# pylint: disable=too-many-lines
"""
The imagespectral.mesma module provides multi-endmember and
endmember-variability spectral unmixing with spectral libraries
(:func:`~rsgispy.imagespectral.endmembers.make_spectral_library`: spectra
grouped into classes, e.g. several vegetation, soil and water spectra):

* :func:`mesma` — Multiple Endmember Spectral Mixture Analysis (Roberts et
  al. 1998): the best of many endmember models per pixel;
* library pruning: :func:`calc_library_ear_masa_cob` and
  :func:`prune_library` (EAR, MASA, CoB) and :func:`select_library_ies`
  (iterative endmember selection);
* :func:`automcu` — Monte Carlo unmixing with endmember bundles (Asner &
  Lobell 2000), giving the mean and spread of each fraction;
* :func:`sunsal` — sparse unmixing with a large library (Bioucas-Dias &
  Figueiredo 2010);
* :func:`elmm` — the extended linear mixing model (Drumetz et al. 2016),
  which scales each endmember per pixel.

The raster functions follow the conventions of
:mod:`rsgispy.imagespectral.unmixing`: a pixel is processed when it is inside
the optional ``valid_msk_img`` and every band is finite, not the input
no-data value and ``> 0``; ``gain`` divides the image and the spectra; every
function has a tile-graph ``*_node`` variant; and pixels that are not
processed are written as ``out_no_data_val`` (``None``: ``-9999`` for float)
in every band. Each pixel's result depends only on that pixel, so results
do not depend on the block size. The error thresholds (``max_rmse``,
``max_resid``) are in the gain-divided units, by default reflectance
``0-1``.

.. versionadded:: 0.5.1
"""

import itertools
import math
import warnings
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy._tilegraph._sample import pixel_keys
from rsgispy._tilegraph._wrap import WrapperDiskSink, run_wrapper_graph
from rsgispy.imageprocess import (
    NodeMeta,
    TileContext,
    TileNode,
    TileTensor,
    compute_spatial_intersection,
    ensure_file_exists,
    open_multi_image_datasets,
)
from rsgispy.imagespectral.endmembers import (
    EndmemberInput,
    _check_gain,
    coerce_endmembers_df,
    coerce_spectral_library,
    library_classes,
)
from rsgispy.imagespectral.unmixing import (
    HAVE_SCIPY,
    _band_nodata,
    _cast_out,
    _check_out_no_data_val,
    _grid_sources,
    _out_dtypes,
    _scipy_fcls_solver,
    _valid_refl_pxls,
)

__all__ = [
    "mesma_models",
    "mesma",
    "mesma_node",
    "calc_library_ear_masa_cob",
    "prune_library",
    "select_library_ies",
    "automcu",
    "automcu_node",
    "sunsal",
    "sunsal_node",
    "elmm",
    "elmm_node",
]

LibraryInput = Union[pd.DataFrame, str]

# ---------------------------------------------------------------------------
# Shared pixel-function node and file runner
# ---------------------------------------------------------------------------

#: ``fn(pxls, pxl_idx) -> (out, ok)``: ``pxls`` the valid, gain-divided pixel
#: spectra ``(n, n_bands)``, ``pxl_idx`` their indices in the image
#: (``row * width + col``); ``out`` the ``(n, n_out)`` results and ``ok`` an
#: optional ``(n,)`` mask of pixels with a result (others are no data).
PixelFn = Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, Optional[np.ndarray]]]


class _PixelFnNode(TileNode):
    """
    Apply a per-pixel function to the valid reflectance pixels of the first
    input (optional mask as the second input).
    """

    # pylint: disable=too-many-instance-attributes,too-many-arguments

    def __init__(
        self,
        inputs: Sequence[TileNode],
        pixel_fn: PixelFn,
        spec: Dict[str, Any],
        *,
        band_nodata: Optional[Sequence[Optional[float]]] = None,
        img_label: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(inputs=tuple(inputs), name=name)
        self.pixel_fn = pixel_fn
        self.n_bands = int(spec["n_bands"])
        self.out_names = list(spec["out_names"])
        self.gain = float(spec["gain"])
        self.valid_msk_val = spec["valid_msk_val"]
        self.out_dtype = np.dtype(spec["out_dtype"])
        self.out_nd = float(spec["out_nd"])
        self.no_data_val = spec["no_data_val"]
        self.band_nodata = list(band_nodata) if band_nodata is not None else None
        self.img_label = img_label
        self._nodatavals: List[Optional[float]] = []

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        n_in = inputs[0].n_bands
        if n_in is not None and int(n_in) != self.n_bands:
            label = self.img_label if self.img_label else f"input of {self.label}"
            raise rsgispy.RSGISPyException(
                f"Input image '{label}' has {n_in} bands, expected {self.n_bands}."
            )
        self._nodatavals = (
            list(self.band_nodata)
            if self.band_nodata is not None
            else _band_nodata(self.no_data_val, inputs[0].nodata, self.n_bands)
        )
        return NodeMeta(
            n_bands=len(self.out_names),
            band_names=tuple(self.out_names),
            dtype=self.out_dtype,
            nodata=self.out_nd,
        )

    def evaluate(
        self,
        inputs: Sequence[TileTensor],
        halo_y: int,
        halo_x: int,
        ctx: TileContext,
        state: Any = None,
    ) -> TileTensor:
        aligned = [t.crop(halo_y, halo_x) for t in inputs]
        img = np.asarray(aligned[0].data, dtype=np.float64)
        n_bands, win_h, win_w = (int(v) for v in img.shape)
        out_flat = np.zeros((win_h * win_w, len(self.out_names)), dtype=np.float64)
        vld = np.ones(win_h * win_w, dtype=bool)
        if len(aligned) > 1:
            vld &= aligned[1].data[0].ravel() == self.valid_msk_val
        img_flat = np.moveaxis(img, 0, -1).reshape(-1, n_bands)
        vld &= _valid_refl_pxls(img_flat, self._nodatavals)
        if np.any(vld):
            loc = np.flatnonzero(vld)
            rows = int(ctx.row_off) + loc // win_w
            cols = int(ctx.col_off) + loc % win_w
            pxl_idx = rows.astype(np.int64) * int(ctx.img_width) + cols
            pxls = img_flat[loc]
            if self.gain != 1.0:
                pxls = pxls / self.gain
            res, res_ok = self.pixel_fn(pxls, pxl_idx)
            out_flat[loc] = res
            if res_ok is not None:
                vld[loc] = res_ok
        return aligned[0].with_data(
            _cast_out(out_flat, vld, win_h, win_w, self.out_dtype, self.out_nd)
        )


def _node_spec(
    n_bands: int, out_names: Sequence[str], params: Dict[str, Any], out_dtype: Any
) -> Dict[str, Any]:
    """The ``spec`` of a :class:`_PixelFnNode` from public keyword arguments."""
    return {
        "n_bands": n_bands,
        "out_names": list(out_names),
        "gain": params["gain"],
        "valid_msk_val": params["valid_msk_val"],
        "out_dtype": np.dtype(out_dtype),
        "out_nd": _check_out_no_data_val(params["out_no_data_val"], out_dtype),
        "no_data_val": params["no_data_val"],
    }


def _build_node(
    source: TileNode,
    pixel_fn: PixelFn,
    spec: Dict[str, Any],
    valid_msk_img: Optional[TileNode],
    name: str,
) -> TileNode:
    """A :class:`_PixelFnNode` with the optional mask node."""
    inputs = [source] + ([valid_msk_img] if valid_msk_img is not None else [])
    return _PixelFnNode(inputs, pixel_fn, spec, name=name)


def _run_pixel_fn(
    input_img: str,
    output_img: str,
    pixel_fn: PixelFn,
    spec: Dict[str, Any],
    params: Dict[str, Any],
) -> None:
    """Run a :class:`_PixelFnNode` on ``input_img`` and write ``output_img``."""
    ensure_file_exists(input_img, "Input image")
    valid_msk_img = params["valid_msk_img"]
    in_paths = [input_img] if valid_msk_img is None else [input_img, valid_msk_img]
    with ExitStack() as stack:
        datasets, paths = open_multi_image_datasets(stack, in_paths)
        src_img = datasets[paths[0]]
        grid = compute_spatial_intersection(datasets)
        if src_img.count != spec["n_bands"]:
            raise rsgispy.RSGISPyException(
                f"Input image '{input_img}' has {src_img.count} bands, expected "
                f"{spec['n_bands']}."
            )
        nodatavals = (
            [params["no_data_val"]] * src_img.count
            if params["no_data_val"] is not None
            else list(src_img.nodatavals)
        )
        msk_dtype = datasets[paths[1]].dtypes[0] if valid_msk_img is not None else None
    sources = _grid_sources(
        paths, grid, [None, 1][: len(paths)], [np.float64, msk_dtype][: len(paths)]
    )
    node = _PixelFnNode(sources, pixel_fn, spec, band_nodata=nodatavals,
                        img_label=input_img)
    sink = WrapperDiskSink(
        node,
        output_img,
        gdalformat=params["gdalformat"],
        datatype=params["datatype"],
        nodata=spec["out_nd"],
        band_names=spec["out_names"],
        calc_stats=params["calc_stats"],
        creation_opts=params["creation_opts"],
    )
    run_wrapper_graph(sink, use_pbar=params["use_pbar"])


# ---------------------------------------------------------------------------
# Library helpers and small solvers
# ---------------------------------------------------------------------------


def _library_arrays(
    library: LibraryInput, gain: float, file_format: Optional[str]
) -> Tuple[pd.DataFrame, np.ndarray, List[str], np.ndarray]:
    """
    ``(library, spectra (n_spec, n_bands), class names, class index of each
    spectrum)``; the spectra are divided by ``gain``.
    """
    lib = coerce_spectral_library(library, gain=_check_gain(gain), file_format=file_format)
    classes = library_classes(lib)
    cls_names = list(dict.fromkeys(classes.tolist()))
    cls_idx = np.array([cls_names.index(c) for c in classes], dtype=np.int64)
    return lib, lib.to_numpy(dtype=np.float64).T, cls_names, cls_idx


def _shade_spectrum(shade: Any, n_bands: int, gain: float) -> Optional[np.ndarray]:
    """The shade spectrum (``None``, ``'zero'`` or ``n_bands`` values / gain)."""
    if shade is None:
        return None
    if isinstance(shade, str):
        if shade.lower() != "zero":
            raise rsgispy.RSGISPyException(
                f"shade must be None, 'zero' or a spectrum, got {shade!r}."
            )
        return np.zeros(n_bands, dtype=np.float64)
    vals = np.asarray(shade, dtype=np.float64).ravel()
    if vals.size != n_bands:
        raise rsgispy.RSGISPyException(
            f"The shade spectrum has {vals.size} values, expected {n_bands}."
        )
    return vals / gain


def _sum_to_one_ls(pxls: np.ndarray, em_arr: np.ndarray) -> np.ndarray:
    """Least squares with the fractions summing to one (signs unconstrained)."""
    gram = em_arr @ em_arr.T
    g_inv = np.linalg.pinv(gram)
    x_u = pxls @ em_arr.T @ g_inv
    g_one = g_inv @ np.ones(em_arr.shape[0])
    denom = float(np.sum(g_one))
    if abs(denom) < 1e-15:
        return x_u
    return x_u + ((1.0 - x_u.sum(axis=1)) / denom)[:, None] * g_one[None, :]


def _solver(name: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The model solver: ``'fcls'`` or ``'sum_to_one'``."""
    key = str(name).lower()
    if key == "fcls":
        rsgispy.check_optional_dep(HAVE_SCIPY, "MESMA solver='fcls'", "scipy", "unmixing")
        return _scipy_fcls_solver
    if key == "sum_to_one":
        return _sum_to_one_ls
    raise rsgispy.RSGISPyException(f"solver must be 'fcls' or 'sum_to_one', got {name!r}.")


def _consec_exceed(resid: np.ndarray, max_resid: float, n_consec: int) -> np.ndarray:
    """``(n,)``: whether ``|resid| > max_resid`` in ``n_consec`` consecutive bands."""
    exceed = np.abs(resid) > max_resid
    n_consec = int(n_consec)
    if n_consec <= 1:
        return np.any(exceed, axis=1)
    if n_consec > exceed.shape[1]:
        return np.zeros(exceed.shape[0], dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(exceed, n_consec, axis=1)
    return np.any(np.all(windows, axis=2), axis=1)


def _model_ok(
    frac: np.ndarray, resid: np.ndarray, rmse: np.ndarray, n_mat: int, cons: Dict[str, Any]
) -> np.ndarray:
    """Pixels where a model passes the constraints ``cons``."""
    ok = np.isfinite(rmse)
    mat = frac[:, :n_mat]
    if cons["min_frac"] is not None:
        ok &= np.all(mat >= cons["min_frac"] - 1e-9, axis=1)
    if cons["max_frac"] is not None:
        ok &= np.all(mat <= cons["max_frac"] + 1e-9, axis=1)
    if frac.shape[1] > n_mat:
        shade = frac[:, n_mat]
        if cons["shade_min"] is not None:
            ok &= shade >= cons["shade_min"] - 1e-9
        if cons["shade_max"] is not None:
            ok &= shade <= cons["shade_max"] + 1e-9
    if cons["max_rmse"] is not None:
        ok &= rmse <= cons["max_rmse"]
    if cons["max_resid"] is not None:
        ok &= ~_consec_exceed(resid, cons["max_resid"], cons["n_consec_bands"])
    return ok


def _fit_model(
    pxls: np.ndarray, em_arr: np.ndarray, solver_fn: Callable
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(fractions, residuals, RMSE)`` of the pixels for one model."""
    frac = solver_fn(pxls, em_arr)
    resid = pxls - frac @ em_arr
    rmse = np.sqrt(np.mean(resid * resid, axis=1))
    return frac, resid, rmse


# ---------------------------------------------------------------------------
# MESMA
# ---------------------------------------------------------------------------


def _enumerate_models(
    cls_idx: np.ndarray, n_classes: int, levels: Sequence[int]
) -> List[Tuple[int, Tuple[int, ...]]]:
    """``(level, spectrum indices)`` of every model, by level then class order."""
    members = [np.flatnonzero(cls_idx == c).tolist() for c in range(n_classes)]
    lvls = sorted({int(v) for v in levels})
    if not lvls or lvls[0] < 1 or lvls[-1] > n_classes:
        raise rsgispy.RSGISPyException(
            f"levels must be between 1 and the number of classes ({n_classes}), "
            f"got {tuple(levels)}."
        )
    models: List[Tuple[int, Tuple[int, ...]]] = []
    for lvl in lvls:
        for combo in itertools.combinations(range(n_classes), lvl):
            for spec_idx in itertools.product(*(members[c] for c in combo)):
                models.append((lvl, tuple(int(i) for i in spec_idx)))
    return models


def mesma_models(
    library: LibraryInput,
    *,
    levels: Sequence[int] = (2, 3),
    shade: Any = None,
    file_format: Optional[str] = None,
) -> pd.DataFrame:
    """
    The endmember models tried by :func:`mesma`: for each level (number of
    classes in a model), every combination of that many classes, with one
    spectrum from each (plus the shade endmember when ``shade`` is given).

    :param library: Spectral library (see
                    :func:`~rsgispy.imagespectral.endmembers.make_spectral_library`)
                    or its file.
    :param levels: Numbers of classes per model (Default = ``(2, 3)``). With a
                   shade endmember, level ``1`` is the classic
                   two-endmember (spectrum + shade) model.
    :param shade: ``None`` (Default), ``'zero'`` or a shade spectrum; only
                  noted in the ``spectra`` column.
    :param file_format: Optional table format of a library file.
    :return: :class:`pandas.DataFrame` with ``model`` (1-based index, as
             written by :func:`mesma`), ``level``, ``classes`` and ``spectra``
             (names joined by ``+``).

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        models = ms.mesma_models("library.csv", levels=(1, 2), shade="zero")
    """
    lib, _, cls_names, cls_idx = _library_arrays(library, 1.0, file_format)
    names = list(lib.columns.get_level_values("spectrum"))
    rows = []
    for m_idx, (lvl, spec_idx) in enumerate(
        _enumerate_models(cls_idx, len(cls_names), levels), start=1
    ):
        spectra = [names[i] for i in spec_idx] + (["shade"] if shade is not None else [])
        rows.append(
            {
                "model": m_idx,
                "level": lvl,
                "classes": "+".join(cls_names[cls_idx[i]] for i in spec_idx),
                "spectra": "+".join(spectra),
            }
        )
    return pd.DataFrame(rows, columns=["model", "level", "classes", "spectra"])


def _mesma_fn(
    lib_arr: np.ndarray,
    cls_idx: np.ndarray,
    n_classes: int,
    models: List[Tuple[int, Tuple[int, ...]]],
    opts: Dict[str, Any],
) -> PixelFn:
    """The per-pixel MESMA function (see :func:`mesma`)."""
    # pylint: disable=too-many-locals
    solver_fn = _solver(opts["solver"])
    shade = opts["shade_spec"]
    gain_thr = float(opts["min_rmse_gain"] or 0.0)

    def _fn(pxls: np.ndarray, _: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_pxl = pxls.shape[0]
        n_out = n_classes + (1 if shade is not None else 0) + 2
        best_out = np.zeros((n_pxl, n_out), dtype=np.float64)
        best_rmse = np.full(n_pxl, np.inf)
        chosen = np.zeros(n_pxl, dtype=bool)
        for lvl in sorted({m[0] for m in models}):
            lvl_rmse = np.full(n_pxl, np.inf)
            lvl_out = np.zeros_like(best_out)
            for m_idx, (m_lvl, spec_idx) in enumerate(models, start=1):
                if m_lvl != lvl:
                    continue
                em_arr = lib_arr[list(spec_idx)]
                if shade is not None:
                    em_arr = np.vstack([em_arr, shade])
                frac, resid, rmse = _fit_model(pxls, em_arr, solver_fn)
                better = _model_ok(frac, resid, rmse, len(spec_idx), opts) & (
                    rmse < lvl_rmse
                )
                if not np.any(better):
                    continue
                lvl_rmse[better] = rmse[better]
                row_out = np.zeros((int(np.sum(better)), n_out))
                for col, s_idx in enumerate(spec_idx):
                    row_out[:, cls_idx[s_idx]] = frac[better, col]
                if shade is not None:
                    row_out[:, n_classes] = frac[better, len(spec_idx)]
                row_out[:, -2] = m_idx
                row_out[:, -1] = rmse[better]
                lvl_out[better] = row_out
            take = np.isfinite(lvl_rmse) & (
                ~chosen | (lvl_rmse < best_rmse - gain_thr)
            )
            best_out[take] = lvl_out[take]
            best_rmse[take] = lvl_rmse[take]
            chosen |= take
        if shade is not None and opts["shade_normalise"]:
            denom = 1.0 - best_out[:, n_classes]
            with np.errstate(divide="ignore", invalid="ignore"):
                best_out[:, :n_classes] = np.where(
                    np.abs(denom)[:, None] > 1e-12,
                    best_out[:, :n_classes] / denom[:, None],
                    0.0,
                )
        return best_out, chosen

    return _fn


def _mesma_setup(
    library: LibraryInput, params: Dict[str, Any]
) -> Tuple[PixelFn, List[str], int, pd.DataFrame]:
    """MESMA pixel function, output band names, band count and model table."""
    gain = _check_gain(params["gain"])
    _, lib_arr, cls_names, cls_idx = _library_arrays(library, gain, params["file_format"])
    n_bands = lib_arr.shape[1]
    models = _enumerate_models(cls_idx, len(cls_names), params["levels"])
    if len(models) > int(params["max_models_warn"]):
        warnings.warn(
            f"MESMA will fit {len(models)} models to every pixel; the run time grows "
            "with the number of models (prune the library or use fewer levels).",
            UserWarning,
            stacklevel=3,
        )
    opts = dict(params)
    opts["shade_spec"] = _shade_spectrum(params["shade"], n_bands, gain)
    pixel_fn = _mesma_fn(lib_arr, cls_idx, len(cls_names), models, opts)
    out_names = cls_names + (["shade"] if params["shade"] is not None else []) + [
        "model",
        "RMSE",
    ]
    table = mesma_models(library, levels=params["levels"], shade=params["shade"],
                         file_format=params["file_format"])
    return pixel_fn, out_names, n_bands, table


def mesma_node(
    source: TileNode,
    library: LibraryInput,
    *,
    levels: Sequence[int] = (2, 3),
    shade: Any = None,
    solver: str = "fcls",
    min_frac: Optional[float] = -0.05,
    max_frac: Optional[float] = 1.05,
    shade_min: Optional[float] = 0.0,
    shade_max: Optional[float] = 0.8,
    max_rmse: Optional[float] = 0.025,
    max_resid: Optional[float] = 0.025,
    n_consec_bands: int = 7,
    min_rmse_gain: Optional[float] = None,
    shade_normalise: bool = False,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    max_models_warn: int = 10000,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`mesma`, with the same parameters and output
    bands (the model table is given by :func:`mesma_models`).

    :param source: Upstream reflectance :class:`~rsgispy.imageprocess.TileNode`.
    :param library: Spectral library or its file.
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param name: Optional node name (Default = ``'mesma'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    The other parameters are those of :func:`mesma`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        import rsgispy.imagespectral.mesma as ms

        node = ms.mesma_node(RasterSource("refl.tif"), "library.csv", shade="zero",
                             levels=(1, 2))
        TileGraph(DiskSink(node, "mesma.tif")).run()
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    pixel_fn, out_names, n_bands, _ = _mesma_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_dtype)
    return _build_node(source, pixel_fn, spec, valid_msk_img, name or "mesma")


def mesma(
    input_img: str,
    output_img: str,
    library: LibraryInput,
    *,
    levels: Sequence[int] = (2, 3),
    shade: Any = None,
    solver: str = "fcls",
    min_frac: Optional[float] = -0.05,
    max_frac: Optional[float] = 1.05,
    shade_min: Optional[float] = 0.0,
    shade_max: Optional[float] = 0.8,
    max_rmse: Optional[float] = 0.025,
    max_resid: Optional[float] = 0.025,
    n_consec_bands: int = 7,
    min_rmse_gain: Optional[float] = None,
    shade_normalise: bool = False,
    out_models_file: Optional[str] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    datatype: int = rsgispy.TYPE_32FLOAT,
    out_no_data_val: Optional[float] = None,
    max_models_warn: int = 10000,
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """
    Multiple Endmember Spectral Mixture Analysis (MESMA; Roberts et al. 1998).

    Each pixel is unmixed with every model of :func:`mesma_models`: for each
    level in ``levels``, every combination of that many classes of the
    library, with one spectrum from each, optionally plus a shade
    (photometric) endmember. The fractions of a model are solved with FCLS
    (``solver='fcls'``, non-negative and summing to one) or least squares
    with the fractions summing to one (``'sum_to_one'``). A model passes
    when its material fractions are in ``[min_frac, max_frac]``, its shade
    fraction in ``[shade_min, shade_max]``, its RMSE is at most
    ``max_rmse``, and its residual is not above ``max_resid`` in
    ``n_consec_bands`` consecutive bands; ``None`` switches a constraint off.
    The passing model with the lowest RMSE is kept. With ``min_rmse_gain``,
    a model of a higher level is preferred only if it lowers the RMSE by
    more than ``min_rmse_gain``, which stops noise from always favouring the
    most complex models.

    The output bands are the fraction of each class (``0`` for classes not
    in the chosen model), the ``shade`` fraction (with a shade endmember),
    the chosen ``model`` (1-based index of :func:`mesma_models`) and its
    ``RMSE``. With ``shade_normalise=True`` the class fractions are divided
    by ``1 - shade``. Pixels where no model passes are written as
    ``out_no_data_val`` in every band, which differs from a valid fraction of
    ``0``.

    All models are fitted to all valid pixels of a block at once (one
    vectorised solve per model). The number of models grows
    combinatorially with the library and the levels, and so does the run
    time: a warning is given above ``max_models_warn`` models; prune the
    library first (:func:`prune_library`, :func:`select_library_ies`).

    Roberts, D.A., Gardner, M., Church, R., Ustin, S., Scheer, G. and Green,
    R.O. (1998) Mapping chaparral in the Santa Monica Mountains using
    multiple endmember spectral mixture models. Remote Sensing of
    Environment, 65(3), 267-279. https://doi.org/10.1016/S0034-4257(98)00037-6

    :param input_img: Path to the input reflectance image.
    :param output_img: Path to the output image.
    :param library: Spectral library (see
                    :func:`~rsgispy.imagespectral.endmembers.make_spectral_library`)
                    or its file (:func:`~rsgispy.imagespectral.endmembers.write_spectral_library`).
    :param levels: Numbers of classes per model (Default = ``(2, 3)``).
    :param shade: ``None`` (Default: no shade endmember), ``'zero'`` (a
                  zero-reflectance shade) or a shade spectrum (``n_bands``
                  values, in the library units).
    :param solver: ``'fcls'`` (Default; requires ``scipy``) or
                   ``'sum_to_one'``.
    :param min_frac: Minimum material fraction (Default = ``-0.05``).
    :param max_frac: Maximum material fraction (Default = ``1.05``).
    :param shade_min: Minimum shade fraction (Default = ``0.0``).
    :param shade_max: Maximum shade fraction (Default = ``0.8``).
    :param max_rmse: Maximum RMSE (Default = ``0.025``).
    :param max_resid: Maximum absolute residual for ``n_consec_bands``
                      consecutive bands (Default = ``0.025``).
    :param n_consec_bands: Number of consecutive bands for ``max_resid``
                           (Default = ``7``).
    :param min_rmse_gain: RMSE reduction a higher-level model must give to
                          replace a lower-level one (Default = ``None``: the
                          lowest RMSE wins).
    :param shade_normalise: If ``True``, divide the class fractions by
                            ``1 - shade`` (Default = ``False``).
    :param out_models_file: Optional CSV path for the model table.
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid
                          pixels (Default = ``1``).
    :param gain: Positive divisor of the image and library spectra
                 (Default = ``1.0``).
    :param file_format: Optional table format of a library file.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param max_models_warn: Warn above this number of models
                            (Default = ``10000``).
    :param calc_stats: If ``True``, populate image statistics and pyramids.
    :param use_pbar: If ``True``, display a tqdm progress bar.
    :param creation_opts: Optional GDAL creation options.
    :return: The model table (:func:`mesma_models`).

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        models = ms.mesma(
            "refl.tif", "mesma.tif", "library.csv", levels=(1, 2), shade="zero",
            out_models_file="mesma_models.csv",
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    _, out_np_dtype = _out_dtypes(datatype)
    pixel_fn, out_names, n_bands, table = _mesma_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_np_dtype)
    _run_pixel_fn(input_img, output_img, pixel_fn, spec, params)
    if out_models_file is not None:
        table.to_csv(out_models_file, index=False)
    return table


# ---------------------------------------------------------------------------
# Library pruning
# ---------------------------------------------------------------------------


def _pairwise_models(
    lib_arr: np.ndarray, ref_arr: np.ndarray, shade: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Model every reference spectrum ``j`` with every library spectrum ``i``
    (optionally with a zero shade): ``(fraction, RMSE, residual-free
    angle)`` matrices ``(n_lib, n_ref)``.
    """
    dots = lib_arr @ ref_arr.T  # (n_lib, n_ref)
    lib_sq = np.einsum("ij,ij->i", lib_arr, lib_arr)
    ref_sq = np.einsum("ij,ij->i", ref_arr, ref_arr)
    n_bands = lib_arr.shape[1]
    if shade:
        frac = dots / np.maximum(lib_sq, 1e-30)[:, None]
        sq_err = ref_sq[None, :] - 2.0 * frac * dots + frac**2 * lib_sq[:, None]
    else:
        frac = np.ones_like(dots)
        sq_err = ref_sq[None, :] - 2.0 * dots + lib_sq[:, None]
    rmse = np.sqrt(np.maximum(sq_err, 0.0) / n_bands)
    cos = dots / np.maximum(np.sqrt(lib_sq[:, None] * ref_sq[None, :]), 1e-30)
    return frac, rmse, np.arccos(np.clip(cos, -1.0, 1.0))


def calc_library_ear_masa_cob(
    library: LibraryInput,
    *,
    shade: bool = True,
    min_frac: Optional[float] = -0.05,
    max_frac: Optional[float] = 1.05,
    max_rmse: Optional[float] = 0.025,
    gain: float = 1.0,
    file_format: Optional[str] = None,
) -> pd.DataFrame:
    """
    Score every spectrum of a library by how well it models the other
    spectra, for choosing representative endmembers (:func:`prune_library`).

    Each spectrum :math:`j` is modelled by each spectrum :math:`i` alone
    (with a zero-reflectance shade when ``shade=True``, so :math:`j \\approx
    f\\, s_i`; otherwise :math:`j \\approx s_i`). For spectrum :math:`i`:

    * ``ear``: the Endmember Average RMSE (Dennison & Roberts 2003), the mean
      RMSE of modelling the other spectra of its class; ``out_ear`` the same
      for the spectra of the other classes;
    * ``masa``: the Minimum Average Spectral Angle (Dennison et al. 2004),
      the mean spectral angle (radians) to the other spectra of its class;
      ``out_masa`` to the other classes;
    * ``in_cob`` / ``out_cob``: the Count-based Endmember Selection (CoB;
      Roberts et al. 2003) counts of spectra of its class / of other classes
      it models within the fraction range ``[min_frac, max_frac]`` and
      ``max_rmse``; ``cobi`` = (``in_cob`` / other spectra in its class) /
      (``out_cob`` / spectra in other classes), infinite when ``out_cob`` is
      0.

    Classes with one spectrum have ``NaN`` in-class scores.

    Dennison, P.E. and Roberts, D.A. (2003) Endmember selection for multiple
    endmember spectral mixture analysis using endmember average RMSE. Remote
    Sensing of Environment, 87(2-3), 123-135.
    https://doi.org/10.1016/S0034-4257(03)00135-4

    Dennison, P.E., Halligan, K.Q. and Roberts, D.A. (2004) A comparison of
    error metrics and constraints for multiple endmember spectral mixture
    analysis and spectral angle mapper. Remote Sensing of Environment,
    93(3), 359-367. https://doi.org/10.1016/j.rse.2004.07.013

    Roberts, D.A., Dennison, P.E., Gardner, M.E., Hetzel, Y., Ustin, S.L. and
    Lee, C.T. (2003) Evaluation of the potential of Hyperion for fire danger
    assessment by comparison to the Airborne Visible/Infrared Imaging
    Spectrometer. IEEE Transactions on Geoscience and Remote Sensing, 41(6),
    1297-1310. https://doi.org/10.1109/TGRS.2003.812904

    :param library: Spectral library or its file.
    :param shade: Model with a zero-reflectance shade (Default = ``True``).
    :param min_frac: Minimum fraction for CoB (Default = ``-0.05``; ``None``
                     for no limit).
    :param max_frac: Maximum fraction for CoB (Default = ``1.05``).
    :param max_rmse: Maximum RMSE for CoB (Default = ``0.025``).
    :param gain: Positive divisor of the library spectra (Default = ``1.0``).
    :param file_format: Optional table format of a library file.
    :return: :class:`pandas.DataFrame` indexed by spectrum name with
             ``class``, ``ear``, ``masa``, ``in_cob``, ``out_cob``, ``cobi``,
             ``out_ear`` and ``out_masa``.

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        scores = ms.calc_library_ear_masa_cob("library.csv")
    """
    # pylint: disable=too-many-arguments,too-many-locals
    lib, lib_arr, cls_names, cls_idx = _library_arrays(library, gain, file_format)
    frac, rmse, angle = _pairwise_models(lib_arr, lib_arr, shade)
    same = cls_idx[:, None] == cls_idx[None, :]
    not_self = ~np.eye(len(cls_idx), dtype=bool)
    in_mask = same & not_self
    out_mask = ~same
    passing = np.ones_like(rmse, dtype=bool)
    if min_frac is not None:
        passing &= frac >= min_frac
    if max_frac is not None:
        passing &= frac <= max_frac
    if max_rmse is not None:
        passing &= rmse <= max_rmse

    def _mean(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
        cnt = mask.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, np.sum(np.where(mask, vals, 0.0), axis=1) / cnt, np.nan)

    n_in = in_mask.sum(axis=1)
    n_out = out_mask.sum(axis=1)
    in_cob = np.sum(passing & in_mask, axis=1)
    out_cob = np.sum(passing & out_mask, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cobi = np.where(
            n_in > 0,
            (in_cob / np.maximum(n_in, 1)) / (out_cob / np.maximum(n_out, 1)),
            np.nan,
        )
    return pd.DataFrame(
        {
            "class": [cls_names[c] for c in cls_idx],
            "ear": _mean(rmse, in_mask),
            "masa": _mean(angle, in_mask),
            "in_cob": in_cob,
            "out_cob": out_cob,
            "cobi": cobi,
            "out_ear": _mean(rmse, out_mask),
            "out_masa": _mean(angle, out_mask),
        },
        index=pd.Index(list(lib.columns.get_level_values("spectrum")), name="spectrum"),
    )


def prune_library(
    library: LibraryInput,
    *,
    method: str = "ear",
    n_per_class: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    **score_kwargs: Any,
) -> pd.DataFrame:
    """
    Keep the ``n_per_class`` most representative spectra of each class, by
    the scores of :func:`calc_library_ear_masa_cob`: ``'ear'`` (lowest EAR),
    ``'masa'`` (lowest MASA), ``'cob'`` (highest in-CoB, ties by CoBI) or
    ``'cobi'`` (highest CoBI). Classes with no more than ``n_per_class``
    spectra are kept whole.

    :param library: Spectral library or its file.
    :param method: ``'ear'`` (Default), ``'masa'``, ``'cob'`` or ``'cobi'``.
    :param n_per_class: Spectra kept per class (Default = ``1``).
    :param gain: Positive divisor of the library spectra for the scores, so
                 that ``max_rmse`` is in reflectance ``0-1`` (Default =
                 ``1.0``); the returned spectra keep the input units.
    :param file_format: Optional table format of a library file.
    :param score_kwargs: Keyword arguments of
                         :func:`calc_library_ear_masa_cob` (``shade``,
                         ``min_frac``, ``max_frac``, ``max_rmse``).
    :return: The pruned spectral library (in the input units), in the
             original column order.

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        small_lib = ms.prune_library("library.csv", method="ear", n_per_class=3)
    """
    key = str(method).lower()
    if key not in ("ear", "masa", "cob", "cobi"):
        raise rsgispy.RSGISPyException(
            f"method must be 'ear', 'masa', 'cob' or 'cobi', got {method!r}."
        )
    if int(n_per_class) < 1:
        raise rsgispy.RSGISPyException("n_per_class must be at least 1.")
    lib = coerce_spectral_library(library, file_format=file_format)
    scores = calc_library_ear_masa_cob(lib, gain=gain, **score_kwargs)
    keep: List[str] = []
    for _, grp in scores.groupby("class", sort=False):
        if key in ("ear", "masa"):
            ranked = grp.sort_values(key, na_position="last", kind="stable")
        elif key == "cob":
            ranked = grp.sort_values(["in_cob", "cobi"], ascending=False, kind="stable")
        else:
            ranked = grp.sort_values("cobi", ascending=False, na_position="last",
                                     kind="stable")
        keep.extend(ranked.index[: int(n_per_class)])
    names = lib.columns.get_level_values("spectrum")
    return lib.loc[:, [n in set(keep) for n in names]]


def _cohen_kappa(true: np.ndarray, pred: np.ndarray) -> float:
    """Cohen's kappa of integer labels (``-1`` = unclassified, its own category)."""
    cats = np.unique(np.concatenate([true, pred]))
    p_obs = float(np.mean(true == pred))
    p_exp = float(sum(np.mean(true == c) * np.mean(pred == c) for c in cats))
    if math.isclose(p_exp, 1.0):
        return 1.0 if p_obs == 1.0 else 0.0
    return (p_obs - p_exp) / (1.0 - p_exp)


def select_library_ies(
    library: LibraryInput,
    *,
    criterion: str = "kappa",
    ref_spectra: Optional[pd.DataFrame] = None,
    ref_classes: Optional[Sequence[str]] = None,
    shade: bool = True,
    min_frac: Optional[float] = -0.05,
    max_frac: Optional[float] = 1.05,
    max_rmse: Optional[float] = 0.025,
    min_gain: float = 1e-4,
    max_iter: int = 200,
    gain: float = 1.0,
    file_format: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Iterative Endmember Selection (IES; Schaaf et al. 2011): build the subset
    of library spectra that best classifies reference spectra.

    Each reference spectrum is modelled by each selected spectrum alone
    (with a zero shade when ``shade=True``); it is assigned the class of the
    lowest-RMSE model within the fraction range and ``max_rmse`` (or left
    unclassified). Starting from an empty set, IES repeatedly adds the
    library spectrum that most improves the score, then removes any
    selected spectrum whose removal improves it, until no addition improves
    the score by more than ``min_gain``. The score is Cohen's kappa of the
    classification (``criterion='kappa'``, unclassified spectra count as a
    separate category) or minus the mean RMSE of the best models
    (``'rmse'``, unclassified spectra counting ``max_rmse``). The reference
    spectra are by default the library itself, each spectrum not being
    modelled by itself (leave-one-out), as in the paper; training spectra
    from an image can be given instead.

    Schaaf, A.N., Dennison, P.E., Fryer, G.K., Roth, K.L. and Roberts, D.A.
    (2011) Mapping plant functional types at multiple spatial resolutions
    using imaging spectrometer data. GIScience & Remote Sensing, 48(3),
    324-344. https://doi.org/10.2747/1548-1603.48.3.324

    :param library: Spectral library or its file.
    :param criterion: ``'kappa'`` (Default) or ``'rmse'``.
    :param ref_spectra: Optional reference spectra (bands as rows, in the
                        library units) instead of the library itself.
    :param ref_classes: Classes of ``ref_spectra`` (required with it).
    :param shade: Model with a zero-reflectance shade (Default = ``True``).
    :param min_frac: Minimum fraction (Default = ``-0.05``).
    :param max_frac: Maximum fraction (Default = ``1.05``).
    :param max_rmse: Maximum RMSE (Default = ``0.025``).
    :param min_gain: Minimum score improvement to keep adding spectra
                     (Default = ``1e-4``).
    :param max_iter: Maximum number of additions (Default = ``200``).
    :param gain: Positive divisor of the library (and reference) spectra for
                 the modelling, so that ``max_rmse`` is in reflectance ``0-1``;
                 the returned spectra keep the input units.
    :param file_format: Optional table format of a library file.
    :return: ``(library_subset, history)``: the selected spectral library and
             a :class:`pandas.DataFrame` of the steps (``iteration``,
             ``action`` (``'add'`` / ``'remove'``), ``spectrum``, ``score``).

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        ies_lib, history = ms.select_library_ies("library.csv")
    """
    # pylint: disable=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
    key = str(criterion).lower()
    if key not in ("kappa", "rmse"):
        raise rsgispy.RSGISPyException(f"criterion must be 'kappa' or 'rmse', got {criterion!r}.")
    lib, lib_arr, cls_names, cls_idx = _library_arrays(library, gain, file_format)
    names = list(lib.columns.get_level_values("spectrum"))
    if ref_spectra is None:
        ref_arr, ref_idx, self_ref = lib_arr, cls_idx, True
    else:
        if ref_classes is None or len(ref_classes) != ref_spectra.shape[1]:
            raise rsgispy.RSGISPyException("ref_classes must give one class per reference spectrum.")
        ref_df = coerce_endmembers_df(ref_spectra, gain=gain)
        ref_arr = ref_df.to_numpy(dtype=np.float64).T
        unknown = sorted(set(map(str, ref_classes)) - set(cls_names))
        if unknown:
            raise rsgispy.RSGISPyException(f"Reference classes {unknown} are not in the library.")
        ref_idx = np.array([cls_names.index(str(c)) for c in ref_classes])
        self_ref = False
    frac, rmse, _ = _pairwise_models(lib_arr, ref_arr, shade)
    usable = np.ones_like(rmse, dtype=bool)
    if min_frac is not None:
        usable &= frac >= min_frac
    if max_frac is not None:
        usable &= frac <= max_frac
    if max_rmse is not None:
        usable &= rmse <= max_rmse
    if self_ref:
        np.fill_diagonal(usable, False)
    cost = np.where(usable, rmse, np.inf)
    penalty = float(max_rmse) if max_rmse is not None else float(np.nanmax(rmse))

    def _score(sel: List[int]) -> float:
        if not sel:
            return -np.inf
        sub = cost[sel]
        best = np.argmin(sub, axis=0)
        best_cost = sub[best, np.arange(sub.shape[1])]
        pred = np.where(np.isfinite(best_cost), cls_idx[np.asarray(sel)[best]], -1)
        if key == "kappa":
            return _cohen_kappa(ref_idx, pred)
        return -float(np.mean(np.where(np.isfinite(best_cost), best_cost, penalty)))

    selected: List[int] = []
    current = -np.inf
    history = []
    for iteration in range(1, int(max_iter) + 1):
        cand = [i for i in range(len(names)) if i not in selected]
        if not cand:
            break
        scores = [_score(selected + [i]) for i in cand]
        best_i = int(np.argmax(scores))
        if scores[best_i] <= current + min_gain:
            break
        selected.append(cand[best_i])
        current = scores[best_i]
        history.append((iteration, "add", names[cand[best_i]], current))
        for i in list(selected[:-1]):
            reduced = [s for s in selected if s != i]
            red_score = _score(reduced)
            if red_score > current:
                selected = reduced
                current = red_score
                history.append((iteration, "remove", names[i], current))
    hist_df = pd.DataFrame(history, columns=["iteration", "action", "spectrum", "score"])
    keep = set(selected)
    orig = coerce_spectral_library(library, file_format=file_format)
    return orig.loc[:, [i in keep for i in range(len(names))]], hist_df


# ---------------------------------------------------------------------------
# AutoMCU
# ---------------------------------------------------------------------------


def _automcu_fn(
    lib_arr: np.ndarray,
    cls_idx: np.ndarray,
    n_classes: int,
    opts: Dict[str, Any],
) -> PixelFn:
    """The per-pixel AutoMCU function (see :func:`automcu`)."""
    solver_fn = _solver(opts["solver"])
    members = [np.flatnonzero(cls_idx == c) for c in range(n_classes)]
    sizes = np.array([m.size for m in members], dtype=np.uint64)
    shade = opts["shade_spec"]
    n_iter = int(opts["n_iter"])
    seed = int(opts["seed"])

    def _fn(pxls: np.ndarray, pxl_idx: np.ndarray) -> Tuple[np.ndarray, None]:
        n_pxl = pxls.shape[0]
        n_frac = n_classes + (1 if shade is not None else 0)
        sum_f = np.zeros((n_pxl, n_frac))
        sum_f2 = np.zeros((n_pxl, n_frac))
        sum_rmse = np.zeros(n_pxl)
        for it in range(n_iter):
            draws = np.empty((n_pxl, n_classes), dtype=np.int64)
            for c_i in range(n_classes):
                keys = pixel_keys(pxl_idx, seed + it * n_classes + c_i)
                draws[:, c_i] = members[c_i][(keys % sizes[c_i]).astype(np.int64)]
            combos, inverse = np.unique(draws, axis=0, return_inverse=True)
            for k, combo in enumerate(combos):
                sel = np.flatnonzero(inverse.ravel() == k)
                em_arr = lib_arr[combo]
                if shade is not None:
                    em_arr = np.vstack([em_arr, shade])
                frac, _, rmse = _fit_model(pxls[sel], em_arr, solver_fn)
                sum_f[sel] += frac
                sum_f2[sel] += frac * frac
                sum_rmse[sel] += rmse
        mean_f = sum_f / n_iter
        std_f = np.sqrt(np.maximum(sum_f2 / n_iter - mean_f**2, 0.0))
        return np.hstack([mean_f, std_f, (sum_rmse / n_iter)[:, None]]), None

    return _fn


def _automcu_setup(
    library: LibraryInput, params: Dict[str, Any]
) -> Tuple[PixelFn, List[str], int]:
    """AutoMCU pixel function, output band names and band count."""
    gain = _check_gain(params["gain"])
    if int(params["n_iter"]) < 1:
        raise rsgispy.RSGISPyException("n_iter must be at least 1.")
    _, lib_arr, cls_names, cls_idx = _library_arrays(library, gain, params["file_format"])
    opts = dict(params)
    opts["shade_spec"] = _shade_spectrum(params["shade"], lib_arr.shape[1], gain)
    opts["seed"] = (
        int(params["rnd_seed"])
        if params["rnd_seed"] is not None
        else int(np.random.default_rng().integers(0, 2**62))
    )
    frac_names = cls_names + (["shade"] if params["shade"] is not None else [])
    out_names = [f"{n}_mean" for n in frac_names] + [f"{n}_std" for n in frac_names] + [
        "RMSE"
    ]
    return _automcu_fn(lib_arr, cls_idx, len(cls_names), opts), out_names, lib_arr.shape[1]


def automcu_node(
    source: TileNode,
    library: LibraryInput,
    *,
    n_iter: int = 50,
    shade: Any = None,
    solver: str = "fcls",
    rnd_seed: Optional[int] = None,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`automcu`, with the same parameters and output
    bands.

    :param source: Upstream reflectance :class:`~rsgispy.imageprocess.TileNode`.
    :param library: Spectral library or its file.
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param name: Optional node name (Default = ``'automcu'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    The other parameters are those of :func:`automcu`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        import rsgispy.imagespectral.mesma as ms

        node = ms.automcu_node(RasterSource("refl.tif"), "library.csv", rnd_seed=42)
        TileGraph(DiskSink(node, "automcu.tif")).run()
    """
    # pylint: disable=too-many-arguments,unused-argument
    params = dict(locals())
    pixel_fn, out_names, n_bands = _automcu_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_dtype)
    return _build_node(source, pixel_fn, spec, valid_msk_img, name or "automcu")


def automcu(
    input_img: str,
    output_img: str,
    library: LibraryInput,
    *,
    n_iter: int = 50,
    shade: Any = None,
    solver: str = "fcls",
    rnd_seed: Optional[int] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    datatype: int = rsgispy.TYPE_32FLOAT,
    out_no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Monte Carlo spectral unmixing with endmember bundles (AutoMCU; Asner &
    Lobell 2000).

    Each class of the library is a bundle of spectra. Every pixel is unmixed
    ``n_iter`` times, each time with one spectrum drawn at random from every
    bundle (optionally plus a shade endmember), and the fractions are
    summarised over the draws. The draws of a pixel depend only on its
    position and ``rnd_seed``, so the result does not depend on the block
    size. The output bands are the mean fraction of each class
    (``<class>_mean``), its standard deviation over the draws
    (``<class>_std``, the uncertainty due to the endmember variability) and
    the mean ``RMSE``.

    Asner, G.P. and Lobell, D.B. (2000) A biogeophysical approach for
    automated SWIR unmixing of soils and vegetation. Remote Sensing of
    Environment, 74(1), 99-112. https://doi.org/10.1016/S0034-4257(00)00126-7

    :param input_img: Path to the input reflectance image.
    :param output_img: Path to the output image.
    :param library: Spectral library or its file.
    :param n_iter: Number of draws per pixel (Default = ``50``).
    :param shade: ``None`` (Default), ``'zero'`` or a shade spectrum.
    :param solver: ``'fcls'`` (Default; requires ``scipy``) or
                   ``'sum_to_one'``.
    :param rnd_seed: Optional seed of the draws (``None``: random).
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid
                          pixels (Default = ``1``).
    :param gain: Positive divisor of the image and library spectra
                 (Default = ``1.0``).
    :param file_format: Optional table format of a library file.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids.
    :param use_pbar: If ``True``, display a tqdm progress bar.
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        ms.automcu("refl.tif", "automcu.tif", "library.csv", n_iter=100, rnd_seed=42)
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    _, out_np_dtype = _out_dtypes(datatype)
    pixel_fn, out_names, n_bands = _automcu_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_np_dtype)
    _run_pixel_fn(input_img, output_img, pixel_fn, spec, params)


# ---------------------------------------------------------------------------
# SUnSAL
# ---------------------------------------------------------------------------


def _sunsal_solve(pxls: np.ndarray, lib_arr: np.ndarray, opts: Dict[str, Any]) -> np.ndarray:
    """
    ADMM for ``min 1/2 ||A x - y||^2 + lambda ||x||_1`` (optionally
    ``x >= 0`` and ``sum(x) = 1``), per pixel: each pixel stops on its own
    primal and dual residuals, so a result does not depend on the others.
    """
    # pylint: disable=too-many-locals
    lam, mu = float(opts["lambda_"]), float(opts["mu"])
    m_spec = lib_arr.shape[0]
    a_ty = pxls @ lib_arr.T  # (n, m)
    inv_f = np.linalg.inv(lib_arr @ lib_arr.T + mu * np.eye(m_spec))
    aux = inv_f @ np.ones(m_spec)
    aux_sum = float(np.sum(aux))
    x_mat = a_ty @ inv_f
    z_mat = x_mat.copy()
    if opts["positivity"]:
        z_mat = np.maximum(z_mat, 0.0)
    d_mat = np.zeros_like(x_mat)
    active = np.ones(pxls.shape[0], dtype=bool)
    tol = float(opts["tol"]) * math.sqrt(m_spec)
    for _ in range(int(opts["max_iter"])):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        w_mat = (a_ty[idx] + mu * (z_mat[idx] + d_mat[idx])) @ inv_f
        if opts["sum_to_one"]:
            w_mat = w_mat - ((w_mat.sum(axis=1) - 1.0) / aux_sum)[:, None] * aux[None, :]
        z_old = z_mat[idx]
        v_mat = w_mat - d_mat[idx]
        z_new = np.sign(v_mat) * np.maximum(np.abs(v_mat) - lam / mu, 0.0)
        if opts["positivity"]:
            z_new = np.maximum(z_new, 0.0)
        d_mat[idx] -= w_mat - z_new
        x_mat[idx] = w_mat
        z_mat[idx] = z_new
        res_p = np.linalg.norm(w_mat - z_new, axis=1)
        res_d = mu * np.linalg.norm(z_new - z_old, axis=1)
        active[idx[(res_p < tol) & (res_d < tol)]] = False
    return z_mat


def _sunsal_setup(
    library: Union[LibraryInput, EndmemberInput], params: Dict[str, Any]
) -> Tuple[PixelFn, List[str], int]:
    """SUnSAL pixel function, output band names and band count."""
    gain = _check_gain(params["gain"])
    if not float(params["mu"]) > 0.0 or not float(params["tol"]) > 0.0:
        raise rsgispy.RSGISPyException("mu and tol must be positive.")
    if not float(params["lambda_"]) >= 0.0:
        raise rsgispy.RSGISPyException("lambda_ must not be negative.")
    try:
        lib, lib_arr, cls_names, cls_idx = _library_arrays(library, gain, params["file_format"])
        spec_names = list(lib.columns.get_level_values("spectrum"))
    except rsgispy.RSGISPyException:
        if params["sum_classes"]:
            raise
        flat = coerce_endmembers_df(library, gain=gain, file_format=params["file_format"])
        lib_arr = flat.to_numpy(dtype=np.float64).T
        spec_names = list(flat.columns)
        cls_names, cls_idx = spec_names, np.arange(len(spec_names))
    opts = dict(params)

    def _fn(pxls: np.ndarray, _: np.ndarray) -> Tuple[np.ndarray, None]:
        abund = _sunsal_solve(pxls, lib_arr, opts)
        if params["sum_classes"]:
            summed = np.zeros((abund.shape[0], len(cls_names)))
            for c_i in range(len(cls_names)):
                summed[:, c_i] = abund[:, cls_idx == c_i].sum(axis=1)
            abund = summed
        return abund, None

    out_names = cls_names if params["sum_classes"] else spec_names
    return _fn, list(out_names), lib_arr.shape[1]


def sunsal_node(
    source: TileNode,
    library: Union[LibraryInput, EndmemberInput],
    *,
    lambda_: float = 1e-4,
    positivity: bool = True,
    sum_to_one: bool = False,
    mu: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-5,
    sum_classes: bool = False,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`sunsal`, with the same parameters and output
    bands.

    :param source: Upstream reflectance :class:`~rsgispy.imageprocess.TileNode`.
    :param library: Spectral library, plain endmember table, or their file.
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param name: Optional node name (Default = ``'sunsal'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    The other parameters are those of :func:`sunsal`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        import rsgispy.imagespectral.mesma as ms

        node = ms.sunsal_node(RasterSource("refl.tif"), "library.csv", sum_classes=True)
        TileGraph(DiskSink(node, "sunsal.tif")).run()
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    pixel_fn, out_names, n_bands = _sunsal_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_dtype)
    return _build_node(source, pixel_fn, spec, valid_msk_img, name or "sunsal")


def sunsal(
    input_img: str,
    output_img: str,
    library: Union[LibraryInput, EndmemberInput],
    *,
    lambda_: float = 1e-4,
    positivity: bool = True,
    sum_to_one: bool = False,
    mu: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-5,
    sum_classes: bool = False,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    datatype: int = rsgispy.TYPE_32FLOAT,
    out_no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Sparse unmixing by variable splitting and augmented Lagrangian (SUnSAL;
    Bioucas-Dias & Figueiredo 2010).

    Each pixel :math:`y` is unmixed with all spectra :math:`A` of a (large)
    library at once by solving :math:`\\min_x \\frac{1}{2}\\|Ax - y\\|^2 +
    \\lambda \\|x\\|_1`, optionally with :math:`x \\ge 0`
    (``positivity``) and :math:`\\sum x = 1` (``sum_to_one``), with the
    alternating direction method of multipliers (ADMM, penalty ``mu``). The
    :math:`\\ell_1` term makes most abundances zero, so the method picks the
    few library spectra present in each pixel. A pixel stops when its primal
    and dual residuals are below ``tol`` (scaled by the square root of the
    library size), or after ``max_iter`` iterations. The output has one
    band per library spectrum, or per class with ``sum_classes=True``.

    The spatially regularised SUnSAL-TV is not provided: its total-variation
    term couples every pixel to its neighbours across the whole image, which
    block-by-block processing cannot reproduce.

    Bioucas-Dias, J.M. and Figueiredo, M.A.T. (2010) Alternating direction
    algorithms for constrained sparse regression: application to
    hyperspectral unmixing. 2nd Workshop on Hyperspectral Image and Signal
    Processing: Evolution in Remote Sensing (WHISPERS), 1-4.
    https://doi.org/10.1109/WHISPERS.2010.5594963

    :param input_img: Path to the input reflectance image.
    :param output_img: Path to the output image.
    :param library: Spectral library, plain endmember table (bands as rows),
                    or their file. ``sum_classes`` needs a library.
    :param lambda_: Weight of the sparsity (:math:`\\ell_1`) term
                    (Default = ``1e-4``, for reflectance ``0-1``).
    :param positivity: Constrain the abundances to be non-negative
                       (Default = ``True``).
    :param sum_to_one: Constrain the abundances to sum to one
                       (Default = ``False``).
    :param mu: ADMM penalty parameter (Default = ``0.01``).
    :param max_iter: Maximum ADMM iterations (Default = ``1000``).
    :param tol: Convergence tolerance (Default = ``1e-5``).
    :param sum_classes: If ``True``, write the abundance summed per class
                        (Default = ``False``: one band per spectrum).
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid
                          pixels (Default = ``1``).
    :param gain: Positive divisor of the image and library spectra
                 (Default = ``1.0``).
    :param file_format: Optional table format of a library file.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids.
    :param use_pbar: If ``True``, display a tqdm progress bar.
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        ms.sunsal("refl.tif", "sunsal.tif", "library.csv", lambda_=1e-4,
                  sum_classes=True)
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    _, out_np_dtype = _out_dtypes(datatype)
    pixel_fn, out_names, n_bands = _sunsal_setup(library, params)
    spec = _node_spec(n_bands, out_names, params, out_np_dtype)
    _run_pixel_fn(input_img, output_img, pixel_fn, spec, params)


# ---------------------------------------------------------------------------
# ELMM
# ---------------------------------------------------------------------------


def _project_simplex(vals: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row of ``vals`` onto the probability simplex."""
    n_cols = vals.shape[1]
    srt = -np.sort(-vals, axis=1)
    css = np.cumsum(srt, axis=1) - 1.0
    ind = np.arange(1, n_cols + 1)
    cond = srt - css / ind > 0
    rho = n_cols - 1 - np.argmax(cond[:, ::-1], axis=1)
    theta = css[np.arange(vals.shape[0]), rho] / (rho + 1.0)
    return np.maximum(vals - theta[:, None], 0.0)


def _elmm_solve(
    pxls: np.ndarray, em_arr: np.ndarray, opts: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ELMM with fixed reference endmembers: alternate the abundances
    (simplex-constrained least squares, accelerated projected gradient) and
    the per-pixel scaling factors (regularised least squares).
    """
    # pylint: disable=too-many-locals
    lam = float(opts["lambda_psi"])
    n_pxl, n_em = pxls.shape[0], em_arr.shape[0]
    gram = em_arr @ em_arr.T  # (P, P)
    s_ty = pxls @ em_arr.T  # (n, P)
    abund = _scipy_fcls_solver(pxls, em_arr) if HAVE_SCIPY else np.full((n_pxl, n_em), 1.0 / n_em)
    psi = np.ones((n_pxl, n_em))
    eye = np.eye(n_em)[None]
    for _ in range(int(opts["max_outer"])):
        # Scaling: (M^T M + lambda I) psi = M^T y + lambda 1, M = S diag(a).
        lhs = abund[:, :, None] * abund[:, None, :] * gram[None] + lam * eye
        rhs = abund * s_ty + lam
        psi = np.maximum(np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0], 1e-6)
        # Abundances: min 1/2 a^T G a - c^T a on the simplex, G = diag(psi) S S^T diag(psi).
        g_mat = psi[:, :, None] * psi[:, None, :] * gram[None]
        c_vec = psi * s_ty
        step = 1.0 / np.maximum(np.linalg.eigvalsh(g_mat)[:, -1], 1e-12)
        a_prev = abund.copy()
        y_mat = abund.copy()
        t_k = 1.0
        for _ in range(int(opts["max_inner"])):
            grad = np.einsum("nij,nj->ni", g_mat, y_mat) - c_vec
            a_new = _project_simplex(y_mat - step[:, None] * grad)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            y_mat = a_new + ((t_k - 1.0) / t_new) * (a_new - a_prev)
            a_prev, t_k = a_new, t_new
        abund = a_prev
    return abund, psi


def _elmm_setup(
    endmembers: EndmemberInput, params: Dict[str, Any]
) -> Tuple[PixelFn, List[str], int]:
    """ELMM pixel function, output band names and band count."""
    gain = _check_gain(params["gain"])
    if not float(params["lambda_psi"]) > 0.0:
        raise rsgispy.RSGISPyException("lambda_psi must be positive.")
    em_df = coerce_endmembers_df(endmembers, gain=gain, file_format=params["file_format"])
    em_arr = em_df.to_numpy(dtype=np.float64).T
    names = [str(c) for c in em_df.columns]
    opts = dict(params)

    def _fn(pxls: np.ndarray, _: np.ndarray) -> Tuple[np.ndarray, None]:
        abund, psi = _elmm_solve(pxls, em_arr, opts)
        pred = np.einsum("np,pb->nb", abund * psi, em_arr)
        rmse = np.sqrt(np.mean((pxls - pred) ** 2, axis=1))
        return np.hstack([abund, psi, rmse[:, None]]), None

    out_names = names + [f"{n}_scale" for n in names] + ["RMSE"]
    return _fn, out_names, em_arr.shape[1]


def elmm_node(
    source: TileNode,
    endmembers: EndmemberInput,
    *,
    lambda_psi: float = 0.1,
    max_outer: int = 20,
    max_inner: int = 50,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`elmm`, with the same parameters and output
    bands.

    :param source: Upstream reflectance :class:`~rsgispy.imageprocess.TileNode`.
    :param endmembers: Reference endmember table (bands as rows) or file.
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param name: Optional node name (Default = ``'elmm'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    The other parameters are those of :func:`elmm`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        import rsgispy.imagespectral.mesma as ms

        node = ms.elmm_node(RasterSource("refl.tif"), "endmembers.csv")
        TileGraph(DiskSink(node, "elmm.tif")).run()
    """
    # pylint: disable=too-many-arguments,unused-argument
    params = dict(locals())
    pixel_fn, out_names, n_bands = _elmm_setup(endmembers, params)
    spec = _node_spec(n_bands, out_names, params, out_dtype)
    return _build_node(source, pixel_fn, spec, valid_msk_img, name or "elmm")


def elmm(
    input_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
    lambda_psi: float = 0.1,
    max_outer: int = 20,
    max_inner: int = 50,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    datatype: int = rsgispy.TYPE_32FLOAT,
    out_no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Unmix with the extended linear mixing model (ELMM; Drumetz et al. 2016),
    with fixed reference endmembers.

    Each pixel is modelled as :math:`y = \\sum_p a_p \\psi_p s_p`: the
    reference endmembers :math:`s_p` are scaled by per-pixel factors
    :math:`\\psi_p > 0`, which absorb illumination and topographic
    variation, and the abundances :math:`a` are non-negative and sum to one.
    The problem :math:`\\min \\frac{1}{2}\\|y - S\\,\\mathrm{diag}(\\psi)\\,a\\|^2
    + \\frac{\\lambda_\\psi}{2}\\|\\psi - 1\\|^2` is solved per pixel by
    alternating the scaling factors (a regularised linear least-squares
    problem, solved exactly) and the abundances (simplex-constrained least
    squares, ``max_inner`` accelerated projected-gradient steps), starting
    from FCLS, for ``max_outer`` rounds. The paper's spatial regularisation
    of the abundances is not used, so each pixel is independent and the
    result does not depend on the block size. A large ``lambda_psi`` keeps
    :math:`\\psi \\approx 1`, giving FCLS.

    The output bands are the abundances (named after the endmembers), the
    scaling factors (``<endmember>_scale``) and the ``RMSE``.

    Drumetz, L., Veganzones, M.-A., Henrot, S., Phlypo, R., Chanussot, J. and
    Jutten, C. (2016) Blind hyperspectral unmixing using an extended linear
    mixing model to address spectral variability. IEEE Transactions on Image
    Processing, 25(8), 3890-3905. https://doi.org/10.1109/TIP.2016.2579259

    :param input_img: Path to the input reflectance image.
    :param output_img: Path to the output image.
    :param endmembers: Reference endmember table (bands as rows) or file.
    :param lambda_psi: Weight of the scaling regularisation (Default =
                       ``0.1``, for reflectance ``0-1``; smaller values let
                       the scaling factors vary more, but as the scaling and
                       the abundances trade off, too small a value makes the
                       abundances less reliable).
    :param max_outer: Number of alternating rounds (Default = ``20``).
    :param max_inner: Projected-gradient steps per abundance update
                      (Default = ``50``).
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid
                          pixels (Default = ``1``).
    :param gain: Positive divisor of the image and endmember spectra
                 (Default = ``1.0``).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids.
    :param use_pbar: If ``True``, display a tqdm progress bar.
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.mesma as ms

        ms.elmm("refl.tif", "elmm.tif", "endmembers.csv")
    """
    # pylint: disable=too-many-arguments,too-many-locals,unused-argument
    params = dict(locals())
    _, out_np_dtype = _out_dtypes(datatype)
    pixel_fn, out_names, n_bands = _elmm_setup(endmembers, params)
    spec = _node_spec(n_bands, out_names, params, out_np_dtype)
    _run_pixel_fn(input_img, output_img, pixel_fn, spec, params)
