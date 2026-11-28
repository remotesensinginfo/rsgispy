# pylint: disable=too-many-lines
"""
The imagespectral.unmixing module provides linear spectral unmixing solvers,
abundance rescaling, reflectance prediction, RMSE/RMSPE evaluation, and
multi-endmember model summarisation using ``rasterio``, ``numpy``, and
``pandas``.

Unmixing solvers (each with a tile-graph ``*_node`` variant):

* :func:`spec_unmix_ucls` — vectorised unconstrained least squares (core
  ``numpy`` only)
* :func:`spec_unmix_nnls` — batched active-set Lawson–Hanson non-negative
  least squares (requires ``scipy``)
* :func:`spec_unmix_fcls` — batched affine-nullspace fully constrained least
  squares (non-negative and sum-to-one, requires ``scipy``)

Conventions shared by the functions of this module:

* **Valid pixels.** A reflectance pixel is unmixed (or its error calculated)
  only when it is inside the optional valid mask (``valid_msk_img`` equal to
  ``valid_msk_val``) and every band is finite, not the input no-data value
  (``no_data_val``, by default the image header's) and ``> 0``. Values
  ``<= 0`` are not valid reflectance: they are fill values (0 is a common
  no-data value) or come from noise and atmospheric over-correction of dark
  surfaces (e.g. water in the SWIR), and would give unreliable fractions;
  clip valid pixels to a small positive value first if they must be
  unmixed. Abundance images (the input of
  :func:`predict_refl_linear_unmixing` and :func:`rescale_unmixing_results`)
  only need finite, non-no-data values, as abundances can be ``<= 0``.
* **gain** divides both the image and the endmember spectra (it must be
  positive and is applied whenever it is not ``1``), e.g. ``gain=10000`` for
  reflectance stored as integers ``x 10000``. Scaling both by the same
  factor leaves the UCLS, NNLS and FCLS abundances unchanged; it matters for
  the sum-to-one ``weight``, which is in the divided (``0-1`` reflectance)
  units.
* **Output no data.** ``out_no_data_val=None`` gives
  :func:`~rsgispy.imageprocess.default_out_nodata` of the output data type
  (``-9999`` for floating point), written in every band of pixels that are
  not processed and recorded as the output no-data value. It is distinct
  from ``0``, which is a valid fraction or error.

.. versionchanged:: 0.5.1
   The ``pysptools`` / ``cvxopt`` / ``pyMCR`` wrappers
   (``spec_unmix_spts_*``, ``spec_unmix_pymcr_*``) and
   ``exhcon_linear_spec_unmix`` were removed. The valid mask argument of
   the nodes is ``valid_msk_img`` (it was ``vld_msk``), only the input,
   output and endmembers arguments are positional, ``gain`` is applied
   below ``1`` too, and the file functions take ``no_data_val``,
   ``datatype`` and ``creation_opts``.
"""

from contextlib import ExitStack
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window

import rsgispy
from rsgispy._tilegraph._wrap import (
    GridRasterSource,
    WrapperDiskSink,
    run_wrapper_graph,
)
from rsgispy.imageprocess import (
    validate_out_nodata,
    NodeMeta,
    TileContext,
    TileNode,
    TileTensor,
    cast_result_block,
    compute_spatial_intersection,
    ensure_file_exists,
    iter_dataset_windows,
    open_multi_image_datasets,
    open_output_dataset,
)
from rsgispy.imagespectral.endmembers import (
    EndmemberInput,
    ImageEndmemberInfo,
    _check_gain,
    coerce_endmembers_df,
    prepare_endmembers_array,
)
from rsgispy.imageutils.metadata import set_band_names
from rsgispy.imageutils.stats import pop_img_stats, pop_thmt_img_stats

try:
    import scipy.optimize

    HAVE_SCIPY = True
except ImportError:
    scipy = None  # type: ignore[assignment]
    HAVE_SCIPY = False

__all__: List[str] = [
    "spec_unmix_ucls",
    "spec_unmix_ucls_node",
    "spec_unmix_nnls",
    "spec_unmix_nnls_node",
    "spec_unmix_fcls",
    "spec_unmix_fcls_node",
    "rescale_unmixing_results",
    "rescale_unmixing_results_node",
    "predict_refl_linear_unmixing",
    "predict_refl_linear_unmixing_node",
    "calc_unmixing_rmse_residual_err",
    "calc_unmixing_rmse_residual_err_node",
    "summarise_multi_endmember_linear_unmixing",
]


def _check_out_no_data_val(
    out_no_data_val: Optional[float], out_np_dtype: Any = np.float32
) -> float:
    """
    Resolve and validate the output no-data value of an unmixing output
    (:func:`rsgispy.imageprocess.validate_out_nodata`: ``None`` gives
    ``-9999`` or the integer type's limit).
    """
    return float(validate_out_nodata(out_no_data_val, np.dtype(out_np_dtype)))


def _check_weight(weight: Optional[float]) -> Optional[float]:
    """Return ``weight`` as a float, raising unless it is ``None`` or positive and finite."""
    if weight is None:
        return None
    w_val = float(weight)
    if not math.isfinite(w_val) or w_val <= 0.0:
        raise rsgispy.RSGISPyException(
            f"weight must be a positive, finite number, got {weight!r}."
        )
    return w_val


def _out_dtypes(datatype: int) -> Tuple[str, np.dtype]:
    """Return the rasterio and NumPy output types of a ``rsgispy.TYPE_*`` constant."""
    return (
        rsgispy.get_rasterio_datatype(datatype),
        np.dtype(rsgispy.get_numpy_datatype(datatype)),
    )


def _valid_pxls(flat: np.ndarray, nodatavals: Sequence[Optional[float]]) -> np.ndarray:
    """
    Return a boolean mask of the rows of a ``(n_pxls, n_bands)`` array that
    are finite in every band and not equal to that band's no-data value.
    """
    vld = np.all(np.isfinite(flat), axis=1)
    for b_idx, b_nd in enumerate(nodatavals[: flat.shape[1]]):
        if b_nd is not None and math.isfinite(float(b_nd)):
            vld &= flat[:, b_idx] != float(b_nd)
    return vld


def _valid_refl_pxls(
    flat: np.ndarray, nodatavals: Sequence[Optional[float]]
) -> np.ndarray:
    """:func:`_valid_pxls` and ``> 0`` in every band (the reflectance rule)."""
    return _valid_pxls(flat, nodatavals) & np.all(flat > 0.0, axis=1)


def _band_nodata(
    no_data_val: Optional[float], meta_nodata: Optional[float], n_bands: int
) -> List[Optional[float]]:
    """Per-band input no-data values: ``no_data_val`` or the node's."""
    nodata = no_data_val if no_data_val is not None else meta_nodata
    return [nodata] * int(n_bands)


def _to_block(out_flat: np.ndarray, win_h: int, win_w: int) -> np.ndarray:
    """``(n_pxls, n_out)`` to a ``(n_out, win_h, win_w)`` block."""
    return np.moveaxis(out_flat.reshape((win_h, win_w, out_flat.shape[1])), -1, 0)


def _cast_out(
    out_flat: np.ndarray,
    vld: np.ndarray,
    win_h: int,
    win_w: int,
    out_dtype: np.dtype,
    out_nd: float,
) -> np.ndarray:
    """Cast a ``(n_pxls, n_out)`` result to ``out_dtype``, invalid pixels as ``out_nd``."""
    return cast_result_block(
        _to_block(out_flat, win_h, win_w),
        win_h,
        win_w,
        out_dtype,
        nodata=out_nd,
        valid_mask=vld.reshape((win_h, win_w)),
    )


def _grid_sources(
    paths: Sequence[str],
    grid: Any,
    bands: Sequence[Optional[Any]],
    dtypes: Sequence[Any],
) -> List[TileNode]:
    """:class:`GridRasterSource` nodes of ``paths`` on their common ``grid``."""
    return [
        GridRasterSource(path, grid, grid.offsets[path], bands=b_sel, dtype=dtype)
        for path, b_sel, dtype in zip(paths, bands, dtypes, strict=True)
    ]


class _UnmixNode(TileNode):
    """
    Linear spectral unmixing of the first input with ``solver_fn``, one
    output band per endmember. Pixels outside the optional mask input
    (``valid_msk_val``) or not valid reflectance (see the module docs) are
    written as ``out_nd`` in every band.
    """

    # pylint: disable=too-many-instance-attributes,too-many-arguments

    def __init__(
        self,
        inputs: Sequence[TileNode],
        solver_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        endmembers: Tuple[List[str], np.ndarray, Optional[float]],
        settings: Tuple[float, int, float, Any],
        *,
        band_nodata: Optional[Sequence[Optional[float]]] = None,
        no_data_val: Optional[float] = None,
        img_label: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(inputs=tuple(inputs), name=name or "spec_unmix")
        self.solver_fn = solver_fn
        self.em_names, self.endmembers_arr, self.weight = endmembers
        self.gain, self.valid_msk_val, self.out_nd, out_dtype = settings
        self.out_dtype = np.dtype(out_dtype)
        self.band_nodata = list(band_nodata) if band_nodata is not None else None
        self.no_data_val = no_data_val
        self.img_label = img_label
        self._nodatavals: List[Optional[float]] = []

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        expected_bands = self.endmembers_arr.shape[1] - (
            1 if self.weight is not None else 0
        )
        n_in = inputs[0].n_bands
        if n_in is not None and int(n_in) != expected_bands:
            label = self.img_label if self.img_label else f"input of {self.label}"
            raise rsgispy.RSGISPyException(
                f"Input image '{label}' has {n_in} bands, expected {expected_bands}."
            )
        if self.band_nodata is not None:
            self._nodatavals = list(self.band_nodata)
        else:
            self._nodatavals = _band_nodata(
                self.no_data_val, inputs[0].nodata, expected_bands
            )
        return NodeMeta(
            n_bands=len(self.em_names),
            band_names=tuple(self.em_names),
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
        # pylint: disable=too-many-locals
        aligned = [t.crop(halo_y, halo_x) for t in inputs]
        img = aligned[0].data
        n_bands, win_h, win_w = (int(v) for v in img.shape)
        n_em = len(self.em_names)
        out_flat = np.zeros((win_h * win_w, n_em), dtype=np.float64)
        if len(aligned) > 1:
            vld = aligned[1].data[0].ravel() == self.valid_msk_val
        else:
            vld = np.ones(win_h * win_w, dtype=bool)
        if np.any(vld):
            img_flat = np.moveaxis(np.asarray(img, dtype=np.float64), 0, -1).reshape(
                -1, n_bands
            )
            vld &= _valid_refl_pxls(img_flat, self._nodatavals)
            if np.any(vld):
                vld_pxls = img_flat[vld]
                if self.gain != 1.0:
                    vld_pxls = vld_pxls / self.gain
                if self.weight is not None:
                    w_col = np.full((vld_pxls.shape[0], 1), self.weight, dtype=np.float64)
                    vld_pxls = np.hstack([vld_pxls, w_col])
                out_flat[vld] = self.solver_fn(vld_pxls, self.endmembers_arr)
        return aligned[0].with_data(
            _cast_out(out_flat, vld, win_h, win_w, self.out_dtype, self.out_nd)
        )


def _unmix_node(
    source: TileNode,
    solver_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    params: Dict[str, Any],
    name: str,
) -> TileNode:
    """
    Build an unmixing node from the keyword arguments of a ``*_node``
    function (``params``: ``endmembers``, ``valid_msk_img``,
    ``valid_msk_val``, ``gain``, ``weight``, ``file_format``,
    ``no_data_val``, ``out_dtype`` and ``out_no_data_val``).
    """
    gain = _check_gain(params["gain"])
    weight = _check_weight(params["weight"])
    out_dtype = np.dtype(params["out_dtype"])
    out_nd = _check_out_no_data_val(params["out_no_data_val"], out_dtype)
    em_names, _, _, endmembers_arr = prepare_endmembers_array(
        params["endmembers"], gain=gain, weight=weight, file_format=params["file_format"]
    )
    vld_msk = params["valid_msk_img"]
    inputs = [source] + ([vld_msk] if vld_msk is not None else [])
    return _UnmixNode(
        inputs,
        solver_fn,
        (em_names, endmembers_arr, weight),
        (gain, params["valid_msk_val"], out_nd, out_dtype),
        no_data_val=params["no_data_val"],
        name=name,
    )


def _run_windowed_unmixer(
    input_img: str,
    output_img: str,
    solver_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    params: Dict[str, Any],
) -> None:
    """
    Shared file-based unmixing runner (a tile graph); ``params`` holds the
    keyword arguments of the public function.
    """
    # pylint: disable=too-many-locals
    ensure_file_exists(input_img, "Input image")
    gain = _check_gain(params["gain"])
    weight = _check_weight(params["weight"])
    out_rio_dtype, out_np_dtype = _out_dtypes(params["datatype"])
    _ = out_rio_dtype
    out_nd = _check_out_no_data_val(params["out_no_data_val"], out_np_dtype)
    em_names, _, _, endmembers_arr = prepare_endmembers_array(
        params["endmembers"], gain=gain, weight=weight, file_format=params["file_format"]
    )
    valid_msk_img = params["valid_msk_img"]
    in_paths = [input_img] if valid_msk_img is None else [input_img, valid_msk_img]
    with ExitStack() as stack:
        datasets, paths = open_multi_image_datasets(stack, in_paths)
        src_img = datasets[paths[0]]
        grid = compute_spatial_intersection(datasets)
        expected_bands = endmembers_arr.shape[1] - (1 if weight is not None else 0)
        if src_img.count != expected_bands:
            raise rsgispy.RSGISPyException(
                f"Input image '{input_img}' has {src_img.count} bands, expected "
                f"{expected_bands}."
            )
        if params["no_data_val"] is not None:
            nodatavals = [params["no_data_val"]] * src_img.count
        else:
            nodatavals = list(src_img.nodatavals)
        msk_dtype = datasets[paths[1]].dtypes[0] if valid_msk_img is not None else None

    inputs = _grid_sources(
        paths, grid, [None, 1][: len(paths)], [np.float64, msk_dtype][: len(paths)]
    )
    node = _UnmixNode(
        inputs,
        solver_fn,
        (em_names, endmembers_arr, weight),
        (gain, params["valid_msk_val"], out_nd, out_np_dtype),
        band_nodata=nodatavals,
        img_label=input_img,
    )
    sink = WrapperDiskSink(
        node,
        output_img,
        gdalformat=params["gdalformat"],
        datatype=params["datatype"],
        nodata=out_nd,
        band_names=em_names,
        calc_stats=params["calc_stats"],
        creation_opts=params["creation_opts"],
    )
    run_wrapper_graph(sink, use_pbar=params["use_pbar"])


def _numpy_ucls_solver(
    vld_pxls: np.ndarray, endmembers_arr: np.ndarray
) -> np.ndarray:
    """Vectorised unconstrained least squares solver using ``numpy.linalg.lstsq``."""
    abundances, _, _, _ = np.linalg.lstsq(
        endmembers_arr.T, vld_pxls.T, rcond=None
    )
    return abundances.T


def _scipy_nnls_loop(vld_pxls: np.ndarray, end_t: np.ndarray) -> np.ndarray:
    """Fallback row-wise Lawson–Hanson NNLS solver via ``scipy.optimize.nnls``."""
    n_pxls = vld_pxls.shape[0]
    m = end_t.shape[1]
    out = np.empty((n_pxls, m), dtype=np.float64)
    for idx in range(n_pxls):
        out[idx] = scipy.optimize.nnls(end_t, vld_pxls[idx])[0]
    return out


def _scipy_nnls_solver(
    vld_pxls: np.ndarray, endmembers_arr: np.ndarray
) -> np.ndarray:
    """
    Batched active-set (Lawson–Hanson) NNLS solver using NumPy/SciPy.

    Solves batches sharing the same passive variable set in a single linear
    least-squares call, falling back to ``scipy.optimize.nnls`` for high
    endmember counts (``m > 20``) or degenerate active sets.
    """
    # pylint: disable=too-many-locals
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_nnls", "scipy", "unmixing")
    end_t = np.ascontiguousarray(endmembers_arr.T, dtype=np.float64)
    n_pxls = vld_pxls.shape[0]
    m = endmembers_arr.shape[0]
    if n_pxls == 0 or m == 0:
        return np.empty((n_pxls, m), dtype=np.float64)
    if m > 20:
        return _scipy_nnls_loop(vld_pxls, end_t)

    x0 = np.linalg.lstsq(end_t, vld_pxls.T, rcond=None)[0].T
    out = np.empty((n_pxls, m), dtype=np.float64)
    unconstrained_ok = np.all(x0 >= -1e-12, axis=1)
    if np.any(unconstrained_ok):
        out[unconstrained_ok] = np.clip(x0[unconstrained_ok], 0.0, None)

    rem_idx = np.flatnonzero(~unconstrained_ok)
    if rem_idx.size == 0:
        return out

    y_rem = np.ascontiguousarray(vld_pxls[rem_idx], dtype=np.float64)
    n_rem = y_rem.shape[0]
    x_mat = np.zeros((n_rem, m), dtype=np.float64)
    p_mask = np.zeros((n_rem, m), dtype=bool)
    active = np.ones(n_rem, dtype=bool)

    e_norm = max(float(np.linalg.norm(end_t)), 1e-12)
    y_norms = np.maximum(np.linalg.norm(y_rem, axis=1), 1e-12)
    weights = np.int64(1) << np.arange(m, dtype=np.int64)

    for _ in range(max(3 * m, 10)):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        grad = (x_mat[act_idx] @ end_t.T - y_rem[act_idx]) @ end_t
        masked_grad = np.where(~p_mask[act_idx], grad, np.inf)
        best_col = np.argmin(masked_grad, axis=1)
        min_g = masked_grad[np.arange(act_idx.size), best_col]
        tol_act = (
            1e-11
            * e_norm
            * np.maximum(
                e_norm * np.linalg.norm(x_mat[act_idx], axis=1), y_norms[act_idx]
            )
        )
        conv = min_g >= -tol_act
        if np.any(conv):
            active[act_idx[conv]] = False
        need_add = act_idx[~conv]
        if need_add.size == 0:
            break
        p_mask[need_add, best_col[~conv]] = True

        for _ in range(m + 2):
            keys = p_mask[need_add] @ weights
            s_mat = np.zeros((need_add.size, m), dtype=np.float64)
            for key in np.unique(keys):
                if key == 0:
                    continue
                row_sel = np.flatnonzero(keys == key)
                cols = np.flatnonzero((key & weights) != 0)
                s_sub = np.linalg.lstsq(
                    end_t[:, cols], y_rem[need_add[row_sel]].T, rcond=None
                )[0].T
                s_mat[np.ix_(row_sel, cols)] = s_sub

            neg_mask = np.any((s_mat <= -1e-12) & p_mask[need_add], axis=1)
            if np.any(~neg_mask):
                x_mat[need_add[~neg_mask]] = np.clip(s_mat[~neg_mask], 0.0, None)
            if not np.any(neg_mask):
                break

            fix = need_add[neg_mask]
            s_fix = s_mat[neg_mask]
            x_fix = x_mat[fix]
            valid_step = p_mask[fix] & (s_fix <= 0.0) & (x_fix > s_fix)
            denom = np.where(valid_step, x_fix - s_fix, 1.0)
            ratios = np.where(valid_step, x_fix / denom, np.inf)
            alpha = np.min(ratios, axis=1, keepdims=True)
            alpha = np.where(np.isfinite(alpha), alpha, 0.0)
            x_new = x_fix + alpha * (s_fix - x_fix)
            x_new[x_new < 1e-12] = 0.0
            x_mat[fix] = x_new
            p_mask[fix] &= x_new > 0.0
            need_add = fix

    if np.any(active):
        rem_act = np.flatnonzero(active)
        x_mat[rem_act] = _scipy_nnls_loop(y_rem[rem_act], end_t)

    out[rem_idx] = np.clip(x_mat, 0.0, None)
    return out


def _solve_simplex_eq_subset(
    end_t: np.ndarray,
    y_mat: np.ndarray,
    cols: np.ndarray,
    null_basis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve equality-constrained least squares (sum = 1) on passive columns."""
    k = int(cols.size)
    if k == 1:
        return np.ones((y_mat.shape[0], 1), dtype=np.float64)
    if null_basis is None:
        q_full, _ = np.linalg.qr(
            np.ones((k, 1), dtype=np.float64), mode="complete"
        )
        null_basis = q_full[:, 1:]
    e_sub = end_t[:, cols]
    x0 = np.full(k, 1.0 / float(k), dtype=np.float64)
    rhs = y_mat.T - (e_sub @ x0)[:, None]
    w_coef = np.linalg.lstsq(e_sub @ null_basis, rhs, rcond=None)[0]
    return (x0[:, None] + null_basis @ w_coef).T


def _scipy_fcls_heinz_chang_loop(
    vld_pxls: np.ndarray, endmembers_arr: np.ndarray
) -> np.ndarray:
    """Fallback row-wise Heinz & Chang (2001) FCLS via ``scipy.optimize.nnls``."""
    m = endmembers_arr.shape[0]
    n_pxls = vld_pxls.shape[0]
    scale = max(float(np.max(np.abs(endmembers_arr))), 1e-12)
    delta = 1e-5 / scale
    end_aug = np.vstack(
        [delta * endmembers_arr.T, np.ones((1, m), dtype=np.float64)]
    )
    pxls_aug = np.hstack(
        [delta * vld_pxls, np.ones((n_pxls, 1), dtype=np.float64)]
    )
    out = np.empty((n_pxls, m), dtype=np.float64)
    for idx in range(n_pxls):
        out[idx] = scipy.optimize.nnls(end_aug, pxls_aug[idx])[0]
    out = np.clip(out, 0.0, None)
    row_sums = np.sum(out, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(row_sums > 0.0, out / row_sums, 0.0)
    return out


def _scipy_fcls_solver(
    vld_pxls: np.ndarray, endmembers_arr: np.ndarray
) -> np.ndarray:
    """
    Batched affine-nullspace active-set FCLS solver (non-negative, sum-to-one).

    Minimises :math:`\\|E^T x - y\\|_2` directly on the simplex
    :math:`x \\ge 0, \\mathbf{1}^T x = 1` across pixel batches sharing the same
    active set, with scale-invariant KKT checks and ``scipy.optimize.nnls``
    fallback for high endmember counts (``m > 20``) or degenerate pixels.
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_fcls", "scipy", "unmixing")
    end_t = np.ascontiguousarray(endmembers_arr.T, dtype=np.float64)
    n_pxls = vld_pxls.shape[0]
    m = endmembers_arr.shape[0]
    if n_pxls == 0 or m == 0:
        return np.empty((n_pxls, m), dtype=np.float64)
    if m == 1:
        return np.ones((n_pxls, 1), dtype=np.float64)
    if m > 20:
        return _scipy_fcls_heinz_chang_loop(vld_pxls, endmembers_arr)

    null_cache: Dict[int, np.ndarray] = {}

    def _get_null(k_size: int) -> np.ndarray:
        if k_size not in null_cache:
            q_full, _ = np.linalg.qr(
                np.ones((k_size, 1), dtype=np.float64), mode="complete"
            )
            null_cache[k_size] = q_full[:, 1:]
        return null_cache[k_size]

    all_cols = np.arange(m, dtype=np.int64)
    x_full = _solve_simplex_eq_subset(
        end_t, vld_pxls, all_cols, null_basis=_get_null(m)
    )
    out = np.empty((n_pxls, m), dtype=np.float64)
    ok_full = np.all(x_full >= -1e-12, axis=1)
    if np.any(ok_full):
        xf = np.clip(x_full[ok_full], 0.0, None)
        xf_sum = np.sum(xf, axis=1, keepdims=True)
        out[ok_full] = np.where(xf_sum > 0.0, xf / xf_sum, 0.0)

    rem_idx = np.flatnonzero(~ok_full)
    if rem_idx.size == 0:
        return out

    y_rem = np.ascontiguousarray(vld_pxls[rem_idx], dtype=np.float64)
    n_rem = y_rem.shape[0]
    diffs = y_rem[:, None, :] - endmembers_arr[None, :, :]
    best_v = np.argmin(np.sum(diffs * diffs, axis=2), axis=1)

    x_mat = np.zeros((n_rem, m), dtype=np.float64)
    p_mask = np.zeros((n_rem, m), dtype=bool)
    x_mat[np.arange(n_rem), best_v] = 1.0
    p_mask[np.arange(n_rem), best_v] = True
    active = np.ones(n_rem, dtype=bool)

    e_norm = max(float(np.linalg.norm(end_t)), 1e-12)
    y_norms = np.maximum(np.linalg.norm(y_rem, axis=1), 1e-12)
    weights = np.int64(1) << np.arange(m, dtype=np.int64)

    for _ in range(max(3 * m, 10)):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        grad = (x_mat[act_idx] @ end_t.T - y_rem[act_idx]) @ end_t
        p_act = p_mask[act_idx]
        p_counts = np.maximum(np.sum(p_act, axis=1), 1)
        mu = np.sum(grad * p_act, axis=1) / p_counts
        reduced = grad - mu[:, None]
        masked_red = np.where(~p_act, reduced, np.inf)
        best_col = np.argmin(masked_red, axis=1)
        min_red = masked_red[np.arange(act_idx.size), best_col]
        tol_act = 1e-11 * e_norm * np.maximum(e_norm, y_norms[act_idx])
        conv = min_red >= -tol_act
        if np.any(conv):
            active[act_idx[conv]] = False
        need_add = act_idx[~conv]
        if need_add.size == 0:
            break
        p_mask[need_add, best_col[~conv]] = True

        for _ in range(m + 2):
            keys = p_mask[need_add] @ weights
            s_mat = np.zeros((need_add.size, m), dtype=np.float64)
            for key in np.unique(keys):
                if key == 0:
                    continue
                row_sel = np.flatnonzero(keys == key)
                cols = np.flatnonzero((key & weights) != 0)
                s_sub = _solve_simplex_eq_subset(
                    end_t,
                    y_rem[need_add[row_sel]],
                    cols,
                    null_basis=_get_null(int(cols.size))
                    if cols.size > 1
                    else None,
                )
                s_mat[np.ix_(row_sel, cols)] = s_sub

            neg_mask = np.any((s_mat <= -1e-12) & p_mask[need_add], axis=1)
            if np.any(~neg_mask):
                s_ok = np.clip(s_mat[~neg_mask], 0.0, None)
                s_sum = np.sum(s_ok, axis=1, keepdims=True)
                s_ok = np.where(s_sum > 0.0, s_ok / s_sum, 0.0)
                x_mat[need_add[~neg_mask]] = s_ok
            if not np.any(neg_mask):
                break

            fix = need_add[neg_mask]
            s_fix = s_mat[neg_mask]
            x_fix = x_mat[fix]
            valid_step = p_mask[fix] & (s_fix <= 0.0) & (x_fix > s_fix)
            denom = np.where(valid_step, x_fix - s_fix, 1.0)
            ratios = np.where(valid_step, x_fix / denom, np.inf)
            alpha = np.min(ratios, axis=1, keepdims=True)
            alpha = np.where(np.isfinite(alpha), alpha, 0.0)
            x_new = x_fix + alpha * (s_fix - x_fix)
            x_new[x_new < 1e-12] = 0.0
            row_s = np.sum(x_new, axis=1, keepdims=True)
            x_new = np.where(row_s > 0.0, x_new / row_s, x_fix)
            x_mat[fix] = x_new
            p_mask[fix] &= x_new > 0.0
            no_passive = ~np.any(p_mask[fix], axis=1)
            if np.any(no_passive):
                empty_rows = fix[no_passive]
                p_mask[empty_rows, np.argmax(x_mat[empty_rows], axis=1)] = True
            need_add = fix

    if np.any(active):
        rem_act = np.flatnonzero(active)
        x_mat[rem_act] = _scipy_fcls_heinz_chang_loop(
            y_rem[rem_act], endmembers_arr
        )

    x_mat = np.clip(x_mat, 0.0, None)
    row_sums = np.sum(x_mat, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_mat = np.where(row_sums > 0.0, x_mat / row_sums, 0.0)
    out[rem_idx] = x_mat
    return out


def spec_unmix_ucls(
    input_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    weight: Optional[float] = None,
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
    Perform unconstrained least-squares (UCLS) linear spectral unmixing using
    vectorised ``numpy.linalg.lstsq`` (core ``numpy`` only).

    The output has one band per endmember, named after it. Pixels outside
    ``valid_msk_img``, or that are not valid reflectance (a non-finite value,
    the input no-data value or a value ``<= 0`` in any band; see the module
    documentation), are written as ``out_no_data_val`` in every band.

    :param input_img: Path to the input image file.
    :param output_img: Path to the output abundance image file.
    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`rsgispy.imagespectral.endmembers.read_endmembers_df`.
    :param valid_msk_img: Optional path to a valid pixel mask image
                          (Default = ``None``: no mask).
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of both the image and the endmember spectra,
                 applied when it is not ``1`` (Default = ``1.0``). It only
                 changes the abundances through ``weight``.
    :param weight: Optional Scarth et al. (2010) sum-to-one weight: a
                   positive value appended to every pixel and endmember
                   spectrum, so the fit favours fractions summing to one
                   (larger values enforce it more strongly), in the
                   gain-divided units (Default = ``None``: no constraint).
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param no_data_val: Input no-data value (Default = ``None``: the image
                        header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``:
                            :func:`~rsgispy.imageprocess.default_out_nodata`
                            of ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.spec_unmix_ucls(
            "img.tif", "unmix_ucls.tif", "endmembers.csv",
            valid_msk_img="mask.tif", weight=1.0,
        )
    """
    # pylint: disable=too-many-arguments,unused-argument
    _run_windowed_unmixer(input_img, output_img, _numpy_ucls_solver, locals())


def spec_unmix_ucls_node(
    source: TileNode,
    endmembers: EndmemberInput,
    *,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    weight: Optional[float] = None,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`spec_unmix_ucls` (unconstrained least-squares
    unmixing with given endmembers), for chaining in a
    :class:`~rsgispy.imageprocess.TileGraph`.

    The node outputs one band per endmember (named after it) of type
    ``out_dtype``, with ``out_no_data_val`` as no-data value. Pixels outside
    ``valid_msk_img`` (a node whose first band is compared with
    ``valid_msk_val``), or that are not valid reflectance (input no data:
    ``no_data_val``, by default that of ``source``), are not unmixed. The
    solver works on the valid pixels of each block together, so when a
    downstream window filter makes the node also compute a halo, the results
    can differ from :func:`spec_unmix_ucls` in the last bits.

    :param source: Upstream :class:`~rsgispy.imageprocess.TileNode` with the
                   endmembers' bands.
    :param endmembers: Endmembers table or file (bands as rows).
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param valid_msk_val: Valid value in ``valid_msk_img`` (Default = ``1``).
    :param gain: Positive divisor of image and endmembers, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param weight: Optional Scarth et al. (2010) sum-to-one weight (see
                   :func:`spec_unmix_ucls`).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Optional input no-data value.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name (Default = ``'spec_unmix_ucls'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import (
            predict_refl_linear_unmixing_node, spec_unmix_ucls_node,
        )

        img = RasterSource("img.tif")
        fracs = spec_unmix_ucls_node(img, "endmembers.csv")
        pred = predict_refl_linear_unmixing_node(fracs, "endmembers.csv")
        TileGraph([DiskSink(fracs, "fracs.tif"), DiskSink(pred, "pred.tif")]).run()
    """
    # pylint: disable=too-many-arguments,unused-argument
    return _unmix_node(source, _numpy_ucls_solver, locals(), name or "spec_unmix_ucls")


def spec_unmix_nnls_node(
    source: TileNode,
    endmembers: EndmemberInput,
    *,
    valid_msk_img: Optional[TileNode] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    weight: Optional[float] = None,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`spec_unmix_nnls` (non-negative least-squares
    unmixing with given endmembers; requires ``scipy``), with the same
    parameters and outputs as :func:`spec_unmix_ucls_node`.

    :param source: Upstream :class:`~rsgispy.imageprocess.TileNode` with the
                   endmembers' bands.
    :param endmembers: Endmembers table or file (bands as rows).
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param valid_msk_val: Valid value in ``valid_msk_img`` (Default = ``1``).
    :param gain: Positive divisor of image and endmembers, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param weight: Optional Scarth et al. (2010) sum-to-one weight (see
                   :func:`spec_unmix_ucls`).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Optional input no-data value.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name (Default = ``'spec_unmix_nnls'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import spec_unmix_nnls_node

        fracs = spec_unmix_nnls_node(RasterSource("img.tif"), "endmembers.csv")
        TileGraph(DiskSink(fracs, "fracs_nnls.tif")).run()
    """
    # pylint: disable=too-many-arguments,unused-argument
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_nnls_node", "scipy", "unmixing")
    return _unmix_node(source, _scipy_nnls_solver, locals(), name or "spec_unmix_nnls")


def spec_unmix_nnls(
    input_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    weight: Optional[float] = None,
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
    Perform non-negative least-squares (NNLS) linear spectral unmixing using
    a batched active-set (Lawson–Hanson) solver (requires ``scipy``).

    Inputs, outputs and the valid pixel rule are as for
    :func:`spec_unmix_ucls`.

    :param input_img: Path to the input image file.
    :param output_img: Path to the output abundance image file.
    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`rsgispy.imagespectral.endmembers.read_endmembers_df`.
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of both the image and the endmember spectra,
                 applied when it is not ``1`` (Default = ``1.0``).
    :param weight: Optional Scarth et al. (2010) sum-to-one weight (see
                   :func:`spec_unmix_ucls`).
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param no_data_val: Input no-data value (Default = ``None``: the image
                        header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.spec_unmix_nnls(
            "img.tif", "unmix_nnls.tif", "endmembers.csv", valid_msk_img="mask.tif"
        )
    """
    # pylint: disable=too-many-arguments,unused-argument
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_nnls", "scipy", "unmixing")
    _run_windowed_unmixer(input_img, output_img, _scipy_nnls_solver, locals())


def spec_unmix_fcls_node(
    source: TileNode,
    endmembers: EndmemberInput,
    *,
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
    Tile-graph node of :func:`spec_unmix_fcls` (fully constrained
    least-squares unmixing, non-negative and sum-to-one, with given
    endmembers; requires ``scipy``), with the same outputs as
    :func:`spec_unmix_ucls_node`. It has no ``weight``: the fractions sum
    to one exactly.

    :param source: Upstream :class:`~rsgispy.imageprocess.TileNode` with the
                   endmembers' bands.
    :param endmembers: Endmembers table or file (bands as rows).
    :param valid_msk_img: Optional node whose first band is a valid-pixel mask.
    :param valid_msk_val: Valid value in ``valid_msk_img`` (Default = ``1``).
    :param gain: Positive divisor of image and endmembers, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Optional input no-data value.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name (Default = ``'spec_unmix_fcls'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import spec_unmix_fcls_node
        from rsgispy.imageutils.masking import gen_valid_mask_node

        img = RasterSource("img.tif")
        fracs = spec_unmix_fcls_node(
            img, "endmembers.csv", valid_msk_img=gen_valid_mask_node(img)
        )
        TileGraph(DiskSink(fracs, "fracs_fcls.tif")).run()
    """
    # pylint: disable=too-many-arguments,unused-argument
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_fcls_node", "scipy", "unmixing")
    params = dict(locals(), weight=None)
    return _unmix_node(source, _scipy_fcls_solver, params, name or "spec_unmix_fcls")


def spec_unmix_fcls(
    input_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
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
    Perform fully constrained least-squares (FCLS: non-negative and
    sum-to-one) linear spectral unmixing using a batched affine-nullspace
    active-set solver with a ``scipy.optimize.nnls`` (Heinz–Chang) fallback
    (requires ``scipy``).

    Inputs, outputs and the valid pixel rule are as for
    :func:`spec_unmix_ucls`. There is no ``weight``: the fractions sum to one
    exactly.

    :param input_img: Path to the input image file.
    :param output_img: Path to the output abundance image file.
    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`rsgispy.imagespectral.endmembers.read_endmembers_df`.
    :param valid_msk_img: Optional path to a valid pixel mask image.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of both the image and the endmember spectra,
                 applied when it is not ``1`` (Default = ``1.0``).
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param no_data_val: Input no-data value (Default = ``None``: the image
                        header's).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.spec_unmix_fcls(
            "img.tif", "unmix_fcls.tif", "endmembers.csv", valid_msk_img="mask.tif"
        )
    """
    # pylint: disable=too-many-arguments,unused-argument
    rsgispy.check_optional_dep(HAVE_SCIPY, "spec_unmix_fcls", "scipy", "unmixing")
    _run_windowed_unmixer(
        input_img, output_img, _scipy_fcls_solver, dict(locals(), weight=None)
    )


class _RescaleNode(TileNode):
    """Clamp negative abundances to 0 and normalise them to sum to 1."""

    def __init__(
        self,
        source: TileNode,
        out_dtype: Any,
        out_nd: float,
        *,
        band_nodata: Optional[Sequence[Optional[float]]] = None,
        no_data_val: Optional[float] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(inputs=(source,), name=name or "rescale_unmixing_results")
        self.out_dtype = np.dtype(out_dtype)
        self.out_nd = out_nd
        self.band_nodata = list(band_nodata) if band_nodata is not None else None
        self.no_data_val = no_data_val
        self._nodatavals: List[Optional[float]] = []

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        n_bands = int(inputs[0].n_bands or 0)
        self._nodatavals = (
            list(self.band_nodata)
            if self.band_nodata is not None
            else _band_nodata(self.no_data_val, inputs[0].nodata, n_bands)
        )
        return inputs[0].replace(dtype=self.out_dtype, nodata=self.out_nd)

    def evaluate(
        self,
        inputs: Sequence[TileTensor],
        halo_y: int,
        halo_x: int,
        ctx: TileContext,
        state: Any = None,
    ) -> TileTensor:
        aligned = inputs[0].crop(halo_y, halo_x)
        blk = np.asarray(aligned.data, dtype=np.float64)
        n_bands, win_h, win_w = (int(v) for v in blk.shape)
        flat = np.moveaxis(blk, 0, -1).reshape(-1, n_bands)
        vld = _valid_pxls(flat, self._nodatavals)
        flat = np.where(flat < 0.0, 0.0, flat)
        band_sum = np.sum(flat, axis=1)
        vld &= np.isfinite(band_sum) & (band_sum > 0.0)
        out_flat = np.zeros_like(flat)
        out_flat[vld] = flat[vld] / band_sum[vld, np.newaxis]
        return aligned.with_data(
            _cast_out(out_flat, vld, win_h, win_w, self.out_dtype, self.out_nd)
        )


def rescale_unmixing_results_node(
    source: TileNode,
    *,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`rescale_unmixing_results`: negative abundances
    of ``source`` are set to zero and each pixel's abundances normalised to
    sum to ``1``. The band names are kept.

    :param source: Upstream abundance :class:`~rsgispy.imageprocess.TileNode`
                   (e.g. an unmixing node).
    :param no_data_val: Optional abundance no-data value (Default = ``None``:
                        that of ``source``).
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name (Default = ``'rescale_unmixing_results'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import (
            rescale_unmixing_results_node, spec_unmix_ucls_node,
        )

        fracs = spec_unmix_ucls_node(RasterSource("img.tif"), "endmembers.csv")
        TileGraph(DiskSink(rescale_unmixing_results_node(fracs), "fracs.tif")).run()
    """
    out_nd = _check_out_no_data_val(out_no_data_val, out_dtype)
    return _RescaleNode(source, out_dtype, out_nd, no_data_val=no_data_val, name=name)


def rescale_unmixing_results(
    input_img: str,
    output_img: str,
    *,
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    datatype: int = rsgispy.TYPE_32FLOAT,
    out_no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Clamp negative abundances to zero and normalise each pixel's abundances
    so they sum to ``1.0`` across bands.

    Pixels that are no data in ``input_img`` (``no_data_val``, by default its
    header value, or a non-finite value in any band) and pixels with no
    positive abundance, which cannot be normalised, are written as
    ``out_no_data_val``. The band names are kept.

    :param input_img: Path to the input unmixed abundance image file.
    :param output_img: Path to the output rescaled abundance image file.
    :param no_data_val: Abundance no-data value (Default = ``None``: the
                        header value).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float;
                            ``0`` is a valid abundance).
    :param calc_stats: If ``True``, populate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.rescale_unmixing_results("unmix_ucls.tif", "unmix_rescaled.tif")
    """
    # pylint: disable=too-many-arguments
    ensure_file_exists(input_img, "Input image")
    _, out_np_dtype = _out_dtypes(datatype)
    out_nd = _check_out_no_data_val(out_no_data_val, out_np_dtype)
    with rasterio.open(input_img, "r") as src:
        nodatavals = (
            [no_data_val] * src.count if no_data_val is not None else list(src.nodatavals)
        )
        band_names = [
            d if d else f"Band_{i + 1}" for i, d in enumerate(src.descriptions)
        ]
        grid = compute_spatial_intersection({input_img: src})
    node = _RescaleNode(
        _grid_sources([input_img], grid, [None], [np.float64])[0],
        out_np_dtype,
        out_nd,
        band_nodata=nodatavals,
    )
    sink = WrapperDiskSink(
        node,
        output_img,
        gdalformat=gdalformat,
        datatype=datatype,
        nodata=out_nd,
        band_names=band_names,
        calc_stats=calc_stats,
        creation_opts=creation_opts,
    )
    run_wrapper_graph(sink, use_pbar=use_pbar)


def _predict_refl_endmembers(
    endmembers: EndmemberInput, file_format: Optional[str]
) -> Tuple[np.ndarray, List[str]]:
    """Return the ``(m, n_bands)`` endmember matrix and the band names."""
    em_df = coerce_endmembers_df(endmembers, file_format=file_format)
    return em_df.to_numpy(dtype=np.float64).T, [str(idx) for idx in em_df.index]


class _PredictReflNode(TileNode):
    """Predicted reflectance ``coefs @ endmembers``."""

    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals

    def __init__(
        self,
        source: TileNode,
        endmembers_arr: np.ndarray,
        band_names: Sequence[str],
        out: Tuple[Any, float],
        *,
        band_nodata: Optional[Sequence[Optional[float]]] = None,
        no_data_val: Optional[float] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(inputs=(source,), name=name or "predict_refl_linear_unmixing")
        self.endmembers_arr = endmembers_arr
        self.band_names = [str(n) for n in band_names]
        self.out_dtype, self.out_nd = np.dtype(out[0]), out[1]
        self.band_nodata = list(band_nodata) if band_nodata is not None else None
        self.no_data_val = no_data_val
        self._nodatavals: List[Optional[float]] = []

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        m = int(self.endmembers_arr.shape[0])
        n_in = inputs[0].n_bands
        if n_in is not None and int(n_in) < m:
            raise rsgispy.RSGISPyException(
                f"Unmixing input of {self.label} has {n_in} bands, but "
                f"endmembers define {m}."
            )
        self._nodatavals = (
            list(self.band_nodata)
            if self.band_nodata is not None
            else _band_nodata(self.no_data_val, inputs[0].nodata, m)
        )
        return NodeMeta(
            n_bands=int(self.endmembers_arr.shape[1]),
            band_names=tuple(self.band_names),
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
        aligned = inputs[0].crop(halo_y, halo_x)
        m, n_bands = (int(v) for v in self.endmembers_arr.shape)
        blk = np.asarray(aligned.data[:m], dtype=np.float64)
        win_h, win_w = int(blk.shape[1]), int(blk.shape[2])
        coefs_flat = np.moveaxis(blk, 0, -1).reshape(-1, m)
        vld = _valid_pxls(coefs_flat, self._nodatavals)
        pred_flat = np.zeros((coefs_flat.shape[0], n_bands), dtype=np.float64)
        pred_flat[vld] = coefs_flat[vld] @ self.endmembers_arr
        return aligned.with_data(
            _cast_out(pred_flat, vld, win_h, win_w, self.out_dtype, self.out_nd)
        )


def predict_refl_linear_unmixing_node(
    source: TileNode,
    endmembers: EndmemberInput,
    *,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`predict_refl_linear_unmixing`: the reflectance
    predicted from the abundances in the first ``n_endmembers`` bands of
    ``source`` (e.g. an unmixing node) and the endmembers, in the units of
    the endmember table, one band per endmember band (named after the
    table's rows). Pixels where a coefficient is non-finite or no data
    (``no_data_val``, by default that of ``source``) are set to
    ``out_no_data_val``.

    :param source: Upstream :class:`~rsgispy.imageprocess.TileNode` with the
                   abundances.
    :param endmembers: Endmembers table or file (bands as rows).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Optional no-data value of the abundances.
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name
                 (Default = ``'predict_refl_linear_unmixing'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import (
            predict_refl_linear_unmixing_node, spec_unmix_fcls_node,
        )

        fracs = spec_unmix_fcls_node(RasterSource("img.tif"), "endmembers.csv")
        pred = predict_refl_linear_unmixing_node(fracs, "endmembers.csv")
        TileGraph(DiskSink(pred, "pred_refl.tif")).run()
    """
    # pylint: disable=too-many-arguments
    out_nd = _check_out_no_data_val(out_no_data_val, out_dtype)
    endmembers_arr, band_names = _predict_refl_endmembers(endmembers, file_format)
    return _PredictReflNode(
        source,
        endmembers_arr,
        band_names,
        (out_dtype, out_nd),
        no_data_val=no_data_val,
        name=name,
    )


def predict_refl_linear_unmixing(
    unmix_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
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
    Predict per-band reflectance values, in the units of the endmember table,
    from unmixed abundances and an endmembers :class:`pandas.DataFrame` (or
    file path).

    Pixels that are no data in ``unmix_img`` (``no_data_val``, by default its
    header value, or a non-finite value in any abundance band, e.g. pixels
    the unmixing skipped) are written as ``out_no_data_val``.

    :param unmix_img: Path to the input abundance image (the first
                      ``n_endmembers`` bands are used).
    :param output_img: Path to the output predicted reflectance image.
    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`rsgispy.imagespectral.endmembers.read_endmembers_df`.
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param no_data_val: Abundance no-data value (Default = ``None``: the
                        header value).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float).
    :param calc_stats: If ``True``, populate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.predict_refl_linear_unmixing(
            "unmix.tif", "pred_refl.tif", "endmembers.csv"
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ensure_file_exists(unmix_img, "Input unmixing image")
    _, out_np_dtype = _out_dtypes(datatype)
    out_nd = _check_out_no_data_val(out_no_data_val, out_np_dtype)
    endmembers_arr, band_names = _predict_refl_endmembers(endmembers, file_format)
    m = int(endmembers_arr.shape[0])
    with rasterio.open(unmix_img, "r") as src:
        if src.count < m:
            raise rsgispy.RSGISPyException(
                f"Unmixing image '{unmix_img}' has {src.count} bands, "
                f"but endmembers define {m}."
            )
        nodatavals = (
            [no_data_val] * m if no_data_val is not None else list(src.nodatavals)[:m]
        )
        grid = compute_spatial_intersection({unmix_img: src})
    node = _PredictReflNode(
        _grid_sources([unmix_img], grid, [list(range(1, m + 1))], [np.float64])[0],
        endmembers_arr,
        band_names,
        (out_np_dtype, out_nd),
        band_nodata=nodatavals,
    )
    sink = WrapperDiskSink(
        node,
        output_img,
        gdalformat=gdalformat,
        datatype=datatype,
        nodata=out_nd,
        band_names=band_names,
        calc_stats=calc_stats,
        creation_opts=creation_opts,
    )
    run_wrapper_graph(sink, use_pbar=use_pbar)


#: Output bands of :func:`calc_unmixing_rmse_residual_err`.
_ERR_BAND_NAMES = ("RMSE", "RMSPE", "Residual")


def _unmix_errors(
    obs: np.ndarray, coefs: np.ndarray, endmembers_arr: np.ndarray
) -> np.ndarray:
    """
    ``(n_pxls, 3)`` RMSE, RMSPE (%) and mean absolute residual of the
    observed spectra ``obs`` (all ``> 0``) against ``coefs @ endmembers_arr``.
    """
    diff = obs - coefs @ endmembers_arr
    n_bands = float(obs.shape[1])
    rmse = np.sqrt(np.sum(diff * diff, axis=1) / n_bands)
    rel = diff / obs
    rmspe = np.sqrt(np.sum(rel * rel, axis=1) / n_bands) * 100.0
    residual = np.sum(np.abs(diff), axis=1) / n_bands
    return np.stack([rmse, rmspe, residual], axis=-1)


class _UnmixErrNode(TileNode):
    """RMSE, RMSPE and mean absolute residual of an unmixing (3 bands)."""

    # pylint: disable=too-many-arguments

    def __init__(
        self,
        inputs: Sequence[TileNode],
        endmembers_arr: np.ndarray,
        out: Tuple[Any, float],
        *,
        band_nodata: Optional[Tuple[Sequence[Optional[float]], Sequence[Optional[float]]]] = None,
        no_data_val: Optional[float] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(inputs=tuple(inputs), name=name or "calc_unmixing_rmse_residual_err")
        self.endmembers_arr = endmembers_arr
        self.out_dtype, self.out_nd = np.dtype(out[0]), out[1]
        self.band_nodata = band_nodata
        self.no_data_val = no_data_val
        self._nodatavals: Tuple[List[Optional[float]], List[Optional[float]]] = ([], [])

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        m, n_bands = (int(v) for v in self.endmembers_arr.shape)
        n_img, n_unmix = inputs[0].n_bands, inputs[1].n_bands
        if n_img is not None and int(n_img) != n_bands:
            raise rsgispy.RSGISPyException(
                f"Reflectance input of {self.label} has {n_img} bands, expected "
                f"{n_bands}."
            )
        if n_unmix is not None and int(n_unmix) < m:
            raise rsgispy.RSGISPyException(
                f"Unmixing input of {self.label} has {n_unmix} bands, expected at "
                f"least {m}."
            )
        if self.band_nodata is not None:
            self._nodatavals = (list(self.band_nodata[0]), list(self.band_nodata[1]))
        else:
            self._nodatavals = (
                _band_nodata(self.no_data_val, inputs[0].nodata, n_bands),
                _band_nodata(None, inputs[1].nodata, m),
            )
        return NodeMeta(
            n_bands=3, band_names=_ERR_BAND_NAMES, dtype=self.out_dtype, nodata=self.out_nd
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
        m, n_bands = (int(v) for v in self.endmembers_arr.shape)
        obs = np.asarray(aligned[0].data, dtype=np.float64)
        win_h, win_w = int(obs.shape[1]), int(obs.shape[2])
        obs_flat = np.moveaxis(obs, 0, -1).reshape(-1, n_bands)
        coefs = np.asarray(aligned[1].data[:m], dtype=np.float64)
        coef_flat = np.moveaxis(coefs, 0, -1).reshape(-1, m)
        vld = _valid_refl_pxls(obs_flat, self._nodatavals[0]) & _valid_pxls(
            coef_flat, self._nodatavals[1]
        )
        out_flat = np.zeros((obs_flat.shape[0], 3), dtype=np.float64)
        if np.any(vld):
            out_flat[vld] = _unmix_errors(
                obs_flat[vld], coef_flat[vld], self.endmembers_arr
            )
        return aligned[0].with_data(
            _cast_out(out_flat, vld, win_h, win_w, self.out_dtype, self.out_nd)
        )


def calc_unmixing_rmse_residual_err_node(
    source: TileNode,
    unmix: TileNode,
    endmembers: EndmemberInput,
    *,
    file_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    out_dtype: Any = np.float32,
    out_no_data_val: Optional[float] = None,
    name: Optional[str] = None,
) -> TileNode:
    """
    Tile-graph node of :func:`calc_unmixing_rmse_residual_err`: the
    ``RMSE``, ``RMSPE`` and ``Residual`` bands of the reflectance ``source``
    against the reflectance predicted from the abundances ``unmix`` (e.g. an
    unmixing node; its first ``n_endmembers`` bands are used).

    :param source: Reflectance :class:`~rsgispy.imageprocess.TileNode`, in
                   the units of the endmember table.
    :param unmix: Abundance :class:`~rsgispy.imageprocess.TileNode` (its
                  no-data value is taken from its metadata).
    :param endmembers: Endmembers table or file (bands as rows).
    :param file_format: Optional table format of an endmembers file.
    :param no_data_val: Optional reflectance no-data value (Default = ``None``:
                        that of ``source``).
    :param out_dtype: NumPy output data type (Default = ``numpy.float32``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``out_dtype``, ``-9999`` for float).
    :param name: Optional node name
                 (Default = ``'calc_unmixing_rmse_residual_err'``).
    :return: :class:`~rsgispy.imageprocess.TileNode`.

    .. code:: python

        from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
        from rsgispy.imagespectral.unmixing import (
            calc_unmixing_rmse_residual_err_node, spec_unmix_fcls_node,
        )

        img = RasterSource("img.tif")
        fracs = spec_unmix_fcls_node(img, "endmembers.csv")
        err = calc_unmixing_rmse_residual_err_node(img, fracs, "endmembers.csv")
        TileGraph([DiskSink(fracs, "fracs.tif"), DiskSink(err, "err.tif")]).run()
    """
    # pylint: disable=too-many-arguments
    out_nd = _check_out_no_data_val(out_no_data_val, out_dtype)
    _, _, _, endmembers_arr = prepare_endmembers_array(endmembers, file_format=file_format)
    return _UnmixErrNode(
        [source, unmix], endmembers_arr, (out_dtype, out_nd), no_data_val=no_data_val,
        name=name,
    )


def calc_unmixing_rmse_residual_err(
    input_img: str,
    unmix_img: str,
    output_img: str,
    endmembers: EndmemberInput,
    *,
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
    Calculate the error of a linear unmixing against the original image.

    For each pixel, with :math:`r_b` the observed and :math:`\\hat{r}_b` the
    predicted reflectance (abundances times endmembers) of band :math:`b`
    out of :math:`n`, the three output bands are:

    * ``RMSE`` :math:`= \\sqrt{\\frac{1}{n} \\sum_b (r_b - \\hat{r}_b)^2}`, in
      the units of the image (and endmember table);
    * ``RMSPE`` :math:`= 100 \\sqrt{\\frac{1}{n} \\sum_b ((r_b - \\hat{r}_b) /
      r_b)^2}`, the root mean square of the errors as a percentage of the
      observed value of each band;
    * ``Residual`` :math:`= \\frac{1}{n} \\sum_b |r_b - \\hat{r}_b|`, the mean
      absolute residual.

    Pixels that are not valid reflectance in ``input_img`` (a non-finite
    value, the no-data value or a value ``<= 0`` in any band, as for the
    unmixing functions), or no data in ``unmix_img`` (e.g. pixels the
    unmixing skipped), are written as ``out_no_data_val``. The band names
    are always set.

    :param input_img: Path to the original reference reflectance image file.
    :param unmix_img: Path to the abundance image (the first ``n_endmembers``
                      bands are used; its header no-data value is used).
    :param output_img: Path to the 3-band output error image file.
    :param endmembers: :class:`pandas.DataFrame` (columns = class names,
                       rows = bands) or file path readable by
                       :func:`rsgispy.imagespectral.endmembers.read_endmembers_df`.
    :param file_format: Optional format override when ``endmembers`` is a file
                        path (Default = ``None``).
    :param no_data_val: No-data value of ``input_img`` (Default = ``None``:
                        the header value).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Output ``rsgispy.TYPE_*`` data type
                     (Default = ``rsgispy.TYPE_32FLOAT``).
    :param out_no_data_val: Output no-data value (Default = ``None``: the
                            default for ``datatype``, ``-9999`` for float;
                            ``0`` is a valid error).
    :param calc_stats: If ``True``, calculate image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).
    :param creation_opts: Optional GDAL creation options.

    .. code:: python

        import rsgispy.imagespectral.unmixing as su

        su.calc_unmixing_rmse_residual_err(
            "s2_refl.tif", "unmix.tif", "unmix_err.tif", "endmembers.csv"
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals
    _, out_np_dtype = _out_dtypes(datatype)
    out_nd = _check_out_no_data_val(out_no_data_val, out_np_dtype)
    _, m, n_bands, endmembers_arr = prepare_endmembers_array(
        endmembers, file_format=file_format
    )
    with ExitStack() as stack:
        datasets, paths = open_multi_image_datasets(stack, [input_img, unmix_img])
        src_orig = datasets[paths[0]]
        src_unmix = datasets[paths[-1]]
        grid = compute_spatial_intersection(datasets)
        if src_orig.count != n_bands:
            raise rsgispy.RSGISPyException(
                f"Input image '{input_img}' has {src_orig.count} bands, "
                f"expected {n_bands}."
            )
        if src_unmix.count < m:
            raise rsgispy.RSGISPyException(
                f"Unmixed image '{unmix_img}' has {src_unmix.count} bands, "
                f"expected at least {m}."
            )
        img_nd = (
            [no_data_val] * n_bands
            if no_data_val is not None
            else list(src_orig.nodatavals)
        )
        unmix_nd = list(src_unmix.nodatavals)[:m]
    sources = _grid_sources(
        [paths[0], paths[-1]], grid, [None, list(range(1, m + 1))], [np.float64] * 2
    )
    node = _UnmixErrNode(
        sources, endmembers_arr, (out_np_dtype, out_nd), band_nodata=(img_nd, unmix_nd)
    )
    sink = WrapperDiskSink(
        node,
        output_img,
        gdalformat=gdalformat,
        datatype=datatype,
        nodata=out_nd,
        band_names=list(_ERR_BAND_NAMES),
        calc_stats=calc_stats,
        creation_opts=creation_opts,
    )
    run_wrapper_graph(sink, use_pbar=use_pbar)


def summarise_multi_endmember_linear_unmixing(
    input_img: str,
    out_unmix_img: str,
    out_ref_img: str,
    in_unmixed_datasets: Sequence[ImageEndmemberInfo],
    *,
    metric: str = "rmse",
    no_data_val: Optional[float] = None,
    gdalformat: str = "GTIFF",
    out_no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
) -> None:
    """
    Merge multiple linear spectral unmixing results by selecting, at each
    pixel, the model with the lowest error (``metric``: the ``RMSE`` or
    ``RMSPE`` of :func:`calc_unmixing_rmse_residual_err`).

    A model is not considered at pixels where its abundances are no data (its
    no-data value or a non-finite value in any band). Pixels with no usable
    model, or that are not valid reflectance in ``input_img`` (a non-finite
    value, the no-data value or a value ``<= 0`` in any band), are written as
    ``out_no_data_val`` in ``out_unmix_img`` and ``0`` in ``out_ref_img``.

    .. versionchanged:: 0.5.1
       ``out_no_data_val`` defaults to ``-9999`` (it was ``999``), the
       unused ``tmp_dir`` argument was removed, and the selection metric is
       an argument (it was always the RMSPE).

    :param input_img: Path to the original input reflectance image file.
    :param out_unmix_img: Path to the combined output abundance image file.
    :param out_ref_img: Path to the 1-based reference index image indicating
                        which candidate dataset achieved the lowest error per
                        pixel (``0`` for invalid pixels).
    :param in_unmixed_datasets: Sequence of
                                :class:`rsgispy.imagespectral.endmembers.ImageEndmemberInfo`
                                objects describing each candidate unmixing run.
    :param metric: Error used to choose the model: ``'rmse'`` (Default) or
                   ``'rmspe'``.
    :param no_data_val: No-data value of ``input_img`` (Default = ``None``:
                        the header value).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param out_no_data_val: No-data value of ``out_unmix_img``
                            (Default = ``None``: ``-9999``).
    :param calc_stats: If ``True``, set band names and compute statistics and
                       pyramids (Default = ``True``).
    :param use_pbar: If ``True``, display a tqdm progress bar during processing
                     (Default = ``True``).

    .. code:: python

        import rsgispy.imagespectral.endmembers as em
        import rsgispy.imagespectral.unmixing as su

        info_a = em.ImageEndmemberInfo("unmix_a.tif", "em_a.csv")
        info_b = em.ImageEndmemberInfo("unmix_b.tif", "em_b.csv")
        su.summarise_multi_endmember_linear_unmixing(
            "s2_refl.tif",
            "unmix_best.tif",
            "unmix_ref.tif",
            [info_a, info_b],
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    metric_key = str(metric).lower()
    if metric_key not in ("rmse", "rmspe"):
        raise rsgispy.RSGISPyException(
            f"metric must be 'rmse' or 'rmspe', got {metric!r}."
        )
    err_col = 0 if metric_key == "rmse" else 1
    unmix_nodata = _check_out_no_data_val(out_no_data_val)
    if (
        not isinstance(in_unmixed_datasets, (list, tuple))
        or not in_unmixed_datasets
    ):
        raise rsgispy.RSGISPyException(
            "in_unmixed_datasets must be a non-empty list of ImageEndmemberInfo."
        )

    endmember_names: List[str] = []
    em_infos: List[Tuple[int, int, np.ndarray]] = []
    resolved_ds_names: List[List[str]] = []
    img_paths = [input_img]

    for ds_info in in_unmixed_datasets:
        if not isinstance(ds_info, ImageEndmemberInfo):
            raise rsgispy.RSGISPyException(
                "in_unmixed_datasets must contain ImageEndmemberInfo instances."
            )
        em_names, em_m, em_n, em_arr = prepare_endmembers_array(
            ds_info.endmembers, file_format=ds_info.file_format
        )
        if ds_info.endmember_names is not None:
            if not isinstance(ds_info.endmember_names, (list, tuple)):
                raise rsgispy.RSGISPyException(
                    "unmixed_dataset.endmember_names must be a list or tuple."
                )
            if em_m != len(ds_info.endmember_names):
                raise rsgispy.RSGISPyException(
                    f"Endmember count ({em_m}) does not match "
                    f"endmember_names length ({len(ds_info.endmember_names)})."
                )
            ds_names = [str(name) for name in ds_info.endmember_names]
        else:
            ds_names = em_names

        resolved_ds_names.append(ds_names)
        em_infos.append((em_m, em_n, em_arr))
        img_paths.append(ds_info.unmix_img)
        for name in ds_names:
            if name not in endmember_names:
                endmember_names.append(name)

    name_to_band: Dict[str, int] = {
        name: idx for idx, name in enumerate(endmember_names)
    }
    n_out_bands = len(endmember_names)
    n_models = len(in_unmixed_datasets)
    ref_dtype = "uint8" if n_models <= 254 else "uint16"

    with ExitStack() as stack:
        datasets, resolved_paths = open_multi_image_datasets(stack, img_paths)
        src_orig = datasets[resolved_paths[0]]
        for ds_idx, ds_info in enumerate(in_unmixed_datasets):
            u_ds = datasets[resolved_paths[ds_idx + 1]]
            em_m, em_n, _ = em_infos[ds_idx]
            ds_names = resolved_ds_names[ds_idx]
            if u_ds.count != len(ds_names):
                raise rsgispy.RSGISPyException(
                    f"Band count ({u_ds.count}) of '{ds_info.unmix_img}' "
                    f"does not match endmember names ({len(ds_names)})."
                )
            if em_m != u_ds.count:
                raise rsgispy.RSGISPyException(
                    f"Band count ({u_ds.count}) of '{ds_info.unmix_img}' "
                    f"does not match endmember count ({em_m})."
                )
            if em_n != src_orig.count:
                raise rsgispy.RSGISPyException(
                    f"Input image '{input_img}' band count ({src_orig.count}) "
                    f"does not match endmember band count ({em_n})."
                )

        grid = compute_spatial_intersection(datasets)
        dst_unmix = open_output_dataset(
            stack=stack,
            output_img=out_unmix_img,
            gdalformat=gdalformat,
            out_rio_dtype="float32",
            grid=grid,
            count=n_out_bands,
        )
        dst_unmix.nodata = unmix_nodata
        for b_idx, b_name in enumerate(endmember_names, start=1):
            dst_unmix.set_band_description(b_idx, b_name)

        dst_ref = open_output_dataset(
            stack=stack,
            output_img=out_ref_img,
            gdalformat=gdalformat,
            out_rio_dtype=ref_dtype,
            grid=grid,
            count=1,
        )
        dst_ref.nodata = 0

        orig_xoff, orig_yoff = grid.offsets[resolved_paths[0]]
        model_band_maps = [
            [name_to_band[name] for name in ds_names]
            for ds_names in resolved_ds_names
        ]

        for win in iter_dataset_windows(
            grid.height, grid.width, use_pbar=use_pbar
        ):
            win_h = int(win.height)
            win_w = int(win.width)
            n_pxls = win_h * win_w

            orig_win = Window(
                int(win.col_off) + orig_xoff,
                int(win.row_off) + orig_yoff,
                win_w,
                win_h,
            )
            orig_blk = src_orig.read(window=orig_win).astype(
                np.float64, copy=False
            )
            orig_flat = np.moveaxis(orig_blk, 0, -1).reshape(-1, src_orig.count)
            orig_nd = (
                [no_data_val] * src_orig.count
                if no_data_val is not None
                else list(src_orig.nodatavals)
            )
            vld = _valid_refl_pxls(orig_flat, orig_nd)

            best_err = np.full(n_pxls, np.inf, dtype=np.float64)
            best_ref = np.zeros(n_pxls, dtype=np.int32)
            best_abund = np.full(
                (n_pxls, n_out_bands), unmix_nodata, dtype=np.float32
            )

            if np.any(vld):
                v_orig = orig_flat[vld]
                for ds_idx in range(n_models):
                    u_path = resolved_paths[ds_idx + 1]
                    u_ds = datasets[u_path]
                    u_xoff, u_yoff = grid.offsets[u_path]
                    u_win = Window(
                        int(win.col_off) + u_xoff,
                        int(win.row_off) + u_yoff,
                        win_w,
                        win_h,
                    )
                    u_blk = u_ds.read(window=u_win).astype(
                        np.float64, copy=False
                    )
                    u_flat = np.moveaxis(u_blk, 0, -1).reshape(-1, u_ds.count)
                    v_coef = u_flat[vld]

                    em_arr = em_infos[ds_idx][2]
                    coef_ok = _valid_pxls(v_coef, u_ds.nodatavals)
                    with np.errstate(invalid="ignore", over="ignore"):
                        rmspe = _unmix_errors(v_orig, v_coef, em_arr)[:, err_col]
                    rmspe = np.where(
                        coef_ok & np.isfinite(rmspe), rmspe, np.inf
                    )

                    v_idx = np.flatnonzero(vld)
                    better = rmspe < best_err[v_idx]
                    if np.any(better):
                        win_pxls = v_idx[better]
                        best_err[win_pxls] = rmspe[better]
                        best_ref[win_pxls] = ds_idx + 1
                        best_abund[win_pxls, :] = 0.0
                        for local_b, global_b in enumerate(
                            model_band_maps[ds_idx]
                        ):
                            best_abund[win_pxls, global_b] = v_coef[
                                better, local_b
                            ]

            out_unmix_blk = np.moveaxis(
                best_abund.reshape((win_h, win_w, n_out_bands)), -1, 0
            )
            dst_unmix.write(out_unmix_blk, window=win)
            dst_ref.write(
                best_ref.astype(ref_dtype).reshape((1, win_h, win_w)), window=win
            )

    if calc_stats:
        set_band_names(out_unmix_img, endmember_names, feedback=False)
        pop_img_stats(
            out_unmix_img,
            no_data_val=unmix_nodata,
            calc_pyramids=True,
            use_pbar=use_pbar,
        )
        pop_thmt_img_stats(
            out_ref_img,
            add_clr_tab=True,
            calc_pyramids=True,
            ignore_zero=True,
            use_pbar=use_pbar,
        )
