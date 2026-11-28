"""
The imagespectral.endmember_extract module finds endmembers in an image:

* estimating the number of endmembers:
  :func:`estimate_n_endmembers_hysime` (HySime) and
  :func:`estimate_n_endmembers_hfc` (virtual dimensionality, HFC);
* extracting endmember spectra: :func:`extract_endmembers_atgp` (ATGP),
  :func:`extract_endmembers_vca` (VCA) and :func:`extract_endmembers_nfindr`
  (N-FINDR);
* selecting endmembers after the Pixel Purity Index
  (:func:`~rsgispy.imagespectral.endmembers.calc_ppi`):
  :func:`select_ppi_endmembers`.

All of them read the image block by block and work on a random sample of at
most ``max_pxls`` valid pixels. The sample is chosen with a key computed
from each pixel's position and ``rnd_seed``, so it does not depend on the
block size, and the whole image is never held in memory. A pixel is valid
when it is inside the optional ``valid_msk_img`` and finite and not the
no-data value (``no_data_val``, by default the image header's) in every
band. Values ``<= 0`` are valid, so the methods also work on MNF or PCA
components (:func:`~rsgispy.imagespectral.transforms.calc_mnf`).

The extracted endmembers are image pixels (for ATGP, VCA and N-FINDR) or
means of pixels (for :func:`select_ppi_endmembers`), returned as a
:class:`pandas.DataFrame` with bands as rows and endmembers as columns, the
layout used by :mod:`rsgispy.imagespectral.endmembers` and the unmixing
functions. ``gain`` divides the returned spectra.

.. versionadded:: 0.5.1
"""

import math
import os
from typing import Any, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.transform

import rsgispy
from rsgispy._tilegraph._sample import pixel_keys
from rsgispy.imageprocess import ensure_file_exists, iter_dataset_windows, same_pixel_grid
from rsgispy.imagespectral.endmembers import _check_gain, _normalise_endmembers_df
from rsgispy.imagespectral.transforms import _canonicalise_eigenvector_signs

__all__ = [
    "estimate_n_endmembers_hysime",
    "estimate_n_endmembers_hfc",
    "extract_endmembers_atgp",
    "extract_endmembers_vca",
    "extract_endmembers_nfindr",
    "select_ppi_endmembers",
]

#: Default maximum number of sampled valid pixels.
DEFAULT_MAX_PXLS = 200_000

_ExtractResult = Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]


class _PixelSample:
    """Sampled pixels: spectra ``(n, n_bands)``, positions and image metadata."""

    # pylint: disable=too-few-public-methods,too-many-instance-attributes

    def __init__(
        self,
        pxls: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        aux: np.ndarray,
        band_labels: List[str],
        src_info: Tuple[Any, Any],
    ) -> None:
        self.pxls = pxls
        self.rows = rows
        self.cols = cols
        self.aux = aux
        self.band_labels = band_labels
        self.transform, self.crs = src_info

    def coords(self, idx: Sequence[int], names: Sequence[str]) -> pd.DataFrame:
        """Row, column and pixel-centre coordinates of the sampled pixels ``idx``."""
        idx_arr = np.asarray(idx, dtype=np.int64)
        rows = self.rows[idx_arr]
        cols = self.cols[idx_arr]
        x_c, y_c = rasterio.transform.xy(self.transform, rows, cols)
        return pd.DataFrame(
            {
                "endmember": list(names),
                "row": rows.astype(np.int64),
                "col": cols.astype(np.int64),
                "x": np.asarray(x_c, dtype=np.float64),
                "y": np.asarray(y_c, dtype=np.float64),
            }
        )


def _band_labels(src: Any) -> List[str]:
    """Band descriptions of ``src``, or ``band_1``, ``band_2``, ... when missing."""
    descs = src.descriptions or ()
    if len(descs) == src.count and all(d is not None and str(d).strip() for d in descs):
        return [str(d).strip() for d in descs]
    return [f"band_{i + 1}" for i in range(src.count)]


def _resolve_seed(rnd_seed: Optional[int]) -> int:
    """``rnd_seed``, or a random seed when it is ``None``."""
    if rnd_seed is not None:
        return int(rnd_seed)
    return int(np.random.default_rng().integers(0, 2**62))


def _sample_pixels(
    input_img: str,
    opts: dict,
    aux: Optional[Tuple[str, float]] = None,
) -> _PixelSample:
    """
    Stream ``input_img`` and keep the ``opts['max_pxls']`` valid pixels with
    the smallest sampling keys (all valid pixels when it is ``None``),
    sorted by key. ``opts`` holds ``no_data_val``, ``valid_msk_img``,
    ``valid_msk_val``, ``max_pxls``, ``rnd_seed`` and ``use_pbar``. ``aux``
    is an optional ``(image, min_value)``: only pixels whose first band in
    that image (on the same grid) is ``>= min_value`` are kept, and its
    values are returned in ``aux``.
    """
    # pylint: disable=too-many-locals,too-many-branches
    ensure_file_exists(input_img, "Input image")
    max_pxls = opts["max_pxls"]
    if max_pxls is not None and int(max_pxls) < 1:
        raise rsgispy.RSGISPyException(f"max_pxls must be at least 1, got {max_pxls}.")
    seed = _resolve_seed(opts["rnd_seed"])
    kept: List[Tuple[np.ndarray, ...]] = []
    n_kept = 0
    with rasterio.open(input_img) as src:
        n_bands = src.count
        nodatavals = (
            [opts["no_data_val"]] * n_bands
            if opts["no_data_val"] is not None
            else list(src.nodatavals)
        )
        others = []
        for path, label in ((opts["valid_msk_img"], "Valid mask"),
                            (aux[0] if aux else None, "Auxiliary image")):
            if path is None:
                others.append(None)
                continue
            ensure_file_exists(path, label)
            other = rasterio.open(path)
            if not same_pixel_grid(src, other, missing_crs_matches=True):
                other.close()
                raise rsgispy.RSGISPyException(
                    f"{label} '{path}' is not on the pixel grid of '{input_img}'."
                )
            others.append(other)
        try:
            for win in iter_dataset_windows(src.height, src.width,
                                            use_pbar=opts["use_pbar"]):
                blk = src.read(window=win).astype(np.float64, copy=False)
                flat = np.moveaxis(blk, 0, -1).reshape(-1, n_bands)
                vld = np.all(np.isfinite(flat), axis=1)
                for b_idx, b_nd in enumerate(nodatavals):
                    if b_nd is not None and math.isfinite(float(b_nd)):
                        vld &= flat[:, b_idx] != float(b_nd)
                if others[0] is not None:
                    vld &= others[0].read(1, window=win).ravel() == opts["valid_msk_val"]
                aux_vals = np.zeros(flat.shape[0], dtype=np.float64)
                if others[1] is not None:
                    aux_vals = others[1].read(1, window=win).ravel().astype(np.float64)
                    vld &= aux_vals >= float(aux[1])
                if not np.any(vld):
                    continue
                loc = np.flatnonzero(vld)
                rows = int(win.row_off) + loc // int(win.width)
                cols = int(win.col_off) + loc % int(win.width)
                keys = pixel_keys(rows.astype(np.uint64) * np.uint64(src.width)
                                  + cols.astype(np.uint64), seed)
                kept.append((keys, rows, cols, flat[loc], aux_vals[loc]))
                n_kept += loc.size
                if max_pxls is not None and n_kept > 2 * int(max_pxls):
                    kept = [_keep_smallest(kept, int(max_pxls))]
                    n_kept = kept[0][0].size
        finally:
            for other in others:
                if other is not None:
                    other.close()
        band_labels = _band_labels(src)
        src_info = (src.transform, src.crs)
    if not kept:
        raise rsgispy.RSGISPyException(f"No valid pixels were found in '{input_img}'.")
    keys, rows, cols, pxls, aux_vals = _keep_smallest(
        kept, int(max_pxls) if max_pxls is not None else n_kept
    )
    return _PixelSample(pxls, rows, cols, aux_vals, band_labels, src_info)


def _keep_smallest(
    parts: List[Tuple[np.ndarray, ...]], k_max: int
) -> Tuple[np.ndarray, ...]:
    """Concatenate sample ``parts`` and keep the ``k_max`` smallest keys, sorted."""
    cat = [np.concatenate([p[i] for p in parts]) for i in range(len(parts[0]))]
    order = np.argsort(cat[0], kind="stable")[:k_max]
    return tuple(arr[order] for arr in cat)


def _sample_opts(**kwargs: Any) -> dict:
    """Validated sampling options (see :func:`_sample_pixels`)."""
    return dict(kwargs)


def _check_n_endmembers(n_endmembers: int, sample: _PixelSample) -> int:
    """Validate ``n_endmembers`` against the sample size."""
    n_em = int(n_endmembers)
    if n_em < 2:
        raise rsgispy.RSGISPyException(f"n_endmembers must be at least 2, got {n_endmembers}.")
    if n_em > sample.pxls.shape[0]:
        raise rsgispy.RSGISPyException(
            f"n_endmembers ({n_em}) is larger than the number of sampled pixels "
            f"({sample.pxls.shape[0]})."
        )
    return n_em


def _endmember_names(endmember_names: Optional[Sequence[str]], n_em: int) -> List[str]:
    """``endmember_names`` (validated) or ``endmember_1`` ... ``endmember_n``."""
    if endmember_names is None:
        return [f"endmember_{i + 1}" for i in range(n_em)]
    names = [str(n) for n in endmember_names]
    if len(names) != n_em or len(set(names)) != n_em:
        raise rsgispy.RSGISPyException(
            f"endmember_names must have {n_em} unique names, got {names}."
        )
    return names


def _result(
    sample: _PixelSample,
    spectra: np.ndarray,
    names: List[str],
    gain: float,
    coord_idx: Optional[Sequence[int]] = None,
) -> _ExtractResult:
    """Endmember DataFrame (``spectra``: ``(n_em, n_bands)``), with coordinates."""
    em_df = _normalise_endmembers_df(
        pd.DataFrame(
            spectra.T / gain, index=pd.Index(sample.band_labels, name="band"), columns=names
        )
    )
    if coord_idx is None:
        return em_df
    return em_df, sample.coords(coord_idx, names)


def _hysime(pxls: np.ndarray) -> Tuple[int, pd.DataFrame]:
    """
    HySime on the sampled spectra ``(n, n_bands)``: noise by multiple
    regression, then the subspace minimising the mean squared error.
    """
    # pylint: disable=too-many-locals
    y_mat = pxls.T.astype(np.float64)  # (L, N)
    n_bands, n_pxls = y_mat.shape
    if n_pxls <= n_bands:
        raise rsgispy.RSGISPyException(
            f"HySime needs more valid pixels ({n_pxls}) than bands ({n_bands})."
        )
    corr = y_mat @ y_mat.T
    small = 1e-6 * np.trace(corr) / n_bands
    corr_inv = np.linalg.inv(corr + small * np.eye(n_bands))
    noise = np.empty_like(y_mat)
    for i in range(n_bands):
        xx_mat = corr_inv - np.outer(corr_inv[:, i], corr_inv[i, :]) / corr_inv[i, i]
        rr_a = corr[:, i].copy()
        rr_a[i] = 0.0
        beta = xx_mat @ rr_a
        beta[i] = 0.0
        noise[i] = y_mat[i] - beta @ y_mat
    r_noise = np.diag(np.diag(noise @ noise.T) / n_pxls)
    r_y = corr / n_pxls
    signal = y_mat - noise
    r_x = signal @ signal.T / n_pxls
    eig_vals, eig_vecs = np.linalg.eigh(r_x)
    order = np.argsort(eig_vals)[::-1]
    eig_vecs = eig_vecs[:, order]
    p_y = np.einsum("ij,ik,kj->j", eig_vecs, r_y, eig_vecs)
    p_n = np.einsum("ij,ik,kj->j", eig_vecs, r_noise, eig_vecs)
    cost = -p_y + 2.0 * p_n
    diag = pd.DataFrame(
        {
            "component": np.arange(1, n_bands + 1),
            "signal_power": p_y,
            "noise_power": p_n,
            "cost": cost,
        }
    )
    return int(np.sum(cost < 0.0)), diag


def estimate_n_endmembers_hysime(
    input_img: str,
    *,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> Tuple[int, pd.DataFrame]:
    """
    Estimate the number of endmembers (the signal subspace dimension) with
    HySime (Bioucas-Dias & Nascimento 2008).

    The noise of each band is estimated by regressing it on all other bands
    (multiple regression). The eigenvectors of the signal correlation matrix
    are then ranked, and the subspace kept is the one minimising the mean
    squared error between the projected and the true signal: component
    :math:`k` is kept when :math:`-p_k + 2\\sigma^2_k < 0`, with :math:`p_k`
    the power of the data and :math:`\\sigma^2_k` the power of the noise
    along it. The correlation matrices are not mean-centred, as in the
    paper. Run it on the image itself, not on MNF components (which are
    already noise-whitened). It needs more sampled pixels than bands.

    Bioucas-Dias, J.M. and Nascimento, J.M.P. (2008) Hyperspectral subspace
    identification. IEEE Transactions on Geoscience and Remote Sensing,
    46(8), 2435-2445. https://doi.org/10.1109/TGRS.2008.918089

    :param input_img: Path to the input multi-band image.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param max_pxls: Maximum number of sampled valid pixels
                     (Default = ``200000``; ``None`` for all, which holds them
                     all in memory).
    :param rnd_seed: Optional seed of the pixel sample.
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: ``(n_endmembers, diagnostics)``: the estimate and a
             :class:`pandas.DataFrame` with one row per component
             (``component``, ``signal_power``, ``noise_power``, ``cost``).

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee

        n_em, diag = ee.estimate_n_endmembers_hysime("refl.tif", rnd_seed=42)
    """
    # pylint: disable=too-many-arguments
    sample = _sample_pixels(input_img, _sample_opts(
        no_data_val=no_data_val, valid_msk_img=valid_msk_img,
        valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=rnd_seed,
        use_pbar=use_pbar,
    ))
    return _hysime(sample.pxls)


def estimate_n_endmembers_hfc(
    input_img: str,
    *,
    false_alarm: float = 1e-3,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> Tuple[int, pd.DataFrame]:
    """
    Estimate the number of endmembers as the virtual dimensionality (VD) by
    the Harsanyi–Farrand–Chang (HFC) method (Chang & Du 2004).

    With :math:`\\lambda^{R}_l` and :math:`\\lambda^{K}_l` the sorted
    eigenvalues of the sample correlation and covariance matrices, a
    component holds signal when :math:`\\lambda^{R}_l - \\lambda^{K}_l`
    exceeds the Neyman–Pearson threshold :math:`\\tau_l = \\Phi^{-1}(1 -
    P_F)\\,\\sigma_l`, with :math:`\\sigma^2_l = 2((\\lambda^{R}_l)^2 +
    (\\lambda^{K}_l)^2)/N` the variance of the difference under the noise
    hypothesis, :math:`N` the number of pixels and :math:`P_F` the
    false-alarm probability. The VD is the number of such components.

    Chang, C.-I. and Du, Q. (2004) Estimation of number of spectrally
    distinct signal sources in hyperspectral imagery. IEEE Transactions on
    Geoscience and Remote Sensing, 42(3), 608-619.
    https://doi.org/10.1109/TGRS.2003.819189

    :param input_img: Path to the input multi-band image.
    :param false_alarm: False-alarm probability :math:`P_F` in ``(0, 1)``
                        (Default = ``1e-3``).
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param max_pxls: Maximum number of sampled valid pixels
                     (Default = ``200000``; ``None`` for all).
    :param rnd_seed: Optional seed of the pixel sample.
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: ``(n_endmembers, diagnostics)``: the VD and a
             :class:`pandas.DataFrame` with one row per component
             (``component``, ``eig_corr``, ``eig_cov``, ``threshold``,
             ``signal``).

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee

        n_em, diag = ee.estimate_n_endmembers_hfc("refl.tif", false_alarm=1e-4)
    """
    # pylint: disable=too-many-arguments,import-outside-toplevel
    from scipy.special import ndtri

    if not 0.0 < float(false_alarm) < 1.0:
        raise rsgispy.RSGISPyException(
            f"false_alarm must be in (0, 1), got {false_alarm}."
        )
    sample = _sample_pixels(input_img, _sample_opts(
        no_data_val=no_data_val, valid_msk_img=valid_msk_img,
        valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=rnd_seed,
        use_pbar=use_pbar,
    ))
    pxls = sample.pxls
    n_pxls = pxls.shape[0]
    corr = pxls.T @ pxls / n_pxls
    cov = np.cov(pxls, rowvar=False, bias=True)
    eig_r = np.sort(np.linalg.eigvalsh(corr))[::-1]
    eig_k = np.sort(np.linalg.eigvalsh(np.atleast_2d(cov)))[::-1]
    sigma = np.sqrt(2.0 * (eig_r**2 + eig_k**2) / n_pxls)
    thres = float(ndtri(1.0 - float(false_alarm))) * sigma
    signal = (eig_r - eig_k) > thres
    diag = pd.DataFrame(
        {
            "component": np.arange(1, eig_r.size + 1),
            "eig_corr": eig_r,
            "eig_cov": eig_k,
            "threshold": thres,
            "signal": signal,
        }
    )
    return int(np.sum(signal)), diag


def _atgp(pxls: np.ndarray, n_em: int) -> List[int]:
    """ATGP: the brightest pixel, then the largest orthogonal-complement norms."""
    resid = np.array(pxls, dtype=np.float64, copy=True)
    idx = [int(np.argmax(np.einsum("ij,ij->i", resid, resid)))]
    for _ in range(1, n_em):
        vec = resid[idx[-1]]
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            raise rsgispy.RSGISPyException(
                "ATGP found no further independent pixel: the image has fewer "
                f"than {n_em} linearly independent spectra."
            )
        unit = vec / norm
        resid -= np.outer(resid @ unit, unit)
        idx.append(int(np.argmax(np.einsum("ij,ij->i", resid, resid))))
    return idx


def _n_from_hysime(n_endmembers: Optional[int], sample: _PixelSample) -> int:
    """``n_endmembers``, or the HySime estimate of the sample when ``None``."""
    if n_endmembers is None:
        n_endmembers = _hysime(sample.pxls)[0]
    return _check_n_endmembers(n_endmembers, sample)


def extract_endmembers_atgp(
    input_img: str,
    n_endmembers: Optional[int] = None,
    *,
    endmember_names: Optional[Sequence[str]] = None,
    return_coords: bool = False,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> _ExtractResult:
    """
    Extract endmembers with the Automatic Target Generation Process (ATGP;
    Ren & Chang 2003).

    The first endmember is the pixel with the largest norm. Each following
    one is the pixel with the largest norm after projecting all pixels onto
    the orthogonal complement of the endmembers found so far. ATGP is
    deterministic (given the pixel sample) and is used to start N-FINDR.

    Ren, H. and Chang, C.-I. (2003) Automatic spectral target recognition in
    hyperspectral imagery. IEEE Transactions on Aerospace and Electronic
    Systems, 39(4), 1232-1249. https://doi.org/10.1109/TAES.2003.1261124

    :param input_img: Path to the input multi-band image.
    :param n_endmembers: Number of endmembers (Default = ``None``: the
                         :func:`estimate_n_endmembers_hysime` estimate).
    :param endmember_names: Optional endmember (column) names
                            (Default = ``endmember_1``, ...).
    :param return_coords: If ``True``, also return a DataFrame of the
                          selected pixels (``endmember``, ``row``, ``col``,
                          ``x``, ``y`` of the pixel centre).
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of the returned spectra, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param max_pxls: Maximum number of sampled valid pixels
                     (Default = ``200000``; ``None`` for all).
    :param rnd_seed: Optional seed of the pixel sample.
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: Endmember :class:`pandas.DataFrame` (bands as rows), or
             ``(endmembers, coords)`` when ``return_coords=True``.

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee

        ems = ee.extract_endmembers_atgp("refl.tif", 5, gain=10000)
    """
    # pylint: disable=too-many-arguments
    gain = _check_gain(gain)
    sample = _sample_pixels(input_img, _sample_opts(
        no_data_val=no_data_val, valid_msk_img=valid_msk_img,
        valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=rnd_seed,
        use_pbar=use_pbar,
    ))
    n_em = _n_from_hysime(n_endmembers, sample)
    names = _endmember_names(endmember_names, n_em)
    idx = _atgp(sample.pxls, n_em)
    return _result(sample, sample.pxls[idx], names, gain, idx if return_coords else None)


def _vca(pxls: np.ndarray, n_em: int, rng: np.random.Generator) -> List[int]:
    """Vertex Component Analysis (Nascimento & Bioucas-Dias 2005) on ``(n, L)``."""
    # pylint: disable=too-many-locals
    r_mat = pxls.T.astype(np.float64)  # (L, N)
    n_bands, n_pxls = r_mat.shape
    if n_em > n_bands:
        raise rsgispy.RSGISPyException(
            f"VCA needs n_endmembers ({n_em}) <= the number of bands ({n_bands})."
        )
    r_mean = r_mat.mean(axis=1, keepdims=True)
    r_o = r_mat - r_mean
    # Singular vectors are only defined up to sign, and BLAS libraries differ
    # (e.g. OpenBLAS and Apple Accelerate); fix the signs so the projections,
    # and so the selected pixels, are the same on every platform.
    u_d = _canonicalise_eigenvector_signs(
        np.linalg.svd(r_o @ r_o.T / n_pxls)[0][:, :n_em]
    )
    x_p = u_d.T @ r_o
    p_y = float(np.sum(r_mat**2)) / n_pxls
    p_x = float(np.sum(x_p**2)) / n_pxls + float(np.sum(r_mean**2))
    denom = p_y - p_x
    snr = (
        10.0 * math.log10(max((p_x - n_em / n_bands * p_y) / denom, 1e-12))
        if denom > 0.0
        else math.inf
    )
    snr_th = 15.0 + 10.0 * math.log10(n_em)
    if snr < snr_th:
        # Low SNR: project onto the (p - 1)-dimensional affine subspace.
        d_dim = n_em - 1
        x_low = x_p[:d_dim]
        scale = math.sqrt(float(np.max(np.sum(x_low**2, axis=0))))
        y_mat = np.vstack([x_low, np.full((1, n_pxls), scale)])
    else:
        # High SNR: projective projection onto the p-dimensional subspace.
        u_d = _canonicalise_eigenvector_signs(
            np.linalg.svd(r_mat @ r_mat.T / n_pxls)[0][:, :n_em]
        )
        x_p = u_d.T @ r_mat
        u_mean = x_p.mean(axis=1, keepdims=True)
        y_mat = x_p / (u_mean.T @ x_p)
    a_mat = np.zeros((n_em, n_em))
    a_mat[-1, 0] = 1.0
    idx: List[int] = []
    for i in range(n_em):
        w_vec = rng.standard_normal(n_em)
        f_vec = w_vec - a_mat @ np.linalg.pinv(a_mat) @ w_vec
        f_vec /= max(float(np.linalg.norm(f_vec)), 1e-12)
        v_proj = f_vec @ y_mat
        idx.append(int(np.argmax(np.abs(v_proj))))
        a_mat[:, i] = y_mat[:, idx[-1]]
    return idx


def extract_endmembers_vca(
    input_img: str,
    n_endmembers: Optional[int] = None,
    *,
    endmember_names: Optional[Sequence[str]] = None,
    return_coords: bool = False,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> _ExtractResult:
    """
    Extract endmembers with Vertex Component Analysis (VCA; Nascimento &
    Bioucas-Dias 2005).

    The data are projected onto their signal subspace: onto the
    ``(n_endmembers - 1)``-dimensional affine subspace when the estimated
    SNR is below :math:`15 + 10 \\log_{10}(p)` dB, otherwise with a
    projective projection onto the ``n_endmembers``-dimensional subspace.
    Endmembers are then found one at a time as the pixel with the most
    extreme projection onto a random direction orthogonal to the endmembers
    found so far. The returned spectra are those of the selected image
    pixels. The random directions are drawn from ``rnd_seed``.

    Nascimento, J.M.P. and Bioucas-Dias, J.M. (2005) Vertex component
    analysis: a fast algorithm to unmix hyperspectral data. IEEE
    Transactions on Geoscience and Remote Sensing, 43(4), 898-910.
    https://doi.org/10.1109/TGRS.2005.844293

    :param input_img: Path to the input multi-band image.
    :param n_endmembers: Number of endmembers, at most the number of bands
                         (Default = ``None``: the
                         :func:`estimate_n_endmembers_hysime` estimate).
    :param endmember_names: Optional endmember (column) names.
    :param return_coords: If ``True``, also return the selected pixels'
                          coordinates (see :func:`extract_endmembers_atgp`).
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of the returned spectra, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param max_pxls: Maximum number of sampled valid pixels
                     (Default = ``200000``; ``None`` for all).
    :param rnd_seed: Optional seed of the pixel sample and directions.
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: Endmember :class:`pandas.DataFrame` (bands as rows), or
             ``(endmembers, coords)`` when ``return_coords=True``.

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee

        ems, coords = ee.extract_endmembers_vca(
            "refl.tif", 5, return_coords=True, rnd_seed=42
        )
    """
    # pylint: disable=too-many-arguments
    gain = _check_gain(gain)
    seed = _resolve_seed(rnd_seed)
    sample = _sample_pixels(input_img, _sample_opts(
        no_data_val=no_data_val, valid_msk_img=valid_msk_img,
        valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=seed,
        use_pbar=use_pbar,
    ))
    n_em = _n_from_hysime(n_endmembers, sample)
    names = _endmember_names(endmember_names, n_em)
    idx = _vca(sample.pxls, n_em, np.random.default_rng(seed))
    if len(set(idx)) < n_em:
        raise rsgispy.RSGISPyException(
            "VCA selected the same pixel twice: the image has fewer than "
            f"{n_em} distinct endmembers; use a smaller n_endmembers."
        )
    return _result(sample, sample.pxls[idx], names, gain, idx if return_coords else None)


def _nfindr(
    pxls: np.ndarray, n_em: int, init_idx: List[int], max_iter: int
) -> List[int]:
    """N-FINDR with the determinant-ratio update (Winter 1999)."""
    centred = pxls - pxls.mean(axis=0, keepdims=True)
    v_mat = np.linalg.svd(centred, full_matrices=False)[2][: n_em - 1].T
    c_mat = np.vstack([np.ones(pxls.shape[0]), (centred @ v_mat).T])  # (p, n)
    idx = list(init_idx)
    e_mat = c_mat[:, idx].copy()
    for _ in range(int(max_iter)):
        try:
            ratios = np.abs(np.linalg.solve(e_mat, c_mat))  # (p, n)
        except np.linalg.LinAlgError as err:
            raise rsgispy.RSGISPyException(
                "N-FINDR started from a degenerate simplex (zero volume); use "
                "init='atgp' or another rnd_seed."
            ) from err
        pos = int(np.argmax(ratios))
        i_em, j_pxl = divmod(pos, ratios.shape[1])
        if ratios[i_em, j_pxl] <= 1.0 + 1e-9:
            break
        idx[i_em] = j_pxl
        e_mat[:, i_em] = c_mat[:, j_pxl]
    return idx


def extract_endmembers_nfindr(
    input_img: str,
    n_endmembers: Optional[int] = None,
    *,
    init: str = "atgp",
    max_iter: int = 1000,
    endmember_names: Optional[Sequence[str]] = None,
    return_coords: bool = False,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> _ExtractResult:
    """
    Extract endmembers with N-FINDR (Winter 1999): the pixels spanning the
    simplex of largest volume.

    The pixels are reduced to ``n_endmembers - 1`` dimensions by principal
    components. Starting from an initial set of pixels, N-FINDR repeatedly
    makes the swap of one endmember for one pixel that increases the simplex
    volume most. With :math:`E` the matrix of the endmembers (augmented
    with a row of ones), replacing endmember :math:`i` by pixel :math:`c`
    scales the volume by :math:`|(E^{-1}c)_i|` (the determinant-update
    form), so all candidate swaps are evaluated at once. It stops when no
    swap increases the volume, or after ``max_iter`` swaps. Each swap
    increases the volume, so it always ends.

    Winter, M.E. (1999) N-FINDR: an algorithm for fast autonomous spectral
    end-member determination in hyperspectral data. Proceedings of SPIE
    3753, Imaging Spectrometry V, 266-275. https://doi.org/10.1117/12.366289

    :param input_img: Path to the input multi-band image.
    :param n_endmembers: Number of endmembers (Default = ``None``: the
                         :func:`estimate_n_endmembers_hysime` estimate).
    :param init: Initial endmembers: ``'atgp'`` (Default, deterministic) or
                 ``'random'`` (sampled pixels drawn from ``rnd_seed``).
    :param max_iter: Maximum number of swaps (Default = ``1000``).
    :param endmember_names: Optional endmember (column) names.
    :param return_coords: If ``True``, also return the selected pixels'
                          coordinates (see :func:`extract_endmembers_atgp`).
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of the returned spectra, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param max_pxls: Maximum number of sampled valid pixels
                     (Default = ``200000``; ``None`` for all).
    :param rnd_seed: Optional seed of the pixel sample (and the random
                     initialisation).
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: Endmember :class:`pandas.DataFrame` (bands as rows), or
             ``(endmembers, coords)`` when ``return_coords=True``.

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee

        ems = ee.extract_endmembers_nfindr("refl.tif", 5, rnd_seed=42)
    """
    # pylint: disable=too-many-arguments,too-many-locals
    gain = _check_gain(gain)
    init_key = str(init).lower()
    if init_key not in ("atgp", "random"):
        raise rsgispy.RSGISPyException(f"init must be 'atgp' or 'random', got {init!r}.")
    seed = _resolve_seed(rnd_seed)
    sample = _sample_pixels(input_img, _sample_opts(
        no_data_val=no_data_val, valid_msk_img=valid_msk_img,
        valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=seed,
        use_pbar=use_pbar,
    ))
    n_em = _n_from_hysime(n_endmembers, sample)
    names = _endmember_names(endmember_names, n_em)
    if init_key == "atgp":
        init_idx = _atgp(sample.pxls, n_em)
    else:
        rng = np.random.default_rng(seed)
        init_idx = [int(v) for v in rng.choice(sample.pxls.shape[0], n_em, replace=False)]
    idx = _nfindr(sample.pxls, n_em, init_idx, max_iter)
    return _result(sample, sample.pxls[idx], names, gain, idx if return_coords else None)


def select_ppi_endmembers(
    input_img: str,
    ppi_img: str,
    n_endmembers: int,
    *,
    min_ppi: int = 1,
    endmember_names: Optional[Sequence[str]] = None,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    out_format: Optional[str] = None,
    no_data_val: Optional[float] = None,
    valid_msk_img: Optional[str] = None,
    valid_msk_val: int = 1,
    gain: float = 1.0,
    max_pxls: Optional[int] = DEFAULT_MAX_PXLS,
    n_iter: int = 50,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> pd.DataFrame:
    """
    Select endmembers from the purest pixels found by the Pixel Purity
    Index: the pixels whose PPI count is at least ``min_ppi`` are clustered
    in the spectral space of ``input_img`` (k-means, ``scipy.cluster.vq``,
    k-means++ initialisation) into ``n_endmembers`` clusters, and the
    cluster mean spectra are the endmembers, ordered by cluster size
    (largest first).

    The PPI workflow is: reduce the image with
    :func:`~rsgispy.imagespectral.transforms.calc_mnf` (keeping the
    components with signal), count the extreme pixels with
    :func:`~rsgispy.imagespectral.endmembers.calc_ppi` on those components,
    select the endmembers from the reflectance image with this function,
    then unmix (e.g.
    :func:`~rsgispy.imagespectral.unmixing.spec_unmix_fcls`). ``ppi_img``
    must be on the pixel grid of ``input_img``.

    :param input_img: Path to the image whose spectra are clustered (usually
                      the reflectance image).
    :param ppi_img: Path to the PPI count image from
                    :func:`~rsgispy.imagespectral.endmembers.calc_ppi`.
    :param n_endmembers: Number of endmembers (clusters).
    :param min_ppi: Minimum PPI count of a pixel to be used (Default = ``1``).
    :param endmember_names: Optional endmember (column) names.
    :param out_vec_file: Optional output point layer of the pixels used,
                         with their ``endmember`` cluster, ``ppi`` count,
                         ``row`` and ``col`` (Default = ``None``).
    :param out_vec_lyr: Layer name of ``out_vec_file``.
    :param out_format: Optional vector driver of ``out_vec_file``.
    :param no_data_val: Input no-data value (Default = ``None``: the header's).
    :param valid_msk_img: Optional valid pixel mask on the same pixel grid.
    :param valid_msk_val: Pixel value in ``valid_msk_img`` marking valid pixels
                          (Default = ``1``).
    :param gain: Positive divisor of the returned spectra, applied when it is
                 not ``1`` (Default = ``1.0``).
    :param max_pxls: Maximum number of PPI pixels used
                     (Default = ``200000``; ``None`` for all).
    :param n_iter: Number of k-means iterations (Default = ``50``).
    :param rnd_seed: Optional seed of the pixel sample and the k-means
                     initialisation.
    :param use_pbar: If ``True``, display a tqdm progress bar
                     (Default = ``True``).
    :return: Endmember :class:`pandas.DataFrame` (bands as rows).

    .. code:: python

        import rsgispy.imagespectral.endmember_extract as ee
        import rsgispy.imagespectral.endmembers as em

        em.calc_ppi("mnf.tif", "ppi.tif", n_skewers=10000, rnd_seed=42)
        ems = ee.select_ppi_endmembers(
            "refl.tif", "ppi.tif", 5, min_ppi=10, out_vec_file="ppi_pxls.gpkg"
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals,import-outside-toplevel
    from scipy.cluster.vq import kmeans2

    gain = _check_gain(gain)
    ensure_file_exists(ppi_img, "PPI image")
    seed = _resolve_seed(rnd_seed)
    try:
        sample = _sample_pixels(
            input_img,
            _sample_opts(
                no_data_val=no_data_val, valid_msk_img=valid_msk_img,
                valid_msk_val=valid_msk_val, max_pxls=max_pxls, rnd_seed=seed,
                use_pbar=use_pbar,
            ),
            aux=(ppi_img, float(min_ppi)),
        )
    except rsgispy.RSGISPyException as err:
        if "No valid pixels" not in str(err):
            raise
        raise rsgispy.RSGISPyException(
            f"No valid pixel has a PPI count >= min_ppi ({min_ppi}) in '{ppi_img}'."
        ) from err
    n_em = int(n_endmembers)
    if n_em < 2 or n_em > sample.pxls.shape[0]:
        raise rsgispy.RSGISPyException(
            f"n_endmembers ({n_em}) must be at least 2 and at most the number of "
            f"pixels with a PPI count >= min_ppi ({sample.pxls.shape[0]})."
        )
    names = _endmember_names(endmember_names, n_em)
    centroids, labels = kmeans2(
        sample.pxls, n_em, iter=int(n_iter), minit="++", missing="raise",
        seed=np.random.default_rng(seed),
    )
    sizes = np.bincount(labels, minlength=n_em)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty(n_em, dtype=np.int64)
    rank[order] = np.arange(n_em)
    em_df = _result(sample, centroids[order], names, gain)
    if out_vec_file is not None:
        # pylint: disable=import-outside-toplevel
        from rsgispy.vectorprocess import write_vec_gdf

        x_c, y_c = rasterio.transform.xy(sample.transform, sample.rows, sample.cols)
        pts = gpd.GeoDataFrame(
            {
                "endmember": [names[r] for r in rank[labels]],
                "ppi": sample.aux.astype(np.int64),
                "row": sample.rows.astype(np.int64),
                "col": sample.cols.astype(np.int64),
            },
            geometry=gpd.points_from_xy(x_c, y_c),
            crs=sample.crs,
        )
        write_vec_gdf(pts, out_vec_file, out_vec_lyr, out_format=out_format, overwrite=True)
    return em_df

