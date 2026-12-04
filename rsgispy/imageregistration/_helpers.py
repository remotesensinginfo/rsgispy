"""
Internal shared image-registration surface search, sub-pixel refinement,
and tie-point I/O helpers for :mod:`rsgispy.imageregistration`.
"""

import os
import uuid
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

try:
    import pyarrow.parquet as pq

    HAVE_PYARROW = True
except ImportError:
    pq = None
    HAVE_PYARROW = False

import rasterio
from rasterio.control import GroundControlPoint
from rasterio.transform import Affine

import rsgispy
from rsgispy._numba import use_compiled
from rsgispy.imageprocess import (
    StagedOutput,
    ensure_file_exists,
    is_cog_layout,
    set_dataset_nodata,
    update_cog,
)
from rsgispy.imageregistration import (
    TYPE_ENVI_IMG2IMG,
    TYPE_ENVI_IMG2MAP,
    TYPE_RSGIS_IMG2MAP,
    TYPE_RSGIS_MAPOFFS,
)
from rsgispy.imageregistration._kernels import (
    SUPPORTED_KERNEL_METRICS,
    masked_values_finite,
    shift_surface_kernel,
)
from rsgispy.tools.stats import _mutual_information_from_counts, calc_similarity_metric
from rsgispy.tools.tables import _TABLE_EXTS, write_dataframe_table
from rsgispy.vectorprocess import _VECTOR_EXTS, is_geoparquet_file, write_vec_gdf


def find_surface_extremum(
    surface: np.ndarray,
    maximise: bool,
) -> Tuple[int, int]:
    """Return ``(iy, ix)`` of the finite maximum or minimum in ``surface``."""
    if maximise:
        filled = np.where(np.isfinite(surface), surface, -np.inf)
        iy, ix = np.unravel_index(np.argmax(filled), surface.shape)
    else:
        filled = np.where(np.isfinite(surface), surface, np.inf)
        iy, ix = np.unravel_index(np.argmin(filled), surface.shape)
    return int(iy), int(ix)


def _quadratic_subpixel_offset(
    v_minus: float,
    v_zero: float,
    v_plus: float,
) -> float:
    """1D quadratic extremum offset clamped to ``[-0.5, 0.5]``."""
    denom = v_minus - 2.0 * v_zero + v_plus
    if abs(denom) <= 1e-12:
        return 0.0
    delta = 0.5 * (v_minus - v_plus) / denom
    return float(max(-0.5, min(0.5, delta)))


def refine_grid_subpixel(
    surface: np.ndarray,
    iy: int,
    ix: int,
    sub_pxl_res: int,
    maximise: bool,
) -> Tuple[float, float, float]:
    """
    Refine integer peak/trough ``(iy, ix)`` on a 2D metric surface using
    2D parabolic interpolation quantised to ``1 / sub_pxl_res``.
    """
    ny, nx = surface.shape
    val = float(surface[iy, ix])
    if sub_pxl_res <= 1:
        return float(iy), float(ix), val

    sy_off = 0.0
    sx_off = 0.0
    if 0 < iy < ny - 1:
        vm, v0, vp = float(surface[iy - 1, ix]), val, float(surface[iy + 1, ix])
        if np.isfinite(vm) and np.isfinite(v0) and np.isfinite(vp):
            if (maximise and v0 >= vm and v0 >= vp) or (
                not maximise and v0 <= vm and v0 <= vp
            ):
                sy_off = _quadratic_subpixel_offset(vm, v0, vp)
    if 0 < ix < nx - 1:
        vm, v0, vp = float(surface[iy, ix - 1]), val, float(surface[iy, ix + 1])
        if np.isfinite(vm) and np.isfinite(v0) and np.isfinite(vp):
            if (maximise and v0 >= vm and v0 >= vp) or (
                not maximise and v0 <= vm and v0 <= vp
            ):
                sx_off = _quadratic_subpixel_offset(vm, v0, vp)

    step = float(max(1, int(sub_pxl_res)))
    sy_off = round(sy_off * step) / step
    sx_off = round(sx_off * step) / step
    return float(iy) + sy_off, float(ix) + sx_off, val


#: Pixels in each row block of the NumPy shift search: it bounds the size of
#: the temporary arrays (the compiled kernel needs none).
_SHIFT_BLOCK_PXLS = 1 << 18


def _overlap_blocks(
    ref_b: np.ndarray,
    flt_b: np.ndarray,
    mask: Optional[np.ndarray],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Yield the matched ``(ref, flt)`` values of the overlap views ``ref_b`` and
    ``flt_b`` one block of rows at a time: views of the block when ``mask`` is
    ``None`` (every pixel valid), otherwise copies of its valid pixels (a
    block with none is skipped).
    """
    n_rows, n_cols = ref_b.shape
    step = max(1, _SHIFT_BLOCK_PXLS // max(1, n_cols))
    for r_0 in range(0, n_rows, step):
        r_1 = min(n_rows, r_0 + step)
        if mask is None:
            yield ref_b[r_0:r_1], flt_b[r_0:r_1]
            continue
        blk_mask = mask[r_0:r_1]
        r_vals = ref_b[r_0:r_1][blk_mask]
        if r_vals.size:
            yield r_vals, flt_b[r_0:r_1][blk_mask]


def _overlap_similarity(
    ref_b: np.ndarray,
    flt_b: np.ndarray,
    mask: Optional[np.ndarray],
    n_val: int,
    metric_id: int,
    hist_bins: int,
) -> float:
    """
    :func:`rsgispy.tools.stats.calc_similarity_metric` of the ``n_val`` valid
    pixel pairs of the float64 overlap views ``ref_b`` and ``flt_b`` (``mask``
    selects them; ``None`` when all are valid), computed one block of rows at
    a time (:func:`_overlap_blocks`) so the temporary arrays stay small.
    Correlation takes two passes (means, then deviations); mutual information
    takes two passes (minimum/maximum, then binning with the bin edges of the
    whole overlap, so the summed histogram is exactly that of the whole
    overlap).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    # pylint: disable=too-many-return-statements
    if n_val < 2:
        return float("nan")
    if metric_id == rsgispy.METRIC_CORRELATION:
        r_sum = 0.0
        f_sum = 0.0
        for r_blk, f_blk in _overlap_blocks(ref_b, flt_b, mask):
            r_sum += float(np.sum(r_blk))
            f_sum += float(np.sum(f_blk))
        r_mean = r_sum / n_val
        f_mean = f_sum / n_val
        r_ss = 0.0
        f_ss = 0.0
        rf_s = 0.0
        for r_blk, f_blk in _overlap_blocks(ref_b, flt_b, mask):
            r_0 = r_blk - r_mean
            f_0 = f_blk - f_mean
            r_ss += float(np.sum(r_0 * r_0))
            f_ss += float(np.sum(f_0 * f_0))
            rf_s += float(np.sum(r_0 * f_0))
        denom = float(np.sqrt(r_ss * f_ss))
        if denom <= 1e-12:
            return 0.0
        return float(rf_s / denom)
    if metric_id in (
        rsgispy.METRIC_EUCLIDEAN,
        rsgispy.METRIC_SQDIFF,
        rsgispy.METRIC_MANHATTAN,
    ):
        acc = 0.0
        for r_blk, f_blk in _overlap_blocks(ref_b, flt_b, mask):
            diff = r_blk - f_blk
            if metric_id == rsgispy.METRIC_MANHATTAN:
                np.abs(diff, out=diff)
            else:
                np.multiply(diff, diff, out=diff)
            acc += float(np.sum(diff))
        mean = acc / n_val
        return float(np.sqrt(mean)) if metric_id == rsgispy.METRIC_EUCLIDEAN else mean
    if metric_id in (rsgispy.METRIC_MUTUAL_INFO, rsgispy.METRIC_NORM_MUTUAL_INFO):
        # np.minimum/np.maximum propagate NaN as np.min/np.max do, so the
        # histogram raises the same ValueError for non-finite values.
        lims = None
        for r_blk, f_blk in _overlap_blocks(ref_b, flt_b, mask):
            blk = (np.min(r_blk), np.max(r_blk), np.min(f_blk), np.max(f_blk))
            lims = blk if lims is None else (
                np.minimum(lims[0], blk[0]),
                np.maximum(lims[1], blk[1]),
                np.minimum(lims[2], blk[2]),
                np.maximum(lims[3], blk[3]),
            )
        a_min, a_max, b_min, b_max = lims
        if a_max - a_min == 0.0 or b_max - b_min == 0.0:
            return 0.0
        hist_range = [[a_min, a_max], [b_min, b_max]]
        c_xy = np.zeros((hist_bins, hist_bins), dtype=np.float64)
        for r_blk, f_blk in _overlap_blocks(ref_b, flt_b, mask):
            c_xy += np.histogram2d(
                r_blk.ravel(), f_blk.ravel(), bins=hist_bins, range=hist_range
            )[0]
        return _mutual_information_from_counts(
            c_xy, normalised=metric_id == rsgispy.METRIC_NORM_MUTUAL_INFO
        )
    r_sub = ref_b.ravel() if mask is None else ref_b[mask]
    f_sub = flt_b.ravel() if mask is None else flt_b[mask]
    return calc_similarity_metric(r_sub, f_sub, metric_id=metric_id, hist_bins=hist_bins)


def search_shift_surface(
    ref_bands_arr: np.ndarray,
    flt_bands_arr: np.ndarray,
    ref_valid: np.ndarray,
    flt_valid: np.ndarray,
    metric_id: int,
    maximise: bool,
    x_search: int,
    y_search: int,
    hist_bins: int = 64,
    min_valid_pxls: int = 16,
    *,
    x_centre: int = 0,
    y_centre: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate a similarity/distance surface over integer pixel shifts
    ``sy in [y_centre - y_search, y_centre + y_search]``,
    ``sx in [x_centre - x_search, x_centre + x_search]`` where ``flt``
    shifted by ``(-sy, -sx)`` aligns with ``ref``; index ``[yi, xi]`` of the
    surface is the shift ``(y_centre + yi - y_search, x_centre + xi - x_search)``.

    The compiled kernel computes each metric directly from the arrays; the
    NumPy fallback builds the combined valid mask once per shift and works
    through the overlap in blocks of rows (:func:`_overlap_similarity`), so
    neither allocates temporary arrays the size of the image per shift.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    if (
        int(metric_id) in SUPPORTED_KERNEL_METRICS
        and use_compiled(
            shift_surface_kernel,
            "search_shift_surface",
            fallback_desc="the NumPy similarity search",
        )
        and masked_values_finite(ref_bands_arr, ref_valid)
        and masked_values_finite(flt_bands_arr, flt_valid)
    ):
        surface, counts = shift_surface_kernel(
            np.ascontiguousarray(ref_bands_arr, dtype=np.float64),
            np.ascontiguousarray(flt_bands_arr, dtype=np.float64),
            np.ascontiguousarray(ref_valid, dtype=np.bool_),
            np.ascontiguousarray(flt_valid, dtype=np.bool_),
            int(y_search),
            int(x_search),
            int(metric_id),
            int(hist_bins),
            int(min_valid_pxls),
            int(y_centre),
            int(x_centre),
        )
        if not np.any(np.isfinite(surface)):
            raise rsgispy.RSGISPyException(
                "Insufficient overlapping valid pixels to evaluate image shift."
            )
        return surface, counts

    ref_bands_arr = np.asarray(ref_bands_arr, dtype=np.float64)
    flt_bands_arr = np.asarray(flt_bands_arr, dtype=np.float64)
    sy_vals = int(y_centre) + np.arange(-int(y_search), int(y_search) + 1)
    sx_vals = int(x_centre) + np.arange(-int(x_search), int(x_search) + 1)
    h, w = ref_valid.shape
    n_bands = ref_bands_arr.shape[0]
    surface = np.full((sy_vals.size, sx_vals.size), np.nan, dtype=np.float64)
    counts = np.zeros((sy_vals.size, sx_vals.size), dtype=np.int64)

    for yi, sy in enumerate(sy_vals):
        # Match ref[r, c] with flt[r - sy, c - sx]
        r_ref_0 = max(0, sy)
        r_ref_1 = min(h, h + sy)
        r_flt_0 = r_ref_0 - sy
        r_flt_1 = r_ref_1 - sy
        if r_ref_1 <= r_ref_0:
            continue

        for xi, sx in enumerate(sx_vals):
            c_ref_0 = max(0, sx)
            c_ref_1 = min(w, w + sx)
            c_flt_0 = c_ref_0 - sx
            c_flt_1 = c_ref_1 - sx
            if c_ref_1 <= c_ref_0:
                continue

            # The combined mask is built once per shift and shared by the bands.
            mask = (
                ref_valid[r_ref_0:r_ref_1, c_ref_0:c_ref_1]
                & flt_valid[r_flt_0:r_flt_1, c_flt_0:c_flt_1]
            )
            n_val = int(np.count_nonzero(mask))
            if n_val < min_valid_pxls:
                continue
            blk_mask = None if n_val == mask.size else mask

            band_scores: List[float] = []
            for b in range(n_bands):
                val = _overlap_similarity(
                    ref_bands_arr[b, r_ref_0:r_ref_1, c_ref_0:c_ref_1],
                    flt_bands_arr[b, r_flt_0:r_flt_1, c_flt_0:c_flt_1],
                    blk_mask,
                    n_val,
                    int(metric_id),
                    hist_bins,
                )
                if np.isfinite(val):
                    band_scores.append(val)
            if band_scores:
                surface[yi, xi] = float(np.mean(band_scores))
                counts[yi, xi] = n_val

    if not np.any(np.isfinite(surface)):
        raise rsgispy.RSGISPyException(
            "Insufficient overlapping valid pixels to evaluate image shift."
        )
    _ = maximise
    return surface, counts


#: Pyramid shift search: half-width (pixels) of the window searched at each
#: finer level around twice the coarser level's best shift. Twice a coarse
#: shift is within a pixel of the best shift when the coarse estimate is right
#: to half a coarse pixel; the second pixel keeps the neighbours that the
#: sub-pixel refinement needs inside the window.
_PYRAMID_RADIUS = 2
#: Pyramid shift search: a coarser level is only made while the image keeps
#: at least this many pixels on each side.
_PYRAMID_MIN_SIZE = 32
#: Pyramid shift search: the number of best peaks of the coarsest level that
#: are each followed to full resolution. Where a pattern repeats, a coarse
#: level can score a wrong peak above the right one, because the finer
#: detail that tells them apart is averaged out.
_PYRAMID_CANDIDATES = 5


def _downsample_2x(
    bands: np.ndarray,
    valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The 2 x 2 block means of ``bands`` (``n_bands x h x w``), as float64, and
    the blocks whose four pixels are all valid. An odd last row or column is
    left out.
    """
    h_2, w_2 = valid.shape[0] // 2, valid.shape[1] // 2
    blk = bands[:, : 2 * h_2, : 2 * w_2]
    # Invalid pixels may hold anything (e.g. inf); their blocks are invalid.
    with np.errstate(invalid="ignore", over="ignore"):
        out = blk[:, 0::2, 0::2].astype(np.float64)
        out += blk[:, 1::2, 0::2]
        out += blk[:, 0::2, 1::2]
        out += blk[:, 1::2, 1::2]
        out *= 0.25
    vld = valid[: 2 * h_2, : 2 * w_2]
    out_valid = vld[0::2, 0::2] & vld[1::2, 0::2] & vld[0::2, 1::2] & vld[1::2, 1::2]
    return out, out_valid


def _surface_peaks(
    surface: np.ndarray,
    maximise: bool,
    n_peaks: int,
) -> List[Tuple[int, int]]:
    """
    The indices ``(row, col)`` of up to ``n_peaks`` local extrema of
    ``surface`` (maxima if ``maximise``, else minima), best first. A finite
    cell is a local extremum when no cell of its 8-neighbourhood is better;
    non-finite cells are ignored.
    """
    finite = np.isfinite(surface)
    score = np.where(finite, surface if maximise else -surface, -np.inf)
    padded = np.pad(score, 1, constant_values=-np.inf)
    h, w = score.shape
    best_nb = np.full(score.shape, -np.inf)
    for d_y in range(3):
        for d_x in range(3):
            if d_y != 1 or d_x != 1:
                np.maximum(best_nb, padded[d_y : d_y + h, d_x : d_x + w], out=best_nb)
    rows, cols = np.nonzero(finite & (score >= best_nb))
    order = np.argsort(-score[rows, cols], kind="stable")[: int(n_peaks)]
    return [(int(rows[k]), int(cols[k])) for k in order]


def pyramid_shift_search(
    ref_bands_arr: np.ndarray,
    flt_bands_arr: np.ndarray,
    ref_valid: np.ndarray,
    flt_valid: np.ndarray,
    metric_id: int,
    maximise: bool,
    x_search: int,
    y_search: int,
    levels: int,
    hist_bins: int = 64,
    min_valid_pxls: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Coarse-to-fine version of :func:`search_shift_surface` for large images
    and search windows, with up to ``levels`` coarser levels.

    Each coarser level halves the resolution (:func:`_downsample_2x`), as long
    as the image keeps at least ``_PYRAMID_MIN_SIZE`` pixels on each side. The
    whole search window, scaled to the coarsest level (rounded up), is
    searched there; a level whose overlap has too few valid pixels is left
    out. The ``_PYRAMID_CANDIDATES`` best peaks of that surface (local
    extrema, :func:`_surface_peaks`) are then followed separately: each finer
    level searches the shifts within ``_PYRAMID_RADIUS`` pixels of twice the
    candidate's best shift on the coarser level, inside the scaled search
    window. While the best shift is on the edge of that window but not of the
    search window, the window is moved to it and searched again. A candidate
    is dropped when it reaches a best shift that another candidate has
    reached on the same level, and a window is only evaluated once per
    level. Mutual information uses half as many histogram bins per
    coarser level (at least 8), so that the joint histogram of a quarter of
    the pixels is as well filled.

    Returns the ``(surface, counts)`` of :func:`search_shift_surface` with
    ``x_centre = y_centre = 0``, in which only the full-resolution windows
    are evaluated (NaN and 0 elsewhere). Their values are those of the full
    search for the same shifts, so the best shift, its sub-pixel refinement
    and its counts are those of the full search whenever the full search's
    best shift is in one of these windows.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pyramid = [(ref_bands_arr, flt_bands_arr, ref_valid, flt_valid)]
    while (
        len(pyramid) <= int(levels)
        and min(pyramid[-1][2].shape) // 2 >= _PYRAMID_MIN_SIZE
    ):
        ref_l, flt_l, ref_v_l, flt_v_l = pyramid[-1]
        ref_c, ref_v_c = _downsample_2x(ref_l, ref_v_l)
        flt_c, flt_v_c = _downsample_2x(flt_l, flt_v_l)
        pyramid.append((ref_c, flt_c, ref_v_c, flt_v_c))

    def scaled(search: int, lvl: int) -> int:
        return -(-int(search) // (1 << lvl))

    def level_bins(lvl: int) -> int:
        return max(min(8, int(hist_bins)), int(hist_bins) >> lvl)

    # The whole window on the coarsest level that has enough valid pixels.
    top = len(pyramid) - 1
    while True:
        r_y, r_x = scaled(y_search, top), scaled(x_search, top)
        try:
            surface, counts = search_shift_surface(
                *pyramid[top], metric_id, maximise, r_x, r_y, level_bins(top),
                min_valid_pxls,
            )
            break
        except rsgispy.RSGISPyException:
            if top == 0:
                raise
            top -= 1
    if top == 0:
        return surface, counts
    cands = [
        (i_y - r_y, i_x - r_x)
        for i_y, i_x in _surface_peaks(surface, maximise, _PYRAMID_CANDIDATES)
    ]

    windows: Dict[Tuple[int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = {}
    for lvl in range(top - 1, -1, -1):
        s_y, s_x = scaled(y_search, lvl), scaled(x_search, lvl)
        r_y, r_x = min(_PYRAMID_RADIUS, s_y), min(_PYRAMID_RADIUS, s_x)
        windows = {}
        seen = set()  # the best shifts found on this level, by any candidate
        next_cands: List[Tuple[int, int]] = []
        for b_y, b_x in cands:
            c_y, c_x = 2 * b_y, 2 * b_x
            final: Optional[Tuple[int, int]] = None
            for _ in range(s_y + s_x + 2):
                # The window, moved inside the search window if need be.
                w_y = min(max(c_y, r_y - s_y), s_y - r_y)
                w_x = min(max(c_x, r_x - s_x), s_x - r_x)
                if (w_y, w_x) not in windows:
                    try:
                        windows[(w_y, w_x)] = search_shift_surface(
                            *pyramid[lvl], metric_id, maximise, r_x, r_y,
                            level_bins(lvl), min_valid_pxls,
                            x_centre=w_x, y_centre=w_y,
                        )
                    except rsgispy.RSGISPyException:
                        windows[(w_y, w_x)] = None  # too few valid pixels
                window = windows[(w_y, w_x)]
                if window is None:
                    final = None
                    break
                i_y, i_x = find_surface_extremum(window[0], maximise=maximise)
                b_y, b_x = w_y + i_y - r_y, w_x + i_x - r_x
                if (b_y, b_x) in seen:
                    # Another candidate has been here and went on from it.
                    final = None
                    break
                seen.add((b_y, b_x))
                final = (b_y, b_x)
                on_edge = (i_y in (0, 2 * r_y) and abs(b_y) < s_y) or (
                    i_x in (0, 2 * r_x) and abs(b_x) < s_x
                )
                if not on_edge:
                    break
                c_y, c_x = b_y, b_x
            if final is not None:
                next_cands.append(final)
        if not next_cands:
            raise rsgispy.RSGISPyException(
                "Insufficient overlapping valid pixels to evaluate image shift."
            )
        cands = next_cands

    # The full-resolution windows in the frame of the full search.
    full = np.full((2 * int(y_search) + 1, 2 * int(x_search) + 1), np.nan)
    full_counts = np.zeros(full.shape, dtype=np.int64)
    for (w_y, w_x), window in windows.items():
        if window is None:
            continue
        y_0 = w_y - r_y + int(y_search)
        x_0 = w_x - r_x + int(x_search)
        full[y_0 : y_0 + 2 * r_y + 1, x_0 : x_0 + 2 * r_x + 1] = window[0]
        full_counts[y_0 : y_0 + 2 * r_y + 1, x_0 : x_0 + 2 * r_x + 1] = window[1]
    return full, full_counts


def crs_to_attr(crs: Any) -> Optional[str]:
    """
    Return ``crs`` as a WKT string for ``DataFrame.attrs["crs"]`` (``None``
    if it is ``None``). A string, unlike a CRS object, survives pandas'
    Parquet metadata.
    """
    if crs is None:
        return None
    return pyproj.CRS.from_user_input(crs).to_wkt()


def _gdf_to_tie_df(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Drop the geometry of a tie-point GeoDataFrame, keeping its CRS in attrs."""
    tie_df = pd.DataFrame(gdf.drop(columns=[gdf.geometry.name], errors="ignore"))
    crs_wkt = crs_to_attr(gdf.crs)
    if crs_wkt is not None:
        tie_df.attrs["crs"] = crs_wkt
    return tie_df


def load_tie_points_table(
    tie_points: Union[pd.DataFrame, gpd.GeoDataFrame, str, os.PathLike],
) -> pd.DataFrame:
    """
    Normalise a tie-point DataFrame, GeoDataFrame, or file path into a
    non-empty :class:`pandas.DataFrame` copy. The CRS of a GeoDataFrame or of
    a vector or GeoParquet file is kept as WKT in ``attrs["crs"]``.
    """
    if isinstance(tie_points, (str, os.PathLike)):
        tie_df = read_tie_points_file(tie_points)
    elif isinstance(tie_points, gpd.GeoDataFrame):
        tie_df = _gdf_to_tie_df(tie_points)
    else:
        tie_df = tie_points.copy()

    if len(tie_df) == 0:
        raise rsgispy.RSGISPyException("Input tie_points table is empty.")
    return tie_df


# Text GCP file headers, matched case-insensitively against comment lines.
# Each maps to (layout, one_based). RSGISLib and ENVI write 1-based image
# coordinates (RSGISLib's gcp_to_gdal uses imgX - 1 as the GDAL pixel); the
# files rsgispy writes are 0-based, and are recognised by their column line.
_GCP_TEXT_HEADERS = (
    ("rsgislib image to map gcp file", ("img2map", True)),
    ("rsgislib map offsets gcp file", ("rsgislib_mapoffs", False)),
    ("rsgis_img2map", ("img2map", False)),
    ("rsgis_mapoffs", ("rsgis_mapoffs", False)),
    ("envi image to image gcp file", ("img2img", True)),
    ("envi image to map gcp file", ("img2map", True)),
    ("envi registration gcp file", ("img2map", True)),
)

# Column lines rsgispy writes under its ENVI headers: these files are 0-based.
_RSGISPY_ENVI_COLUMN_LINES = (
    "base x, base y, warp x, warp y",
    "map x, map y, image x, image y",
)

# Columns produced for each text layout.
_GCP_TEXT_COLUMNS = {
    "img2map": ("ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y"),
    "img2img": ("ref_pxl_x", "ref_pxl_y", "flt_pxl_x", "flt_pxl_y"),
    "rsgis_mapoffs": ("ref_x", "ref_y", "dx_map", "dy_map"),
    "rsgislib_mapoffs": ("ref_x", "ref_y", "shift_pxl_x", "shift_pxl_y"),
}


def _detect_gcp_text_layout(comment_lines: List[str]) -> Tuple[str, bool, bool]:
    """
    Work out the layout of a GCP text file from its comment lines.

    :return: ``(layout, one_based, recognised)``. A file with no recognised
             header is read as 0-based image-to-map.
    """
    layout = None
    one_based = False
    rsgispy_columns = False
    for line in comment_lines:
        low = line.lstrip("#;").strip().lower()
        if any(low == col_line for col_line in _RSGISPY_ENVI_COLUMN_LINES):
            rsgispy_columns = True
        if layout is None:
            for header, (hdr_layout, hdr_one_based) in _GCP_TEXT_HEADERS:
                if header in low:
                    layout, one_based = hdr_layout, hdr_one_based
                    break
    if layout is None:
        return "img2map", False, False
    if rsgispy_columns and layout in ("img2map", "img2img"):
        one_based = False
    return layout, one_based, True


def read_tie_points_file(in_gcp_file: Union[str, os.PathLike]) -> pd.DataFrame:
    """
    Read tie points from a CSV, Parquet, vector point file, or RSGIS/ENVI GCP
    text file into a standardised :class:`pandas.DataFrame`.

    The geometry of a vector or GeoParquet file is dropped and its CRS kept as
    WKT in ``DataFrame.attrs["crs"]``; :func:`write_tie_points_file` uses it
    when no CRS is given. Text files are identified by their header comment:

    * ``#RSGIS_IMG2MAP`` (rsgispy), ``# RSGISLib Image to Map GCP File``,
      ``; ENVI Image to Map GCP File`` and ``; ENVI Registration GCP File``
      give ``ref_x, ref_y, flt_pxl_x, flt_pxl_y, metric``;
    * ``; ENVI Image to Image GCP File`` gives ``ref_pxl_x, ref_pxl_y,
      flt_pxl_x, flt_pxl_y, metric``;
    * ``#RSGIS_MAPOFFS`` (rsgispy) gives ``ref_x, ref_y, dx_map, dy_map,
      flt_x, flt_y, metric``, where ``dx_map = ref_x - flt_x`` in map units;
    * ``# RSGISLib Map offsets GCP File`` gives ``ref_x, ref_y, shift_pxl_x,
      shift_pxl_y, metric``. The shifts are in floating-image pixels (as in
      RSGISLib, despite its "(E,N)" header): the floating-image pixel is the
      pixel of ``(ref_x, ref_y)`` in the floating image minus the shift.

    Image coordinates are returned as GDAL 0-based pixel/line values. RSGISLib
    and ENVI files hold 1-based values, so 1 is subtracted from them; files
    written by rsgispy are already 0-based. A file with no recognised header is
    read as 0-based image-to-map, with a warning if it has comment lines.
    Columns are separated by commas, tabs or spaces; a missing metric is 1.0.

    :raises rsgispy.RSGISPyException: if a data line is not numeric or has fewer
                                      than four values, or there are no points.
    """
    # pylint: disable=too-many-locals
    path_str = os.fspath(in_gcp_file)
    ensure_file_exists(path_str, label="Tie-point file")
    lower_path = path_str.lower().strip()

    if is_geoparquet_file(path_str):
        rsgispy.check_optional_dep(
            HAVE_PYARROW, "read_tie_points_file", "pyarrow", "vector"
        )
        if b"geo" in (pq.read_schema(path_str).metadata or {}):
            return _gdf_to_tie_df(gpd.read_parquet(path_str))
        return pd.read_parquet(path_str)
    if lower_path.endswith(".csv"):
        return pd.read_csv(path_str)
    if lower_path.endswith(".tsv"):
        return pd.read_csv(path_str, sep="\t")
    if lower_path.endswith(_VECTOR_EXTS):
        return _gdf_to_tie_df(gpd.read_file(path_str))

    comment_lines: List[str] = []
    data_lines: List[Tuple[int, str]] = []
    with open(path_str, "r", encoding="utf-8") as fp:
        for line_num, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#") or line.startswith(";"):
                comment_lines.append(line)
            else:
                data_lines.append((line_num, line))

    layout, one_based, recognised = _detect_gcp_text_layout(comment_lines)
    if not recognised and comment_lines:
        warnings.warn(
            f"No recognised GCP header in '{path_str}'; reading it as an "
            "image-to-map file (ref_x, ref_y, flt_pxl_x, flt_pxl_y, metric) "
            "with 0-based image coordinates.",
            UserWarning,
            stacklevel=2,
        )

    cols = _GCP_TEXT_COLUMNS[layout]
    pxl_cols = {col for col in cols if "_pxl_" in col and not col.startswith("shift")}
    rows: List[Dict[str, float]] = []
    for line_num, line in data_lines:
        parts = line.replace(",", " ").split()
        try:
            if len(parts) < 4:
                raise ValueError("fewer than four values")
            vals = [float(p) for p in parts[:5]]
        except ValueError as exc:
            raise rsgispy.RSGISPyException(
                f"Could not read tie point on line {line_num} of '{path_str}' "
                f"({exc}): '{line}'"
            ) from exc
        row = {
            col: (val - 1.0 if one_based and col in pxl_cols else val)
            for col, val in zip(cols, vals[:4], strict=True)
        }
        if layout == "rsgis_mapoffs":
            row["flt_x"] = row["ref_x"] - row["dx_map"]
            row["flt_y"] = row["ref_y"] - row["dy_map"]
        row["metric"] = vals[4] if len(vals) > 4 else 1.0
        rows.append(row)
    if not rows:
        raise rsgispy.RSGISPyException(
            f"No tie points found in '{path_str}'."
        )
    return pd.DataFrame(rows)


def write_tie_points_file(
    tie_df: pd.DataFrame,
    out_gcp_file: Union[str, os.PathLike],
    output_type: int = TYPE_RSGIS_IMG2MAP,
    crs: Any = None,
) -> None:
    """
    Write a tie-point :class:`pandas.DataFrame` to a tabular file (CSV, Parquet,
    etc.), vector point file, or RSGIS/ENVI GCP text file. A vector file takes
    its CRS from ``crs``, or else from ``tie_df.attrs["crs"]``.
    """
    path_str = os.fspath(out_gcp_file)
    lower_path = path_str.lower().strip()
    if crs is None:
        crs = tie_df.attrs.get("crs")

    if is_geoparquet_file(path_str) or lower_path.endswith(_TABLE_EXTS):
        write_dataframe_table(tie_df, path_str)
        return

    if lower_path.endswith(_VECTOR_EXTS):
        x_col = "flt_x" if "flt_x" in tie_df.columns else "ref_x"
        y_col = "flt_y" if "flt_y" in tie_df.columns else "ref_y"
        gdf = gpd.GeoDataFrame(
            tie_df.copy(),
            geometry=gpd.points_from_xy(tie_df[x_col], tie_df[y_col]),
            crs=crs,
        )
        write_vec_gdf(gdf, path_str)
        return

    out_dir = os.path.dirname(os.path.abspath(path_str))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with open(path_str, "w", encoding="utf-8") as fp:
        if output_type == TYPE_ENVI_IMG2IMG:
            fp.write("; ENVI Image to Image GCP File\n")
            fp.write("; Base X, Base Y, Warp X, Warp Y\n")
            for _, row in tie_df.iterrows():
                fp.write(
                    f"{row['ref_pxl_x']:.6f} {row['ref_pxl_y']:.6f} "
                    f"{row['flt_pxl_x']:.6f} {row['flt_pxl_y']:.6f}\n"
                )
        elif output_type == TYPE_ENVI_IMG2MAP:
            fp.write("; ENVI Registration GCP File\n")
            fp.write("; Map X, Map Y, Image X, Image Y\n")
            for _, row in tie_df.iterrows():
                fp.write(
                    f"{row['ref_x']:.6f} {row['ref_y']:.6f} "
                    f"{row['flt_pxl_x']:.6f} {row['flt_pxl_y']:.6f}\n"
                )
        elif output_type == TYPE_RSGIS_MAPOFFS:
            fp.write("#RSGIS_MAPOFFS\n")
            fp.write("#ref_x ref_y dx_map dy_map metric\n")
            for _, row in tie_df.iterrows():
                fp.write(
                    f"{row['ref_x']:.6f} {row['ref_y']:.6f} "
                    f"{row['dx_map']:.6f} {row['dy_map']:.6f} "
                    f"{row.get('metric', 1.0):.6f}\n"
                )
        else:
            fp.write("#RSGIS_IMG2MAP\n")
            fp.write("#ref_x ref_y flt_pxl_x flt_pxl_y metric\n")
            for _, row in tie_df.iterrows():
                fp.write(
                    f"{row['ref_x']:.6f} {row['ref_y']:.6f} "
                    f"{row['flt_pxl_x']:.6f} {row['flt_pxl_y']:.6f} "
                    f"{row.get('metric', 1.0):.6f}\n"
                )


def _crs_transformer(src_crs: Any, dst_crs: Any) -> Optional[pyproj.Transformer]:
    """
    Return an ``always_xy`` transformer from ``src_crs`` to ``dst_crs``, or
    ``None`` when either is unknown or they are the same CRS.
    """
    if src_crs is None or dst_crs is None:
        return None
    src = pyproj.CRS.from_user_input(src_crs)
    dst = pyproj.CRS.from_user_input(dst_crs)
    if src == dst:
        return None
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


def _has_cols(tie_df: pd.DataFrame, *cols: str) -> bool:
    return set(cols).issubset(tie_df.columns)


def _xy(tie_df: pd.DataFrame, x_col: str, y_col: str) -> Tuple[np.ndarray, np.ndarray]:
    return (
        tie_df[x_col].to_numpy(dtype=np.float64),
        tie_df[y_col].to_numpy(dtype=np.float64),
    )


def complete_tie_point_coords(
    tie_df: pd.DataFrame,
    flt_transform: Affine,
    flt_crs: Any = None,
    map_crs: Any = None,
    ref_transform: Optional[Affine] = None,
    ref_crs: Any = None,
) -> pd.DataFrame:
    """
    Fill in the coordinate columns a tie-point table is missing (in place).

    ``ref_x/ref_y`` and ``flt_x/flt_y`` are map coordinates in ``map_crs`` (the
    reference or GCP CRS); ``flt_pxl_x/flt_pxl_y`` are 0-based pixel/line
    coordinates in the floating image (``flt_transform``, ``flt_crs``). Map
    coordinates are transformed between ``map_crs`` and ``flt_crs`` when they
    differ. In order:

    * ``ref_x/ref_y`` from ``ref_pxl_x/ref_pxl_y`` with ``ref_transform``
      (in ``ref_crs``, default ``map_crs``);
    * ``flt_pxl_x/flt_pxl_y`` from ``flt_x/flt_y``;
    * ``flt_pxl_x/flt_pxl_y`` from RSGISLib pixel shifts
      (``shift_pxl_x/shift_pxl_y``): the floating-image pixel of
      ``(ref_x, ref_y)`` minus the shift;
    * ``flt_x/flt_y`` from ``flt_pxl_x/flt_pxl_y``.

    :return: ``tie_df``, with the derived columns added.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if ref_crs is None:
        ref_crs = map_crs
    if (
        ref_transform is not None
        and not _has_cols(tie_df, "ref_x", "ref_y")
        and _has_cols(tie_df, "ref_pxl_x", "ref_pxl_y")
    ):
        rx, ry = ref_transform @ _xy(tie_df, "ref_pxl_x", "ref_pxl_y")
        to_map = _crs_transformer(ref_crs, map_crs)
        if to_map is not None:
            rx, ry = to_map.transform(rx, ry)
        tie_df["ref_x"] = np.asarray(rx, dtype=np.float64)
        tie_df["ref_y"] = np.asarray(ry, dtype=np.float64)

    to_flt = _crs_transformer(map_crs, flt_crs)
    inv_flt = ~flt_transform
    if not _has_cols(tie_df, "flt_pxl_x", "flt_pxl_y"):
        if _has_cols(tie_df, "flt_x", "flt_y"):
            fx, fy = _xy(tie_df, "flt_x", "flt_y")
            if to_flt is not None:
                fx, fy = to_flt.transform(fx, fy)
            px, py = inv_flt @ (np.asarray(fx), np.asarray(fy))
            tie_df["flt_pxl_x"] = np.asarray(px, dtype=np.float64)
            tie_df["flt_pxl_y"] = np.asarray(py, dtype=np.float64)
        elif _has_cols(tie_df, "shift_pxl_x", "shift_pxl_y", "ref_x", "ref_y"):
            rx, ry = _xy(tie_df, "ref_x", "ref_y")
            if to_flt is not None:
                rx, ry = to_flt.transform(rx, ry)
            px, py = inv_flt @ (np.asarray(rx), np.asarray(ry))
            sx, sy = _xy(tie_df, "shift_pxl_x", "shift_pxl_y")
            tie_df["flt_pxl_x"] = np.asarray(px, dtype=np.float64) - sx
            tie_df["flt_pxl_y"] = np.asarray(py, dtype=np.float64) - sy

    if not _has_cols(tie_df, "flt_x", "flt_y") and _has_cols(
        tie_df, "flt_pxl_x", "flt_pxl_y"
    ):
        fx, fy = flt_transform @ _xy(tie_df, "flt_pxl_x", "flt_pxl_y")
        if to_flt is not None:
            fx, fy = _crs_transformer(flt_crs, map_crs).transform(fx, fy)
        tie_df["flt_x"] = np.asarray(fx, dtype=np.float64)
        tie_df["flt_y"] = np.asarray(fy, dtype=np.float64)
    return tie_df


def df_to_gcps(tie_df: pd.DataFrame) -> List[GroundControlPoint]:
    """Convert tie-point DataFrame rows into ``rasterio`` ``GroundControlPoint`` objects."""
    required = ["ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y"]
    missing = [col for col in required if col not in tie_df.columns]
    if missing:
        raise rsgispy.RSGISPyException(
            "Tie-point table must contain 'ref_x', 'ref_y', 'flt_pxl_x', and "
            f"'flt_pxl_y' (missing: {', '.join(missing)}; columns: "
            f"{', '.join(map(str, tie_df.columns))})."
        )
    gcps: List[GroundControlPoint] = []
    has_z = "ref_z" in tie_df.columns
    for idx, row in tie_df.reset_index(drop=True).iterrows():
        gcps.append(
            GroundControlPoint(
                row=float(row["flt_pxl_y"]),
                col=float(row["flt_pxl_x"]),
                x=float(row["ref_x"]),
                y=float(row["ref_y"]),
                z=float(row["ref_z"]) if has_z else 0.0,
                id=str(idx + 1),
            )
        )
    return gcps


def _can_update_in_place(
    img_path: str, gdalformat: str, datatype: Optional[int]
) -> bool:
    """
    Return ``True`` if ``img_path`` can be updated in place: its data type is
    unchanged and it already has the format ``gdalformat`` asks for (a
    GeoTIFF, which may be a COG, for ``'GTIFF'``; an intact COG for ``'COG'``).
    """
    with rasterio.open(img_path, "r") as src:
        driver = src.driver
        dtypes = {np.dtype(dt) for dt in src.dtypes}
    if datatype is not None and dtypes != {
        np.dtype(rsgispy.get_rasterio_datatype(datatype))
    }:
        return False
    fmt = gdalformat.upper().strip()
    if fmt == "COG":
        return is_cog_layout(img_path)
    if fmt == "GTIFF":
        return driver == "GTiff"
    return driver.upper() == fmt


def _dataset_files(img_path: str) -> List[str]:
    """Return the files of the dataset ``img_path`` and its GDAL sidecars."""
    with rasterio.open(img_path, "r") as src:
        files = [os.path.abspath(f) for f in src.files]
    for ext in (".aux.xml", ".ovr", ".msk"):
        side = os.path.abspath(img_path + ext)
        if os.path.exists(side) and side not in files:
            files.append(side)
    return files


def _replace_dataset_files(tmp_path: str, tmp_stem: str, out_path: str) -> None:
    """
    Move the dataset ``tmp_path`` (and its companion files, whose names start
    with ``tmp_stem``) over ``out_path``, then delete the companion files of
    the old ``out_path`` that were not replaced (e.g. stale statistics).
    """
    out_dir, out_base = os.path.split(os.path.abspath(out_path))
    out_stem = os.path.splitext(out_base)[0]
    old_files = set(_dataset_files(out_path)) if os.path.exists(out_path) else set()
    new_files = set()
    for tmp_file in _dataset_files(tmp_path):
        target = os.path.join(
            out_dir, os.path.basename(tmp_file).replace(tmp_stem, out_stem, 1)
        )
        os.replace(tmp_file, target)
        new_files.add(target)
    for old_file in old_files - new_files:
        if os.path.exists(old_file):
            os.remove(old_file)


def copy_raster_with_updates(
    in_path: str,
    out_path: str,
    gdalformat: str = "GTIFF",
    datatype: Optional[int] = None,
    new_transform: Optional[Affine] = None,
    gcps: Optional[Tuple[Any, Any]] = None,
    no_data_val: Optional[float] = None,
) -> Optional[float]:
    """
    Stream-copy ``in_path`` to ``out_path`` with optional updated transform,
    output datatype, nodata value, or embedded GCPs, keeping the band
    descriptions, scales, offsets, units, colour tables and metadata. Returns
    the output nodata value. The output uses the creation options of
    :func:`rsgispy.imageprocess.get_gdal_img_creation_opts` for ``gdalformat``;
    a COG output is written through a temporary GeoTIFF
    (:class:`rsgispy.imageprocess.StagedOutput`).

    When ``out_path`` is ``in_path``:

    * if the data type and format are unchanged, only the header (transform,
      nodata, GCPs) is updated in place, and a COG is rebuilt with
      :func:`rsgispy.imageprocess.update_cog`;
    * otherwise the new file is written next to it and moved into place once
      complete, so the input is never deleted while it is being read.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    same_path = os.path.abspath(in_path) == os.path.abspath(out_path)
    if same_path and _can_update_in_place(out_path, gdalformat, datatype):

        def _update_header(img_path: str) -> None:
            with rasterio.open(img_path, "r+") as dst:
                if new_transform is not None:
                    dst.transform = new_transform
                if gcps is not None:
                    dst.gcps = gcps
                if no_data_val is not None:
                    set_dataset_nodata(dst, no_data_val)

        if is_cog_layout(out_path):
            update_cog(out_path, _update_header)
        else:
            _update_header(out_path)
        with rasterio.open(out_path, "r") as out_src:
            return out_src.nodata

    if same_path and gdalformat.upper().strip() != "COG":
        # (A COG output is already written to a temporary file and moved.)
        out_dir, out_base = os.path.split(os.path.abspath(out_path))
        out_stem, out_ext = os.path.splitext(out_base)
        tmp_stem = f".{out_stem}.{uuid.uuid4().hex[:12]}.rsgispy_tmp"
        tmp_path = os.path.join(out_dir, tmp_stem + out_ext)
        try:
            nd_val = copy_raster_with_updates(
                in_path,
                tmp_path,
                gdalformat=gdalformat,
                datatype=datatype,
                new_transform=new_transform,
                gcps=gcps,
                no_data_val=no_data_val,
            )
            _replace_dataset_files(tmp_path, tmp_stem, out_path)
        finally:
            for tmp_file in os.listdir(out_dir):
                if tmp_file.startswith(tmp_stem):
                    os.remove(os.path.join(out_dir, tmp_file))
        return nd_val

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    with StagedOutput(out_path, gdalformat) as stage, rasterio.open(
        in_path, "r"
    ) as src:
        out_dtype = (
            rsgispy.get_rasterio_datatype(datatype)
            if datatype is not None
            else src.dtypes[0]
        )
        np_dtype = np.dtype(out_dtype)
        # The output layout (tiling, compression, interleave) comes from the
        # resolved creation options for ``gdalformat``, not from the source.
        profile = {
            key: val
            for key, val in src.profile.items()
            if key
            not in ("tiled", "blockxsize", "blockysize", "compress", "interleave")
        }
        profile.update(
            driver=stage.write_format, dtype=out_dtype, **stage.write_opts
        )
        if new_transform is not None:
            profile["transform"] = new_transform
        if no_data_val is not None:
            profile["nodata"] = no_data_val

        with rasterio.open(stage.path, "w", **profile) as dst:
            for _, win in src.block_windows(1):
                arr = src.read(window=win)
                if arr.dtype != np_dtype:
                    arr = arr.astype(np_dtype)
                dst.write(arr, window=win)
            for b_idx in range(1, src.count + 1):
                desc = src.descriptions[b_idx - 1]
                if desc:
                    dst.set_band_description(b_idx, desc)
                tags = src.tags(b_idx)
                if tags:
                    dst.update_tags(b_idx, **tags)
                try:
                    cmap = src.colormap(b_idx)
                    if cmap:
                        dst.write_colormap(b_idx, cmap)
                except ValueError:
                    pass
                unit = src.units[b_idx - 1]
                if unit:
                    dst.set_band_unit(b_idx, unit)
            if any(val != 1.0 for val in src.scales) or any(
                val != 0.0 for val in src.offsets
            ):
                dst.scales = src.scales
                dst.offsets = src.offsets
            ds_tags = src.tags()
            if ds_tags:
                dst.update_tags(**ds_tags)
            if gcps is not None:
                dst.gcps = gcps
            return no_data_val if no_data_val is not None else src.nodata
