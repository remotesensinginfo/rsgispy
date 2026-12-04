"""
Whole-image shift estimation and linear geotransform offset utilities for
:mod:`rsgispy.imageregistration`.
"""

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyproj
import rasterio
from rasterio.transform import Affine

import rsgispy
from rsgispy.imageprocess import (
    ensure_file_exists,
    extract_overlap_arrays,
    resolve_band_pair,
)
from rsgispy.imageregistration._helpers import (
    copy_raster_with_updates,
    find_surface_extremum,
    pyramid_shift_search,
    refine_grid_subpixel,
    search_shift_surface,
)
from rsgispy.imageutils.stats import pop_img_stats
from rsgispy.tools.stats import phase_cross_correlation_2d, resolve_metric_type

__all__ = [
    "find_image_offset",
    "apply_offset_to_image",
]


def find_image_offset(
    in_ref_img: str,
    in_float_img: str,
    ref_img_bands: Optional[Sequence[int]] = None,
    flt_img_bands: Optional[Sequence[int]] = None,
    metric_type: Union[int, str] = rsgispy.METRIC_CORRELATION,
    x_search: int = 15,
    y_search: int = 15,
    sub_pxl_res: int = 4,
    hist_bins: int = 64,
    ref_no_data: Optional[float] = None,
    flt_no_data: Optional[float] = None,
    out_map_units: bool = False,
    return_details: bool = False,
    *,
    pyramid_levels: int = 0,
) -> Union[Tuple[float, float], Dict[str, Any]]:
    """
    Estimate the global linear X/Y shift offset between ``in_float_img`` and
    ``in_ref_img`` across their overlapping region.

    Supports Pearson correlation (``rsgispy.METRIC_CORRELATION`` /
    ``'correlation'``), mutual information (``rsgispy.METRIC_MUTUAL_INFO`` /
    ``'mutual_info'``), normalised mutual information
    (``rsgispy.METRIC_NORM_MUTUAL_INFO`` / ``'norm_mutual_info'``), FFT phase
    cross-correlation (``rsgispy.METRIC_PHASE_CORR`` /
    ``'phase_correlation'``), Euclidean distance (``rsgispy.METRIC_EUCLIDEAN``),
    Manhattan distance (``rsgispy.METRIC_MANHATTAN``), and mean squared
    difference (``rsgispy.METRIC_SQDIFF``).

    By default returns ``(x_offset, y_offset)`` (matching
    ``rsgislib.imageregistration.find_image_offset`` in pixel units, or map
    units when ``out_map_units=True``). Set ``return_details=True`` to return a
    summary dictionary containing both map and pixel offsets, metric score, and
    valid pixel count.

    The offsets are the correction to add to the floating image's origin, as
    :func:`apply_offset_to_image` does. Map offsets are in the floating
    image's CRS, and pixel offsets in floating-image pixels (map offset
    divided by the floating pixel size; positive Y is north), as in RSGISLib.
    When the CRSs differ, the floating image is matched on the reference grid
    and the correction is converted into the floating CRS at the centre of the
    overlap. The details also give the offset in reference pixels
    (``x_offset_ref_pxl``, ``y_offset_ref_pxl``), measured in the reference
    CRS.

    :param in_ref_img: Path to the reference raster image.
    :param in_float_img: Path to the floating raster image to align.
    :param ref_img_bands: 1-based band indices from ``in_ref_img`` (or ``None``
                          to use all matching bands).
    :param flt_img_bands: 1-based band indices from ``in_float_img`` (or ``None``
                          to use all matching bands).
    :param metric_type: Similarity/distance metric constant ``rsgispy.METRIC_*``
                        or name string (Default = :data:`rsgispy.METRIC_CORRELATION`).
    :param x_search: Maximum search shift in pixels along X for spatial metrics
                     (Default = ``15``). Not used with
                     :data:`rsgispy.METRIC_PHASE_CORR`, which does not search.
    :param y_search: Maximum search shift in pixels along Y for spatial metrics
                     (Default = ``15``). Not used with
                     :data:`rsgispy.METRIC_PHASE_CORR`.
    :param sub_pxl_res: Sub-pixel refinement factor (e.g., ``4`` estimates shifts
                        to ``0.25`` pixels; Default = ``4``).
    :param hist_bins: Histogram bin count for mutual information metrics
                      (Default = ``64``).
    :param ref_no_data: Optional nodata override for ``in_ref_img``.
    :param flt_no_data: Optional nodata override for ``in_float_img``.
    :param out_map_units: If ``True`` (and ``return_details=False``), return
                          ``(x_offset_map, y_offset_map)`` instead of pixel
                          offsets (Default = ``False``).
    :param return_details: If ``True``, return a dictionary with
                           ``x_offset_map``, ``y_offset_map``, ``x_offset_pxl``,
                           ``y_offset_pxl``, ``x_offset_ref_pxl``,
                           ``y_offset_ref_pxl``, ``metric_value``,
                           ``metric_name``, ``n_valid_pxls`` and
                           ``at_search_limit`` (Default = ``False``).
    :param pyramid_levels: Number of coarser levels for a coarse-to-fine
                           search, for large images and search windows
                           (Default = ``0``: every shift in the search window
                           is evaluated at full resolution). Each level halves
                           the resolution (2 x 2 block means), as long as the
                           image keeps at least 32 pixels on each side. The
                           whole search window is searched only on the coarsest
                           level, and its five best peaks are followed to full
                           resolution: each finer level searches the shifts
                           within 2 pixels of twice a peak's best shift on the
                           coarser level, moving that window while the best
                           shift is on its edge. This evaluates far fewer
                           shifts at full resolution. The result is that of the
                           full search when one of the coarse peaks leads to
                           the right shift; it can be missed when the coarse
                           levels have too little texture, or when a pattern
                           repeats so often that the right peak is not among
                           the five best. Not used with
                           :data:`rsgispy.METRIC_PHASE_CORR`.
    :return: ``(x_offset, y_offset)`` tuple when ``return_details=False``, or a
             diagnostics dictionary when ``return_details=True``. If the best
             shift is on the edge of the search window, the true offset may be
             larger: a :class:`RuntimeWarning` is issued and
             ``at_search_limit`` is ``True``.

    .. code:: python

        import rsgispy
        import rsgispy.imageregistration.shift as imreg_shift

        x_off, y_off = imreg_shift.find_image_offset(
            in_ref_img="ref.tif",
            in_float_img="float.tif",
            ref_img_bands=[1],
            flt_img_bands=[1],
            metric_type=rsgispy.METRIC_CORRELATION,
            x_search=10,
            y_search=10,
            sub_pxl_res=4,
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    ref_path = os.fspath(in_ref_img)
    flt_path = os.fspath(in_float_img)
    ensure_file_exists(ref_path, label="Reference image")
    ensure_file_exists(flt_path, label="Floating image")
    metric_id, metric_name, maximise = resolve_metric_type(metric_type)

    if x_search < 0 or y_search < 0:
        raise rsgispy.RSGISPyException("x_search and y_search must be >= 0.")
    if sub_pxl_res < 1:
        raise rsgispy.RSGISPyException("sub_pxl_res must be >= 1.")
    try:
        n_levels = int(pyramid_levels)
    except (TypeError, ValueError):
        n_levels = -1
    if n_levels != pyramid_levels or n_levels < 0:
        raise rsgispy.RSGISPyException(
            f"pyramid_levels must be a whole number >= 0 (got {pyramid_levels!r})."
        )

    with rasterio.open(ref_path, "r") as ref_src, rasterio.open(
        flt_path, "r"
    ) as flt_src:
        ref_crs = ref_src.crs
        flt_crs = flt_src.crs
        flt_transform = flt_src.transform
        r_bands, f_bands = resolve_band_pair(
            ref_src, flt_src, ref_img_bands, flt_img_bands, ref_path, flt_path
        )
        ov = extract_overlap_arrays(
            ref_src,
            flt_src,
            r_bands,
            f_bands,
            ref_path,
            flt_path,
            ref_no_data=ref_no_data,
            flt_no_data=flt_no_data,
        )

    ov_transform = ov["ov_transform"]
    ref_valid = ov["ref_valid"]
    flt_valid = ov["flt_valid"]
    comb_valid = ref_valid & flt_valid
    n_valid = int(np.count_nonzero(comb_valid))

    if metric_id == rsgispy.METRIC_PHASE_CORR:
        if n_valid < 16:
            raise rsgispy.RSGISPyException(
                "Insufficient overlapping valid pixels for phase correlation."
            )
        row_shifts: List[float] = []
        col_shifts: List[float] = []
        peaks: List[float] = []
        for b_idx in range(len(r_bands)):
            r_b = ov["ref_arr"][b_idx].copy()
            f_b = ov["flt_arr"][b_idx].copy()
            r_mean = float(np.mean(r_b[ref_valid])) if np.any(ref_valid) else 0.0
            f_mean = float(np.mean(f_b[flt_valid])) if np.any(flt_valid) else 0.0
            r_b[~ref_valid] = r_mean
            f_b[~flt_valid] = f_mean
            dy, dx, pk = phase_cross_correlation_2d(
                r_b, f_b, upsample_factor=sub_pxl_res
            )
            row_shifts.append(dy)
            col_shifts.append(dx)
            peaks.append(pk)
        row_shift = float(np.mean(row_shifts))
        col_shift = float(np.mean(col_shifts))
        metric_val = float(np.mean(peaks))
        at_search_limit = False
    else:
        if n_levels > 0:
            # Only the last full-resolution window of the surface is evaluated.
            surface, counts = pyramid_shift_search(
                ov["ref_arr"],
                ov["flt_arr"],
                ref_valid,
                flt_valid,
                metric_id=metric_id,
                maximise=maximise,
                x_search=x_search,
                y_search=y_search,
                levels=n_levels,
                hist_bins=hist_bins,
            )
        else:
            surface, counts = search_shift_surface(
                ov["ref_arr"],
                ov["flt_arr"],
                ref_valid,
                flt_valid,
                metric_id=metric_id,
                maximise=maximise,
                x_search=x_search,
                y_search=y_search,
                hist_bins=hist_bins,
            )
        iy, ix = find_surface_extremum(surface, maximise=maximise)
        iy_f, ix_f, metric_val = refine_grid_subpixel(
            surface, iy, ix, sub_pxl_res=sub_pxl_res, maximise=maximise
        )
        row_shift = iy_f - float(y_search)
        col_shift = ix_f - float(x_search)
        n_valid = int(counts[iy, ix])
        at_search_limit = (x_search > 0 and ix in (0, surface.shape[1] - 1)) or (
            y_search > 0 and iy in (0, surface.shape[0] - 1)
        )
        if at_search_limit:
            warnings.warn(
                f"The best shift ({col_shift:g}, {row_shift:g} pixels) is at the "
                f"edge of the search window (x_search={x_search}, "
                f"y_search={y_search}), so the true offset may be larger. "
                "Increase x_search / y_search.",
                RuntimeWarning,
                stacklevel=2,
            )

    # The correction in the reference CRS. When the grids differ, the floating
    # image was matched after reprojection onto the reference grid.
    flt_win_transform = ov["flt_win_transform"]
    x_offset_map = float(
        (ov_transform.c - flt_win_transform.c) + col_shift * ov_transform.a
    )
    y_offset_map = float(
        (ov_transform.f - flt_win_transform.f) + row_shift * ov_transform.e
    )
    x_offset_ref_pxl = float(x_offset_map / abs(ov_transform.a))
    y_offset_ref_pxl = float(y_offset_map / abs(ov_transform.e))
    if (
        ref_crs is not None
        and flt_crs is not None
        and pyproj.CRS.from_user_input(ref_crs) != pyproj.CRS.from_user_input(flt_crs)
    ):
        # Express the correction in the floating CRS, where it is applied:
        # transform the overlap centre and the centre plus the offset.
        to_flt = pyproj.Transformer.from_crs(
            pyproj.CRS.from_user_input(ref_crs),
            pyproj.CRS.from_user_input(flt_crs),
            always_xy=True,
        )
        c_x, c_y = ov_transform @ (ov["width"] / 2.0, ov["height"] / 2.0)
        (f_x0, f_x1), (f_y0, f_y1) = to_flt.transform(
            [c_x, c_x + x_offset_map], [c_y, c_y + y_offset_map]
        )
        x_offset_map = float(f_x1 - f_x0)
        y_offset_map = float(f_y1 - f_y0)
    # Pixel offsets are in floating-image pixels (as in RSGISLib), the units
    # apply_offset_to_image(in_pxl_units=True) uses.
    x_offset_pxl = float(x_offset_map / abs(flt_transform.a))
    y_offset_pxl = float(y_offset_map / abs(flt_transform.e))

    if return_details:
        return {
            "x_offset_map": x_offset_map,
            "y_offset_map": y_offset_map,
            "x_offset_pxl": x_offset_pxl,
            "y_offset_pxl": y_offset_pxl,
            "x_offset_ref_pxl": x_offset_ref_pxl,
            "y_offset_ref_pxl": y_offset_ref_pxl,
            "metric_value": float(metric_val),
            "metric_name": metric_name,
            "n_valid_pxls": n_valid,
            "at_search_limit": bool(at_search_limit),
        }
    if out_map_units:
        return x_offset_map, y_offset_map
    return x_offset_pxl, y_offset_pxl


def _offset_transform(
    transform: Affine,
    x_offset: float,
    y_offset: float,
    in_pxl_units: bool = False,
) -> Affine:
    """
    ``transform`` with its origin moved by ``(x_offset, y_offset)``, in map
    units or (``in_pxl_units``) in pixels of ``transform``.
    """
    if in_pxl_units:
        dx_map = float(x_offset) * abs(transform.a)
        dy_map = float(y_offset) * abs(transform.e)
    else:
        dx_map = float(x_offset)
        dy_map = float(y_offset)
    return Affine(
        transform.a,
        transform.b,
        transform.c + dx_map,
        transform.d,
        transform.e,
        transform.f + dy_map,
    )


def apply_offset_to_image(
    input_img: str,
    output_img: str,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    in_pxl_units: bool = False,
    *,
    gdalformat: str = "GTIFF",
    datatype: Optional[int] = None,
    no_data_val: Optional[float] = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
) -> None:
    """
    Apply a linear X, Y translation offset to the image geotransform header
    without resampling pixel values.

    ``output_img`` may be ``input_img``. If the data type and format are
    unchanged, only the header is then updated in place (a COG is rebuilt, as
    GDAL can't edit one in place); otherwise the new file is written next to
    it and replaces it once complete.

    :param input_img: Path to the input raster image.
    :param output_img: Path to the output shifted raster image.
    :param x_offset: X offset to add to the image origin (in map units by
                     default, or pixels of ``input_img`` if
                     ``in_pxl_units=True``, the units of
                     :func:`find_image_offset`'s pixel offsets).
    :param y_offset: Y offset to add to the image origin (in map units by
                     default, or pixels of ``input_img`` if
                     ``in_pxl_units=True``; positive is north).
    :param in_pxl_units: If ``True``, interpret ``(x_offset, y_offset)`` as
                         pixel offsets rather than map units (Default = ``False``).
    :param gdalformat: Output GDAL format name (Default = ``'GTIFF'``).
    :param datatype: Optional ``rsgispy.TYPE_*`` output data type (``None``
                     preserves input pixel dtype).
    :param no_data_val: Optional output no-data value (``None`` preserves input
                        no-data value).
    :param calc_stats: If ``True``, compute output image statistics and pyramids
                       (Default = ``True``).
    :param use_pbar: If ``True``, display a progress bar when computing statistics
                     (Default = ``True``).

    .. code:: python

        import rsgispy
        import rsgispy.imageregistration.shift as imreg_shift

        imreg_shift.apply_offset_to_image(
            input_img="float.tif",
            output_img="shifted.tif",
            x_offset=-20.0,
            y_offset=30.0,
            gdalformat="GTIFF",
            datatype=rsgispy.TYPE_32FLOAT,
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    in_path = os.fspath(input_img)
    out_path = os.fspath(output_img)
    ensure_file_exists(in_path, label="Input image")

    with rasterio.open(in_path, "r") as src:
        new_transform = _offset_transform(
            src.transform, x_offset, y_offset, in_pxl_units
        )

    nodata_val = copy_raster_with_updates(
        in_path,
        out_path,
        gdalformat=gdalformat,
        datatype=datatype,
        new_transform=new_transform,
        no_data_val=no_data_val,
    )

    if calc_stats:
        pop_img_stats(
            out_path,
            no_data_val=None if nodata_val is None else float(nodata_val),
            calc_pyramids=True,
            use_pbar=use_pbar,
        )
