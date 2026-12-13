"""
The elevation.geomorphons module provides the geomorphons landform
classification of a digital elevation model (DEM) using ``rasterio`` and
``numpy``, with an optional ``numba`` compiled kernel.

Geomorphons (Jasiewicz & Stepinski, 2013) classify each DEM cell into one of
ten landform elements from the pattern of the terrain around it, seen along
eight lines of sight (N, NE, E, SE, S, SW, W, NW). Along each line the
steepest upward and downward elevation angles within the search radius set
a ternary value: ``+1`` when the terrain is higher, ``-1`` when it is lower
and ``0`` when it is level. The numbers of ``-1`` and ``+1`` values map to
the landform class.

The file-based function :func:`geomorphons` processes the DEM out of core in
blocks with a halo equal to the search radius, so tiled and whole-image runs
give identical results, and the blocks can be processed on several threads.
:func:`geomorphons_array` runs the same kernel on an in-memory array.

References
----------
Jasiewicz, J., Stepinski, T.F., 2013. Geomorphons - a pattern recognition
approach to classification and mapping of landforms. Geomorphology 182,
147-156. https://doi.org/10.1016/j.geomorph.2012.11.005
"""

import math
from typing import Any

import numpy as np
import rasterio

import rsgispy
from rsgispy._io import DiskSink, RasterSource, SelectBands, TileGraph, WindowOp
from rsgispy._numba import (
    NUMBA_INSTALLED,
    is_numba_available,
    njit,
    numba_enabled,
    warn_numba_fallback,
)
from rsgispy.elevation._helpers import reject_geographic_crs
from rsgispy.imageprocess import (
    build_valid_mask,
    ensure_file_exists,
    validate_band_index,
)

__all__ = [
    "GEOMORPHON_CLASS_COLOURS",
    "GEOMORPHON_CLASS_NAMES",
    "geomorphons",
    "geomorphons_array",
]

#: Names of the geomorphon classes in the output image (``0`` is no data).
GEOMORPHON_CLASS_NAMES: dict[int, str] = {
    1: "flat",
    2: "peak",
    3: "ridge",
    4: "shoulder",
    5: "spur",
    6: "slope",
    7: "hollow",
    8: "footslope",
    9: "valley",
    10: "pit",
}

#: Colours of the geomorphon classes (those of GRASS ``r.geomorphon``).
GEOMORPHON_CLASS_COLOURS: dict[int, str] = {
    1: "#dcdcdc",
    2: "#380000",
    3: "#c80000",
    4: "#ff5014",
    5: "#fad23c",
    6: "#ffff3c",
    7: "#b4e614",
    8: "#3cfa96",
    9: "#0000ff",
    10: "#000038",
}

# No-data value of the optional ternary-code image (codes are 0 to 6560).
_TERNARY_NODATA = 65535

# Line-of-sight directions as (row step, column step), rows increasing to the
# south: N, NE, E, SE, S, SW, W, NW. Direction i has weight 3**i in the
# ternary code.
_DIR_DY = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int64)
_DIR_DX = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int64)

_FL, _PK, _RI, _SH, _SP, _SL, _HL, _FS, _VL, _PT = range(1, 11)

# Landform lookup table: rows are the number of -1 (lower) directions, columns
# the number of +1 (higher) directions. Combinations with more than 8
# directions are impossible and hold 0. Checked against determine_form() in
# GRASS r.geomorphon (raster/r.geomorphon/geom.c) and Fig. 4 of Jasiewicz &
# Stepinski (2013): the table is identical, so no change was needed. GRASS
# uses the same class codes (FL=1 ... PT=10).
_FORMS_LUT = np.array(
    [
        [_FL, _FL, _FL, _FS, _FS, _VL, _VL, _VL, _PT],
        [_FL, _FL, _FS, _FS, _FS, _VL, _VL, _VL, 0],
        [_FL, _SH, _SL, _SL, _HL, _HL, _VL, 0, 0],
        [_SH, _SH, _SL, _SL, _SL, _HL, 0, 0, 0],
        [_SH, _SH, _SP, _SL, _SL, 0, 0, 0, 0],
        [_RI, _RI, _SP, _SP, 0, 0, 0, 0, 0],
        [_RI, _RI, _RI, 0, 0, 0, 0, 0, 0],
        [_RI, _RI, 0, 0, 0, 0, 0, 0, 0],
        [_PK, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.uint8,
)

# Notes on the ternary rule, compared with GRASS r.geomorphon (pattern.c):
#
# * This module uses the rule of the paper: with phi = 90 - max(beta) and
#   psi = 90 + min(beta), a direction is +1 when psi - phi > t and -1 when
#   phi - psi > t. As psi - phi = max(beta) + min(beta), the steeper of the
#   upward and downward angles decides the sign. GRASS's default comparison
#   ("anglev1") differs: a direction is non-zero when |max(beta)| > t OR
#   |min(beta)| > t, and its sign is that of the larger magnitude. The two
#   rules differ where both angles are large and nearly equal (e.g. +5 and
#   -4.5 degrees with t = 1: 0 here, +1 in GRASS).
# * With flat_dist > 0, GRASS lowers the zenith and nadir thresholds
#   separately, each from the distance of the cell giving that angle:
#   atan(flat_dist * tan(t) / d) when d > flat_dist. Here the +1 test uses the
#   zenith threshold (from the distance of the max(beta) cell) and the -1 test
#   the nadir threshold (from the distance of the min(beta) cell), as the
#   dominant angle defines the form in each case.
# * GRASS samples while the distance is below the search radius in map units
#   and sets cells within skip + 1 of the region edge to NULL. Here each line
#   steps over cells skip + 1 to search (diagonal steps are longer), and
#   lines that leave the raster or cross no data use their valid samples
#   (a line with none is 0), so edge cells are classified.
# * GRASS's ternary output is rotated and mirrored to one of 498 canonical
#   codes; the ternary image here is the raw code sum((v_i + 1) * 3**i) in the
#   direction order N, NE, E, SE, S, SW, W, NW (i = 0 to 7).


def _validate_params(
    search: int, skip: int, flat_thres: float, flat_dist: float
) -> None:
    """Raise :class:`rsgispy.RSGISPyException` for invalid parameters."""
    if isinstance(search, bool) or int(search) != search or search < 1:
        raise rsgispy.RSGISPyException(
            f"search must be an integer >= 1 (cells), got {search!r}."
        )
    if isinstance(skip, bool) or int(skip) != skip or skip < 0:
        raise rsgispy.RSGISPyException(
            f"skip must be an integer >= 0 (cells), got {skip!r}."
        )
    if skip >= search:
        raise rsgispy.RSGISPyException(
            f"skip ({skip}) must be less than search ({search})."
        )
    if not math.isfinite(float(flat_thres)) or flat_thres < 0.0:
        raise rsgispy.RSGISPyException(
            f"flat_thres must be a finite angle >= 0 degrees, got {flat_thres!r}."
        )
    if not math.isfinite(float(flat_dist)) or flat_dist < 0.0:
        raise rsgispy.RSGISPyException(
            f"flat_dist must be a finite distance >= 0, got {flat_dist!r}."
        )


def _validate_res(x_res: float, y_res: float) -> tuple[float, float]:
    """Return the absolute pixel sizes, raising if they are not valid."""
    x_res = abs(float(x_res))
    y_res = abs(float(y_res))
    if not (
        math.isfinite(x_res) and x_res > 0.0 and math.isfinite(y_res) and y_res > 0.0
    ):
        raise rsgispy.RSGISPyException(f"Invalid pixel resolution: ({x_res}, {y_res}).")
    return x_res, y_res


def _dir_step_dists(x_res: float, y_res: float) -> np.ndarray:
    """Horizontal length of one step along each of the 8 directions."""
    return np.sqrt((_DIR_DX * x_res) ** 2 + (_DIR_DY * y_res) ** 2).astype(np.float64)


@njit(cache=True, nogil=True)
def _geomorphons_kernel(
    dem: np.ndarray,
    pad: int,
    dir_dy: np.ndarray,
    dir_dx: np.ndarray,
    step_dists: np.ndarray,
    search: int,
    skip: int,
    flat_thres: float,
    flat_dist: float,
    forms_lut: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compiled geomorphons kernel.

    ``dem`` is a float64 array with NaN for no data and for cells outside the
    image, padded by ``pad`` (>= ``search``) cells on each side. Returns the
    classes (``uint8``, 0 for no data) and ternary codes (``int32``, -1 for no
    data) of the ``pad``-cropped core. ``flat_thres`` is in radians.
    """
    # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    out_h = dem.shape[0] - 2 * pad
    out_w = dem.shape[1] - 2 * pad
    forms = np.zeros((out_h, out_w), dtype=np.uint8)
    ternary = np.full((out_h, out_w), -1, dtype=np.int32)
    tan_t = math.tan(flat_thres)
    for row in range(out_h):
        for col in range(out_w):
            z0 = dem[row + pad, col + pad]
            if np.isnan(z0):
                continue
            n_minus = 0
            n_plus = 0
            code = 0
            power = 1
            for d in range(8):
                s_max = -np.inf
                s_min = np.inf
                d_max = 0.0
                d_min = 0.0
                for k in range(skip + 1, search + 1):
                    z = dem[row + pad + k * dir_dy[d], col + pad + k * dir_dx[d]]
                    if np.isnan(z):
                        continue
                    dist = k * step_dists[d]
                    s = (z - z0) / dist
                    if s > s_max:
                        s_max = s
                        d_max = dist
                    if s < s_min:
                        s_min = s
                        d_min = dist
                val = 0
                if d_max > 0.0:
                    t_zen = flat_thres
                    t_nad = flat_thres
                    if flat_dist > 0.0:
                        if d_max > flat_dist:
                            t_zen = math.atan(flat_dist * tan_t / d_max)
                        if d_min > flat_dist:
                            t_nad = math.atan(flat_dist * tan_t / d_min)
                    # psi - phi = max(beta) + min(beta)
                    diff = math.atan(s_max) + math.atan(s_min)
                    if diff > t_zen:
                        val = 1
                        n_plus += 1
                    elif -diff > t_nad:
                        val = -1
                        n_minus += 1
                code += (val + 1) * power
                power *= 3
            forms[row, col] = forms_lut[n_minus, n_plus]
            ternary[row, col] = code
    return forms, ternary


def _geomorphons_numpy(
    dem: np.ndarray,
    pad: int,
    step_dists: np.ndarray,
    search: int,
    skip: int,
    flat_thres: float,
    flat_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorised NumPy fallback of :func:`_geomorphons_kernel` (same inputs and
    outputs), looping over directions and steps with whole-block arrays.
    """
    # pylint: disable=too-many-arguments,too-many-locals
    out_h = dem.shape[0] - 2 * pad
    out_w = dem.shape[1] - 2 * pad
    z0 = dem[pad : pad + out_h, pad : pad + out_w]
    valid = ~np.isnan(z0)
    n_minus = np.zeros((out_h, out_w), dtype=np.int64)
    n_plus = np.zeros((out_h, out_w), dtype=np.int64)
    code = np.zeros((out_h, out_w), dtype=np.int64)
    tan_t = math.tan(flat_thres)
    with np.errstate(invalid="ignore", divide="ignore"):
        for d in range(8):
            dy = int(_DIR_DY[d])
            dx = int(_DIR_DX[d])
            s_max = np.full((out_h, out_w), -np.inf)
            s_min = np.full((out_h, out_w), np.inf)
            d_max = np.zeros((out_h, out_w))
            d_min = np.zeros((out_h, out_w))
            for k in range(skip + 1, search + 1):
                r0 = pad + k * dy
                c0 = pad + k * dx
                z = dem[r0 : r0 + out_h, c0 : c0 + out_w]
                dist = k * float(step_dists[d])
                s = (z - z0) / dist
                upd = s > s_max  # False for NaN
                s_max = np.where(upd, s, s_max)
                d_max = np.where(upd, dist, d_max)
                upd = s < s_min
                s_min = np.where(upd, s, s_min)
                d_min = np.where(upd, dist, d_min)
            has = d_max > 0.0
            t_zen = np.full((out_h, out_w), flat_thres)
            t_nad = np.full((out_h, out_w), flat_thres)
            if flat_dist > 0.0:
                far = d_max > flat_dist
                t_zen[far] = np.arctan(flat_dist * tan_t / d_max[far])
                far = d_min > flat_dist
                t_nad[far] = np.arctan(flat_dist * tan_t / d_min[far])
            diff = np.zeros((out_h, out_w))
            diff[has] = np.arctan(s_max[has]) + np.arctan(s_min[has])
            plus = has & (diff > t_zen)
            minus = has & ~plus & (-diff > t_nad)
            n_plus += plus
            n_minus += minus
            val = plus.astype(np.int64) - minus.astype(np.int64)
            code += (val + 1) * (3**d)
    forms = _FORMS_LUT[n_minus, n_plus]
    forms = np.where(valid, forms, 0).astype(np.uint8)
    ternary = np.where(valid, code, -1).astype(np.int32)
    return forms, ternary


def _use_compiled(use_numba: bool) -> bool:
    """
    ``True`` to run the compiled kernel. As
    :func:`rsgispy.segmentation.utils.call_kernel`, warn when ``use_numba`` is
    requested but ``numba`` is not installed, and stay silent when
    acceleration was disabled on purpose.
    """
    if not use_numba:
        return False
    if is_numba_available():
        return numba_enabled()
    if not NUMBA_INSTALLED:
        warn_numba_fallback(
            "geomorphons",
            fallback_desc="the vectorised NumPy fallback",
            stacklevel=4,
        )
    return False


def _run_padded(
    dem_pad: np.ndarray,
    pad: int,
    x_res: float,
    y_res: float,
    search: int,
    skip: int,
    flat_thres: float,
    flat_dist: float,
    use_numba: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify the core of a NaN-padded float64 DEM block."""
    # pylint: disable=too-many-arguments
    step_dists = _dir_step_dists(x_res, y_res)
    t_rad = math.radians(float(flat_thres))
    if _use_compiled(use_numba):
        return _geomorphons_kernel(
            dem_pad,
            int(pad),
            _DIR_DY,
            _DIR_DX,
            step_dists,
            int(search),
            int(skip),
            t_rad,
            float(flat_dist),
            _FORMS_LUT,
        )
    return _geomorphons_numpy(
        dem_pad, int(pad), step_dists, int(search), int(skip), t_rad, float(flat_dist)
    )


def _to_nan_float(arr: np.ndarray, no_data_val: float | None) -> np.ndarray:
    """Cast to float64 with NaN for no data and non-finite values."""
    out = np.array(arr, dtype=np.float64, copy=True)
    out[~build_valid_mask(out, no_data_val) | ~np.isfinite(out)] = np.nan
    return out


def geomorphons_array(
    dem: np.ndarray,
    x_res: float,
    y_res: float,
    search: int = 50,
    skip: int = 0,
    flat_thres: float = 1.0,
    flat_dist: float = 0.0,
    no_data_val: float | None = None,
    use_numba: bool = True,
) -> np.ndarray:
    """
    Classify a DEM array into geomorphons landform classes.

    The array version of :func:`geomorphons`; see that function for the
    method and the classes.

    Parameters
    ----------
    dem : numpy.ndarray
        2D DEM array (rows, columns), north up.
    x_res, y_res : float
        Pixel size in the x (East-West) and y (North-South) directions, in
        the same units as the elevations (e.g. metres).
    search : int, optional
        Outer search radius in cells (default 50).
    skip : int, optional
        Inner radius in cells: cells 1 to ``skip`` along each line of sight
        are ignored (default 0).
    flat_thres : float, optional
        Flatness threshold in degrees (default 1.0).
    flat_dist : float, optional
        Flatness distance in map units: beyond it the flatness threshold is
        lowered to ``atan(flat_dist * tan(flat_thres) / d)``, where ``d`` is
        the distance of the cell defining the angle (default 0.0: disabled).
    no_data_val : float, optional
        DEM no-data value (default ``None``: only NaN is no data).
    use_numba : bool, optional
        Use the compiled ``numba`` kernel when available (default ``True``);
        without ``numba`` a warning is given and the NumPy fallback is used.

    Returns
    -------
    numpy.ndarray
        ``uint8`` array of classes 1 to 10 (see
        :data:`GEOMORPHON_CLASS_NAMES`) with 0 for no-data cells.

    Raises
    ------
    rsgispy.RSGISPyException
        If ``dem`` is not 2D or a parameter is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from rsgispy.elevation import geomorphons_array
    >>> yy, xx = np.mgrid[0:41, 0:41]
    >>> cone = 100.0 - np.hypot(yy - 20, xx - 20)
    >>> int(geomorphons_array(cone, 10.0, 10.0, search=10)[20, 20])
    2
    """
    # pylint: disable=too-many-arguments
    _validate_params(search, skip, flat_thres, flat_dist)
    x_res, y_res = _validate_res(x_res, y_res)
    dem = np.asarray(dem)
    if dem.ndim != 2:
        raise rsgispy.RSGISPyException(
            f"dem must be a 2D array, got {dem.ndim} dimensions."
        )
    pad = int(search)
    dem_pad = np.pad(
        _to_nan_float(dem, no_data_val), pad, mode="constant", constant_values=np.nan
    )
    forms, _ = _run_padded(
        dem_pad, pad, x_res, y_res, search, skip, flat_thres, flat_dist, use_numba
    )
    return forms


def _make_block_fn(
    no_data_val: float | None,
    x_res: float,
    y_res: float,
    search: int,
    skip: int,
    flat_thres: float,
    flat_dist: float,
    use_numba: bool,
) -> Any:
    """``WindowOp`` function returning the classes and ternary codes."""
    # pylint: disable=too-many-arguments

    def _block(arr: np.ndarray, ctx: Any) -> np.ndarray:
        dem = _to_nan_float(arr[0], no_data_val)
        # Cells outside the image are no data (the WindowOp border pads them).
        h, w = dem.shape
        dem[: ctx.oob_top, :] = np.nan
        dem[h - ctx.oob_bottom :, :] = np.nan
        dem[:, : ctx.oob_left] = np.nan
        dem[:, w - ctx.oob_right :] = np.nan
        forms, ternary = _run_padded(
            dem, search, x_res, y_res, search, skip, flat_thres, flat_dist, use_numba
        )
        ternary = np.where(ternary < 0, _TERNARY_NODATA, ternary)
        # Pad the core back to the input size; the WindowOp crops the halo.
        out = np.zeros((2, h, w), dtype=np.float64)
        out[0, search : h - search, search : w - search] = forms
        out[1, search : h - search, search : w - search] = ternary
        return out

    return _block


def geomorphons(
    input_img: str,
    output_img: str,
    search: int = 50,
    skip: int = 0,
    flat_thres: float = 1.0,
    flat_dist: float = 0.0,
    img_band: int = 1,
    output_ternary_img: str | None = None,
    use_numba: bool = True,
    *,
    gdalformat: str = "GTIFF",
    datatype: int | None = None,
    no_data_val: float | None = None,
    calc_stats: bool = True,
    use_pbar: bool = True,
    n_jobs: int | None = 1,
) -> None:
    """
    Classify a DEM into geomorphons landform classes (Jasiewicz & Stepinski,
    2013).

    For each valid cell the terrain is looked at along 8 lines of sight (N,
    NE, E, SE, S, SW, W, NW), stepping from cell ``skip + 1`` to cell
    ``search`` with the true horizontal distance (diagonal steps are
    ``sqrt(x_res**2 + y_res**2)``). The elevation angle of each sample is
    ``beta = atan((z - z0) / d)``; the zenith angle is
    ``phi = 90 - max(beta)`` and the nadir angle ``psi = 90 + min(beta)``.
    A direction is ``+1`` (terrain higher) when ``psi - phi > t``, ``-1``
    (terrain lower) when ``phi - psi > t`` and ``0`` otherwise, where ``t``
    is ``flat_thres``, lowered beyond ``flat_dist`` as in GRASS
    ``r.geomorphon -dist``. Lines that leave the raster or cross no data use
    their valid samples; a line with none is ``0``. The numbers of ``-1`` and
    ``+1`` directions give the class:

    * 1 flat: (nearly) level in all directions.
    * 2 peak: lower in all directions (summit).
    * 3 ridge: lower in most directions, level or higher along one axis.
    * 4 shoulder: the convex break where a slope meets a flat top.
    * 5 spur: a convex, ridge-like form running down a slope.
    * 6 slope: higher on one side, lower on the other (planar hillside).
    * 7 hollow: a concave, valley-like form running down a slope.
    * 8 footslope: the concave break where a slope meets flat ground below.
    * 9 valley: higher in most directions, level or lower along one axis.
    * 10 pit: higher in all directions (depression).

    The DEM is processed in blocks with a halo of ``search`` cells, so large
    DEMs can be classified and the result is identical to a whole-image run.

    Parameters
    ----------
    input_img : str
        Path to the input DEM image (in a projected CRS).
    output_img : str
        Path to the output class image (band name ``'geomorphons'``, 0 = no
        data). For a ``uint8`` or ``uint16`` output the class names and a
        colour table are written (:data:`GEOMORPHON_CLASS_NAMES`).
    search : int, optional
        Outer search radius in cells (default 50).
    skip : int, optional
        Inner radius in cells ignored along each line of sight (default 0).
    flat_thres : float, optional
        Flatness threshold in degrees (default 1.0).
    flat_dist : float, optional
        Flatness distance in map units: beyond it the threshold is lowered to
        ``atan(flat_dist * tan(flat_thres) / d)``, where ``d`` is the
        distance of the cell defining the angle (default 0.0: disabled).
    img_band : int, optional
        1-based DEM band of ``input_img`` (default 1).
    output_ternary_img : str, optional
        Optional path of a ``uint16`` image of the 8-direction ternary code,
        ``sum((v_i + 1) * 3**i)`` for the values ``v_i`` in the order N, NE,
        E, SE, S, SW, W, NW (0 to 6560; no data = 65535). The code is not
        rotated to a canonical form (unlike GRASS).
    use_numba : bool, optional
        Use the compiled ``numba`` kernel when available (default ``True``);
        without ``numba`` a warning is given and the NumPy fallback is used.
    gdalformat : str, optional
        Output GDAL/rasterio driver (default ``'GTIFF'``).
    datatype : int, optional
        ``rsgispy.TYPE_*`` output data type of the class image (default
        ``rsgispy.TYPE_8UINT``).
    no_data_val : float, optional
        DEM no-data value (default ``None``: read from the image).
    calc_stats : bool, optional
        Calculate statistics and pyramids on the outputs (default ``True``).
    use_pbar : bool, optional
        Show a progress bar (default ``True``).
    n_jobs : int, optional
        Number of threads processing blocks (default 1; ``None`` or ``-1``:
        the number of CPUs). The results do not depend on it.

    Raises
    ------
    rsgispy.RSGISPyException
        If the DEM uses a geographic CRS (pixel size in degrees), if
        ``skip >= search``, ``search < 1``, ``flat_thres < 0`` or another
        parameter is invalid.

    References
    ----------
    Jasiewicz, J., Stepinski, T.F., 2013. Geomorphons - a pattern recognition
    approach to classification and mapping of landforms. Geomorphology 182,
    147-156. https://doi.org/10.1016/j.geomorph.2012.11.005

    Examples
    --------
    .. code:: python

        import rsgispy.elevation

        rsgispy.elevation.geomorphons(
            "dem.tif",
            "geomorphons.kea",
            search=30,
            skip=2,
            flat_thres=1.0,
            gdalformat="KEA",
            n_jobs=4,
        )
    """
    # pylint: disable=too-many-arguments,too-many-locals
    _validate_params(search, skip, flat_thres, flat_dist)
    ensure_file_exists(input_img)
    with rasterio.open(input_img) as src:
        validate_band_index(img_band, src.count, input_img)
        reject_geographic_crs(src.crs, "geomorphons")
        x_res, y_res = _validate_res(src.transform.a, src.transform.e)
        eff_nd = no_data_val
        if eff_nd is None:
            eff_nd = src.nodatavals[img_band - 1]
    eff_dtype = rsgispy.TYPE_8UINT if datatype is None else int(datatype)
    out_np_dtype = np.dtype(rsgispy.get_numpy_datatype(eff_dtype))

    node = WindowOp(
        RasterSource(input_img, bands=img_band),
        int(search),
        _make_block_fn(
            eff_nd, x_res, y_res, search, skip, flat_thres, flat_dist, use_numba
        ),
        pass_ctx=True,
        name="geomorphons",
    )
    cls_kwargs: dict[str, Any] = {}
    if out_np_dtype in (np.dtype(np.uint8), np.dtype(np.uint16)):
        cls_kwargs["classes"] = {
            val: (name, GEOMORPHON_CLASS_COLOURS[val])
            for val, name in GEOMORPHON_CLASS_NAMES.items()
        }
    sinks = [
        DiskSink(
            SelectBands(node, 1),
            output_img,
            gdalformat=gdalformat,
            datatype=eff_dtype,
            nodata=0,
            band_names=["geomorphons"],
            calc_stats=calc_stats,
            inherit_meta=False,
            **cls_kwargs,
        )
    ]
    if output_ternary_img is not None:
        sinks.append(
            DiskSink(
                SelectBands(node, 2),
                output_ternary_img,
                gdalformat=gdalformat,
                datatype=rsgispy.TYPE_16UINT,
                nodata=_TERNARY_NODATA,
                band_names=["geomorphons_ternary"],
                calc_stats=calc_stats,
                inherit_meta=False,
            )
        )
    TileGraph(sinks, block_size=None).run(use_pbar=use_pbar, n_jobs=n_jobs)
