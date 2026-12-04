"""
The chip grid: snapping boxes to the grid, deterministic chip ids, choosing
each chip's native CRS and building index footprints (split at the
antimeridian).
"""

import functools
import math
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyproj
import shapely
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon, box

import rsgispy
from rsgispy.ml.chips.spec import GridSpec

__all__ = [
    "utm_zone_band",
    "iter_utm_zone_parts",
    "make_chip_id",
    "snap_coord",
    "box_for_centre",
    "boxes_covering",
    "is_on_grid",
    "utm_epsg_for_lonlat",
    "native_crs_for_lonlat",
    "check_native_crs",
    "chip_footprints",
    "chip_transform",
]

_TOL = 1e-6


def snap_coord(val: float, origin: float, step: float, how: str = "nearest") -> float:
    """
    Snap a coordinate to ``origin + k * step``.

    :param val: The coordinate.
    :param origin: Grid origin.
    :param step: Snapping distance.
    :param how: ``"nearest"``, ``"floor"`` or ``"ceil"``.

    .. code:: python

        from rsgispy.ml.chips.grid import snap_coord

        print(snap_coord(402571.0, 0.0, 60.0, "floor"))  # 402540.0
    """
    pos = (val - origin) / step
    if how == "floor":
        k = math.floor(pos + _TOL)
    elif how == "ceil":
        k = math.ceil(pos - _TOL)
    else:
        k = math.floor(pos + 0.5)
    return origin + k * step


def is_on_grid(val: float, origin: float, step: float) -> bool:
    """
    Whether a coordinate is a whole number of ``step`` from ``origin``.

    .. code:: python

        from rsgispy.ml.chips.grid import is_on_grid

        print(is_on_grid(402540.0, 0.0, 60.0))  # True
    """
    pos = (val - origin) / step
    return abs(pos - round(pos)) <= _TOL * max(1.0, abs(pos)) ** 0.5


def make_chip_id(
    epsg: Union[int, str],
    xmin: float,
    ymax: float,
    grid: GridSpec,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> str:
    """
    Make the default chip id, ``<epsg>_<ix>_<iy>``, where ``ix`` and ``iy`` are
    the pixel indices of the chip's top-left corner on the dataset grid. The
    suffix ``_<w>x<h>`` is added when the size differs from the grid default.

    :param epsg: EPSG code of the native CRS (an int or ``"EPSG:xxxx"``).
    :param xmin: Minimum x of the native box.
    :param ymax: Maximum y of the native box.
    :param grid: The dataset grid.
    :param width: Width in pixels (Default = the grid default).
    :param height: Height in pixels (Default = the grid default).

    .. code:: python

        from rsgispy.ml.chips import GridSpec
        from rsgispy.ml.chips.grid import make_chip_id

        grid = GridSpec(res=10.0, chip_width=256, chip_height=256)
        print(make_chip_id(32750, 402560.0, 9012480.0, grid))  # 32750_40256_901248
    """
    code = str(epsg).upper().replace("EPSG:", "")
    ix = int(round((xmin - grid.origin[0]) / grid.res))
    iy = int(round((ymax - grid.origin[1]) / grid.res))
    chip_id = f"{code}_{ix}_{iy}"
    width = grid.chip_width if width is None else int(width)
    height = grid.chip_height if height is None else int(height)
    if width != grid.chip_width or height != grid.chip_height:
        chip_id += f"_{width}x{height}"
    return chip_id


def box_for_centre(
    x: float,
    y: float,
    grid: GridSpec,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """
    The grid-snapped box of a chip centred (as nearly as the snapping allows)
    on a point.

    :return: ``(xmin, ymin, xmax, ymax)`` in the native CRS.

    .. code:: python

        from rsgispy.ml.chips import GridSpec
        from rsgispy.ml.chips.grid import box_for_centre

        print(box_for_centre(402000.0, 9011000.0, GridSpec(10.0, 64, 64)))
    """
    width = grid.chip_width if width is None else int(width)
    height = grid.chip_height if height is None else int(height)
    span_x = width * grid.res
    span_y = height * grid.res
    xmin = snap_coord(x - span_x / 2.0, grid.origin[0], grid.snap_dist)
    ymax = snap_coord(y + span_y / 2.0, grid.origin[1], grid.snap_dist)
    return xmin, ymax - span_y, xmin + span_x, ymax


def boxes_covering(
    bounds: Tuple[float, float, float, float],
    grid: GridSpec,
    *,
    stride: Optional[Union[int, Tuple[int, int]]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> np.ndarray:
    """
    The grid-snapped chip boxes that cover a rectangle.

    :param bounds: ``(xmin, ymin, xmax, ymax)`` in the native CRS.
    :param grid: The dataset grid.
    :param stride: Step between chips in pixels, an int or ``(x, y)`` (Default = the
                   chip size, so chips do not overlap). Each step must be a
                   whole multiple of the grid's ``snap`` distance.
    :param width: Chip width in pixels (Default = the grid default).
    :param height: Chip height in pixels (Default = the grid default).
    :return: An ``(n, 4)`` array of ``xmin, ymin, xmax, ymax``.

    .. code:: python

        from rsgispy.ml.chips import GridSpec
        from rsgispy.ml.chips.grid import boxes_covering

        boxes = boxes_covering((400000, 5800000, 401000, 5800500), GridSpec(10.0, 64, 64))
    """
    width = grid.chip_width if width is None else int(width)
    height = grid.chip_height if height is None else int(height)
    if stride is None:
        stride = (width, height)
    elif isinstance(stride, (int, np.integer)):
        stride = (int(stride), int(stride))
    step_x = stride[0] * grid.res
    step_y = stride[1] * grid.res
    for step in (step_x, step_y):
        ratio = step / grid.snap_dist
        if step <= 0 or abs(ratio - round(ratio)) > _TOL:
            raise rsgispy.RSGISPyException(
                f"The stride ({step:g} map units) must be a positive whole multiple of the "
                f"grid's snap distance ({grid.snap_dist:g})."
            )
    span_x = width * grid.res
    span_y = height * grid.res
    xmin0 = snap_coord(bounds[0], grid.origin[0], grid.snap_dist, "floor")
    ymax0 = snap_coord(bounds[3], grid.origin[1], grid.snap_dist, "ceil")
    n_x = max(1, int(math.ceil((bounds[2] - xmin0) / step_x - _TOL)))
    n_y = max(1, int(math.ceil((ymax0 - bounds[1]) / step_y - _TOL)))
    xs = xmin0 + np.arange(n_x) * step_x
    ys = ymax0 - np.arange(n_y) * step_y
    xx, yy = np.meshgrid(xs, ys)
    xx = xx.ravel()
    yy = yy.ravel()
    return np.column_stack([xx, yy - span_y, xx + span_x, yy])


def chip_transform(xmin: float, ymax: float, res: float):
    """
    The affine transform of a chip at a resolution.

    .. code:: python

        from rsgispy.ml.chips.grid import chip_transform

        trans = chip_transform(402560.0, 9012480.0, 10.0)
    """
    from rasterio.transform import from_origin  # pylint: disable=import-outside-toplevel

    return from_origin(xmin, ymax, res, res)


def utm_epsg_for_lonlat(lon: float, lat: float) -> int:
    """
    The EPSG code of the WGS84 UTM zone of a point (with the Norway and
    Svalbard exceptions).

    .. code:: python

        from rsgispy.ml.chips.grid import utm_epsg_for_lonlat

        print(utm_epsg_for_lonlat(-4.08, 52.41))  # 32630
    """
    from rsgispy.tools import utm  # pylint: disable=import-outside-toplevel

    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    zone = utm.latlon_to_zone_number(float(lat), lon)
    return utm.epsg_for_utm(int(zone), "N" if lat >= 0 else "S")


@functools.lru_cache(maxsize=256)
def check_native_crs(crs: str) -> str:
    """
    Check that a CRS can be a chip's native CRS (projected, in metres, with an
    EPSG code) and return it as ``EPSG:xxxx``.

    .. code:: python

        from rsgispy.ml.chips.grid import check_native_crs

        print(check_native_crs("EPSG:32630"))
    """
    try:
        crs_obj = pyproj.CRS.from_user_input(crs)
    except pyproj.exceptions.CRSError as exc:
        raise rsgispy.RSGISPyException(f"'{crs}' is not a valid CRS.") from exc
    epsg = crs_obj.to_epsg()
    if epsg is None:
        raise rsgispy.RSGISPyException(f"The native CRS '{crs}' must have an EPSG code.")
    if not crs_obj.is_projected:
        raise rsgispy.RSGISPyException(f"The native CRS EPSG:{epsg} must be projected.")
    units = {ax.unit_name.lower() for ax in crs_obj.axis_info}
    if not units <= {"metre", "meter", "metres", "meters"}:
        raise rsgispy.RSGISPyException(
            f"The native CRS EPSG:{epsg} must use metres (it uses {sorted(units)})."
        )
    return f"EPSG:{epsg}"


def native_crs_for_lonlat(crs: Union[str, int], lon: float, lat: float) -> str:
    """
    The native CRS of a chip at a point: ``"utm"`` gives the point's UTM zone,
    anything else is checked with :func:`check_native_crs`.

    :return: ``EPSG:xxxx``.

    .. code:: python

        from rsgispy.ml.chips.grid import native_crs_for_lonlat

        print(native_crs_for_lonlat("utm", -4.08, 52.41))  # EPSG:32630
    """
    if isinstance(crs, str) and crs.lower() == "utm":
        return f"EPSG:{utm_epsg_for_lonlat(lon, lat)}"
    if isinstance(crs, int):
        crs = f"EPSG:{crs}"
    return check_native_crs(str(crs))


@functools.lru_cache(maxsize=256)
def _transformer(src: str, dst: str) -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(src, dst, always_xy=True)


@functools.lru_cache(maxsize=32)
def _is_geographic(crs: str) -> bool:
    return pyproj.CRS.from_user_input(crs).is_geographic


def _densified_ring(xmin: float, ymin: float, xmax: float, ymax: float, n_seg: int
                    ) -> Tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    xs = np.concatenate([xmin + (xmax - xmin) * t, np.full(n_seg, xmax),
                         xmax - (xmax - xmin) * t, np.full(n_seg, xmin)])
    ys = np.concatenate([np.full(n_seg, ymin), ymin + (ymax - ymin) * t,
                         np.full(n_seg, ymax), ymax - (ymax - ymin) * t])
    return xs, ys


def _split_antimeridian(lons: np.ndarray, lats: np.ndarray) -> MultiPolygon:
    lons = np.where(lons < 0.0, lons + 360.0, lons)
    poly = Polygon(np.column_stack([lons, lats]))
    if not poly.is_valid:
        poly = shapely.make_valid(poly)
    west = poly.intersection(box(-180.0, -90.0, 180.0, 90.0))
    east = shapely.affinity.translate(poly.intersection(box(180.0, -90.0, 540.0, 90.0)), xoff=-360.0)
    parts: List[Polygon] = []
    for geom in (west, east):
        parts.extend(_polygons_of(geom))
    return MultiPolygon(parts)


def _polygons_of(geom) -> List[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for part in getattr(geom, "geoms", []) for g in _polygons_of(part)]


def chip_footprints(
    proj_codes: Sequence[str],
    boxes: Union[np.ndarray, Sequence[Sequence[float]]],
    index_crs: str = "EPSG:4326",
    *,
    max_seg_len: float = 10000.0,
) -> List[MultiPolygon]:
    """
    Footprints of chips in the index CRS: the native box, densified and
    reprojected. With a geographic index CRS, a footprint that crosses the
    antimeridian (±180°) is split into a two-part MultiPolygon. Every
    footprint is returned as a MultiPolygon.

    :param proj_codes: Native CRS of each chip.
    :param boxes: ``(n, 4)`` native boxes (``xmin, ymin, xmax, ymax``).
    :param index_crs: CRS of the index (Default = ``EPSG:4326``).
    :param max_seg_len: Longest edge segment, in native units, before the
                        edges are densified (Default = 10 km; chips smaller
                        than this keep only their corners).

    .. code:: python

        from rsgispy.ml.chips.grid import chip_footprints

        fps = chip_footprints(["EPSG:32760"], [[830000, 8070000, 832560, 8072560]])
    """
    arr = np.asarray(boxes, dtype=float).reshape(-1, 4)
    codes = list(proj_codes)
    out: List[Optional[MultiPolygon]] = [None] * len(codes)
    geographic = _is_geographic(index_crs)
    for code in sorted(set(codes)):
        idxs = [i for i, c in enumerate(codes) if c == code]
        trans = _transformer(code, index_crs)
        for i in idxs:
            span = max(arr[i, 2] - arr[i, 0], arr[i, 3] - arr[i, 1])
            n_seg = int(min(64, max(1, math.ceil(span / max_seg_len))))
            xs, ys = _densified_ring(*arr[i], n_seg)
            tx, ty = trans.transform(xs, ys)
            tx = np.asarray(tx)
            ty = np.asarray(ty)
            if geographic and (tx.max() - tx.min()) > 180.0:
                out[i] = _split_antimeridian(tx, ty)
            else:
                out[i] = MultiPolygon([Polygon(np.column_stack([tx, ty]))])
    return out  # type: ignore[return-value]


def utm_zone_band(epsg: str, margin: float = 0.0):
    """
    The lon/lat box of a standard 6° UTM zone and hemisphere, widened by
    ``margin`` degrees.

    .. code:: python

        from rsgispy.ml.chips.grid import utm_zone_band

        print(utm_zone_band("EPSG:32630").bounds)  # (-6.0, 0.0, 0.0, 90.0)
    """
    code = int(str(epsg).upper().replace("EPSG:", ""))
    zone = code % 100
    north = code // 100 == 326
    lon0 = -180.0 + (zone - 1) * 6.0
    lat0, lat1 = (0.0, 90.0) if north else (-90.0, 0.0)
    return box(lon0 - margin, max(-90.0, lat0 - margin), lon0 + 6.0 + margin,
               min(90.0, lat1 + margin))


def iter_utm_zone_parts(geom_ll) -> Iterable[Tuple[str, object]]:
    """
    Split a lon/lat geometry into its parts in each standard 6° UTM zone and
    hemisphere (the Norway and Svalbard exceptions are not applied to areas).

    :param geom_ll: A geometry in EPSG:4326.
    :return: ``(EPSG:xxxx, part)`` pairs.

    .. code:: python

        from shapely.geometry import box
        from rsgispy.ml.chips.grid import iter_utm_zone_parts

        parts = dict(iter_utm_zone_parts(box(-7.0, 50.0, -5.0, 51.0)))
    """
    minx, miny, maxx, maxy = geom_ll.bounds
    z0 = max(1, int(math.floor((minx + 180.0) / 6.0)) + 1)
    z1 = min(60, int(math.floor((maxx + 180.0) / 6.0)) + 1)
    for zone in range(z0, z1 + 1):
        for code, lat0, lat1 in ((32600 + zone, 0.0, 90.0), (32700 + zone, -90.0, 0.0)):
            if maxy < lat0 or miny > lat1:
                continue
            part = geom_ll.intersection(utm_zone_band(f"EPSG:{code}"))
            if part.is_empty or part.area == 0.0:
                continue
            yield f"EPSG:{code}", part
