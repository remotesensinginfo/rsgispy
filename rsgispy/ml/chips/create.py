"""
Adding chips to a dataset: from a table of native boxes, by tiling areas of
interest, around points, or over polygons.
"""

import os
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely

import rsgispy
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.grid import (
    box_for_centre,
    boxes_covering,
    check_native_crs,
    chip_footprints,
    is_on_grid,
    iter_utm_zone_parts,
    make_chip_id,
    native_crs_for_lonlat,
    utm_zone_band,
)
from rsgispy.ml.chips.spec import utc_now_iso

__all__ = [
    "add_chips",
    "chips_from_aoi",
    "chips_from_points",
    "chips_from_polygons",
    "chips_from_class_sample",
]

_BOX_COLS = ("proj_xmin", "proj_ymin", "proj_xmax", "proj_ymax")
_COMPUTED_COLS = {"chip_id", "proj_code", "width", "height", "created"} | set(_BOX_COLS)
_CHIP_COL_NAMES = [c.name for c in _schema.CHIPS_COLUMNS]
_ZONE_MARGIN_DEG = 1.0


def _transform_geom(geom, trans: pyproj.Transformer):
    """Transform a shapely geometry with a pyproj transformer (always_xy)."""

    def _xy(coords: np.ndarray) -> np.ndarray:
        return np.column_stack(trans.transform(coords[:, 0], coords[:, 1]))

    return shapely.transform(geom, _xy)


def _sql_type_for(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "REAL"
    return "TEXT"


def _boxes_from_geometry(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    if gdf.crs is None:
        raise rsgispy.RSGISPyException("The chip geometries have no CRS.")
    code = check_native_crs(gdf.crs.to_string())
    bounds = gdf.geometry.bounds
    out = pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
    out["proj_code"] = code
    out["proj_xmin"] = bounds["minx"].to_numpy()
    out["proj_ymin"] = bounds["miny"].to_numpy()
    out["proj_xmax"] = bounds["maxx"].to_numpy()
    out["proj_ymax"] = bounds["maxy"].to_numpy()
    return out


def add_chips(ds: Union[ChipDataset, PathLike], gdf: pd.DataFrame) -> int:
    """
    Add chips to a dataset.

    Each row is one chip. Give the native box as the columns ``proj_code``,
    ``proj_xmin``, ``proj_ymin``, ``proj_xmax`` and ``proj_ymax``, or as the
    box geometries of a GeoDataFrame in a projected CRS. Boxes must lie on the
    dataset grid (corners a whole number of ``grid.snap`` from the origin).
    ``chip_id`` is optional (Default = ``<epsg>_<ix>_<iy>``); ``width`` and
    ``height`` are computed from the box. Other columns of the ``chips`` layer
    (``split``, ``stratum``, ``incl_prob``, ``region``, ``notes``, …) are
    copied, and so are ``user_*`` columns (added to the layer if needed); any
    other column is an error.

    The same box always gives the same id, so a chip already in the dataset
    is skipped with a warning; an id already used for a different box is an
    error.

    :param ds: The dataset (or its folder).
    :param gdf: The chips (a DataFrame or GeoDataFrame).
    :return: The number of chips added.

    .. code:: python

        import pandas as pd
        from rsgispy.ml.chips import add_chips

        n = add_chips("my_chips", pd.DataFrame({
            "proj_code": ["EPSG:32630"], "proj_xmin": [400000.0],
            "proj_ymin": [5800000.0], "proj_xmax": [402560.0],
            "proj_ymax": [5802560.0]}))
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    ds = as_dataset(ds)
    ds.require_writable()
    grid = ds.spec.grid
    if isinstance(gdf, gpd.GeoDataFrame) and not set(_BOX_COLS) <= set(gdf.columns):
        df = _boxes_from_geometry(gdf)
    else:
        df = pd.DataFrame(gdf).copy()
        if isinstance(gdf, gpd.GeoDataFrame):
            df = df.drop(columns=[gdf.geometry.name])
    missing = [c for c in ("proj_code",) + _BOX_COLS if c not in df.columns]
    if missing:
        raise rsgispy.RSGISPyException(f"add_chips needs the columns {', '.join(missing)}.")
    if df.empty:
        return 0
    unknown = [
        c for c in df.columns
        if c not in _CHIP_COL_NAMES and not str(c).startswith("user_")
    ]
    if unknown:
        raise rsgispy.RSGISPyException(
            f"Unknown chip columns {unknown}: rename user columns with the prefix 'user_'."
        )
    df = df.reset_index(drop=True)
    df["proj_code"] = [check_native_crs(str(c)) for c in df["proj_code"]]
    boxes = df[list(_BOX_COLS)].to_numpy(dtype=float)
    widths = (boxes[:, 2] - boxes[:, 0]) / grid.res
    heights = (boxes[:, 3] - boxes[:, 1]) / grid.res
    bad = []
    for idx, (bx, w_px, h_px) in enumerate(zip(boxes, widths, heights, strict=True)):
        ok = (
            w_px >= 1 - 1e-9 and h_px >= 1 - 1e-9
            and abs(w_px - round(w_px)) < 1e-6 and abs(h_px - round(h_px)) < 1e-6
            and all(is_on_grid(bx[k], grid.origin[k % 2], grid.snap_dist) for k in range(4))
        )
        if not ok:
            bad.append(idx)
    if bad:
        raise rsgispy.RSGISPyException(
            f"{len(bad)} chip box(es) are not on the dataset grid (res {grid.res:g}, snap "
            f"{grid.snap_dist:g}, origin {grid.origin}); first: row {bad[0]} "
            f"{boxes[bad[0]].tolist()}."
        )
    df["width"] = np.round(widths).astype(int)
    df["height"] = np.round(heights).astype(int)
    default_ids = [
        make_chip_id(code, bx[0], bx[3], grid, w_px, h_px)
        for code, bx, w_px, h_px in zip(df["proj_code"], boxes, df["width"], df["height"], strict=True)
    ]
    if "chip_id" in df.columns:
        ids = [
            d if (c is None or (isinstance(c, float) and np.isnan(c))) else str(c)
            for c, d in zip(df["chip_id"], default_ids, strict=True)
        ]
    else:
        ids = default_ids
    bad_ids = [i for i in ids if not _schema.CHIP_ID_RE.match(i)]
    if bad_ids:
        raise rsgispy.RSGISPyException(
            f"Chip ids must match {_schema.CHIP_ID_PATTERN} (no dots); first bad id: '{bad_ids[0]}'."
        )
    df["chip_id"] = ids

    keys = [(c, *np.round(bx, 6)) for c, bx in zip(df["proj_code"], boxes, strict=True)]
    first: Dict[str, Tuple] = {}
    keep = np.ones(len(df), dtype=bool)
    n_dup_in = 0
    for idx, (chip_id, key) in enumerate(zip(ids, keys, strict=True)):
        if chip_id in first:
            if first[chip_id] != key:
                raise rsgispy.RSGISPyException(
                    f"The chip id '{chip_id}' is given for two different boxes."
                )
            keep[idx] = False
            n_dup_in += 1
        else:
            first[chip_id] = key
    if n_dup_in:
        warnings.warn(f"{n_dup_in} duplicate chip(s) in the input were skipped.", stacklevel=2)
    df = df[keep].reset_index(drop=True)

    with _gpkg.open_index(ds.index_path) as con:
        existing = {
            row[0]: (row[1], *np.round(row[2:6], 6))
            for row in con.execute(
                "SELECT chip_id, proj_code, proj_xmin, proj_ymin, proj_xmax, proj_ymax FROM chips"
            )
        }
        keep = np.ones(len(df), dtype=bool)
        n_dup_ix = 0
        for idx, (chip_id, code, *bx) in enumerate(
            zip(df["chip_id"], df["proj_code"], *(df[c] for c in _BOX_COLS), strict=True)
        ):
            if chip_id in existing:
                if existing[chip_id] != (code, *np.round(bx, 6)):
                    raise rsgispy.RSGISPyException(
                        f"The chip id '{chip_id}' is already used for a different box."
                    )
                keep[idx] = False
                n_dup_ix += 1
        if n_dup_ix:
            warnings.warn(
                f"{n_dup_ix} chip(s) are already in the dataset and were skipped.", stacklevel=2
            )
        df = df[keep].reset_index(drop=True)
        if df.empty:
            return 0
        footprints = chip_footprints(
            df["proj_code"].tolist(), df[list(_BOX_COLS)].to_numpy(float), ds.spec.index_crs
        )
        now = utc_now_iso()
        if "active" not in df.columns:
            df["active"] = 1
        df["active"] = df["active"].fillna(1).astype(int)
        df["created"] = now
        tbl_cols = _gpkg.table_columns(con, _schema.CHIPS_LAYER)
        with _gpkg.transaction(con):
            for col in df.columns:
                if col not in tbl_cols:
                    _gpkg.add_column(con, _schema.CHIPS_LAYER, col, _sql_type_for(df[col]))
            records = df.to_dict("records")
            n_added = _gpkg.insert_rows(con, _schema.CHIPS_LAYER, records, geoms=footprints)
    return n_added


def _read_vec(vec_file: str, vec_lyr: Optional[str]) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(vec_file, layer=vec_lyr) if vec_lyr is not None else gpd.read_file(vec_file)
    if gdf.crs is None:
        raise rsgispy.RSGISPyException(f"'{vec_file}' has no CRS.")
    return gdf


def _attr_map(attrs: Optional[Union[Sequence[str], Mapping[str, str]]],
              columns: Sequence[str]) -> Dict[str, str]:
    if attrs is None:
        return {}
    if isinstance(attrs, Mapping):
        pairs = dict(attrs)
    else:
        pairs = {a: a for a in attrs}
    out: Dict[str, str] = {}
    for src, dst in pairs.items():
        if src not in columns:
            raise rsgispy.RSGISPyException(f"Attribute '{src}' is not a column of the vector layer.")
        if dst in _COMPUTED_COLS or dst == "active":
            raise rsgispy.RSGISPyException(f"Attribute '{src}' cannot be copied to '{dst}'.")
        if dst not in _CHIP_COL_NAMES and not dst.startswith("user_"):
            dst = f"user_{dst}"
        out[src] = dst
    return out


def _lonlat(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    return gdf if gdf.crs.equals("EPSG:4326") else gdf.to_crs("EPSG:4326")


def _rows_for_boxes(code: str, boxes: np.ndarray, attrs: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for bx in boxes:
        row = {"proj_code": code, "proj_xmin": bx[0], "proj_ymin": bx[1],
               "proj_xmax": bx[2], "proj_ymax": bx[3]}
        row.update(attrs)
        rows.append(row)
    return rows


def _centre_in_zone(code: str, boxes: np.ndarray) -> np.ndarray:
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    trans = pyproj.Transformer.from_crs(code, "EPSG:4326", always_xy=True)
    lon, lat = trans.transform(cx, cy)
    lon = np.asarray(lon)
    lat = np.asarray(lat)
    zone_box = utm_zone_band(code).bounds
    in_lon = (lon >= zone_box[0]) & (lon < zone_box[2])
    if zone_box[1] >= 0.0:
        in_lat = lat >= 0.0
    else:
        in_lat = lat < 0.0
    return in_lon & in_lat


def _tile_geometry(
    geom_ll,
    crs: Union[str, int],
    grid,
    stride: Optional[Tuple[int, int]],
    min_cover: float,
) -> List[Tuple[str, np.ndarray]]:
    """Chip boxes covering a lon/lat geometry, by native CRS."""
    out: List[Tuple[str, np.ndarray]] = []
    if isinstance(crs, str) and crs.lower() == "utm":
        parts = list(iter_utm_zone_parts(geom_ll))
        zone_based = True
    else:
        code = native_crs_for_lonlat(crs, 0.0, 0.0)
        parts = [(code, geom_ll)]
        zone_based = False
    for code, part in parts:
        trans = pyproj.Transformer.from_crs("EPSG:4326", code, always_xy=True)
        if zone_based:
            cover_ll = geom_ll.intersection(utm_zone_band(code, _ZONE_MARGIN_DEG))
        else:
            cover_ll = geom_ll
        part_nat = _transform_geom(part, trans)
        cover_nat = _transform_geom(cover_ll, trans)
        if not cover_nat.is_valid:
            cover_nat = shapely.make_valid(cover_nat)
        boxes = boxes_covering(part_nat.bounds, grid, stride=stride)
        if boxes.size == 0:
            continue
        if zone_based:
            boxes = boxes[_centre_in_zone(code, boxes)]
        if boxes.size == 0:
            continue
        polys = shapely.box(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3])
        shapely.prepare(cover_nat)
        hits = shapely.intersects(polys, cover_nat)
        boxes = boxes[hits]
        polys = polys[hits]
        if boxes.size == 0:
            continue
        frac = shapely.area(shapely.intersection(polys, cover_nat)) / shapely.area(polys)
        keep = frac >= min_cover - 1e-12 if min_cover > 0 else frac > 0
        if np.any(keep):
            out.append((code, boxes[keep]))
    return out


def _norm_stride(stride: Optional[Union[int, Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
    if stride is None:
        return None
    if isinstance(stride, (int, np.integer)):
        return int(stride), int(stride)
    return int(stride[0]), int(stride[1])


def chips_from_aoi(
    ds: Union[ChipDataset, PathLike],
    vec_file: str,
    vec_lyr: Optional[str] = None,
    *,
    stride: Optional[Union[int, Tuple[int, int]]] = None,
    min_cover: float = 0.5,
    crs: Union[str, int] = "utm",
    attrs: Optional[Union[Sequence[str], Mapping[str, str]]] = None,
    use_pbar: bool = True,
) -> int:
    """
    Tile areas of interest with chips on the dataset grid.

    With ``crs="utm"`` each AOI is split along the standard 6° UTM zones and
    each part is tiled in its own zone (a chip belongs to the zone of its
    centre), so an AOI can span many zones. Chips are kept when at least
    ``min_cover`` of their area is inside the AOI.

    :param ds: The dataset (or its folder).
    :param vec_file: Vector file of AOI polygons.
    :param vec_lyr: Layer name (Default = the first layer).
    :param stride: Step between chips in pixels, an int or ``(x, y)``
                   (Default = the chip size: no overlap). A whole multiple of
                   the grid's snap distance.
    :param min_cover: Minimum fraction of a chip inside the AOI
                      (Default = 0.5; 0 keeps every chip that touches it).
    :param crs: ``"utm"`` or a projected CRS (in metres) for every chip
                (Default = ``"utm"``).
    :param attrs: AOI columns to copy to the chips: a list, or a mapping of
                  column to chip column. Names that are not ``chips`` columns
                  get the prefix ``user_``.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The number of chips added.

    .. code:: python

        from rsgispy.ml.chips import chips_from_aoi

        n = chips_from_aoi("my_chips", "aoi.gpkg", "aoi", min_cover=0.25,
                           attrs=["region"])
    """
    # pylint: disable=too-many-arguments,too-many-locals
    from tqdm.auto import tqdm  # pylint: disable=import-outside-toplevel

    ds = as_dataset(ds)
    gdf = _read_vec(vec_file, vec_lyr)
    amap = _attr_map(attrs, list(gdf.columns))
    gdf_ll = _lonlat(gdf)
    stride_t = _norm_stride(stride)
    rows: List[Dict[str, Any]] = []
    for idx in tqdm(range(len(gdf_ll)), disable=not use_pbar, desc="AOIs"):
        geom = gdf_ll.geometry.iloc[idx]
        if geom is None or geom.is_empty:
            continue
        vals = {dst: gdf_ll[src].iloc[idx] for src, dst in amap.items()}
        for code, boxes in _tile_geometry(geom, crs, ds.spec.grid, stride_t, min_cover):
            rows.extend(_rows_for_boxes(code, boxes, vals))
    if not rows:
        return 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*duplicate chip.*")
        return add_chips(ds, pd.DataFrame(rows))


def chips_from_points(
    ds: Union[ChipDataset, PathLike],
    vec_file: str,
    vec_lyr: Optional[str] = None,
    *,
    id_col: Optional[str] = None,
    crs: Union[str, int] = "utm",
    attrs: Optional[Union[Sequence[str], Mapping[str, str]]] = None,
) -> int:
    """
    Add one chip of the default size centred on each point (as nearly as the
    grid snapping allows).

    :param ds: The dataset (or its folder).
    :param vec_file: Vector file of points.
    :param vec_lyr: Layer name (Default = the first layer).
    :param id_col: Optional column of chip ids (Default = deterministic ids).
    :param crs: ``"utm"`` (the zone of each point) or a projected CRS
                (Default = ``"utm"``).
    :param attrs: Columns to copy to the chips (see :func:`chips_from_aoi`).
    :return: The number of chips added.

    .. code:: python

        from rsgispy.ml.chips import chips_from_points

        n = chips_from_points("my_chips", "plots.gpkg", attrs=["plot_name"])
    """
    ds = as_dataset(ds)
    gdf = _read_vec(vec_file, vec_lyr)
    amap = _attr_map(attrs, list(gdf.columns))
    if id_col is not None and id_col not in gdf.columns:
        raise rsgispy.RSGISPyException(f"'{id_col}' is not a column of '{vec_file}'.")
    gdf_ll = _lonlat(gdf)
    rows: List[Dict[str, Any]] = []
    for idx in range(len(gdf_ll)):
        geom = gdf_ll.geometry.iloc[idx]
        if geom is None or geom.is_empty:
            continue
        pt = geom.centroid if geom.geom_type != "Point" else geom
        code = native_crs_for_lonlat(crs, pt.x, pt.y)
        trans = pyproj.Transformer.from_crs("EPSG:4326", code, always_xy=True)
        x, y = trans.transform(pt.x, pt.y)
        bx = box_for_centre(x, y, ds.spec.grid)
        row = _rows_for_boxes(code, np.asarray([bx]), {dst: gdf_ll[src].iloc[idx]
                                                       for src, dst in amap.items()})[0]
        if id_col is not None:
            row["chip_id"] = str(gdf_ll[id_col].iloc[idx])
        rows.append(row)
    if not rows:
        return 0
    return add_chips(ds, pd.DataFrame(rows))


def chips_from_polygons(
    ds: Union[ChipDataset, PathLike],
    vec_file: str,
    vec_lyr: Optional[str] = None,
    *,
    mode: str = "centre",
    crs: Union[str, int] = "utm",
    attrs: Optional[Union[Sequence[str], Mapping[str, str]]] = None,
) -> int:
    """
    Add chips for polygons: one chip centred on each polygon's centroid
    (``mode="centre"``), or every chip that touches each polygon
    (``mode="cover"``).

    :param ds: The dataset (or its folder).
    :param vec_file: Vector file of polygons.
    :param vec_lyr: Layer name (Default = the first layer).
    :param mode: ``"centre"`` or ``"cover"`` (Default = ``"centre"``).
    :param crs: ``"utm"`` or a projected CRS (Default = ``"utm"``).
    :param attrs: Columns to copy to the chips (see :func:`chips_from_aoi`).
    :return: The number of chips added.

    .. code:: python

        from rsgispy.ml.chips import chips_from_polygons

        n = chips_from_polygons("my_chips", "fields.gpkg", mode="cover")
    """
    ds = as_dataset(ds)
    if mode not in ("centre", "cover"):
        raise rsgispy.RSGISPyException("mode must be 'centre' or 'cover'.")
    gdf = _read_vec(vec_file, vec_lyr)
    amap = _attr_map(attrs, list(gdf.columns))
    gdf_ll = _lonlat(gdf)
    rows: List[Dict[str, Any]] = []
    for idx in range(len(gdf_ll)):
        geom = gdf_ll.geometry.iloc[idx]
        if geom is None or geom.is_empty:
            continue
        vals = {dst: gdf_ll[src].iloc[idx] for src, dst in amap.items()}
        if mode == "cover":
            for code, boxes in _tile_geometry(geom, crs, ds.spec.grid, None, 0.0):
                rows.extend(_rows_for_boxes(code, boxes, vals))
            continue
        cen_ll = geom.centroid
        code = native_crs_for_lonlat(crs, cen_ll.x, cen_ll.y)
        trans = pyproj.Transformer.from_crs("EPSG:4326", code, always_xy=True)
        geom_nat = _transform_geom(geom, trans)
        cen = geom_nat.centroid
        bx = box_for_centre(cen.x, cen.y, ds.spec.grid)
        rows.extend(_rows_for_boxes(code, np.asarray([bx]), vals))
    if not rows:
        return 0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*duplicate chip.*")
        return add_chips(ds, pd.DataFrame(rows))



def chips_from_class_sample(
    ds: Union[ChipDataset, PathLike],
    class_img: str,
    n_smpls: int,
    *,
    classes: Optional[Sequence[int]] = None,
    alloc: str = "equal",
    img_band: int = 1,
    no_data_val: Optional[float] = None,
    crs: Union[str, int] = "utm",
    rnd_seed: Optional[int] = None,
) -> int:
    """
    Add chips centred on a stratified random sample of the pixels of a class
    image (e.g. an existing land cover map), so rare classes are well
    represented. Each chip records its ``stratum`` (the class value of its
    centre pixel) and ``incl_prob``, the inclusion probability of that pixel
    under the design (``n_h / N_h``: the samples over the pixels of the
    class), which :func:`estimate_auto_label_accuracy` uses to weight
    accuracy estimates. If ``dataset.json`` has no ``sampling``, it is set to
    ``stratified_random`` with the image as ``strata_source``.

    Points closer together than a chip can fall in the same chip; such chips
    are added once (with a warning).

    :param ds: The dataset (or its folder).
    :param class_img: The class image.
    :param n_smpls: Total number of samples.
    :param classes: Only sample these class values (Default = every value
                    that is not nodata).
    :param alloc: ``"equal"`` (the same number per class) or
                  ``"proportional"`` (in proportion to the class areas)
                  (Default = ``"equal"``).
    :param img_band: Band of the class image (Default = 1).
    :param no_data_val: Nodata value (Default = the image's).
    :param crs: ``"utm"`` (the zone of each point) or a projected CRS
                (Default = ``"utm"``).
    :param rnd_seed: Random seed.
    :return: The number of chips added.

    .. code:: python

        from rsgispy.ml.chips import chips_from_class_sample

        n = chips_from_class_sample("my_chips", "gmw_v4_2020_aoi.tif", 2000,
                                    classes=[0, 1], rnd_seed=42)
    """
    # pylint: disable=too-many-arguments,too-many-locals,import-outside-toplevel
    import rasterio.transform

    from rsgispy.classification.classrefpts import _compute_stratified_allocations
    from rsgispy.imageprocess import read_raster_band
    from rsgispy.ml.chips.spec import SamplingSpec
    from rsgispy.tools._ml_data import resolve_rng

    ds = as_dataset(ds)
    ds.require_writable()
    if alloc not in ("equal", "proportional"):
        raise rsgispy.RSGISPyException(f"alloc must be 'equal' or 'proportional', not {alloc!r}.")
    if int(n_smpls) < 1:
        raise rsgispy.RSGISPyException("n_smpls must be at least 1.")
    data, img_crs, img_trans, valid = read_raster_band(class_img, img_band, no_data_val)
    if img_crs is None:
        raise rsgispy.RSGISPyException(f"'{class_img}' has no CRS.")
    if classes is not None:
        valid &= np.isin(data, list(classes))
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        raise rsgispy.RSGISPyException(f"'{class_img}' has no pixels of the classes to sample.")
    vals = data[rows, cols]
    cls_vals, cls_counts = np.unique(vals, return_counts=True)
    _, n_per_cls, _ = _compute_stratified_allocations(cls_vals, cls_counts, int(n_smpls),
                                                      alloc == "equal", None)
    rng = resolve_rng(rnd_seed)
    pick_rows, pick_cols, pick_vals, probs = [], [], [], []
    for cls_val, cls_count in zip(cls_vals, cls_counts, strict=True):
        n_pick = int(n_per_cls[cls_val])
        if n_pick <= 0:
            continue
        idx = rng.choice(np.flatnonzero(vals == cls_val), size=n_pick, replace=False)
        pick_rows.append(rows[idx])
        pick_cols.append(cols[idx])
        pick_vals.append(vals[idx])
        probs.append(np.full(n_pick, n_pick / float(cls_count)))
    p_rows = np.concatenate(pick_rows)
    p_cols = np.concatenate(pick_cols)
    p_vals = np.concatenate(pick_vals)
    p_prob = np.concatenate(probs)
    xs, ys = rasterio.transform.xy(img_trans, p_rows, p_cols, offset="center")
    to_ll = pyproj.Transformer.from_crs(img_crs, "EPSG:4326", always_xy=True)
    lons, lats = to_ll.transform(np.asarray(xs), np.asarray(ys))
    out_rows: List[Dict[str, Any]] = []
    for lon, lat, val, prob in zip(lons, lats, p_vals, p_prob, strict=True):
        code = native_crs_for_lonlat(crs, float(lon), float(lat))
        trans = pyproj.Transformer.from_crs("EPSG:4326", code, always_xy=True)
        x, y = trans.transform(float(lon), float(lat))
        bx = box_for_centre(x, y, ds.spec.grid)
        row = _rows_for_boxes(code, np.asarray([bx]), {"stratum": str(int(val)),
                                                        "incl_prob": float(prob)})[0]
        out_rows.append(row)
    n_added = add_chips(ds, pd.DataFrame(out_rows))
    if ds.spec.sampling is None:
        ds.spec = ds.spec.replace(sampling=SamplingSpec(
            "stratified_random", strata_source=os.path.basename(os.fspath(class_img))))
        ds.save_spec()
    return n_added
