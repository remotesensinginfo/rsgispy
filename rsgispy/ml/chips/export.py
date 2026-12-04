"""
Exports of a chip dataset to community formats:

* :func:`export_geoparquet`: the chips, or the labels of a target joined with
  their chips, as one GeoParquet table. With ``stac=True`` the columns take
  their STAC names.
* :func:`export_stac`: a static STAC catalogue with a collection for each
  target and an item for each label. The items use the label, ml-aoi and
  projection extensions.

Training packs are written by :func:`~rsgispy.ml.chips.export_training_pack`.
The mapping from the chip index to STAC is given in
:doc:`/formats/chip_dataset`.
"""

import datetime
import json
import math
import os
import pathlib
import re
import shutil
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely.geometry

import rsgispy
from rsgispy.ml.chips import _schema
from rsgispy.ml.chips.dataset import ChipDataset, as_dataset
from rsgispy.ml.chips.grid import chip_footprints
from rsgispy.ml.chips.labels import frame_records, parse_values
from rsgispy.ml.chips.packs import _chip_label, _swap_in
from rsgispy.ml.chips.spec import InputSpec, TargetSpec

__all__ = [
    "export_geoparquet",
    "export_stac",
    "STAC_VERSION",
    "STAC_EXTENSIONS",
    "STAC_PREFIX",
]

PathLike = Union[str, "os.PathLike[str]"]

STAC_VERSION = "1.1.0"
"""The STAC version of exported catalogues."""

LABEL_EXTENSION = "https://stac-extensions.github.io/label/v1.0.1/schema.json"
ML_AOI_EXTENSION = "https://stac-extensions.github.io/ml-aoi/v0.2.0/schema.json"
PROJECTION_EXTENSION = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
STAC_EXTENSIONS = (LABEL_EXTENSION, ML_AOI_EXTENSION, PROJECTION_EXTENSION)
"""The STAC extensions used by the exported items."""

STAC_PREFIX = "rsgispy:"
"""Prefix of the fields with no STAC equivalent."""

LABEL_TASKS = {
    "segmentation": ["segmentation"],
    "pixel_regression": ["regression"],
    "chip_classification": ["classification"],
    "chip_multilabel": ["classification"],
    "chip_regression": ["regression"],
}
"""``label:tasks`` of each target task."""

LABEL_METHODS = {
    "automated": ["automated"],
    "manual": ["manual"],
    "automated_edited": ["automated", "manual"],
    "derived": ["automated"],
}
"""``label:methods`` of each labelling method."""

GEOTIFF_TYPE = "image/tiff; application=geotiff"
GEOJSON_TYPE = "application/geo+json"
JSON_TYPE = "application/json"
LABELS_GEOJSON = "labels.geojson"

_BOX_COLS = ("proj_xmin", "proj_ymin", "proj_xmax", "proj_ymax")
_LICENSE_RE = re.compile(r"^[\w\-\.\+]+$")
_DATA_TYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
               "float16", "float32", "float64")
_JSON_COLS = ("values", "auto_values", "edit_ids", "class_counts", "value_stats")
# label columns that STAC items carry as assets or overviews (not as rsgispy: fields)
_ITEM_SKIP = ("label_id", "valid_start", "valid_end", "split", "proj_code", "width", "height",
              "label_path", "auto_label_path", "weight_path", "class_counts", "value_stats",
              "value", "values") + _BOX_COLS
_CHUNK_ROWS = 50_000


# ---------------------------------------------------------------------------
# Shared: tables, footprints and dates
# ---------------------------------------------------------------------------


def _target_name(ds: ChipDataset, target: Optional[str]) -> Optional[str]:
    if target is not None:
        ds.target_spec(target)
    return target


def _chip_table(ds: ChipDataset) -> Tuple[gpd.GeoDataFrame, Dict[str, str]]:
    """The ``chips`` layer and the SQL type of each column."""
    chips = ds.chips()
    types = {c.name: c.sql_type for c in _schema.CHIPS_COLUMNS}
    return chips, types


def _label_table(ds: ChipDataset, target: str) -> Tuple[gpd.GeoDataFrame, Dict[str, str]]:
    """
    Every label of a target with the columns of its chip. A chip column whose
    name a label column also uses gets the prefix ``chip_``.
    """
    tspec = ds.target_spec(target)
    labels = ds.target(target)
    chips = ds.chips()
    types = {c.name: c.sql_type for c in _schema.target_columns(tspec.task)}
    rename = {}
    for col in _schema.CHIPS_COLUMNS:
        if col.name == "chip_id":
            continue
        name = f"chip_{col.name}" if col.name in labels.columns else col.name
        rename[col.name] = name
        types[name] = col.sql_type
    extra = [c for c in chips.columns if c not in rename and c not in ("chip_id", "geometry")]
    for col in extra:
        rename[col] = f"chip_{col}" if col in labels.columns else col
    chip_part = pd.DataFrame(chips.drop(columns="geometry")).rename(columns=rename)
    merged = labels.merge(chip_part, on="chip_id", how="left")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=labels.crs), types


def _is_lonlat(crs: str) -> bool:
    return pyproj.CRS.from_user_input(crs).to_epsg() == 4326


def _lonlat_footprints(ds: ChipDataset, frame: pd.DataFrame) -> np.ndarray:
    """
    Footprints in longitude and latitude, split at the antimeridian: the
    stored geometries when the index CRS is EPSG:4326, otherwise computed
    from the native boxes.
    """
    if _is_lonlat(ds.spec.index_crs):
        return np.asarray(frame.geometry.values, dtype=object)
    boxes = frame[list(_BOX_COLS)].to_numpy(dtype=float)
    return np.asarray(chip_footprints(list(frame["proj_code"]), boxes, "EPSG:4326"), dtype=object)


def _lonlat_bbox(geom: Any) -> List[float]:
    """``[west, south, east, north]``; ``west > east`` when the box crosses the antimeridian."""
    parts = list(getattr(geom, "geoms", [geom]))
    bnds = np.array([part.bounds for part in parts], dtype=float).reshape(-1, 4)
    west, south, east, north = bnds[:, 0].min(), bnds[:, 1].min(), bnds[:, 2].max(), bnds[:, 3].max()
    if len(parts) > 1 and west <= -180.0 + 1e-9 and east >= 180.0 - 1e-9:
        eastern = bnds[bnds[:, 0] >= 0.0]
        western = bnds[bnds[:, 2] <= 0.0]
        if len(eastern) and len(western):
            west, east = eastern[:, 0].min(), western[:, 2].max()
    return [float(west), float(south), float(east), float(north)]


def _geojson(geom: Any) -> Dict[str, Any]:
    parts = list(getattr(geom, "geoms", [geom]))
    if len(parts) == 1:
        geom = parts[0]
    return json.loads(json.dumps(shapely.geometry.mapping(geom)))


def _day(text: str) -> datetime.date:
    return datetime.date.fromisoformat(str(text)[:10])


def _start_of(day: datetime.date) -> datetime.datetime:
    return datetime.datetime(day.year, day.month, day.day, tzinfo=datetime.timezone.utc)


def _end_of(day: datetime.date) -> datetime.datetime:
    return datetime.datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=datetime.timezone.utc)


def _iso(stamp: datetime.datetime) -> str:
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _period(start: Any, end: Any) -> Dict[str, Optional[str]]:
    """
    STAC dates of a validity period: ``start_datetime`` at the start of the
    first day, ``end_datetime`` at the end of the last day, and ``datetime``
    only when the period is a single day.
    """
    first, last = _day(start), _day(end)
    return {
        "datetime": _iso(_start_of(first)) if first == last else None,
        "start_datetime": _iso(_start_of(first)),
        "end_datetime": _iso(_end_of(last)),
    }


def _is_null(val: Any) -> bool:
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    return isinstance(val, float) and math.isnan(val)


def _plain(val: Any, sql_type: Optional[str]) -> Any:
    """A value as JSON: numpy scalars as Python ones, ``INTEGER`` values as ints."""
    if isinstance(val, np.generic):
        val = val.item()
    if sql_type == "INTEGER" and isinstance(val, float) and val.is_integer():
        return int(val)
    return val


# ---------------------------------------------------------------------------
# GeoParquet
# ---------------------------------------------------------------------------


def _require_pyarrow() -> Any:
    try:
        import pyarrow  # pylint: disable=import-outside-toplevel,import-error
    except ImportError as exc:
        rsgispy.check_optional_dep(False, "export_geoparquet", "pyarrow", "chips", error_detail=str(exc))
        raise
    return pyarrow


def _arrow_array(pa: Any, values: pd.Series, sql_type: Optional[str]) -> Any:
    """A column as an Arrow array typed by its SQL type (``DATE`` as ``date32``)."""
    if sql_type is None:
        if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
            return pa.array(values, from_pandas=True)
        sql_type = "TEXT"
    if sql_type in ("INTEGER", "REAL"):
        num = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
        mask = np.isnan(num)
        if sql_type == "INTEGER":
            return pa.array(np.where(mask, 0, num).astype("int64"), type=pa.int64(), mask=mask)
        return pa.array(num, type=pa.float64(), mask=mask)
    items = [None if _is_null(v) else str(v) for v in values]
    if sql_type == "DATE":
        return pa.array([None if v is None else _day(v) for v in items], type=pa.date32())
    return pa.array(items, type=pa.string())


def _stac_arrays(pa: Any, frame: pd.DataFrame, types: Dict[str, str], id_col: str,
                 with_dates: bool) -> Dict[str, Any]:
    """The columns of a table with STAC names."""
    out: Dict[str, Any] = {"id": _arrow_array(pa, frame[id_col], "TEXT")}
    if with_dates:
        stamp = pa.timestamp("ms", tz="UTC")
        starts = [_day(v) for v in frame["valid_start"]]
        ends = [_day(v) for v in frame["valid_end"]]
        out["datetime"] = pa.array([_start_of(s) if s == e else None for s, e in zip(starts, ends, strict=True)],
                                   type=stamp)
        out["start_datetime"] = pa.array([_start_of(s) for s in starts], type=stamp)
        out["end_datetime"] = pa.array([_end_of(e) for e in ends], type=stamp)
    out["proj:code"] = _arrow_array(pa, frame["proj_code"], "TEXT")
    boxes = frame[list(_BOX_COLS)].to_numpy(dtype="float64")
    out["proj:bbox"] = pa.array(boxes.tolist(), type=pa.list_(pa.float64()))
    shapes = frame[["height", "width"]].to_numpy(dtype="int64")
    out["proj:shape"] = pa.array(shapes.tolist(), type=pa.list_(pa.int64()))
    out["ml-aoi:split"] = _arrow_array(pa, frame["split"], "TEXT")
    mapped = {id_col, "split", "proj_code", "width", "height", *_BOX_COLS}
    if with_dates:
        mapped |= {"valid_start", "valid_end"}
    for col in frame.columns:
        if col == "geometry" or col in mapped:
            continue
        out[f"{STAC_PREFIX}{col}"] = _arrow_array(pa, frame[col], types.get(col))
    return out


def export_geoparquet(
    ds: Union[ChipDataset, PathLike],
    out_file: PathLike,
    *,
    target: Optional[str] = None,
    stac: bool = False,
    overwrite: bool = False,
) -> str:
    """
    Export the chip index as a GeoParquet file: one row per chip or, with a
    ``target``, one row per label of that target with the columns of its
    chip. Every chip and label is written, whatever its status, split or
    ``active`` flag, so the table can be filtered as needed.

    The columns keep their index names and types (``DATE`` columns as
    dates), and the geometries are in the index CRS. A chip column whose
    name a label column also uses gets the prefix ``chip_``. With
    ``stac=True`` the columns take their STAC names, as in
    `stac-geoparquet <https://github.com/stac-utils/stac-geoparquet>`__:
    ``id``; ``datetime``, ``start_datetime`` and ``end_datetime`` from the
    validity period (labels only); ``proj:code``, ``proj:bbox`` and
    ``proj:shape``; ``ml-aoi:split``; and ``rsgispy:<column>`` for the rest.
    The geometries are then in longitude and latitude (``OGC:CRS84``), split
    at the antimeridian. The file's metadata records its provenance
    (Parquet key ``rsgispy_provenance``). Needs ``pyarrow``.

    :param ds: The dataset (or its folder).
    :param out_file: The output file (``.parquet``).
    :param target: Export the labels of this target (Default = the chips).
    :param stac: Use the STAC column names (Default = ``False``).
    :param overwrite: Replace an existing file (Default = ``False``).
    :return: The path of the file.

    .. code:: python

        from rsgispy.ml.chips import export_geoparquet

        export_geoparquet("my_chips", "mangrove_labels.parquet", target="mangrove")
    """
    # pylint: disable=import-outside-toplevel
    from rsgispy.ml.vector import ChunkedVecWriter, build_provenance

    pa = _require_pyarrow()
    ds = as_dataset(ds)
    target = _target_name(ds, target)
    out_file = os.path.abspath(os.fspath(out_file))
    if os.path.normcase(out_file) == os.path.normcase(os.path.abspath(ds.index_path)):
        raise rsgispy.RSGISPyException("The output file is the chip index.")
    if target is None:
        frame, types = _chip_table(ds)
        id_col = "chip_id"
    else:
        frame, types = _label_table(ds, target)
        id_col = "label_id"
    if stac:
        arrays = _stac_arrays(pa, frame, types, id_col, with_dates=target is not None)
        geoms = _lonlat_footprints(ds, frame)
        crs = "OGC:CRS84"
    else:
        arrays = {col: _arrow_array(pa, frame[col], types.get(col))
                  for col in frame.columns if col != "geometry"}
        geoms = np.asarray(frame.geometry.values, dtype=object)
        crs = ds.spec.index_crs
    arrays["geometry"] = pa.array(list(shapely.to_wkb(geoms)) if len(geoms) else [], type=pa.binary())
    table = pa.table(arrays)
    prov = build_provenance(extra={
        "dataset_id": ds.spec.id,
        "dataset_version": ds.spec.version,
        "schema_version": ds.spec.schema_version,
        "target": target,
        "stac": bool(stac),
    })
    with ChunkedVecWriter(out_file, out_format="GeoParquet", crs=crs, geometry_type="MultiPolygon",
                          metadata=prov, overwrite=overwrite) as writer:
        if table.num_rows == 0:
            writer.write(table)
        for start in range(0, table.num_rows, _CHUNK_ROWS):
            writer.write(table.slice(start, _CHUNK_ROWS))
    return out_file


# ---------------------------------------------------------------------------
# STAC
# ---------------------------------------------------------------------------


def _is_catalogue(path: str) -> bool:
    try:
        with open(os.path.join(path, "catalog.json"), encoding="utf-8") as fp:
            return json.load(fp).get("type") == "Catalog"
    except (OSError, ValueError, AttributeError):
        return False


def _check_stac_dir(out_dir: str, overwrite: bool) -> None:
    if not os.path.exists(out_dir):
        return
    if not os.path.isdir(out_dir):
        raise rsgispy.RSGISPyException(f"'{out_dir}' exists and is not a folder.")
    if not os.listdir(out_dir):
        return
    if not overwrite:
        raise rsgispy.RSGISPyException(
            f"'{out_dir}' already exists; use overwrite=True to replace a STAC catalogue."
        )
    if not _is_catalogue(out_dir):
        raise rsgispy.RSGISPyException(
            f"'{out_dir}' is not empty and is not a STAC catalogue, so it is not replaced."
        )


def _write_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


def _href(ds: ChipDataset, path: Any, from_dir: str) -> Optional[str]:
    """A raster of the dataset as an asset href: relative to ``from_dir`` when it is local."""
    full = ds.resolve(path)
    if full is None:
        return None
    if "://" in full or full.startswith("/vsi"):
        return full
    try:
        return os.path.relpath(full, from_dir).replace(os.sep, "/")
    except ValueError:
        return pathlib.Path(full).as_uri()


def _media_type(href: str) -> Optional[str]:
    ext = os.path.splitext(href.split("?")[0])[1].lower()
    return {".tif": GEOTIFF_TYPE, ".tiff": GEOTIFF_TYPE}.get(ext)


def _nodata(val: Optional[float]) -> Any:
    if val is None:
        return None
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    return val


def _band(name: str, description: Optional[str], nodata: Optional[float], dtype: Optional[str],
          unit: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"name": name}
    if description:
        out["description"] = description
    if nodata is not None:
        out["nodata"] = _nodata(nodata)
    if dtype in _DATA_TYPES:
        out["data_type"] = dtype
    if unit:
        out["unit"] = unit
    return out


def _input_bands(ispec: InputSpec) -> List[Dict[str, Any]]:
    return [_band(b.name, b.description, b.nodata if b.nodata is not None else ispec.nodata,
                  ispec.dtype, b.unit) for b in ispec.bands]


def _label_bands(target: str, tspec: TargetSpec) -> List[Dict[str, Any]]:
    n_bands = tspec.n_outputs if tspec.task == "pixel_regression" else 1
    names = [target] if n_bands == 1 else [f"{target}_{k + 1}" for k in range(n_bands)]
    return [_band(n, None, tspec.nodata, tspec.storage_dtype, tspec.unit) for n in names]


def _label_classes(target: str, tspec: TargetSpec) -> Optional[List[Dict[str, Any]]]:
    if not tspec.is_categorical or not tspec.classes:
        return None
    return [{"name": None if tspec.is_pixel else target, "classes": [int(v) for v in tspec.class_values]}]


def _overviews(tspec: TargetSpec, rec: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """``label:overviews``: class counts (segmentation) or band statistics (pixel regression)."""
    if tspec.task == "segmentation" and rec.get("class_counts"):
        counts = json.loads(rec["class_counts"])
        return [{"counts": [{"name": str(k), "count": int(v)} for k, v in counts.items()]}]
    if tspec.task == "pixel_regression" and rec.get("value_stats"):
        bands = json.loads(rec["value_stats"])
        stats = []
        for k, band in enumerate(bands):
            for name in ("min", "max", "mean", "std"):
                if band.get(name) is not None:
                    stats.append({"name": name if len(bands) == 1 else f"{name}_{k + 1}",
                                  "value": float(band[name])})
        return [{"statistics": stats}] if stats else None
    return None


def _chip_value(tspec: TargetSpec, rec: Dict[str, Any]) -> Any:
    """The label of a chip target, as packs store it (or ``None``)."""
    values = parse_values(rec.get("values"))
    if values is not None and tspec.task != "chip_classification":
        return _chip_label(tspec, values)
    if rec.get("value") is None:
        return [] if tspec.task == "chip_multilabel" else None
    return _chip_label(tspec, [rec["value"]] if tspec.task == "chip_multilabel" else rec["value"])


def _rsgispy_fields(rec: Dict[str, Any], types: Dict[str, str], skip: Sequence[str]) -> Dict[str, Any]:
    out = {}
    for key, val in rec.items():
        if key in skip or key == "geometry" or _is_null(val):
            continue
        if key in _JSON_COLS and isinstance(val, str):
            val = json.loads(val)
        out[f"{STAC_PREFIX}{key}"] = _plain(val, types.get(key))
    return out


class _InputRows:
    """The ``chip_inputs`` rows of each chip, sorted by input, step and variant."""

    _COLS = ("input", "step", "variant", "acq_start", "acq_end", "path")

    def __init__(self, ds: ChipDataset) -> None:
        rows = ds.inputs()
        rows = rows.sort_values(["chip_id", "input", "step", "variant"], kind="stable").reset_index(drop=True)
        cids = rows["chip_id"].to_numpy()
        if len(cids):
            starts = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1]])
            ends = np.r_[starts[1:], len(cids)]
            self.ranges = {cids[s]: (int(s), int(e)) for s, e in zip(starts, ends, strict=True)}
        else:
            self.ranges = {}
        self.cols = {c: rows[c].to_numpy() for c in self._COLS}

    def of(self, chip_id: str) -> List[Dict[str, Any]]:
        start, end = self.ranges.get(chip_id, (0, 0))
        return [{c: self.cols[c][i] for c in self._COLS} for i in range(start, end)]


def _input_assets(ds: ChipDataset, rows: List[Dict[str, Any]], item_dir: str,
                  bands: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    assets = {}
    for row in rows:
        href = _href(ds, row["path"], item_dir)
        if href is None:
            continue
        key = f"{row['input']}_s{int(row['step'])}_v{int(row['variant'])}"
        asset: Dict[str, Any] = {"href": href}
        media = _media_type(href)
        if media:
            asset["type"] = media
        asset.update({"title": f"{row['input']}, step {int(row['step'])}, acquisition {int(row['variant'])}",
                      "roles": ["data"], "ml-aoi:role": "feature",
                      "start_datetime": _iso(_start_of(_day(row["acq_start"]))),
                      "end_datetime": _iso(_end_of(_day(row["acq_end"])))})
        if bands.get(row["input"]):
            asset["bands"] = bands[row["input"]]
        assets[key] = asset
    return assets


def _license(ds: ChipDataset) -> str:
    lic = ds.spec.license
    return lic if lic and _LICENSE_RE.match(lic) else "other"


def _validator(validate: bool) -> Any:
    if not validate:
        return None
    try:
        import pystac.validation  # pylint: disable=import-outside-toplevel,import-error
    except ImportError as exc:
        rsgispy.check_optional_dep(False, "export_stac(validate=True)", "pystac", "chips",
                                   error_detail=str(exc))
        raise

    def check(data: Dict[str, Any], what: str) -> None:
        try:
            pystac.validation.validate_dict(data)
        except Exception as exc:  # pylint: disable=broad-except
            raise rsgispy.RSGISPyException(f"The STAC {what} is not valid: {exc}") from exc

    return check


class _Extent:
    """The spatial and temporal extent of a collection, and its summaries."""

    def __init__(self) -> None:
        self.bounds: List[float] = [math.inf, math.inf, -math.inf, -math.inf]
        self.start: Optional[datetime.date] = None
        self.end: Optional[datetime.date] = None
        self.methods: List[str] = []
        self.splits: List[str] = []
        self.codes: List[str] = []

    def add(self, geom: Any, rec: Dict[str, Any]) -> None:
        for part in getattr(geom, "geoms", [geom]):
            west, south, east, north = part.bounds
            self.bounds = [min(self.bounds[0], west), min(self.bounds[1], south),
                           max(self.bounds[2], east), max(self.bounds[3], north)]
        first, last = _day(rec["valid_start"]), _day(rec["valid_end"])
        self.start = first if self.start is None else min(self.start, first)
        self.end = last if self.end is None else max(self.end, last)
        for method in LABEL_METHODS.get(rec.get("method"), []):
            if method not in self.methods:
                self.methods.append(method)
        if rec.get("split") and rec["split"] not in self.splits:
            self.splits.append(rec["split"])
        if rec["proj_code"] not in self.codes:
            self.codes.append(rec["proj_code"])

    def extent(self) -> Dict[str, Any]:
        bbox = self.bounds if math.isfinite(self.bounds[0]) else [-180.0, -90.0, 180.0, 90.0]
        interval = [None if self.start is None else _iso(_start_of(self.start)),
                    None if self.end is None else _iso(_end_of(self.end))]
        return {"spatial": {"bbox": [[float(v) for v in bbox]]}, "temporal": {"interval": [interval]}}


def _item(ds: ChipDataset, target: str, tspec: TargetSpec, rec: Dict[str, Any], geom: Any,
          types: Dict[str, str], coll_id: str, item_dir: str, inputs: _InputRows,
          bands: Dict[str, List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """A label item and, for chip targets, its GeoJSON label."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    props: Dict[str, Any] = _period(rec["valid_start"], rec["valid_end"])
    props["label:description"] = tspec.description or f"The '{target}' label of chip {rec['chip_id']}."
    props["label:type"] = "raster" if tspec.is_pixel else "vector"
    props["label:properties"] = None if tspec.is_pixel else [target]
    classes = _label_classes(target, tspec)
    if classes is not None:
        props["label:classes"] = classes
    props["label:tasks"] = list(LABEL_TASKS[tspec.task])
    if rec.get("method") in LABEL_METHODS:
        props["label:methods"] = list(LABEL_METHODS[rec["method"]])
    overviews = _overviews(tspec, rec)
    if overviews:
        props["label:overviews"] = overviews
    if rec.get("split") in _schema.SPLITS:
        props["ml-aoi:split"] = rec["split"]
    props["proj:code"] = rec["proj_code"]
    props["proj:bbox"] = [float(rec[c]) for c in _BOX_COLS]
    props["proj:shape"] = [int(rec["height"]), int(rec["width"])]
    props.update(_rsgispy_fields(rec, types, _ITEM_SKIP))
    geojson = _geojson(geom)
    assets: Dict[str, Dict[str, Any]] = {}
    label_doc = None
    if tspec.is_pixel:
        href = _href(ds, rec.get("label_path"), item_dir)
        if href is not None:
            assets["labels"] = {"href": href}
            if _media_type(href):
                assets["labels"]["type"] = _media_type(href)
            assets["labels"].update({"title": f"Label: {target}", "roles": ["labels"],
                                     "ml-aoi:role": "label", "bands": _label_bands(target, tspec)})
    else:
        label_doc = {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "id": rec["label_id"], "geometry": geojson,
                          "properties": {target: _chip_value(tspec, rec)}}],
        }
        assets["labels"] = {"href": f"./{LABELS_GEOJSON}", "type": GEOJSON_TYPE, "title": f"Label: {target}",
                            "roles": ["labels"], "ml-aoi:role": "label"}
    assets.update(_input_assets(ds, inputs.of(rec["chip_id"]), item_dir, bands))
    item = {
        "type": "Feature",
        "stac_version": STAC_VERSION,
        "stac_extensions": list(STAC_EXTENSIONS),
        "id": rec["label_id"],
        "geometry": geojson,
        "bbox": _lonlat_bbox(geom),
        "properties": props,
        "links": [
            {"rel": "root", "href": "../../catalog.json", "type": JSON_TYPE},
            {"rel": "parent", "href": "../collection.json", "type": JSON_TYPE},
            {"rel": "collection", "href": "../collection.json", "type": JSON_TYPE},
        ],
        "assets": assets,
        "collection": coll_id,
    }
    return item, label_doc


def _target_fields(target: str, tspec: TargetSpec) -> Dict[str, Any]:
    out: Dict[str, Any] = {f"{STAC_PREFIX}target": target, f"{STAC_PREFIX}task": tspec.task}
    if tspec.classes:
        out[f"{STAC_PREFIX}classes"] = [
            {k: v for k, v in (("value", int(c.value)), ("name", c.name), ("colour", c.colour),
                               ("description", c.description)) if v is not None}
            for c in tspec.classes
        ]
    for key in ("unit", "nodata", "ignore_value", "scale", "offset"):
        val = getattr(tspec, key)
        if val is not None:
            out[f"{STAC_PREFIX}{key}"] = _nodata(val) if key in ("nodata", "ignore_value") else val
    if tspec.n_outputs != 1:
        out[f"{STAC_PREFIX}n_outputs"] = tspec.n_outputs
    return out


def _write_collection(ds: ChipDataset, target: str, root: str, final_root: str, check: Any,
                      use_pbar: bool) -> Tuple[str, str]:
    """Write a target's collection and items; return the collection id and title."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    tspec = ds.target_spec(target)
    frame, types = _label_table(ds, target)
    geoms = _lonlat_footprints(ds, frame)
    inputs = _InputRows(ds)
    bands = {name: _input_bands(ispec) for name, ispec in ds.spec.inputs.items()}
    coll_id = f"{ds.spec.id}-{target}"
    coll_dir = os.path.join(root, target)
    os.makedirs(coll_dir)
    extent = _Extent()
    item_links = []
    pbar = rsgispy.get_tqdm()(total=len(frame), disable=not use_pbar, desc=f"STAC items ({target})")
    for start in range(0, len(frame), _CHUNK_ROWS):
        recs = frame_records(pd.DataFrame(frame.iloc[start:start + _CHUNK_ROWS].drop(columns="geometry")))
        for rec, geom in zip(recs, geoms[start:start + _CHUNK_ROWS], strict=True):
            label_id = rec["label_id"]
            item_dir = os.path.join(coll_dir, label_id)
            final_dir = os.path.join(final_root, target, label_id)
            item, label_doc = _item(ds, target, tspec, rec, geom, types, coll_id, final_dir, inputs, bands)
            if check is not None:
                check(item, f"item '{label_id}'")
            os.makedirs(item_dir)
            _write_json(os.path.join(item_dir, f"{label_id}.json"), item)
            if label_doc is not None:
                _write_json(os.path.join(item_dir, LABELS_GEOJSON), label_doc)
            item_links.append({"rel": "item", "href": f"./{label_id}/{label_id}.json", "type": GEOJSON_TYPE})
            extent.add(geom, rec)
            pbar.update(1)
    pbar.close()
    summaries: Dict[str, Any] = {
        "label:type": ["raster" if tspec.is_pixel else "vector"],
        "label:tasks": list(LABEL_TASKS[tspec.task]),
    }
    if extent.methods:
        summaries["label:methods"] = extent.methods
    classes = _label_classes(target, tspec)
    if classes is not None:
        summaries["label:classes"] = classes
    if extent.splits:
        summaries["ml-aoi:split"] = [s for s in _schema.SPLITS if s in extent.splits]
    if extent.codes:
        summaries["proj:code"] = sorted(extent.codes)
    title = f"{ds.spec.title or ds.spec.id}: {target}"
    coll: Dict[str, Any] = {
        "type": "Collection",
        "stac_version": STAC_VERSION,
        "stac_extensions": [LABEL_EXTENSION, ML_AOI_EXTENSION, PROJECTION_EXTENSION],
        "id": coll_id,
        "title": title,
        "description": tspec.description or f"Labels of the target '{target}' ({tspec.task}) "
                                            f"of the chip dataset '{ds.spec.id}'.",
        "license": _license(ds),
    }
    if ds.spec.keywords:
        coll["keywords"] = list(ds.spec.keywords)
    if ds.spec.providers:
        coll["providers"] = list(ds.spec.providers)
    coll.update({
        "extent": extent.extent(),
        "summaries": summaries,
        "links": [{"rel": "root", "href": "../catalog.json", "type": JSON_TYPE},
                  {"rel": "parent", "href": "../catalog.json", "type": JSON_TYPE}] + item_links,
    })
    coll.update(_target_fields(target, tspec))
    if check is not None:
        check(coll, f"collection '{coll_id}'")
    _write_json(os.path.join(coll_dir, "collection.json"), coll)
    return coll_id, title


def export_stac(
    ds: Union[ChipDataset, PathLike],
    out_dir: PathLike,
    *,
    target: Optional[str] = None,
    validate: bool = False,
    overwrite: bool = False,
    use_pbar: bool = True,
) -> str:
    """
    Export the labels as a static, self-contained STAC catalogue (STAC
    1.1.0): ``catalog.json`` for the dataset, a collection for each target
    (``<target>/collection.json``) and an item for each label
    (``<target>/<label_id>/<label_id>.json``). Every label is exported,
    whatever its status; its status and the other index columns are kept as
    ``rsgispy:<column>`` fields.

    Each item uses the label, ml-aoi and projection extensions:

    * the validity period gives ``start_datetime`` (the start of the first
      day, UTC) and ``end_datetime`` (the end of the last day), and also
      ``datetime`` when the period is a single day (otherwise it is null);
    * the label is the ``labels`` asset: the label raster (``label:type``
      ``raster``) for pixel targets, or a ``labels.geojson`` file holding the
      chip's footprint and its value (``label:type`` ``vector``) for chip
      targets;
    * each input acquisition of the chip is an asset (role ``data``,
      ``ml-aoi:role`` ``feature``) with its acquisition dates and bands;
    * ``label:tasks``, ``label:methods``, ``label:classes`` and
      ``label:overviews`` (class counts or band statistics), ``ml-aoi:split``
      and ``proj:code``, ``proj:bbox`` and ``proj:shape``.

    Links and the hrefs of local rasters are relative, so the catalogue and
    the dataset folder can be moved together. The catalogue is written to a
    temporary folder and moved into place when it is complete.

    :param ds: The dataset (or its folder).
    :param out_dir: The output folder.
    :param target: Export only this target (Default = every target).
    :param validate: Validate every object with ``pystac`` before it is
                     written. The extension schemas that ``pystac`` does not
                     ship (ml-aoi) are fetched from the web
                     (Default = ``False``).
    :param overwrite: Replace an existing STAC catalogue (Default = ``False``).
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The path of ``catalog.json``.

    .. code:: python

        from rsgispy.ml.chips import export_stac

        export_stac("my_chips", "my_chips/exports/stac", target="mangrove")
    """
    # pylint: disable=too-many-arguments
    ds = as_dataset(ds)
    target = _target_name(ds, target)
    if not ds.spec.targets:
        raise rsgispy.RSGISPyException("The dataset has no targets, so there are no labels to export.")
    targets = [target] if target is not None else list(ds.spec.targets)
    check = _validator(validate)
    out_dir = os.path.abspath(os.fspath(out_dir))
    _check_stac_dir(out_dir, overwrite)
    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    tmp_dir = os.path.join(parent, f".{os.path.basename(out_dir)}.tmp-{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp_dir)
    try:
        children = []
        for name in targets:
            _, title = _write_collection(ds, name, tmp_dir, out_dir, check, use_pbar)
            children.append({"rel": "child", "href": f"./{name}/collection.json", "type": JSON_TYPE,
                             "title": title})
        catalog = {
            "type": "Catalog",
            "stac_version": STAC_VERSION,
            "id": ds.spec.id,
            "title": ds.spec.title or ds.spec.id,
            "description": ds.spec.description or f"The rsgispy chip dataset '{ds.spec.id}'.",
            "links": [{"rel": "root", "href": "./catalog.json", "type": JSON_TYPE}] + children,
            f"{STAC_PREFIX}dataset_version": ds.spec.version,
            f"{STAC_PREFIX}schema_version": ds.spec.schema_version,
        }
        if check is not None:
            check(catalog, "catalogue")
        _write_json(os.path.join(tmp_dir, "catalog.json"), catalog)
        _swap_in(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return os.path.join(out_dir, "catalog.json")
