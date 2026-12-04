# pylint: disable=too-many-lines
"""
Attaching imagery to chips (:func:`assign_input_sources`) and extracting input
chips (:func:`extract_input_chips`); extracting labels from existing products
(:func:`extract_auto_labels`) and importing labels (:func:`import_labels`);
and writing the index records of parallel or HPC runs
(:func:`write_chip_records`, :func:`collect_chip_records`).

Functions that do work per chip take ``chip_ids`` and ``write_index``. With
``write_index=False`` they write the chip files and return a DataFrame of
index records without changing the index. Workers save these with
:func:`write_chip_records`, and :func:`collect_chip_records` writes them all
in one transaction. With ``n_jobs`` > 1, worker processes compute and the
calling process writes, so the result does not depend on ``n_jobs``.
"""

import glob
import json
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry import Polygon

import rsgispy
from rsgispy.ml.chips import _gpkg, _hash, _raster, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.labels import (
    AUTO_CHIP_METHODS,
    chip_label_sha256,
    chip_value_columns,
    frame_records,
    pixel_label_stats,
    reduce_pixels,
    review_time,
)
from rsgispy.ml.chips.pairing import acq_matches
from rsgispy.ml.chips.spec import AutoSource, DatasetSpec, TargetSpec, check_date

__all__ = [
    "assign_input_sources",
    "extract_input_chips",
    "extract_auto_labels",
    "import_labels",
    "write_chip_records",
    "collect_chip_records",
]

RECORD_COLS = ("layer", "op", "set_cols")
"""Columns of an index record that say where and how it is written."""

_INPUT_KEYS = ["chip_id", "input", "step", "variant"]
_INPUT_SET = ["path", "resampled", "valid_frac", "cloud_frac", "data_sha256"]
_SOURCE_KEYS = {"path", "acq_start", "acq_end", "source_id", "source_version", "step", "variant"}
_DATE_TAGS = (
    ("acq_start", "acq_end"),
    ("start_datetime", "end_datetime"),
    ("datetime", "datetime"),
    ("acquisition_date", "acquisition_date"),
)
_SQL_CHUNK = 500
_MIN_SHARED_AREA = 1e-6
"""Share of a chip a source must cover to be attached (excludes sources that only touch it)."""

SourceItem = Union[str, "os.PathLike[str]", Mapping[str, Any]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _isnull(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _is_uri(path: str) -> bool:
    return "://" in path or path.startswith("/vsi")


def _user_path(path: Any) -> str:
    """A path given by the user: local paths are made absolute (from the working folder)."""
    path = os.fspath(path)
    return path if _is_uri(path) else os.path.abspath(path)


def _read_where_in(con, table: str, col: str, values: Sequence[Any], *,
                   columns: Optional[Sequence[str]] = None, geometry: bool = False,
                   extra_where: str = "", extra_params: Sequence[Any] = ()) -> pd.DataFrame:
    """Read the rows of a table whose ``col`` is one of ``values`` (in chunks)."""
    vals = list(dict.fromkeys(values))
    frames = []
    for start in range(0, max(len(vals), 1), _SQL_CHUNK):
        chunk = vals[start:start + _SQL_CHUNK]
        if not chunk and frames:
            break
        where = f"{_schema.quote_ident(col)} IN ({','.join('?' for _ in chunk)})" if chunk else "0"
        if extra_where:
            where = f"({where}) AND ({extra_where})"
        frames.append(_gpkg.read_table(con, table, columns=columns, where=where,
                                       params=list(chunk) + list(extra_params), geometry=geometry))
    if len(frames) == 1:
        return frames[0]
    out = pd.concat(frames, ignore_index=True)
    if geometry and frames and hasattr(frames[0], "crs"):
        import geopandas as gpd  # pylint: disable=import-outside-toplevel

        out = gpd.GeoDataFrame(out, geometry="geometry", crs=frames[0].crs)
    return out


def select_chip_frame(ds: ChipDataset, chip_ids: Optional[Sequence[str]] = None, *,
                      geometry: bool = False) -> pd.DataFrame:
    """
    The chips to work on: ``chip_ids`` in the order given (all must exist),
    or every active chip in index order.
    """
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        if chip_ids is None:
            return _gpkg.read_table(con, _schema.CHIPS_LAYER, where="active = 1", geometry=geometry)
        wanted = list(dict.fromkeys(str(c) for c in chip_ids))
        df = _read_where_in(con, _schema.CHIPS_LAYER, "chip_id", wanted, geometry=geometry)
    missing = sorted(set(wanted) - set(df["chip_id"]))
    if missing:
        raise rsgispy.RSGISPyException(
            f"{len(missing)} chip id(s) are not in the index, e.g. '{missing[0]}'."
        )
    pos = {cid: i for i, cid in enumerate(wanted)}
    df = df.iloc[np.argsort([pos[c] for c in df["chip_id"]], kind="stable")]
    return df.reset_index(drop=True)


def chip_box(chip: Any) -> _raster.Box:
    """``(xmin, ymin, xmax, ymax)`` of a chip row."""
    return (float(chip.proj_xmin), float(chip.proj_ymin), float(chip.proj_xmax), float(chip.proj_ymax))


def _n_workers(n_jobs: int) -> int:
    n_jobs = int(n_jobs)
    if n_jobs == -1:
        return os.cpu_count() or 1
    if n_jobs < 1:
        raise rsgispy.RSGISPyException("n_jobs must be at least 1 (or -1 for all cores).")
    return n_jobs


def _run_batches(worker: Callable, common: Dict[str, Any], tasks: List[Dict[str, Any]],
                 n_jobs: int, use_pbar: bool) -> List[Optional[Dict[str, Any]]]:
    """Run ``worker((common, batch))`` over batches of tasks; results in task order."""
    n_workers = _n_workers(n_jobs)
    if not tasks:
        return []
    size = max(1, min(64, math.ceil(len(tasks) / (n_workers * 4))))
    batches = [(common, tasks[i:i + size]) for i in range(0, len(tasks), size)]
    out: List[Optional[Dict[str, Any]]] = []
    pbar = rsgispy.get_tqdm()(total=len(tasks), disable=not use_pbar)
    try:
        if n_workers == 1:
            for batch in batches:
                out.extend(worker(batch))
                pbar.update(len(batch[1]))
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                for batch, res in zip(batches, executor.map(worker, batches), strict=True):
                    out.extend(res)
                    pbar.update(len(batch[1]))
    finally:
        pbar.close()
    return out


def _worker_dataset(common: Mapping[str, Any]) -> ChipDataset:
    return ChipDataset(common["dataset_dir"],
                       DatasetSpec.from_dict(common["spec"], check_version=False))


def _records_frame(records: Sequence[Optional[Mapping[str, Any]]], columns: Sequence[str]
                   ) -> pd.DataFrame:
    rows = [r for r in records if r is not None]
    cols = list(columns)
    for rec in rows:
        for key in rec:
            if key not in cols:
                cols.append(key)
    return pd.DataFrame(rows, columns=cols)


def _file_tags(ds: ChipDataset, chip_id: str, **extra: Any) -> Dict[str, Any]:
    tags = {_schema.TAG_DATASET_ID: ds.spec.id, _schema.TAG_CHIP_ID: chip_id}
    tags.update(extra)
    return tags


# ---------------------------------------------------------------------------
# Writing records
# ---------------------------------------------------------------------------


def _record_layers(ds: ChipDataset) -> Set[str]:
    return {_schema.CHIP_INPUTS_TABLE} | {_schema.target_layer(t) for t in ds.spec.targets}


def update_chip_valid_frac(con, spec: DatasetSpec, chip_ids: Sequence[str]) -> None:
    """
    Recompute ``chips.valid_frac`` from ``chip_inputs``: for each required
    input, the best complete variant (a multi-step variant counts its worst
    step); the chip's value is the lowest over the required inputs, or NULL
    when a required input has no variant with a known ``valid_frac``.
    """
    req = spec.required_inputs
    if not req or not chip_ids:
        return
    rows = _read_where_in(con, _schema.CHIP_INPUTS_TABLE, "chip_id", chip_ids,
                          columns=["chip_id", "input", "step", "variant", "valid_frac"])
    rows = rows[rows["input"].isin(req)]
    best: Dict[Tuple[str, str], float] = {}
    for (chip_id, name, _variant), grp in rows.groupby(["chip_id", "input", "variant"]):
        steps = set(int(s) for s in grp["step"])
        if steps != set(range(spec.inputs[name].n_steps)) or grp["valid_frac"].isna().any():
            continue
        frac = float(grp["valid_frac"].min())
        key = (chip_id, name)
        best[key] = max(best.get(key, frac), frac)
    updates = []
    for chip_id in dict.fromkeys(chip_ids):
        fracs = [best.get((chip_id, name)) for name in req]
        updates.append({"chip_id": chip_id,
                        "valid_frac": None if any(f is None for f in fracs) else min(fracs)})
    _gpkg.update_rows(con, _schema.CHIPS_LAYER, "chip_id", updates)


def _insert_label_records(con, layer: str, rows: List[Dict[str, Any]]) -> None:
    cols = _gpkg.table_columns(con, layer)
    ids = [r.get("label_id") for r in rows]
    if any(_isnull(i) for i in ids):
        raise rsgispy.RSGISPyException(f"An insert record for '{layer}' has no label_id.")
    if len(set(ids)) != len(ids):
        raise rsgispy.RSGISPyException(f"The records insert the same label id twice into '{layer}'.")
    taken = _read_where_in(con, layer, "label_id", ids, columns=["label_id"])
    if len(taken):
        raise rsgispy.RSGISPyException(
            f"Label id '{taken['label_id'].iloc[0]}' already exists in '{layer}': the records "
            "were made from an index that has changed since. Collect the records of one run "
            "before starting another run for the same chips and target."
        )
    chips = _read_where_in(con, _schema.CHIPS_LAYER, "chip_id", [r["chip_id"] for r in rows],
                           columns=["chip_id"], geometry=True)
    geom_of = dict(zip(chips["chip_id"], chips.geometry, strict=True))
    missing = [r["chip_id"] for r in rows if r["chip_id"] not in geom_of]
    if missing:
        raise rsgispy.RSGISPyException(f"Chip '{missing[0]}' of a label record does not exist.")
    clean = [{k: v for k, v in r.items() if k in cols and k not in (_schema.FID_COL, _schema.GEOM_COL)
              and not _isnull(v)} for r in rows]
    _gpkg.insert_rows(con, layer, clean, geoms=[geom_of[r["chip_id"]] for r in rows])


def apply_records(con, ds: ChipDataset, records: pd.DataFrame) -> int:
    """
    Write index records inside the caller's transaction (see
    :func:`collect_chip_records`). Returns the number of records written.
    """
    if records is None or len(records) == 0:
        return 0
    for col in ("layer", "op"):
        if col not in records.columns:
            raise rsgispy.RSGISPyException(f"Index records need a '{col}' column.")
    layers = _record_layers(ds)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in frame_records(records):
        layer, op = rec.get("layer"), rec.get("op")
        if layer not in layers:
            raise rsgispy.RSGISPyException(f"Records for an unknown layer '{layer}'.")
        if op not in ("insert", "update"):
            raise rsgispy.RSGISPyException(f"Unknown record op '{op}' (insert or update).")
        groups.setdefault((layer, op), []).append(rec)
    touched: List[str] = []
    n_done = 0
    for (layer, op), rows in groups.items():
        cols = _gpkg.table_columns(con, layer)
        if op == "insert":
            if layer == _schema.CHIP_INPUTS_TABLE:
                clean = [{k: v for k, v in r.items() if k in cols and k != _schema.FID_COL
                          and not _isnull(v)} for r in rows]
                _gpkg.insert_rows(con, layer, clean)
                touched += [r["chip_id"] for r in rows]
            else:
                _insert_label_records(con, layer, rows)
            n_done += len(rows)
            continue
        keys = _INPUT_KEYS if layer == _schema.CHIP_INPUTS_TABLE else ["label_id"]
        for rec in rows:
            set_cols = [c for c in str(rec.get("set_cols") or "").split(",") if c]
            unknown = [c for c in set_cols + keys if c not in cols]
            if unknown:
                raise rsgispy.RSGISPyException(f"'{layer}' has no column '{unknown[0]}'.")
            upd = {k: rec.get(k) for k in keys + set_cols}
            if _gpkg.update_rows(con, layer, keys, [upd]) != 1:
                raise rsgispy.RSGISPyException(
                    f"No row of '{layer}' matches the record "
                    + ", ".join(f"{k}={rec.get(k)!r}" for k in keys) + "."
                )
            if layer == _schema.CHIP_INPUTS_TABLE:
                touched.append(rec["chip_id"])
            n_done += 1
    if touched:
        update_chip_valid_frac(con, ds.spec, list(dict.fromkeys(touched)))
    return n_done


def _write_records(ds: ChipDataset, records: pd.DataFrame) -> int:
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        return apply_records(con, ds, records)


def _require_pyarrow(feature: str) -> None:
    try:
        import pyarrow  # pylint: disable=import-outside-toplevel,import-error,unused-import  # noqa: F401
    except ImportError as exc:
        rsgispy.check_optional_dep(False, feature, "pyarrow", "chips", error_detail=str(exc))


def _json_default(val: Any) -> Any:
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return None if np.isnan(val) else float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    raise TypeError(f"{type(val).__name__} is not JSON serialisable")


def write_chip_records(records: pd.DataFrame, out_file: PathLike) -> str:
    """
    Save the index records returned with ``write_index=False``, for
    :func:`collect_chip_records`. A ``.json`` file keeps every value exactly;
    a ``.parquet`` file needs pyarrow.

    :param records: The records.
    :param out_file: Output file (``.json`` or ``.parquet``).
    :return: The output file.

    .. code:: python

        from rsgispy.ml.chips import extract_input_chips, write_chip_records

        recs = extract_input_chips("my_chips", "s2", chip_ids=batch_ids, write_index=False)
        write_chip_records(recs, f"records/s2_{job_id}.json")
    """
    out_file = os.fspath(out_file)
    ext = os.path.splitext(out_file)[1].lower()
    out_dir = os.path.dirname(out_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if ext == ".parquet":
        _require_pyarrow("write_chip_records")
        records.to_parquet(out_file, index=False)
    elif ext == ".json":
        tmp = f"{out_file}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(frame_records(records), fp, default=_json_default, allow_nan=False)
        os.replace(tmp, out_file)
    else:
        raise rsgispy.RSGISPyException(f"Records are saved as .json or .parquet, not '{ext}'.")
    return out_file


def read_chip_records(record_file: PathLike) -> pd.DataFrame:
    """Read a records file written by :func:`write_chip_records`."""
    record_file = os.fspath(record_file)
    ext = os.path.splitext(record_file)[1].lower()
    if ext == ".parquet":
        _require_pyarrow("collect_chip_records")
        return pd.read_parquet(record_file)
    if ext == ".json":
        with open(record_file, encoding="utf-8") as fp:
            return pd.DataFrame(json.load(fp))
    raise rsgispy.RSGISPyException(f"'{record_file}' is not a .json or .parquet records file.")


def collect_chip_records(ds: Union[ChipDataset, PathLike],
                         record_files: Union[PathLike, Sequence[PathLike]]) -> int:
    """
    Write the index records saved by parallel or HPC jobs into the chip index,
    all in one transaction: nothing is written if a record cannot be applied.

    :param ds: The dataset (or its folder).
    :param record_files: Record files (``.json`` or ``.parquet``), or a glob
                         pattern such as ``"records/*.json"``.
    :return: The number of records written.

    .. code:: python

        from rsgispy.ml.chips import collect_chip_records

        n = collect_chip_records("my_chips", "records/*.json")
    """
    ds = as_dataset(ds)
    ds.require_writable()
    if isinstance(record_files, (str, os.PathLike)):
        pattern = os.fspath(record_files)
        files = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
    else:
        files = [os.fspath(f) for f in record_files]
    frames = [read_chip_records(f) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return 0
    return _write_records(ds, pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------------------
# Assigning sources
# ---------------------------------------------------------------------------


def _source_item(item: SourceItem, step: int) -> Dict[str, Any]:
    if isinstance(item, (str, os.PathLike)):
        out: Dict[str, Any] = {"path": os.fspath(item)}
    elif isinstance(item, Mapping):
        out = dict(item)
        if "path" not in out:
            raise rsgispy.RSGISPyException(f"Source {item!r} has no 'path'.")
        unknown = set(out) - _SOURCE_KEYS
        if unknown:
            raise rsgispy.RSGISPyException(
                f"Unknown source key(s) {sorted(unknown)} (allowed: {sorted(_SOURCE_KEYS)})."
            )
        out["path"] = os.fspath(out["path"])
    else:
        raise rsgispy.RSGISPyException(f"A source must be a path or a dict, not {type(item).__name__}.")
    out.setdefault("step", step)
    return out


def _date_pair(val: Any, where: str) -> Tuple[str, str]:
    if isinstance(val, (list, tuple)):
        if len(val) != 2:
            raise rsgispy.RSGISPyException(f"{where}: give (start, end) or a single date.")
        start, end = str(val[0])[:10], str(val[1])[:10]
    else:
        start = end = str(val)[:10]
    start = check_date(start, where)
    end = check_date(end, where)
    if end < start:
        raise rsgispy.RSGISPyException(f"{where}: the end {end} is before the start {start}.")
    return start, end


def _tag_dates(tags: Mapping[str, str]) -> Optional[Tuple[str, str]]:
    lower = {str(k).lower(): v for k, v in tags.items()}
    for start_key, end_key in _DATE_TAGS:
        if start_key in lower and end_key in lower:
            return str(lower[start_key])[:10], str(lower[end_key])[:10]
    return None


def _source_dates(item: Mapping[str, Any], dates: Any, src_tags: Optional[Mapping[str, str]]
                  ) -> Tuple[str, str]:
    where = f"source '{item['path']}'"
    if not _isnull(item.get("acq_start")):
        end = item.get("acq_end")
        return _date_pair((item["acq_start"], item["acq_start"] if _isnull(end) else end), where)
    if dates is not None:
        if isinstance(dates, Mapping):
            val = dates.get(item["path"], dates.get(_user_path(item["path"])))
            if val is not None:
                return _date_pair(val, where)
        else:
            return _date_pair(dates, where)
    found = _tag_dates(src_tags or {})
    if found is not None:
        return _date_pair(found, where)
    raise rsgispy.RSGISPyException(
        f"No acquisition dates for {where}: give them with dates=, in the source dict "
        "('acq_start', 'acq_end') or as raster tags (e.g. start_datetime and end_datetime)."
    )


def _raster_footprint(src, dst_crs: str) -> Polygon:
    left, bottom, right, top = src.bounds
    n_pts = 21
    xs = np.concatenate([np.linspace(left, right, n_pts), np.full(n_pts, right),
                         np.linspace(right, left, n_pts), np.full(n_pts, left)])
    ys = np.concatenate([np.full(n_pts, top), np.linspace(top, bottom, n_pts),
                         np.full(n_pts, bottom), np.linspace(bottom, top, n_pts)])
    trans = pyproj.Transformer.from_crs(src.crs, dst_crs, always_xy=True)
    tx, ty = trans.transform(xs, ys)
    poly = Polygon(np.column_stack([tx, ty]))
    return poly if poly.is_valid else poly.buffer(0)


def _matching_label_periods(ds: ChipDataset, target: str, chip_ids: Sequence[str]
                            ) -> Dict[str, List[Tuple[str, str]]]:
    ds.target_spec(target)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_where_in(con, _schema.target_layer(target), "chip_id", chip_ids,
                                columns=["chip_id", "valid_start", "valid_end"])
    out: Dict[str, List[Tuple[str, str]]] = {}
    for row in labels.itertuples(index=False):
        out.setdefault(row.chip_id, []).append((row.valid_start, row.valid_end))
    return out


def assign_input_sources(
    ds: Union[ChipDataset, PathLike],
    input_name: str,
    sources: Union[SourceItem, Sequence[SourceItem], Callable[[pd.Series], Sequence[SourceItem]]],
    *,
    step: int = 0,
    dates: Any = None,
    match_target: Optional[str] = None,
    chip_ids: Optional[Sequence[str]] = None,
) -> int:
    """
    Attach imagery to chips: add ``chip_inputs`` rows that point to the
    scenes, mosaics or composites to read. The chips stay virtual (the
    sources are read when needed) until :func:`extract_input_chips` writes
    chip files. Each source attached to a chip becomes a new *variant* of the
    input for that chip, numbered in order of acquisition date; a source
    already attached to a chip is not added again.

    Acquisition dates are required. They are taken, in this order, from the
    source dicts (``acq_start``, ``acq_end``), from ``dates``, or from the
    raster's tags (``acq_start``/``acq_end``,
    ``start_datetime``/``end_datetime``, ``datetime`` or
    ``acquisition_date``).

    :param ds: The dataset (or its folder).
    :param input_name: The input.
    :param sources: The sources: a raster path (a mosaic covering the
                    chips), a list of raster paths (scenes: each chip gets
                    the sources whose footprint intersects it), dicts with a
                    ``path`` and optional ``acq_start``, ``acq_end``,
                    ``source_id``, ``source_version``, ``step`` and
                    ``variant``, or a function given each chip (a row of the
                    ``chips`` layer) that returns the chip's sources.
    :param step: Time step the sources are for (Default = 0).
    :param dates: Acquisition dates when the sources do not give them: a
                  date, a ``(start, end)`` pair, or a dict from source path to
                  either.
    :param match_target: Only attach a source to a chip if its acquisition
                         range matches the validity period of one of the
                         chip's labels of this target (with the target's
                         ``max_time_gap``).
    :param chip_ids: The chips (Default = all active chips).
    :return: The number of ``chip_inputs`` rows added.

    .. code:: python

        from rsgispy.ml.chips import assign_input_sources

        # Annual ALOS PALSAR mosaics: each year becomes a variant.
        n = assign_input_sources("my_chips", "palsar", [
            {"path": "/data/palsar/palsar_2007.vrt", "acq_start": "2007-06-01", "acq_end": "2007-10-31"},
            {"path": "/data/palsar/palsar_2008.vrt", "acq_start": "2008-06-01", "acq_end": "2008-10-31"},
        ])
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    ds = as_dataset(ds)
    ds.require_writable()
    ispec = ds.input_spec(input_name)
    step = int(step)
    if not 0 <= step < ispec.n_steps:
        raise rsgispy.RSGISPyException(f"Step {step} is out of range for input '{input_name}'.")
    chips = select_chip_frame(ds, chip_ids, geometry=True)
    if chips.empty:
        return 0
    pairs: List[Tuple[str, Dict[str, Any]]] = []
    tags_of: Dict[str, Optional[Mapping[str, str]]] = {}
    with _raster.RasterCache() as cache:
        if callable(sources):
            for idx in range(len(chips)):
                chip = chips.iloc[idx]
                for item in sources(chip) or []:
                    pairs.append((chip["chip_id"], _source_item(item, step)))
        else:
            if isinstance(sources, (str, os.PathLike, Mapping)):
                items = [_source_item(sources, step)]
            else:
                items = [_source_item(s, step) for s in sources]
            footprints = []
            for item in items:
                full = _user_path(item["path"])
                src = cache.get(full)
                footprints.append(_raster_footprint(src, ds.spec.index_crs))
                tags_of[full] = src.tags()
            tree = shapely.STRtree(footprints)
            chip_geoms = chips.geometry.values
            chip_idx, src_idx = tree.query(chip_geoms, predicate="intersects")
            for ci, si in sorted(zip(chip_idx.tolist(), src_idx.tolist(), strict=True)):
                # sources that only touch the chip's edge are not attached
                shared = shapely.intersection(footprints[si], chip_geoms[ci]).area
                if shared > _MIN_SHARED_AREA * chip_geoms[ci].area:
                    pairs.append((chips["chip_id"].iloc[ci], items[si]))
        for _, item in pairs:
            full = _user_path(item["path"])
            if _isnull(item.get("acq_start")) and full not in tags_of:
                if isinstance(dates, Mapping) and (item["path"] in dates or full in dates):
                    tags_of[full] = None
                elif dates is not None and not isinstance(dates, Mapping):
                    tags_of[full] = None
                else:
                    tags_of[full] = cache.get(full).tags()
    rows: List[Dict[str, Any]] = []
    for chip_id, item in pairs:
        full = _user_path(item["path"])
        acq_start, acq_end = _source_dates(item, dates, tags_of.get(full))
        item_step = int(item["step"])
        if not 0 <= item_step < ispec.n_steps:
            raise rsgispy.RSGISPyException(f"Step {item_step} is out of range for input '{input_name}'.")
        stored = full if _is_uri(full) else ds.relpath(full)
        rows.append({
            "chip_id": chip_id, "input": input_name, "step": item_step,
            "variant": None if _isnull(item.get("variant")) else int(item["variant"]),
            "acq_start": acq_start, "acq_end": acq_end, "path": stored, "source_path": stored,
            "source_id": None if _isnull(item.get("source_id")) else str(item["source_id"]),
            "source_version": None if _isnull(item.get("source_version")) else str(item["source_version"]),
        })
    if match_target is not None:
        tspec = ds.target_spec(match_target)
        periods = _matching_label_periods(ds, match_target, list(chips["chip_id"]))
        rows = [r for r in rows if any(
            acq_matches(vs, ve, r["acq_start"], r["acq_end"], tspec.max_time_gap)
            for vs, ve in periods.get(r["chip_id"], [])
        )]
    if not rows:
        return 0
    existing = ds.inputs(input_name, chip_ids=list(dict.fromkeys(r["chip_id"] for r in rows)))
    seen: Set[Tuple[str, int, str, str, str]] = set()
    used: Dict[Tuple[str, int], Set[int]] = {}
    for row in existing.itertuples(index=False):
        seen.add((row.chip_id, int(row.step), row.source_path, row.acq_start, row.acq_end))
        used.setdefault((row.chip_id, int(row.step)), set()).add(int(row.variant))
    new_rows: List[Dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: (r["chip_id"], r["step"], r["acq_start"], r["acq_end"],
                                           r["source_path"])):
        key = (row["chip_id"], row["step"], row["source_path"], row["acq_start"], row["acq_end"])
        if key in seen:
            continue
        seen.add(key)
        taken = used.setdefault((row["chip_id"], row["step"]), set())
        if row["variant"] is None:
            row["variant"] = max(taken) + 1 if taken else 0
        elif row["variant"] in taken:
            raise rsgispy.RSGISPyException(
                f"Variant {row['variant']} of input '{input_name}' step {row['step']} already "
                f"exists for chip '{row['chip_id']}'."
            )
        taken.add(row["variant"])
        new_rows.append(row)
    if new_rows:
        order = {cid: i for i, cid in enumerate(chips["chip_id"])}
        new_rows.sort(key=lambda r: (order[r["chip_id"]], r["step"], r["variant"]))
        with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
            _gpkg.insert_rows(con, _schema.CHIP_INPUTS_TABLE, new_rows)
    return len(new_rows)


# ---------------------------------------------------------------------------
# Extracting input chips
# ---------------------------------------------------------------------------

INPUT_RECORD_COLUMNS = list(RECORD_COLS) + _INPUT_KEYS + _INPUT_SET


def read_input_box(ds: ChipDataset, input_name: str, path: str, crs: str, box: _raster.Box,
                   cache: _raster.RasterCache) -> Tuple[np.ndarray, bool, Optional[float]]:
    """Read all the bands of an input (data and quality bands) on a chip's box."""
    ispec = ds.spec.inputs[input_name]
    full = ds.resolve(path)
    src = cache.get(full)
    if src.count != len(ispec.bands):
        raise rsgispy.RSGISPyException(
            f"'{path}' has {src.count} band(s), but input '{input_name}' has {len(ispec.bands)} "
            f"({', '.join(ispec.band_names)}). Use a VRT to select or order the bands."
        )
    return _raster.read_box(src, crs, box, ds.spec.input_res(input_name),
                            resampling=ispec.resampling, dst_nodata=ispec.nodata,
                            dtype=ispec.dtype, src_epsg=cache.epsg(full, src))


def _extract_input_one(ds: ChipDataset, task: Mapping[str, Any], materialise: bool,
                       creation_opts: Optional[Mapping[str, Any]],
                       cache: _raster.RasterCache) -> Dict[str, Any]:
    name = task["input"]
    ispec = ds.spec.inputs[name]
    box = tuple(task["box"])
    arr, resampled, nodata = read_input_box(ds, name, task["source_path"], task["proj_code"],
                                            box, cache)
    valid, cloud_frac = _raster.input_valid_mask(arr, ispec, nodata)
    rec: Dict[str, Any] = {
        "layer": _schema.CHIP_INPUTS_TABLE, "op": "update", "set_cols": ",".join(_INPUT_SET),
        "chip_id": task["chip_id"], "input": name, "step": int(task["step"]),
        "variant": int(task["variant"]), "path": task["source_path"], "resampled": int(resampled),
        "valid_frac": float(valid.mean()), "cloud_frac": cloud_frac,
        "data_sha256": _hash.array_sha256(arr[ispec.data_band_idxs]),
    }
    if materialise:
        rel = _schema.input_chip_relpath(name, task["chip_id"], task["step"], task["variant"])
        tags = _file_tags(ds, task["chip_id"], **{
            _schema.TAG_INPUT: name, _schema.TAG_STEP: int(task["step"]),
            _schema.TAG_VARIANT: int(task["variant"])})
        _raster.write_chip(ds.resolve(rel), arr, task["proj_code"],
                           _raster.box_transform(box, ds.spec.input_res(name)), nodata=nodata,
                           band_names=ispec.band_names, tags=tags, creation_opts=creation_opts)
        rec["path"] = rel
    return rec


def _input_worker(batch: Tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]
                  ) -> List[Dict[str, Any]]:
    common, tasks = batch
    ds = _worker_dataset(common)
    with _raster.RasterCache() as cache:
        return [_extract_input_one(ds, task, common["materialise"], common["creation_opts"], cache)
                for task in tasks]


def extract_input_chips(
    ds: Union[ChipDataset, PathLike],
    input_name: Optional[str] = None,
    *,
    chip_ids: Optional[Sequence[str]] = None,
    materialise: bool = True,
    overwrite: bool = False,
    n_jobs: int = 1,
    write_index: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
    use_pbar: bool = True,
) -> pd.DataFrame:
    """
    Read each chip's box from its sources and record ``valid_frac``,
    ``cloud_frac``, ``resampled`` and the content hash ``data_sha256``.

    With ``materialise=True`` each chip is written to
    ``inputs/<input>/<chip_id>_s<step>_v<variant>.tif`` and ``path`` points
    to it. With ``materialise=False`` the chips stay virtual (``path`` is the
    source) and only the statistics are recorded. A source on the chip's grid
    (same CRS and pixel size, aligned) is copied unchanged; any other source
    is warped onto the chip's grid with the input's ``resampling``. A
    materialised chip reads back to exactly the array read from its source.

    :param ds: The dataset (or its folder).
    :param input_name: The input (Default = every input).
    :param chip_ids: The chips (Default = all active chips).
    :param materialise: Write chip files (Default = ``True``).
    :param overwrite: Extract again chips already extracted (Default =
                      ``False``).
    :param n_jobs: Worker processes; ``-1`` uses every core (Default = 1).
    :param write_index: Write the results into the index (Default =
                        ``True``). With ``False`` only the chip files are
                        written; save the returned records with
                        :func:`write_chip_records` and write them later with
                        :func:`collect_chip_records`.
    :param creation_opts: Extra GeoTIFF creation options (Default: DEFLATE
                          with a predictor).
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The index records: one ``update`` of ``chip_inputs`` per chip
             input extracted.

    .. code:: python

        from rsgispy.ml.chips import extract_input_chips

        recs = extract_input_chips("my_chips", "s2", n_jobs=4)
        print(recs[["chip_id", "valid_frac", "cloud_frac"]].describe())
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ds = as_dataset(ds)
    ds.require_writable()
    names = list(ds.spec.inputs) if input_name is None else [input_name]
    for name in names:
        ds.input_spec(name)
    chips = select_chip_frame(ds, chip_ids)
    pos = {cid: i for i, cid in enumerate(chips["chip_id"])}
    rows = ds.inputs()
    rows = rows[rows["input"].isin(names) & rows["chip_id"].isin(pos)]
    rows = rows.assign(_o1=rows["chip_id"].map(pos), _o2=rows["input"].map(names.index))
    rows = rows.sort_values(["_o1", "_o2", "step", "variant"], kind="stable")
    chip_of = chips.set_index("chip_id")
    tasks: List[Dict[str, Any]] = []
    for row in rows.itertuples(index=False):
        own = _schema.input_chip_relpath(row.input, row.chip_id, row.step, row.variant)
        is_own = row.path == own
        if materialise:
            if (not overwrite and is_own and not _isnull(row.data_sha256)
                    and os.path.exists(ds.resolve(own))):
                continue
        else:
            if row.path != row.source_path or (not overwrite and not _isnull(row.data_sha256)):
                continue
        chip = chip_of.loc[row.chip_id]
        tasks.append({
            "chip_id": row.chip_id, "input": row.input, "step": int(row.step),
            "variant": int(row.variant), "source_path": row.source_path,
            "proj_code": chip.proj_code, "box": chip_box(chip),
        })
    common = {"dataset_dir": ds.dataset_dir, "spec": ds.spec.to_dict(), "materialise": materialise,
              "creation_opts": dict(creation_opts) if creation_opts else None}
    records = _records_frame(_run_batches(_input_worker, common, tasks, n_jobs, use_pbar),
                             INPUT_RECORD_COLUMNS)
    if write_index and len(records):
        _write_records(ds, records)
    return records


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def apply_class_map(arr: np.ndarray, class_map: Mapping[str, Optional[float]],
                    nodata: Optional[float]) -> np.ndarray:
    """
    Map source values to target values (``float64`` result). Keys are source
    values as strings; ``"*"`` maps every value not listed; ``None`` maps to
    ``nodata``. Without ``"*"`` unlisted values are copied.

    .. code:: python

        import numpy as np
        from rsgispy.ml.chips.extract import apply_class_map

        apply_class_map(np.array([[0, 1, 2]]), {"1": 1, "*": 0}, 255)  # [[0., 1., 0.]]
    """
    src = arr.astype("float64")
    out = np.full(src.shape, np.nan)
    listed = np.zeros(src.shape, dtype=bool)
    for key, val in class_map.items():
        if key == "*":
            continue
        sel = src == float(key)
        out[sel] = np.nan if val is None else float(val)
        listed |= sel
    if "*" in class_map:
        star = class_map["*"]
        out[~listed] = np.nan if star is None else float(star)
    else:
        out[~listed] = src[~listed]
    gaps = np.isnan(out)
    if gaps.any():
        if nodata is None:
            raise rsgispy.RSGISPyException(
                "Some values map to nodata, but the target has no nodata value."
            )
        out[gaps] = nodata
    return out


def _to_storage(arr: np.ndarray, tspec: TargetSpec) -> np.ndarray:
    if not tspec.is_pixel:
        return arr.astype("float64")
    dtype = np.dtype(tspec.storage_dtype)
    if np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(dtype, np.floating):
        arr = np.where(np.isfinite(arr), np.rint(arr), 0 if tspec.nodata is None else tspec.nodata)
    return arr.astype(dtype)


def read_auto_source(ds: ChipDataset, tspec: TargetSpec, src_def: AutoSource, crs: str,
                     box: _raster.Box, res: float, cache: _raster.RasterCache) -> np.ndarray:
    """Read an auto source on a chip's box and map it to target values."""
    full = ds.resolve(src_def.uri)
    src = cache.get(full)
    n_bands = tspec.n_outputs if tspec.task == "pixel_regression" else 1
    bands = list(range(src_def.band, src_def.band + n_bands))
    epsg = cache.epsg(full, src)
    if src_def.class_map:
        raw, _, _ = _raster.read_box(src, crs, box, res, bands=bands, resampling=tspec.resampling,
                                     use_src_nodata=False, src_epsg=epsg)
        arr = apply_class_map(raw, src_def.class_map, tspec.nodata)
    else:
        arr, _, _ = _raster.read_box(src, crs, box, res, bands=bands, resampling=tspec.resampling,
                                     dst_nodata=tspec.nodata, src_epsg=epsg)
    return _to_storage(arr, tspec)


def write_label_file(ds: ChipDataset, target: str, label_id: str, chip_id: str, arr: np.ndarray,
                     rel: str, crs: str, box: _raster.Box,
                     creation_opts: Optional[Mapping[str, Any]] = None) -> None:
    """Write a pixel label chip with its tags (and colour table for segmentation)."""
    tspec = ds.spec.targets[target]
    classes = None
    if tspec.task == "segmentation" and arr.dtype in (np.uint8, np.uint16) and tspec.classes:
        classes = _raster.class_colours(tspec.classes)
    names = [target] if arr.shape[0] == 1 else [f"{target}_{i + 1}" for i in range(arr.shape[0])]
    tags = _file_tags(ds, chip_id, **{_schema.TAG_TARGET: target, _schema.TAG_LABEL_ID: label_id})
    _raster.write_chip(ds.resolve(rel), arr, crs, _raster.box_transform(box, ds.spec.target_res(target)),
                       nodata=tspec.nodata, band_names=names, tags=tags, classes=classes,
                       creation_opts=creation_opts)


def _auto_label_one(ds: ChipDataset, common: Mapping[str, Any], task: Mapping[str, Any],
                    cache: _raster.RasterCache) -> Optional[Dict[str, Any]]:
    target = common["target"]
    tspec = ds.spec.targets[target]
    src_def = tspec.auto_sources[common["source"]]
    box = tuple(task["box"])
    arr = read_auto_source(ds, tspec, src_def, task["proj_code"], box,
                           ds.spec.target_res(target), cache)
    insert = task["op"] == "insert"
    rec: Dict[str, Any] = {"layer": _schema.target_layer(target), "op": task["op"],
                           "label_id": task["label_id"], "chip_id": task["chip_id"]}
    if insert:
        rec.update(valid_start=common["valid_start"], valid_end=common["valid_end"],
                   method="automated", auto_source=common["source"], status="unchecked", weight=1.0)
    set_cols: List[str] = []
    if tspec.is_pixel:
        rel = _schema.label_relpath(target, task["label_id"])
        write_label_file(ds, target, task["label_id"], task["chip_id"], arr, rel, task["proj_code"],
                         box, common["creation_opts"])
        rec["auto_label_path"] = rel
        set_cols.append("auto_label_path")
        if insert or _isnull(task.get("label_path")) or task.get("label_path") == rel:
            rec["label_path"] = rel
            stats = pixel_label_stats(arr, tspec)
            rec.update(stats)
            set_cols += ["label_path"] + list(stats)
    else:
        result = reduce_pixels(arr, AUTO_CHIP_METHODS[tspec.task], class_values=tspec.class_values,
                               nodata=tspec.nodata, ignore_value=tspec.ignore_value)
        if result is None:
            return None
        auto_cols = chip_value_columns(result, tspec, auto=True)
        rec.update(auto_cols)
        set_cols += list(auto_cols)
        if insert or task.get("method") == "automated":
            cols = chip_value_columns(result, tspec, auto=False)
            rec.update(cols)
            set_cols += list(cols)
    if not insert:
        rec["set_cols"] = ",".join(set_cols)
    return rec


def _label_worker(batch: Tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]
                  ) -> List[Optional[Dict[str, Any]]]:
    common, tasks = batch
    ds = _worker_dataset(common)
    with _raster.RasterCache() as cache:
        return [_auto_label_one(ds, common, task, cache) for task in tasks]


def next_label_numbers(con, target: str, chip_ids: Sequence[str]) -> Dict[str, int]:
    """
    The next free label number ``k`` of each chip for a target, so that no
    label id is reused: ids in the target layer, the review log and the
    label edits all count.
    """
    chip_set = set(chip_ids)
    nxt = {cid: 1 for cid in chip_ids}
    ids: List[str] = []
    layer = _schema.target_layer(target)
    if _gpkg.table_exists(con, layer):
        ids += list(_read_where_in(con, layer, "chip_id", list(chip_set), columns=["label_id"])["label_id"])
    ids += list(_read_where_in(con, _schema.REVIEW_LOG_TABLE, "chip_id", list(chip_set),
                               columns=["label_id"], extra_where="target = ?",
                               extra_params=[target])["label_id"])
    edits = _gpkg.read_table(con, _schema.LABEL_EDITS_LAYER, columns=["label_id"], geometry=False,
                             where="target = ? AND label_id IS NOT NULL", params=[target])
    ids += list(edits["label_id"])
    for label_id in ids:
        if _isnull(label_id):
            continue
        chip_id, _, num = str(label_id).rpartition("_")
        if chip_id in chip_set and num.isdigit():
            nxt[chip_id] = max(nxt[chip_id], int(num) + 1)
    return nxt


def _check_period(valid_start: Any, valid_end: Any, where: str) -> Tuple[str, str]:
    if _isnull(valid_start) or _isnull(valid_end):
        raise rsgispy.RSGISPyException(
            f"{where}: the validity period is needed (valid_start and valid_end)."
        )
    vs = check_date(str(valid_start)[:10], f"{where}.valid_start")
    ve = check_date(str(valid_end)[:10], f"{where}.valid_end")
    if ve < vs:
        raise rsgispy.RSGISPyException(f"{where}: valid_end {ve} is before valid_start {vs}.")
    return vs, ve


LABEL_RECORD_COLUMNS = list(RECORD_COLS) + ["label_id", "chip_id"]


def extract_auto_labels(
    ds: Union[ChipDataset, PathLike],
    target: str,
    source: str,
    *,
    chip_ids: Optional[Sequence[str]] = None,
    valid_start: Optional[str] = None,
    valid_end: Optional[str] = None,
    overwrite: bool = False,
    n_jobs: int = 1,
    write_index: bool = True,
    creation_opts: Optional[Mapping[str, Any]] = None,
    use_pbar: bool = True,
) -> pd.DataFrame:
    """
    Extract a label for each chip from an existing product (an auto source
    of the target, e.g. a global mangrove map) and add it to the target
    with ``method = "automated"`` and status ``unchecked``.

    The source is read on the chip's box at the target's ``res`` with its
    ``resampling``, and its ``class_map`` is applied to the raw values
    (including the source's nodata value, which is also the value of pixels
    outside the source). Pixel targets get a label file
    ``labels/<target>/auto/<label_id>.tif`` (with a colour table and class
    names for segmentation) and the statistics ``label_valid_frac`` and
    ``class_counts`` or ``value_stats``. Chip targets get a value: the
    majority class (chip classification), the classes present (multi-label)
    or the mean (regression) of the valid pixels.

    A chip already labelled from this source is skipped (or, with
    ``overwrite``, its automated label is extracted again, keeping its period
    and review). A chip whose existing labels overlap the period is skipped
    with a warning.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param source: Name of the auto source (a key of the target's
                   ``auto_sources``).
    :param chip_ids: The chips (Default = all active chips).
    :param valid_start: First date of the labels' validity period (Default =
                        the source's ``valid_start``).
    :param valid_end: Last date of the period (Default = the source's).
    :param overwrite: Extract again labels already extracted from this source
                      (Default = ``False``).
    :param n_jobs: Worker processes; ``-1`` uses every core (Default = 1).
    :param write_index: Write the labels into the index (Default = ``True``);
                        see :func:`extract_input_chips`.
    :param creation_opts: Extra GeoTIFF creation options.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The index records: an ``insert`` per new label and an
             ``update`` per label extracted again.

    .. code:: python

        from rsgispy.ml.chips import extract_auto_labels

        recs = extract_auto_labels("my_chips", "mangrove", "gmw_v4_2020", n_jobs=4)
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ds = as_dataset(ds)
    ds.require_writable()
    tspec = ds.target_spec(target)
    if tspec.derived_from is not None:
        raise rsgispy.RSGISPyException(
            f"Target '{target}' is derived: compute it with derive_chip_targets."
        )
    if source not in tspec.auto_sources:
        raise rsgispy.RSGISPyException(
            f"'{source}' is not an auto source of target '{target}' (auto sources: "
            f"{', '.join(tspec.auto_sources) or 'none'})."
        )
    src_def = tspec.auto_sources[source]
    vs, ve = _check_period(src_def.valid_start if valid_start is None else valid_start,
                           src_def.valid_end if valid_end is None else valid_end,
                           f"auto source '{source}'")
    chips = select_chip_frame(ds, chip_ids)
    layer = _schema.target_layer(target)
    cols = ["label_id", "chip_id", "valid_start", "valid_end", "auto_source", "method"]
    if tspec.is_pixel:
        cols.append("label_path")
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_where_in(con, layer, "chip_id", list(chips["chip_id"]), columns=cols)
        nxt = next_label_numbers(con, target, list(chips["chip_id"]))
    by_chip: Dict[str, List[Any]] = {}
    for lab in labels.itertuples(index=False):
        by_chip.setdefault(lab.chip_id, []).append(lab)
    tasks: List[Dict[str, Any]] = []
    n_overlap = 0
    for chip in chips.itertuples(index=False):
        mine = by_chip.get(chip.chip_id, [])
        same = [lab for lab in mine if lab.auto_source == source]
        base = {"chip_id": chip.chip_id, "proj_code": chip.proj_code, "box": chip_box(chip)}
        if same:
            if overwrite:
                lab = same[0]
                tasks.append(dict(base, op="update", label_id=lab.label_id, method=lab.method,
                                  label_path=getattr(lab, "label_path", None)))
            continue
        if any(lab.valid_start <= ve and lab.valid_end >= vs for lab in mine):
            n_overlap += 1
            continue
        tasks.append(dict(base, op="insert", label_id=f"{chip.chip_id}_{nxt[chip.chip_id]}"))
        nxt[chip.chip_id] += 1
    if n_overlap:
        warnings.warn(f"{n_overlap} chip(s) skipped: they have '{target}' labels whose validity "
                      f"period overlaps {vs} to {ve}.", stacklevel=2)
    common = {"dataset_dir": ds.dataset_dir, "spec": ds.spec.to_dict(), "target": target,
              "source": source, "valid_start": vs, "valid_end": ve,
              "creation_opts": dict(creation_opts) if creation_opts else None}
    records = _records_frame(_run_batches(_label_worker, common, tasks, n_jobs, use_pbar),
                             LABEL_RECORD_COLUMNS)
    if write_index and len(records):
        _write_records(ds, records)
    return records


def _labels_frame(labels: Any, tspec: TargetSpec) -> pd.DataFrame:
    if isinstance(labels, pd.DataFrame):
        return pd.DataFrame(labels.drop(columns="geometry", errors="ignore")).reset_index(drop=True)
    if isinstance(labels, Mapping):
        rows = []
        for chip_id, val in labels.items():
            if tspec.is_pixel:
                rows.append({"chip_id": chip_id, "path": os.fspath(val)})
            elif isinstance(val, (list, tuple, np.ndarray)):
                rows.append({"chip_id": chip_id, "values": list(np.asarray(val).tolist())})
            else:
                rows.append({"chip_id": chip_id, "value": val})
        return pd.DataFrame(rows)
    return pd.DataFrame(list(labels))


def _chip_label_values(row: Mapping[str, Any], tspec: TargetSpec, where: str
                       ) -> Tuple[Optional[float], Optional[List[float]]]:
    value = row.get("value")
    values = row.get("values")
    if isinstance(values, str):
        values = json.loads(values)
    has_value = not _isnull(value) if not isinstance(value, (list, tuple, np.ndarray)) else True
    has_values = values is not None and not (isinstance(values, float) and math.isnan(values))
    if tspec.task == "chip_classification":
        if not has_value:
            raise rsgispy.RSGISPyException(f"{where}: a chip_classification label needs a value.")
        if int(value) not in tspec.class_values:
            raise rsgispy.RSGISPyException(f"{where}: {value} is not a class of the target.")
        return float(int(value)), None
    if tspec.task == "chip_multilabel":
        if not has_values:
            raise rsgispy.RSGISPyException(f"{where}: a chip_multilabel label needs values.")
        vals = sorted({int(v) for v in values})
        bad = [v for v in vals if v not in tspec.class_values]
        if bad:
            raise rsgispy.RSGISPyException(f"{where}: {bad[0]} is not a class of the target.")
        return None, [float(v) for v in vals]
    if tspec.n_outputs == 1:
        if not has_value:
            raise rsgispy.RSGISPyException(f"{where}: the label needs a value.")
        return float(value), None
    if not has_values or len(list(values)) != tspec.n_outputs:
        raise rsgispy.RSGISPyException(f"{where}: the label needs {tspec.n_outputs} values.")
    return None, [float(v) for v in values]


_IMPORT_OPTIONAL = ("reviewer", "review_notes", "priority", "qa_flags", "auto_source")


def import_labels(
    ds: Union[ChipDataset, PathLike],
    target: str,
    labels: Any,
    *,
    valid_start: Optional[str] = None,
    valid_end: Optional[str] = None,
    method: str = "manual",
    status: str = "unchecked",
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> int:
    """
    Add labels made elsewhere (e.g. digitised by hand or field data).

    ``labels`` is a DataFrame or a list of dicts with a ``chip_id`` column
    and, for pixel targets, ``path`` (a raster covering the chip, read on the
    chip's box at the target's ``res``; it may be a larger raster), or for
    chip targets ``value`` or ``values``. It may also be a dict from chip id
    to path or value. Optional columns: ``valid_start``, ``valid_end``,
    ``status``, ``weight``, ``reviewer``, ``review_notes``, ``priority``,
    ``qa_flags`` and ``auto_source``.

    Manual labels of pixel targets are written to
    ``labels/<target>/final/<label_id>.tif``; with ``method="automated"``
    they are written to ``auto/`` and are also the automated label. The
    labels are checked before anything is written: their periods must not
    overlap each other or the chip's existing labels. Labels imported with a
    status other than ``unchecked`` are recorded as reviewed: their content
    hash goes in ``reviewed_sha256``.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param labels: The labels.
    :param valid_start: Validity period start for rows without one.
    :param valid_end: Validity period end for rows without one.
    :param method: ``manual`` (Default), ``automated`` or
                   ``automated_edited``.
    :param status: Status for rows without one (Default = ``unchecked``).
    :param creation_opts: Extra GeoTIFF creation options.
    :return: The number of labels added.

    .. code:: python

        import pandas as pd
        from rsgispy.ml.chips import import_labels

        n = import_labels("my_chips", "mangrove",
                          pd.DataFrame({"chip_id": ["32750_40256_901248"],
                                        "path": ["/data/digitised/site_a.tif"]}),
                          valid_start="2021-03-14", valid_end="2021-03-14")
    """
    # pylint: disable=too-many-arguments,too-many-locals,too-many-branches
    ds = as_dataset(ds)
    ds.require_writable()
    tspec = ds.target_spec(target)
    if tspec.derived_from is not None:
        raise rsgispy.RSGISPyException(f"Target '{target}' is derived: it cannot be imported.")
    if method not in ("manual", "automated", "automated_edited"):
        raise rsgispy.RSGISPyException(f"method must be manual, automated or automated_edited, "
                                       f"not {method!r}.")
    if status not in _schema.STATUSES:
        raise rsgispy.RSGISPyException(f"Unknown status {status!r}.")
    df = _labels_frame(labels, tspec)
    if df.empty:
        return 0
    if "chip_id" not in df.columns:
        raise rsgispy.RSGISPyException("The labels need a 'chip_id' column.")
    if tspec.is_pixel and "path" not in df.columns:
        raise rsgispy.RSGISPyException("Labels of a pixel target need a 'path' column.")
    chips = select_chip_frame(ds, list(df["chip_id"].astype(str))).set_index("chip_id")
    rows = [{k: (None if not isinstance(v, (list, tuple, np.ndarray)) and _isnull(v) else v)
             for k, v in rec.items()} for rec in df.to_dict("records")]
    periods = []
    for idx, row in enumerate(rows):
        where = f"label {idx} (chip '{row['chip_id']}')"
        periods.append(_check_period(row.get("valid_start") or valid_start,
                                     row.get("valid_end") or valid_end, where))
        row_status = row.get("status") or status
        if row_status not in _schema.STATUSES:
            raise rsgispy.RSGISPyException(f"{where}: unknown status {row_status!r}.")
        src_name = row.get("auto_source")
        if src_name is not None and src_name not in tspec.auto_sources:
            raise rsgispy.RSGISPyException(f"{where}: unknown auto source '{src_name}'.")
    layer = _schema.target_layer(target)
    chip_list = list(dict.fromkeys(str(r["chip_id"]) for r in rows))
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        existing = _read_where_in(con, layer, "chip_id", chip_list,
                                  columns=["label_id", "chip_id", "valid_start", "valid_end"])
        nxt = next_label_numbers(con, target, chip_list)
    taken: Dict[str, List[Tuple[str, str, str]]] = {}
    for lab in existing.itertuples(index=False):
        taken.setdefault(lab.chip_id, []).append((lab.valid_start, lab.valid_end, lab.label_id))
    for idx, (row, (vs, ve)) in enumerate(zip(rows, periods, strict=True)):
        chip_id = str(row["chip_id"])
        for ovs, ove, other in taken.get(chip_id, []):
            if ovs <= ve and ove >= vs:
                raise rsgispy.RSGISPyException(
                    f"Label {idx} for chip '{chip_id}' ({vs} to {ve}) overlaps the period of "
                    f"{other} ({ovs} to {ove})."
                )
        taken.setdefault(chip_id, []).append((vs, ve, f"label {idx}"))
    records: List[Dict[str, Any]] = []
    with _raster.RasterCache() as cache:
        for idx, (row, (vs, ve)) in enumerate(zip(rows, periods, strict=True)):
            chip_id = str(row["chip_id"])
            chip = chips.loc[chip_id]
            label_id = f"{chip_id}_{nxt[chip_id]}"
            nxt[chip_id] += 1
            rec: Dict[str, Any] = {
                "label_id": label_id, "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
                "method": method, "status": row.get("status") or status,
                "weight": 1.0 if row.get("weight") is None else float(row["weight"]),
            }
            rec.update({k: row[k] for k in _IMPORT_OPTIONAL if row.get(k) is not None})
            box = chip_box(chip)
            if tspec.is_pixel:
                full = _user_path(row["path"])
                src = cache.get(full)
                n_bands = tspec.n_outputs if tspec.task == "pixel_regression" else 1
                arr, _, _ = _raster.read_box(src, chip.proj_code, box, ds.spec.target_res(target),
                                             bands=list(range(1, n_bands + 1)),
                                             resampling=tspec.resampling, dst_nodata=tspec.nodata,
                                             src_epsg=cache.epsg(full, src))
                arr = _to_storage(arr, tspec)
                rel = _schema.label_relpath(target, label_id, final=method != "automated")
                write_label_file(ds, target, label_id, chip_id, arr, rel, chip.proj_code, box,
                                 creation_opts)
                rec["label_path"] = rel
                if method == "automated":
                    rec["auto_label_path"] = rel
                rec.update(pixel_label_stats(arr, tspec))
                sha = _hash.array_sha256(arr)
            else:
                result = _chip_label_values(row, tspec, f"label {idx} (chip '{chip_id}')")
                cols = chip_value_columns(result, tspec, auto=False)
                rec.update(cols)
                if method == "automated":
                    rec.update(chip_value_columns(result, tspec, auto=True))
                sha = chip_label_sha256(tspec, cols["value"], cols["values"])
            if rec["status"] != "unchecked":
                rec.update(reviewed_sha256=sha, reviewed_at=review_time())
            records.append(rec)
    frame = pd.DataFrame(records)
    frame.insert(0, "op", "insert")
    frame.insert(0, "layer", layer)
    return _write_records(ds, frame)
