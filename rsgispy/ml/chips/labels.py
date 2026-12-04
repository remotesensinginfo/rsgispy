"""
Label statistics, chip-level values computed from pixel labels, and
:func:`derive_chip_targets`.
"""

import json
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _gpkg, _hash, _raster, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.spec import _DERIVED_TASKS, DatasetSpec, TargetSpec

__all__ = ["derive_chip_targets"]

ChipValue = Tuple[Optional[float], Optional[List[float]]]
"""``(value, values)`` of a chip-level label: one is set, the other ``None``."""


# ---------------------------------------------------------------------------
# Pixel labels
# ---------------------------------------------------------------------------


def label_valid_mask(arr: np.ndarray, nodata: Optional[float], ignore_value: Optional[float]
                     ) -> np.ndarray:
    """
    ``(height, width)`` mask of the pixels that are neither nodata nor
    ``ignore_value`` (nor NaN) in every band of a ``(bands, height, width)``
    label array.
    """
    valid = np.ones(arr.shape[1:], dtype=bool)
    for band in arr:
        if np.issubdtype(band.dtype, np.floating):
            valid &= np.isfinite(band)
        for val in (nodata, ignore_value):
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                valid &= band != val
    return valid


def _json_num(val: float) -> Optional[float]:
    return None if not np.isfinite(val) else float(val)


def pixel_label_stats(arr: np.ndarray, tspec: TargetSpec) -> Dict[str, Any]:
    """
    The statistics columns of a pixel label: ``label_valid_frac`` and
    ``class_counts`` (segmentation) or ``value_stats`` (pixel regression).
    """
    valid = label_valid_mask(arr, tspec.nodata, tspec.ignore_value)
    out: Dict[str, Any] = {"label_valid_frac": float(valid.mean()) if valid.size else 0.0}
    if tspec.task == "segmentation":
        vals, counts = np.unique(arr[0][valid], return_counts=True)
        out["class_counts"] = json.dumps({str(int(v)): int(c) for v, c in zip(vals, counts, strict=True)})
    elif tspec.task == "pixel_regression":
        stats = []
        for band in arr:
            vals = band[valid].astype("float64")
            if vals.size == 0:
                stats.append({"min": None, "max": None, "mean": None, "std": None})
            else:
                stats.append({"min": _json_num(vals.min()), "max": _json_num(vals.max()),
                              "mean": _json_num(vals.mean()), "std": _json_num(vals.std())})
        out["value_stats"] = json.dumps(stats)
    return out


def review_time() -> str:
    """
    The current time for ``reviewed_at``: ISO 8601 UTC with microseconds, so
    that rsgispy's updates always set a new value (see the logging trigger).
    """
    import datetime  # pylint: disable=import-outside-toplevel

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_label_array(path: str) -> np.ndarray:
    """All bands of a label raster, ``(bands, height, width)``, as stored."""
    import rasterio  # pylint: disable=import-outside-toplevel

    with rasterio.open(path) as src:
        return src.read()


def chip_label_sha256(tspec: TargetSpec, value: Any, values: Any) -> Optional[str]:
    """
    Content hash of a chip label: the value hash of ``values`` (a JSON list)
    if set, else of ``value``; ``None`` if neither is set. Classes are hashed
    as integers and multi-label lists sorted.
    """
    if not _is_null(values):
        vals = values if isinstance(values, (list, tuple)) else parse_values(values)
        return _hash.value_sha256(list(vals), categorical=tspec.is_categorical,
                                  sort=tspec.task == "chip_multilabel")
    if not _is_null(value):
        return _hash.value_sha256(float(value), categorical=tspec.is_categorical)
    return None


# ---------------------------------------------------------------------------
# Chip-level values
# ---------------------------------------------------------------------------


def _class_shares(arr: np.ndarray, valid: np.ndarray, class_values: Sequence[int]) -> np.ndarray:
    vals = arr[0][valid]
    n_valid = vals.size
    if n_valid == 0:
        return np.zeros(len(class_values))
    return np.array([np.count_nonzero(vals == cv) / n_valid for cv in class_values], dtype=float)


def reduce_pixels(
    arr: np.ndarray,
    method: str,
    *,
    class_values: Sequence[int] = (),
    nodata: Optional[float] = None,
    ignore_value: Optional[float] = None,
    class_value: Optional[int] = None,
    threshold: Optional[float] = None,
) -> Optional[ChipValue]:
    """
    Compute a chip-level value from a ``(bands, height, width)`` pixel label.

    :param arr: The pixel label.
    :param method: ``majority``, ``presence``, ``class_fraction``,
                   ``class_fractions``, ``mean`` or ``median``.
    :param class_values: The classes of a categorical label.
    :param nodata: Nodata value of the label.
    :param ignore_value: Ignore value of the label.
    :param class_value: The class of ``class_fraction``.
    :param threshold: ``presence``: minimum class share (Default = any pixel).
    :return: ``(value, values)``, or ``None`` when the label has no valid
             pixels.
    """
    # pylint: disable=too-many-arguments,too-many-return-statements
    valid = label_valid_mask(arr, nodata, ignore_value)
    if not valid.any():
        return None
    if method in ("mean", "median"):
        func = np.mean if method == "mean" else np.median
        outs = [float(func(band[valid].astype("float64"))) for band in arr]
        return (outs[0], None) if len(outs) == 1 else (None, outs)
    shares = _class_shares(arr, valid, class_values)
    if method == "majority":
        if not class_values or shares.max() <= 0:
            return None
        return float(class_values[int(np.argmax(shares))]), None
    if method == "presence":
        thres = 0.0 if threshold is None else float(threshold)
        return None, [float(cv) for cv, sh in zip(class_values, shares, strict=True) if sh > thres]
    if method == "class_fraction":
        n_valid = int(valid.sum())
        return float(np.count_nonzero(arr[0][valid] == class_value) / n_valid), None
    if method == "class_fractions":
        return None, [float(sh) for sh in shares]
    raise rsgispy.RSGISPyException(f"Unknown method '{method}'.")


AUTO_CHIP_METHODS = {
    "chip_classification": "majority",
    "chip_multilabel": "presence",
    "chip_regression": "mean",
}
"""How a chip-level label is computed from an auto source raster."""


def chip_value_columns(result: Optional[ChipValue], tspec: TargetSpec, *, auto: bool
                       ) -> Dict[str, Any]:
    """The ``value`` / ``values`` (or ``auto_value`` / ``auto_values``) columns of a chip label."""
    pre = "auto_" if auto else ""
    if result is None:
        return {f"{pre}value": None, f"{pre}values": None}
    value, values = result
    if values is not None and tspec.task in ("chip_classification", "chip_multilabel"):
        values = [int(v) for v in values]
    return {
        f"{pre}value": value,
        f"{pre}values": None if values is None else json.dumps(values),
    }


# ---------------------------------------------------------------------------
# Derived targets
# ---------------------------------------------------------------------------

_DERIVE_COPY = [
    c.name for c in _schema.TARGET_COMMON_COLUMNS
    if c.name not in ("method", "reviewed_sha256", "edit_ids")
]


def _derive_one(ds: ChipDataset, spec: DatasetSpec, parent_name: str, child: TargetSpec,
                chip: Any, label: Any, cache: _raster.RasterCache
                ) -> Tuple[Optional[ChipValue], Optional[ChipValue]]:
    parent = spec.targets[parent_name]
    rule = child.derived_from
    res = spec.target_res(parent_name)
    box = (chip.proj_xmin, chip.proj_ymin, chip.proj_xmax, chip.proj_ymax)
    kwargs = {
        "class_values": parent.class_values,
        "nodata": parent.nodata,
        "ignore_value": parent.ignore_value,
        "class_value": rule.class_value,
        "threshold": rule.threshold,
    }
    results = []
    for col in ("label_path", "auto_label_path"):
        path = getattr(label, col, None)
        if path is None or (isinstance(path, float) and math.isnan(path)):
            results.append(None)
            continue
        full = ds.resolve(path)
        src = cache.get(full)
        arr, _, _ = _raster.read_box(src, chip.proj_code, box, res, resampling=parent.resampling,
                                     dst_nodata=parent.nodata, dtype=parent.storage_dtype,
                                     src_epsg=cache.epsg(full, src))
        results.append(reduce_pixels(arr, rule.method, **kwargs))
    return results[0], results[1]


def derive_chip_targets(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    label_ids: Optional[Sequence[str]] = None,
) -> int:
    """
    Compute the labels of a chip-level target defined with ``derived_from``
    (e.g. the mangrove fraction of each chip) from the labels of its pixel
    target.

    A derived label keeps one source of truth: it copies the label id,
    validity period, status and review columns of its parent label, and is
    recomputed by running this function again after the parent changes.
    ``value`` / ``values`` are computed from the parent's ``label_path`` and
    ``auto_value`` / ``auto_values`` from its ``auto_label_path``. Parent
    labels with no valid pixels give no derived label.

    :param ds: The dataset (or its folder).
    :param target: The derived (chip-level) target.
    :param label_ids: Parent labels to derive (Default = all; derived labels
                      whose parent no longer exists are then removed).
    :return: The number of derived labels written.

    .. code:: python

        from rsgispy.ml.chips import add_target, derive_chip_targets, TargetSpec, DerivedRule

        add_target("my_chips", "mangrove_frac", TargetSpec(
            "chip_regression", derived_from=DerivedRule("mangrove", "class_fraction", class_value=1)))
        n = derive_chip_targets("my_chips", "mangrove_frac")
    """
    # pylint: disable=too-many-locals
    ds = as_dataset(ds)
    ds.require_writable()
    child = ds.target_spec(target)
    rule = child.derived_from
    if rule is None:
        raise rsgispy.RSGISPyException(f"Target '{target}' has no derived_from rule.")
    parent = ds.target_spec(rule.target)
    if parent.task != _DERIVED_TASKS[rule.method][0]:
        raise rsgispy.RSGISPyException(
            f"Method '{rule.method}' needs a {_DERIVED_TASKS[rule.method][0]} target, but "
            f"'{rule.target}' is {parent.task}."
        )
    if rule.method == "class_fractions" and child.n_outputs != len(parent.classes):
        raise rsgispy.RSGISPyException(
            f"Target '{target}' must have n_outputs = {len(parent.classes)} (the classes of "
            f"'{rule.target}') for class_fractions."
        )
    where = None
    params: List[Any] = []
    if label_ids is not None:
        ids = list(label_ids)
        if not ids:
            return 0
        where = f"label_id IN ({','.join('?' for _ in ids)})"
        params = ids
    parents = ds.target(rule.target, where=where, params=params)
    chips = ds.chips().set_index("chip_id")
    child_layer = _schema.target_layer(target)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        existing = _gpkg.read_table(con, child_layer, geometry=False)
        child_cols = list(_gpkg.table_columns(con, child_layer))
    keep_cols = [c for c in child_cols if c.startswith("user_")]
    old_by_id = {row["label_id"]: row for row in existing.to_dict("records")}
    records: List[Dict[str, Any]] = []
    geoms = []
    n_empty = 0
    with _raster.RasterCache() as cache:
        for label in parents.itertuples(index=False):
            chip = chips.loc[label.chip_id]
            value, auto_value = _derive_one(ds, ds.spec, rule.target, child, chip, label, cache)
            if value is None:
                n_empty += 1
                continue
            rec = {col: getattr(label, col, None) for col in _DERIVE_COPY}
            rec["method"] = "derived"
            rec.update(chip_value_columns(value, child, auto=False))
            rec.update(chip_value_columns(auto_value, child, auto=True))
            old = old_by_id.get(label.label_id)
            if old is not None:
                rec.update({c: old.get(c) for c in keep_cols})
            records.append(rec)
            geoms.append(label.geometry)
    if n_empty:
        warnings.warn(f"{n_empty} parent label(s) of '{rule.target}' have no valid pixels and give "
                      f"no '{target}' label.", stacklevel=2)
    remove = set(parents["label_id"])
    if label_ids is None:
        remove |= set(existing["label_id"])
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        ids = sorted(remove)
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            con.execute(
                f"DELETE FROM {_schema.quote_ident(child_layer)} WHERE label_id IN "
                f"({','.join('?' for _ in chunk)})",
                chunk,
            )
        _gpkg.insert_rows(con, child_layer, records, geoms=geoms)
    return len(records)


def parse_values(text: Any) -> Optional[List[float]]:
    """A ``values`` column (JSON list) as a list, or ``None``."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    return list(json.loads(text))


def frame_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Rows of a DataFrame as dicts, with NaN and NA as ``None``."""
    out = []
    for rec in df.to_dict("records"):
        out.append({k: (None if _is_null(v) else v) for k, v in rec.items()})
    return out


def _is_null(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False
