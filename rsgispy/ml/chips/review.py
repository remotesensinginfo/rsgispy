# pylint: disable=too-many-lines
"""
Reviewing labels (see "Review" and "Label edits" in
:doc:`/formats/chip_dataset`).

Statuses and validity periods are set with :func:`set_review_status` and
:func:`set_label_validity`, or in QGIS. Corrections drawn as polygons in the
``label_edits`` layer are burnt into the automated labels with
:func:`apply_label_edits`. Every review records the content hash of the label
it saw (``reviewed_sha256``), so labels that change afterwards are found
(:func:`reset_stale_reviews`); :func:`sync_reviews` records the hash for
reviews made in QGIS. :func:`select_review_sample` and
:func:`estimate_auto_label_accuracy` estimate how accurate the automated
labels are from a reviewed sample, and :func:`review_summary` counts labels by
status. :func:`build_review_vrts` mosaics chips for viewing, and
:func:`write_qgis_styles` stores QGIS styles and forms in the index.
"""

import getpass
import json
import math
import os
import secrets
import statistics
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _gpkg, _hash, _raster, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.extract import (
    _read_where_in,
    _run_batches,
    _worker_dataset,
    chip_box,
    read_input_box,
    write_label_file,
)
from rsgispy.ml.chips.labels import (
    _is_null,
    chip_label_sha256,
    label_valid_mask,
    parse_values,
    pixel_label_stats,
    read_label_array,
    review_time,
)
from rsgispy.ml.chips.pairing import date_ordinal, variant_ranges
from rsgispy.ml.chips.spec import TargetSpec, check_date

__all__ = [
    "set_review_status",
    "set_label_validity",
    "sync_reviews",
    "apply_label_edits",
    "calc_label_agreement",
    "reset_stale_reviews",
    "review_summary",
    "select_review_sample",
    "estimate_auto_label_accuracy",
    "build_review_vrts",
    "write_qgis_styles",
]

REVIEWED_STATUSES = ("confirmed", "corrected", "uncertain", "rejected")
"""Statuses of reviewed labels."""

_JUDGED = ("confirmed", "corrected", "rejected")
"""Statuses that say whether the automated label was right."""

_AUTO_METHODS = ("automated", "automated_edited")
_RESET_NOTE = "Reset by rsgispy: the label changed after it was reviewed."
_OPEN_START = "0000-01-01"
_OPEN_END = "9999-12-31"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reviewer(reviewer: Optional[str]) -> Optional[str]:
    """The reviewer given, else the user name of the session (``None`` if unknown)."""
    if reviewer is not None:
        return str(reviewer)
    try:
        return getpass.getuser()
    except (ImportError, KeyError, OSError):
        return None


def _id_list(label_ids: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(label_ids, str):
        return [label_ids]
    return list(dict.fromkeys(str(x) for x in label_ids))


def _reviewable(ds: ChipDataset, target: str) -> TargetSpec:
    """The spec of a target that is reviewed (refuses derived targets)."""
    tspec = ds.target_spec(target)
    if tspec.derived_from is not None:
        raise rsgispy.RSGISPyException(
            f"Target '{target}' is derived from '{tspec.derived_from.target}' and is not "
            "reviewed separately: review that target and run derive_chip_targets."
        )
    return tspec


def _label_cols(tspec: TargetSpec, extra: Sequence[str] = ()) -> List[str]:
    cols = ["label_id", "chip_id", "valid_start", "valid_end", "method", "status"]
    if tspec.is_pixel:
        cols += ["label_path", "auto_label_path"]
    else:
        cols += ["value", "values", "auto_value", "auto_values"]
    return cols + [c for c in extra if c not in cols]


def _read_labels(con, target: str, label_ids: Optional[Union[str, Sequence[str]]] = None, *,
                 columns: Optional[Sequence[str]] = None, where: Optional[str] = None,
                 params: Sequence[Any] = ()) -> pd.DataFrame:
    """
    Labels of a target: all, or ``label_ids`` (all must exist), optionally
    filtered by an SQL clause.
    """
    layer = _schema.target_layer(target)
    if label_ids is None:
        return _gpkg.read_table(con, layer, columns=columns, geometry=False, where=where,
                                params=params)
    ids = _id_list(label_ids)
    df = _read_where_in(con, layer, "label_id", ids, columns=columns, extra_where=where or "",
                        extra_params=params)
    if where is None:
        missing = sorted(set(ids) - set(df["label_id"]))
        if missing:
            raise rsgispy.RSGISPyException(
                f"{len(missing)} label id(s) are not in target '{target}', e.g. '{missing[0]}'."
            )
    return df


def _path_exists(path: Optional[str]) -> bool:
    if path is None:
        return False
    if "://" in path or path.startswith("/vsi"):
        return True
    return os.path.exists(path)


def _label_array(ds: ChipDataset, path: Any) -> Optional[np.ndarray]:
    full = ds.resolve(path)
    if not _path_exists(full):
        return None
    return read_label_array(full)


def label_content_sha256(ds: ChipDataset, tspec: TargetSpec, label: Any) -> Optional[str]:
    """
    The content hash of a label row: the array hash of its ``label_path``
    raster (pixel targets) or the value hash of ``values`` / ``value``.
    ``None`` when the label has no content (its file is missing, or it has
    no value).
    """
    if tspec.is_pixel:
        arr = _label_array(ds, getattr(label, "label_path", None))
        return None if arr is None else _hash.array_sha256(arr)
    return chip_label_sha256(tspec, getattr(label, "value", None), getattr(label, "values", None))


def _write_label_rows(ds: ChipDataset, target: str, records: Sequence[Mapping[str, Any]]) -> None:
    if records:
        with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
            _gpkg.update_rows(con, _schema.target_layer(target), "label_id", records)


def _status_list(statuses: Any) -> Optional[List[str]]:
    """``None`` or ``"all"``: no filter; a status or a list of statuses."""
    if statuses is None or (isinstance(statuses, str) and statuses == "all"):
        return None
    out = [statuses] if isinstance(statuses, str) else list(statuses)
    for status in out:
        if status not in _schema.STATUSES:
            raise rsgispy.RSGISPyException(
                f"Unknown status {status!r} (allowed: {', '.join(_schema.STATUSES)})."
            )
    return out


def _rng(rnd_seed: Optional[int]) -> np.random.Generator:
    seed = secrets.randbits(128) if rnd_seed is None else abs(int(rnd_seed))
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Status and validity period
# ---------------------------------------------------------------------------


def set_review_status(
    ds: Union[ChipDataset, PathLike],
    target: str,
    label_ids: Union[str, Sequence[str]],
    status: str,
    *,
    reviewer: Optional[str] = None,
    notes: Optional[str] = None,
) -> int:
    """
    Set the review status of labels. The labels get the reviewer, the time
    and the content hash of what was reviewed (``reviewed_sha256``; cleared
    for ``unchecked``). Each change of status is logged in ``review_log``.

    A ``corrected`` pixel label must have its own label file: draw
    ``label_edits`` and run :func:`apply_label_edits`, or point
    ``label_path`` at a corrected copy first (e.g.
    ``labels/<target>/final/<label_id>.tif``).

    :param ds: The dataset (or its folder).
    :param target: The target (not a derived target).
    :param label_ids: A label id or a list of them.
    :param status: ``unchecked``, ``confirmed``, ``corrected``, ``uncertain``
                   or ``rejected``.
    :param reviewer: Who reviewed the labels (Default = the session's user
                     name).
    :param notes: Review notes; they replace the labels' notes.
    :return: The number of labels updated.

    .. code:: python

        from rsgispy.ml.chips import set_review_status

        set_review_status("my_chips", "mangrove", ["32750_40256_901248_1"], "confirmed",
                          reviewer="pfb")
    """
    ds = as_dataset(ds)
    ds.require_writable()
    tspec = _reviewable(ds, target)
    if status not in _schema.STATUSES:
        raise rsgispy.RSGISPyException(
            f"Unknown status {status!r} (allowed: {', '.join(_schema.STATUSES)})."
        )
    ids = _id_list(label_ids)
    if not ids:
        return 0
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, ids, columns=_label_cols(tspec))
    if status == "corrected" and tspec.is_pixel:
        same = labels[labels["auto_label_path"].notna()
                      & (labels["label_path"] == labels["auto_label_path"])]
        if len(same):
            raise rsgispy.RSGISPyException(
                f"{len(same)} label(s) still use the automated label as their label_path, e.g. "
                f"'{same.iloc[0]['label_id']}': a corrected label needs its own file. Draw "
                "label_edits and run apply_label_edits, or point label_path at a corrected copy."
            )
    who = _reviewer(reviewer)
    now = review_time()
    records = []
    no_content = []
    for row in labels.itertuples(index=False):
        sha = None
        if status != "unchecked":
            sha = label_content_sha256(ds, tspec, row)
            if sha is None:
                no_content.append(row.label_id)
        records.append({"label_id": row.label_id, "status": status, "reviewer": who,
                        "reviewed_at": now, "reviewed_sha256": sha, "review_notes": notes})
    if no_content:
        warnings.warn(f"{len(no_content)} label(s) have no content to hash (missing file or "
                      f"value), e.g. '{no_content[0]}': their reviews have no reviewed_sha256.",
                      stacklevel=2)
    _write_label_rows(ds, target, records)
    return len(records)


def set_label_validity(
    ds: Union[ChipDataset, PathLike],
    target: str,
    label_ids: Union[str, Sequence[str]],
    valid_start: Optional[str] = None,
    valid_end: Optional[str] = None,
    *,
    reviewer: Optional[str] = None,
    notes: Optional[str] = None,
) -> int:
    """
    Change the validity period of labels, e.g. when the imagery shows that a
    label holds for longer or shorter than its source said. Each change is
    logged in ``review_log``. A period change does not make a review stale:
    the review is of the label's content.

    The new periods are checked before anything is written: they must not
    overlap other labels of the same chip. To move the boundary between two
    labels of a chip, first shorten one, then extend the other.

    :param ds: The dataset (or its folder).
    :param target: The target (not a derived target).
    :param label_ids: A label id or a list of them.
    :param valid_start: New first valid date (``YYYY-MM-DD``); ``None`` keeps
                        each label's start.
    :param valid_end: New last valid date; ``None`` keeps each label's end.
    :param reviewer: Who made the change (Default = the session's user name).
    :param notes: Review notes; they replace the labels' notes.
    :return: The number of labels whose period changed.

    .. code:: python

        from rsgispy.ml.chips import set_label_validity

        # clearing is visible from 2010-05-31: end label 1 the day before,
        # then extend label 2 back to that date
        set_label_validity("my_chips", "mangrove", "32750_40256_901248_1",
                           valid_end="2010-05-30")
        set_label_validity("my_chips", "mangrove", "32750_40256_901248_2",
                           valid_start="2010-05-31")
    """
    # pylint: disable=too-many-locals
    ds = as_dataset(ds)
    ds.require_writable()
    _reviewable(ds, target)
    if valid_start is None and valid_end is None:
        raise rsgispy.RSGISPyException("Give valid_start, valid_end or both.")
    new_vs = None if valid_start is None else check_date(str(valid_start)[:10], "valid_start")
    new_ve = None if valid_end is None else check_date(str(valid_end)[:10], "valid_end")
    ids = _id_list(label_ids)
    if not ids:
        return 0
    cols = ["label_id", "chip_id", "valid_start", "valid_end"]
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, ids, columns=cols)
        others = _read_where_in(con, _schema.target_layer(target), "chip_id",
                                list(labels["chip_id"].unique()), columns=cols)
    changed: Dict[str, Tuple[str, str]] = {}
    for row in labels.itertuples(index=False):
        vs = new_vs or row.valid_start
        ve = new_ve or row.valid_end
        if ve < vs:
            raise rsgispy.RSGISPyException(
                f"Label '{row.label_id}': valid_end {ve} would be before valid_start {vs}."
            )
        if (vs, ve) != (row.valid_start, row.valid_end):
            changed[row.label_id] = (vs, ve)
    periods: Dict[str, List[Tuple[str, str, str]]] = {}
    for row in others.itertuples(index=False):
        vs, ve = changed.get(row.label_id, (row.valid_start, row.valid_end))
        periods.setdefault(row.chip_id, []).append((vs, ve, row.label_id))
    for items in periods.values():
        for i, (vs_a, ve_a, id_a) in enumerate(items):
            for vs_b, ve_b, id_b in items[i + 1:]:
                if (id_a in changed or id_b in changed) and vs_a <= ve_b and vs_b <= ve_a:
                    raise rsgispy.RSGISPyException(
                        f"The period of '{id_a}' ({vs_a} to {ve_a}) would overlap '{id_b}' "
                        f"({vs_b} to {ve_b}). Change the other label's period first."
                    )
    who = _reviewer(reviewer)
    now = review_time()
    records = [{"label_id": lid, "valid_start": vs, "valid_end": ve, "reviewer": who,
                "reviewed_at": now, "review_notes": notes} for lid, (vs, ve) in changed.items()]
    _write_label_rows(ds, target, records)
    return len(records)


def sync_reviews(
    ds: Union[ChipDataset, PathLike],
    target: Optional[str] = None,
    *,
    reviewer: Optional[str] = None,
) -> int:
    """
    Record the content hash of reviews made outside rsgispy (e.g. in QGIS):
    every reviewed label (status other than ``unchecked``) without a
    ``reviewed_sha256`` gets the hash of its current content, and the
    review time if it has none. Run it after a review session in QGIS.

    :param ds: The dataset (or its folder).
    :param target: The target; ``None`` for every target that is reviewed
                   (not derived).
    :param reviewer: Reviewer recorded for labels that have none (Default =
                     leave them empty).
    :return: The number of labels updated.

    .. code:: python

        from rsgispy.ml.chips import sync_reviews

        n = sync_reviews("my_chips", "mangrove")
    """
    ds = as_dataset(ds)
    ds.require_writable()
    if target is None:
        names = [n for n, t in ds.spec.targets.items() if t.derived_from is None]
    else:
        names = [target]
    total = 0
    for name in names:
        tspec = _reviewable(ds, name)
        with _gpkg.open_index(ds.index_path, readonly=True) as con:
            labels = _read_labels(con, name, columns=_label_cols(tspec, ["reviewer", "reviewed_at"]),
                                  where="status <> 'unchecked' AND reviewed_sha256 IS NULL")
        now = review_time()
        records = []
        no_content = []
        for row in labels.itertuples(index=False):
            sha = label_content_sha256(ds, tspec, row)
            if sha is None:
                no_content.append(row.label_id)
                continue
            rec: Dict[str, Any] = {"label_id": row.label_id, "reviewed_sha256": sha}
            if _is_null(row.reviewer) and reviewer is not None:
                rec["reviewer"] = str(reviewer)
            if _is_null(row.reviewed_at):
                rec["reviewed_at"] = now
            records.append(rec)
        if no_content:
            warnings.warn(f"Target '{name}': {len(no_content)} reviewed label(s) have no content "
                          f"to hash (missing file or value), e.g. '{no_content[0]}'.", stacklevel=2)
        _write_label_rows(ds, name, records)
        total += len(records)
    return total


def find_stale_reviews(ds: ChipDataset, target: str) -> pd.DataFrame:
    """
    Reviewed labels whose content no longer matches ``reviewed_sha256``.
    Labels whose content cannot be read are left out.

    :return: DataFrame with ``label_id``, ``chip_id``, ``status``,
             ``reviewed_sha256`` and ``content_sha256``.
    """
    tspec = ds.target_spec(target)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, columns=_label_cols(tspec, ["reviewed_sha256"]),
                              where="status <> 'unchecked' AND reviewed_sha256 IS NOT NULL")
    rows = []
    for row in labels.itertuples(index=False):
        sha = label_content_sha256(ds, tspec, row)
        if sha is not None and sha != row.reviewed_sha256:
            rows.append({"label_id": row.label_id, "chip_id": row.chip_id, "status": row.status,
                         "reviewed_sha256": row.reviewed_sha256, "content_sha256": sha})
    return pd.DataFrame(rows, columns=["label_id", "chip_id", "status", "reviewed_sha256",
                                       "content_sha256"])


def reset_stale_reviews(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    reviewer: Optional[str] = None,
) -> List[str]:
    """
    Set labels whose content changed after they were reviewed back to
    ``unchecked`` (e.g. after the automated labels were extracted again, or
    a label raster was edited by hand). A change of validity period alone
    does not make a review stale.

    :param ds: The dataset (or its folder).
    :param target: The target (not a derived target).
    :param reviewer: Recorded as who reset the reviews (Default = the
                     session's user name).
    :return: The ids of the labels reset.

    .. code:: python

        from rsgispy.ml.chips import reset_stale_reviews

        reset = reset_stale_reviews("my_chips", "mangrove")
    """
    ds = as_dataset(ds)
    ds.require_writable()
    _reviewable(ds, target)
    stale = find_stale_reviews(ds, target)
    who = _reviewer(reviewer)
    now = review_time()
    records = [{"label_id": lid, "status": "unchecked", "reviewed_sha256": None, "reviewer": who,
                "reviewed_at": now, "review_notes": _RESET_NOTE} for lid in stale["label_id"]]
    _write_label_rows(ds, target, records)
    return list(stale["label_id"])


# ---------------------------------------------------------------------------
# Agreement with the automated labels
# ---------------------------------------------------------------------------


def pixel_agreement(label: np.ndarray, auto: np.ndarray, tspec: TargetSpec
                    ) -> Tuple[int, Optional[float]]:
    """
    ``(n_pxls, agreement)`` of a pixel label with its automated label: the
    pixels compared are those valid (not nodata or ``ignore_value``) in
    either; a pixel agrees when it is valid in both and equal (within
    ``agreement_tolerance`` for continuous targets) in every band.
    """
    if label.shape != auto.shape:
        return 0, None
    valid_l = label_valid_mask(label, tspec.nodata, tspec.ignore_value)
    valid_a = label_valid_mask(auto, tspec.nodata, tspec.ignore_value)
    compare = valid_l | valid_a
    n_pxls = int(compare.sum())
    if n_pxls == 0:
        return 0, None
    if tspec.is_categorical:
        equal = np.all(label == auto, axis=0)
    else:
        tol = tspec.agreement_tolerance or 0.0
        diff = np.abs(label.astype("float64") - auto.astype("float64"))
        equal = np.all(diff <= tol, axis=0)
    agree = valid_l & valid_a & equal
    return n_pxls, float(agree.sum()) / n_pxls


def _chip_agreement(row: Any, tspec: TargetSpec) -> Optional[float]:
    tol = tspec.agreement_tolerance or 0.0
    if not (_is_null(row.values) and _is_null(row.auto_values)):
        if _is_null(row.values) or _is_null(row.auto_values):
            return None
        vals, auto = parse_values(row.values), parse_values(row.auto_values)
        if tspec.task == "chip_multilabel":
            return float({int(v) for v in vals} == {int(v) for v in auto})
        if len(vals) != len(auto):
            return 0.0
        return float(all(abs(a - b) <= tol for a, b in zip(vals, auto, strict=True)))
    if _is_null(row.value) or _is_null(row.auto_value):
        return None
    if tspec.is_categorical:
        return float(int(row.value) == int(row.auto_value))
    return float(abs(float(row.value) - float(row.auto_value)) <= tol)


def _label_agreement(ds: ChipDataset, tspec: TargetSpec, row: Any
                     ) -> Tuple[Optional[int], Optional[float]]:
    if not tspec.is_pixel:
        return None, _chip_agreement(row, tspec)
    if _is_null(row.label_path) or _is_null(row.auto_label_path):
        return None, None
    label = _label_array(ds, row.label_path)
    if label is None:
        return None, None
    if row.label_path == row.auto_label_path:
        n_pxls = int(label_valid_mask(label, tspec.nodata, tspec.ignore_value).sum())
        return n_pxls, (1.0 if n_pxls else None)
    auto = _label_array(ds, row.auto_label_path)
    if auto is None:
        return None, None
    return pixel_agreement(label, auto, tspec)


def calc_label_agreement(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    label_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Agreement of labels with their automated labels.

    For pixel targets it is the share of the compared pixels that agree: the
    pixels valid (not nodata or ``ignore_value``) in either label are
    compared, and a pixel agrees when it is valid in both and has the same
    value (within the target's ``agreement_tolerance`` for continuous
    targets). The values are also written to the labels' ``agreement``
    column. For chip targets it is 1 or 0: whether the value (or the class
    set of a multi-label target) is the automated one.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param label_ids: Only these labels (Default = all).
    :return: DataFrame with ``label_id``, ``chip_id``, ``status``,
             ``method``, ``n_pxls`` (pixel targets: pixels compared) and
             ``agreement`` (``NaN`` without an automated label or a file).

    .. code:: python

        from rsgispy.ml.chips import calc_label_agreement

        agr = calc_label_agreement("my_chips", "mangrove")
        print(agr["agreement"].describe())
    """
    ds = as_dataset(ds)
    tspec = ds.target_spec(target)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, label_ids, columns=_label_cols(tspec))
    rows = []
    for row in labels.itertuples(index=False):
        n_pxls, agreement = _label_agreement(ds, tspec, row)
        rec = {"label_id": row.label_id, "chip_id": row.chip_id, "status": row.status,
               "method": row.method, "agreement": agreement}
        if tspec.is_pixel:
            rec["n_pxls"] = n_pxls
        rows.append(rec)
    cols = ["label_id", "chip_id", "status", "method"] + (["n_pxls"] if tspec.is_pixel else [])
    out = pd.DataFrame(rows, columns=cols + ["agreement"])
    out["agreement"] = out["agreement"].astype("float64")
    if tspec.is_pixel and len(out) and ds.writable:
        _write_label_rows(ds, target, [
            {"label_id": r.label_id, "agreement": None if _is_null(r.agreement) else r.agreement}
            for r in out.itertuples(index=False)
        ])
    return out


# ---------------------------------------------------------------------------
# Label edits
# ---------------------------------------------------------------------------


def _edit_applies(edit: Any, label: Any) -> bool:
    """Whether an edit's scope (label id, period or neither) covers a label."""
    if not _is_null(edit.label_id):
        return str(edit.label_id) == label.label_id
    if _is_null(edit.valid_start) and _is_null(edit.valid_end):
        return True
    start = _OPEN_START if _is_null(edit.valid_start) else str(edit.valid_start)
    end = _OPEN_END if _is_null(edit.valid_end) else str(edit.valid_end)
    return start <= label.valid_end and label.valid_start <= end


def _check_edit_value(value: Any, tspec: TargetSpec) -> Optional[str]:
    """Why an edit value cannot be burnt into a label (``None`` if it can)."""
    if _is_null(value):
        return "has no value"
    val = float(value)
    special = [v for v in (tspec.ignore_value, tspec.nodata) if v is not None]
    if tspec.is_categorical:
        if val not in set(tspec.class_values) | set(special):
            return f"value {val:g} is not a class value, the ignore value or nodata"
        return None
    if not math.isfinite(val):
        return f"value {val} is not finite"
    if tspec.valid_range is not None and val not in special:
        low, high = tspec.valid_range
        if not low <= val <= high:
            return f"value {val:g} is outside valid_range {low:g} to {high:g}"
    dtype = np.dtype(tspec.storage_dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if not info.min <= round(val) <= info.max:
            return f"value {val:g} does not fit the label data type {dtype.name}"
    return None


def _burn_value(value: float, dtype: np.dtype) -> Any:
    if np.issubdtype(dtype, np.integer):
        return dtype.type(int(round(value)))
    return dtype.type(value)


def _edit_label_one(ds: ChipDataset, common: Mapping[str, Any], task: Mapping[str, Any]
                    ) -> Dict[str, Any]:
    import rasterio.features  # pylint: disable=import-outside-toplevel
    import shapely  # pylint: disable=import-outside-toplevel

    target = common["target"]
    tspec = ds.spec.targets[target]
    res = ds.spec.target_res(target)
    box = tuple(task["box"])
    auto = read_label_array(ds.resolve(task["auto_label_path"]))
    shape = _raster.box_shape(box, res)
    if auto.shape[1:] != tuple(shape):
        raise rsgispy.RSGISPyException(
            f"The automated label of '{task['label_id']}' is {auto.shape[1:]} pixels, not the "
            f"chip's {tuple(shape)}."
        )
    transform = _raster.box_transform(box, res)
    allowed = _edit_allowed_masks(ds, common.get("edit_masks"), task, box, tuple(shape))
    arr = auto.copy()
    applied: List[int] = []
    for edit_id, value, wkb in task["edits"]:
        mask = rasterio.features.geometry_mask([shapely.from_wkb(wkb)], out_shape=tuple(shape),
                                               transform=transform, invert=True)
        if float(value) in allowed:
            mask &= allowed[float(value)]
        if mask.any():
            arr[:, mask] = _burn_value(value, arr.dtype)
            applied.append(int(edit_id))
    out: Dict[str, Any] = {"label_id": task["label_id"], "applied": applied}
    if not applied:
        out["revert"] = True
        out["stats"] = pixel_label_stats(auto, tspec)
        return out
    sha = _hash.array_sha256(arr)
    final_rel = _schema.label_relpath(target, task["label_id"], final=True)
    final_full = ds.resolve(final_rel)
    if (task["label_path"] == final_rel and task["edit_ids"] == applied
            and task["reviewed_sha256"] == sha and os.path.exists(final_full)
            and _hash.array_sha256(read_label_array(final_full)) == sha):
        out["unchanged"] = True
        return out
    write_label_file(ds, target, task["label_id"], task["chip_id"], arr, final_rel,
                     task["proj_code"], box, common["creation_opts"])
    out.update(label_path=final_rel, sha=sha, stats=pixel_label_stats(arr, tspec),
               agreement=pixel_agreement(arr, auto, tspec)[1])
    return out


def _check_edit_masks(ds: ChipDataset, tspec: TargetSpec,
                      edit_masks: Optional[Mapping[Any, Tuple[str, str, Sequence[Any]]]]
                      ) -> Dict[float, Tuple[str, int, List[float]]]:
    """
    Check ``edit_masks`` of :func:`apply_label_edits` and return it as edit
    value to ``(input, 0-based band index, allowed values)``.
    """
    out: Dict[float, Tuple[str, int, List[float]]] = {}
    for value, rule in (edit_masks or {}).items():
        why = _check_edit_value(value, tspec)
        if why is not None:
            raise rsgispy.RSGISPyException(f"edit_masks: {why}.")
        try:
            name, band, values = rule
        except (TypeError, ValueError) as exc:
            raise rsgispy.RSGISPyException(
                f"edit_masks[{value}] must be (input, band name, values), not {rule!r}."
            ) from exc
        if name not in ds.spec.inputs:
            raise rsgispy.RSGISPyException(f"edit_masks[{value}]: unknown input '{name}'.")
        ispec = ds.spec.inputs[name]
        if ispec.n_steps != 1:
            raise rsgispy.RSGISPyException(
                f"edit_masks[{value}]: input '{name}' has {ispec.n_steps} steps; only an input "
                "with one step can mask edits."
            )
        if band not in ispec.band_names:
            raise rsgispy.RSGISPyException(
                f"edit_masks[{value}]: input '{name}' has no band '{band}' "
                f"({', '.join(ispec.band_names)})."
            )
        vals = [values] if np.isscalar(values) else list(values)
        out[float(value)] = (name, ispec.band_names.index(band), [float(v) for v in vals])
    return out


def _edit_mask_paths(ds: ChipDataset, chip_ids: Sequence[str], names: Sequence[str]
                     ) -> Dict[Tuple[str, str], str]:
    """``(chip_id, input)`` to the path of the input chip (variant 0) used to mask edits."""
    if not names or not chip_ids:
        return {}
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        rows = _read_where_in(con, _schema.CHIP_INPUTS_TABLE, "chip_id", list(chip_ids),
                              columns=["chip_id", "input", "step", "variant", "path"])
    rows = rows[rows["input"].isin(list(names)) & (rows["variant"] == 0) & (rows["step"] == 0)]
    paths = {(r.chip_id, r.input): r.path for r in rows.itertuples(index=False)}
    missing = [(c, n) for c in chip_ids for n in names if (c, n) not in paths]
    if missing:
        raise rsgispy.RSGISPyException(
            f"{len(missing)} chip(s) have no input to mask the edits with, e.g. input "
            f"'{missing[0][1]}' of chip '{missing[0][0]}' (run assign_input_sources)."
        )
    return paths


def _edit_allowed_masks(ds: ChipDataset, rules: Optional[Mapping[float, Tuple[str, int, List[float]]]],
                        task: Mapping[str, Any], box: Any, shape: Tuple[int, int]
                        ) -> Dict[float, np.ndarray]:
    """Edit value to the pixels of the chip that an edit with that value may change."""
    if not rules:
        return {}
    used = {float(v) for _, v, _ in task["edits"]} & set(rules)
    bands: Dict[str, np.ndarray] = {}
    out: Dict[float, np.ndarray] = {}
    with _raster.RasterCache() as cache:
        for value in sorted(used):
            name, bidx, values = rules[value]
            if name not in bands:
                arr, _, _ = read_input_box(ds, name, task["mask_paths"][name],
                                           task["proj_code"], box, cache)
                if arr.shape[1:] != shape:
                    raise rsgispy.RSGISPyException(
                        f"Input '{name}' of chip '{task['chip_id']}' is {arr.shape[1:]} pixels, "
                        f"not the label's {shape}."
                    )
                bands[name] = arr
            out[value] = np.isin(bands[name][bidx], values)
    return out


def _edit_worker(batch: Tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]
                 ) -> List[Dict[str, Any]]:
    common, tasks = batch
    ds = _worker_dataset(common)
    return [_edit_label_one(ds, common, task) for task in tasks]


def _edit_geoms_native(edits: pd.DataFrame, index_crs: str, codes: Sequence[str]
                       ) -> Dict[Tuple[int, str], bytes]:
    """WKB of each edit geometry in each chip CRS that it is needed in."""
    import geopandas as gpd  # pylint: disable=import-outside-toplevel
    import shapely  # pylint: disable=import-outside-toplevel

    out: Dict[Tuple[int, str], bytes] = {}
    series = gpd.GeoSeries(list(edits.geometry), crs=index_crs)
    for code in codes:
        native = series.to_crs(code)
        for pos, geom in enumerate(native):
            out[(pos, code)] = shapely.to_wkb(geom)
    return out


def _edit_ids(text: Any) -> Optional[List[int]]:
    if _is_null(text):
        return None
    return [int(v) for v in json.loads(text)]


def _editors(edits: pd.DataFrame, applied: Sequence[int]) -> Optional[str]:
    names = edits.set_index("edit_id")["editor"]
    found = [str(names[e]) for e in applied if e in names.index and not _is_null(names[e])]
    return ", ".join(dict.fromkeys(found)) or None


def apply_label_edits(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    label_ids: Optional[Sequence[str]] = None,
    edit_masks: Optional[Mapping[Any, Tuple[str, str, Sequence[Any]]]] = None,
    reviewer: Optional[str] = None,
    n_jobs: int = 1,
    creation_opts: Optional[Mapping[str, Any]] = None,
    use_pbar: bool = True,
) -> List[str]:
    """
    Burn the correction polygons of the ``label_edits`` layer into the
    automated labels of a pixel target.

    For each label, the edits whose scope covers it are burnt into its
    automated label in ``created`` order (then ``edit_id``; edits without
    ``created`` first), so later edits win where edits overlap. An edit with
    a ``label_id`` applies to that label only; an edit with a period
    (``valid_start`` and/or ``valid_end``; a missing end is open) applies to
    the labels whose period overlaps it; an edit with neither applies to
    every label whose chip it covers. A pixel is burnt when its centre is
    inside the edit. Use the target's ``ignore_value`` to blank out an
    ambiguous area.

    ``edit_masks`` limits where edits of a value may change the label: an
    edit whose value is a key changes only the pixels inside it where the
    named band of the input chip (variant 0 of a one-step input) has one of
    the listed values; the other pixels keep the automated label (or an
    earlier edit). For example, driver classes of a change mask can be kept
    to the pixels of their change type, however loosely the polygons are
    drawn. Edit values that are not keys are burnt wherever the edit covers.

    The result is written to ``labels/<target>/final/<label_id>.tif``. The
    label then has that ``label_path``, the method ``automated_edited``, the
    status ``corrected``, the ids of the edits applied (``edit_ids``), its
    statistics and its agreement with the automated label. Running it again
    changes only the labels whose result changed; a label whose edits were
    all removed goes back to its automated label and ``unchecked`` (its old
    file is left in place).

    Labels are left as they are when they are ``rejected``, have no automated
    label, or were corrected by hand (``label_path`` is not the automated
    label and no edits were applied by rsgispy). The corrected file is
    rewritten from the automated label and the edits, so do not also edit it
    by hand.

    :param ds: The dataset (or its folder).
    :param target: A pixel target (not a derived target).
    :param label_ids: Only these labels (Default = every label of the target).
    :param edit_masks: Edit value to ``(input, band name, values)``: edits of
                       that value change only the pixels where the band of
                       the input has one of the values (Default = edits
                       change every pixel they cover).
    :param reviewer: Recorded as the reviewer of the corrected labels
                     (Default = the editors of the edits applied, else the
                     session's user name).
    :param n_jobs: Number of processes (-1 = all cores).
    :param creation_opts: Extra GeoTIFF creation options.
    :param use_pbar: Show a progress bar.
    :return: The ids of the labels changed.

    .. code:: python

        from rsgispy.ml.chips import apply_label_edits

        changed = apply_label_edits("my_chips", "mangrove")

        # Loss drivers only on loss pixels (band chng = 1), gain drivers only
        # on gain pixels (chng = 2).
        masks = {1: ("change", "chng", [1]), 2: ("change", "chng", [1]),
                 3: ("change", "chng", [2])}
        changed = apply_label_edits("my_chips", "drivers", edit_masks=masks)
    """
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements,too-many-arguments
    import shapely  # pylint: disable=import-outside-toplevel

    ds = as_dataset(ds)
    ds.require_writable()
    tspec = _reviewable(ds, target)
    if not tspec.is_pixel:
        raise rsgispy.RSGISPyException(
            f"Target '{target}' is a {tspec.task} target: label edits apply to pixel targets "
            "(set the label's value instead)."
        )
    edit_cols = [_schema.LABEL_EDITS_FID, "value", "label_id", "valid_start", "valid_end",
                 "editor", "created"]
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, label_ids,
                              columns=_label_cols(tspec, ["edit_ids", "reviewed_sha256"]))
        edits = _gpkg.read_table(con, _schema.LABEL_EDITS_LAYER, columns=edit_cols,
                                 where="target = ?", params=[target],
                                 order_by=f"created IS NOT NULL, created, {_schema.LABEL_EDITS_FID}")
        chips = _read_where_in(con, _schema.CHIPS_LAYER, "chip_id", list(labels["chip_id"].unique()),
                               columns=["chip_id", "proj_code", "proj_xmin", "proj_ymin",
                                        "proj_xmax", "proj_ymax"], geometry=True)
    if labels.empty:
        return []
    edits = edits.rename(columns={_schema.LABEL_EDITS_FID: "edit_id"})
    has_geom = np.array([g is not None and not g.is_empty for g in edits.geometry], dtype=bool)
    if not has_geom.all():
        warnings.warn(f"{int((~has_geom).sum())} label edit(s) of target '{target}' have no "
                      "geometry and are ignored.", stacklevel=2)
        edits = edits[has_geom].reset_index(drop=True)
    chips = chips.set_index("chip_id")
    chip_edits: Dict[str, List[int]] = {}
    if len(edits):
        tree = shapely.STRtree(np.asarray(chips.geometry.values))
        e_idx, c_idx = tree.query(np.asarray(edits.geometry.values), predicate="intersects")
        for epos, cpos in sorted(zip(e_idx.tolist(), c_idx.tolist(), strict=True)):
            chip_edits.setdefault(chips.index[cpos], []).append(epos)
    wanted: List[Tuple[Any, List[int]]] = []
    skipped: Dict[str, List[str]] = {"rejected": [], "no automated label": [], "corrected by hand": []}
    for label in labels.itertuples(index=False):
        positions = [p for p in chip_edits.get(label.chip_id, [])
                     if _edit_applies(edits.iloc[p], label)]
        old_ids = _edit_ids(label.edit_ids)
        if not positions and old_ids is None:
            continue
        if label.status == "rejected":
            skipped["rejected"].append(label.label_id)
        elif _is_null(label.auto_label_path):
            skipped["no automated label"].append(label.label_id)
        elif label.label_path != label.auto_label_path and old_ids is None:
            skipped["corrected by hand"].append(label.label_id)
        else:
            wanted.append((label, positions))
    for why, ids in skipped.items():
        if ids:
            warnings.warn(f"{len(ids)} label(s) with edits were left as they are ({why}), e.g. "
                          f"'{ids[0]}'.", stacklevel=2)
    bad = []
    used = sorted({p for _, positions in wanted for p in positions})
    for pos in used:
        why = _check_edit_value(edits.iloc[pos]["value"], tspec)
        if why is not None:
            bad.append(f"edit {int(edits.iloc[pos]['edit_id'])} {why}")
    if bad:
        raise rsgispy.RSGISPyException(
            f"{len(bad)} label edit(s) of target '{target}' cannot be applied: " + "; ".join(bad[:5])
        )
    rules = _check_edit_masks(ds, tspec, edit_masks)
    mask_paths = _edit_mask_paths(ds, sorted({label.chip_id for label, _ in wanted}),
                                  sorted({name for name, _, _ in rules.values()}))
    codes = sorted({chips.loc[label.chip_id, "proj_code"] for label, _ in wanted})
    native = _edit_geoms_native(edits, ds.spec.index_crs, codes) if len(edits) and wanted else {}
    tasks = []
    for label, positions in wanted:
        chip = chips.loc[label.chip_id]
        tasks.append({
            "label_id": label.label_id, "chip_id": label.chip_id, "proj_code": chip.proj_code,
            "box": chip_box(chip), "auto_label_path": label.auto_label_path,
            "label_path": label.label_path, "edit_ids": _edit_ids(label.edit_ids),
            "reviewed_sha256": None if _is_null(label.reviewed_sha256) else label.reviewed_sha256,
            "mask_paths": {name: mask_paths[(label.chip_id, name)]
                           for name in {n for n, _, _ in rules.values()}},
            "edits": [(int(edits.iloc[p]["edit_id"]), float(edits.iloc[p]["value"]),
                       native[(p, chip.proj_code)]) for p in positions],
        })
    common = {"dataset_dir": ds.dataset_dir, "spec": ds.spec.to_dict(), "target": target,
              "creation_opts": dict(creation_opts) if creation_opts else None,
              "edit_masks": rules}
    results = _run_batches(_edit_worker, common, tasks, n_jobs, use_pbar)
    now = review_time()
    records = []
    for task, res in zip(tasks, results, strict=True):
        if res.get("unchanged"):
            continue
        if res.get("revert"):
            if task["edit_ids"] is None:
                continue
            rec = {"label_id": task["label_id"], "label_path": task["auto_label_path"],
                   "method": "automated", "edit_ids": None, "status": "unchecked",
                   "reviewed_sha256": None, "reviewer": _reviewer(reviewer), "reviewed_at": now,
                   "agreement": None}
        else:
            rec = {"label_id": task["label_id"], "label_path": res["label_path"],
                   "method": "automated_edited", "edit_ids": json.dumps(res["applied"]),
                   "status": "corrected", "reviewed_sha256": res["sha"],
                   "reviewer": reviewer if reviewer is not None else (
                       _editors(edits, res["applied"]) or _reviewer(None)),
                   "reviewed_at": now, "agreement": res["agreement"]}
        rec.update(res["stats"])
        records.append(rec)
    _write_label_rows(ds, target, records)
    return [rec["label_id"] for rec in records]


# ---------------------------------------------------------------------------
# Summaries, samples and accuracy
# ---------------------------------------------------------------------------


def _target_names(ds: ChipDataset, target: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if target is None:
        return list(ds.spec.targets)
    names = [target] if isinstance(target, str) else list(target)
    for name in names:
        ds.target_spec(name)
    return names


def _labels_with_chips(con, ds: ChipDataset, target: str, cols: Sequence[str]) -> pd.DataFrame:
    """
    Labels of active chips with the requested columns, taken from the target
    layer or, failing that, the ``chips`` layer (labels keep their order).
    """
    layer = _schema.target_layer(target)
    tcols = _gpkg.table_columns(con, layer)
    ccols = _gpkg.table_columns(con, _schema.CHIPS_LAYER)
    unknown = [c for c in cols if c not in tcols and c not in ccols]
    if unknown:
        raise rsgispy.RSGISPyException(
            f"Unknown column(s) {', '.join(unknown)}: use columns of 'chips' or '{layer}'."
        )
    lab_cols = list(dict.fromkeys(["label_id", "chip_id", "status", "method"]
                                  + [c for c in cols if c in tcols]))
    chip_cols = list(dict.fromkeys(["chip_id"] + [c for c in cols
                                                  if c not in tcols and c in ccols]))
    labels = _gpkg.read_table(con, layer, columns=lab_cols, geometry=False)
    chips = _gpkg.read_table(con, _schema.CHIPS_LAYER, columns=chip_cols, where="active = 1",
                             geometry=False)
    return labels.merge(chips, on="chip_id", how="inner")


def _summary_row(grp: pd.DataFrame, accepted: Sequence[str]) -> Dict[str, Any]:
    counts = grp["status"].value_counts()
    row: Dict[str, Any] = {s: int(counts.get(s, 0)) for s in _schema.STATUSES}
    row["n_labels"] = len(grp)
    row["n_reviewed"] = len(grp) - row["unchecked"]
    row["n_accepted"] = int(sum(row[s] for s in accepted))
    judged = grp[grp["method"].isin(_AUTO_METHODS) & grp["status"].isin(_JUDGED)]
    correct = int(((judged["status"] == "confirmed") & (judged["method"] == "automated")).sum())
    row["auto_accuracy"] = correct / len(judged) if len(judged) else float("nan")
    return row


def review_summary(
    ds: Union[ChipDataset, PathLike],
    target: Optional[Union[str, Sequence[str]]] = None,
    *,
    by: Union[str, Sequence[str]] = ("split",),
) -> pd.DataFrame:
    """
    Count the labels of active chips by status, for each target and group.

    ``auto_accuracy`` is the share of the reviewed automated labels
    (``confirmed``, ``corrected`` or ``rejected``) that were confirmed
    unchanged. It is not weighted: for an estimate with a confidence
    interval that accounts for how the chips were sampled, use
    :func:`estimate_auto_label_accuracy`.

    :param ds: The dataset (or its folder).
    :param target: A target, a list of targets, or ``None`` for all.
    :param by: Columns of the ``chips`` or target layer to group by (Default
               = ``("split",)``; ``()`` for one row per target).
    :return: DataFrame with ``target``, the ``by`` columns, a count for each
             status, ``n_labels``, ``n_reviewed``, ``n_accepted`` (in
             ``accepted_statuses``) and ``auto_accuracy``.

    .. code:: python

        from rsgispy.ml.chips import review_summary

        print(review_summary("my_chips", "mangrove", by=["split", "region"]))
    """
    ds = as_dataset(ds)
    by_cols = [by] if isinstance(by, str) else list(by or ())
    rows = []
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        for name in _target_names(ds, target):
            df = _labels_with_chips(con, ds, name, by_cols)
            if df.empty:
                continue
            if by_cols:
                for key, grp in df.groupby(by_cols, dropna=False, sort=True):
                    keys = key if isinstance(key, tuple) else (key,)
                    row = {"target": name}
                    row.update({c: (None if _is_null(k) else k) for c, k in zip(by_cols, keys,
                                                                                 strict=True)})
                    row.update(_summary_row(grp, ds.spec.accepted_statuses))
                    rows.append(row)
            else:
                rows.append({"target": name, **_summary_row(df, ds.spec.accepted_statuses)})
    cols = (["target"] + by_cols + list(_schema.STATUSES)
            + ["n_labels", "n_reviewed", "n_accepted", "auto_accuracy"])
    return pd.DataFrame(rows, columns=cols)


def _proportional_alloc(sizes: Sequence[int], n_smpls: int) -> List[int]:
    """Largest-remainder proportional allocation of ``n_smpls`` over strata."""
    total = int(sum(sizes))
    if n_smpls >= total:
        return [int(s) for s in sizes]
    quotas = [n_smpls * s / total for s in sizes]
    alloc = [int(math.floor(q)) for q in quotas]
    order = sorted(range(len(sizes)), key=lambda i: (-(quotas[i] - alloc[i]), i))
    for i in order[: n_smpls - sum(alloc)]:
        alloc[i] += 1
    return alloc


def select_review_sample(
    ds: Union[ChipDataset, PathLike],
    target: str,
    n_smpls: int,
    *,
    statuses: Any = ("unchecked",),
    strata_col: Optional[str] = None,
    rnd_seed: Optional[int] = None,
    priority: Optional[float] = None,
) -> List[str]:
    """
    Draw a random sample of labels to review, e.g. to estimate the accuracy
    of the automated labels (:func:`estimate_auto_label_accuracy`) before
    deciding whether every label needs checking.

    Without ``strata_col`` it is a simple random sample of the labels of
    active chips with the given statuses. With ``strata_col`` the sample is
    allocated to the strata in proportion to their size (largest
    remainders), so it stays (close to) self-weighting.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param n_smpls: Sample size (all labels if there are fewer).
    :param statuses: Statuses to sample from (Default = ``("unchecked",)``;
                     ``"all"`` or ``None`` for every status).
    :param strata_col: Optional column of the target or ``chips`` layer to
                       stratify by (e.g. ``stratum``, ``region`` or
                       ``auto_source``).
    :param rnd_seed: Random seed, for a reproducible sample.
    :param priority: If given, set the ``priority`` of the sampled labels to
                     this value, so they can be sorted or filtered in QGIS.
    :return: The sampled label ids, in index order.

    .. code:: python

        from rsgispy.ml.chips import select_review_sample

        smpl = select_review_sample("my_chips", "mangrove", 200, rnd_seed=42, priority=1)
    """
    ds = as_dataset(ds)
    ds.target_spec(target)
    n_smpls = int(n_smpls)
    if n_smpls < 1:
        raise rsgispy.RSGISPyException("n_smpls must be at least 1.")
    status_filter = _status_list(statuses)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        df = _labels_with_chips(con, ds, target, [strata_col] if strata_col else [])
    if status_filter is not None:
        df = df[df["status"].isin(status_filter)].reset_index(drop=True)
    if df.empty:
        warnings.warn(f"Target '{target}' has no labels to sample.", stacklevel=2)
        return []
    rng = _rng(rnd_seed)
    if strata_col is None:
        picked = rng.choice(len(df), size=min(n_smpls, len(df)), replace=False).tolist()
    else:
        keys = df[strata_col].map(lambda v: "" if _is_null(v) else str(v))
        groups = [np.flatnonzero((keys == key).to_numpy()) for key in sorted(keys.unique())]
        alloc = _proportional_alloc([len(g) for g in groups], n_smpls)
        picked = []
        for grp, n_h in zip(groups, alloc, strict=True):
            if n_h:
                picked += grp[rng.choice(len(grp), size=n_h, replace=False)].tolist()
    ids = list(df["label_id"].iloc[sorted(picked)])
    if priority is not None:
        ds.require_writable()
        _write_label_rows(ds, target, [{"label_id": lid, "priority": float(priority)}
                                       for lid in ids])
    return ids


def _weighted_mean(vals: np.ndarray, weights: np.ndarray) -> Tuple[float, float, float]:
    """
    Weighted (Hajek) mean, its standard error (with-replacement
    approximation) and the effective sample size ``(sum w)^2 / sum w^2``.
    """
    total = weights.sum()
    mean = float((weights * vals).sum() / total)
    n_vals = len(vals)
    if n_vals > 1:
        var = n_vals / (n_vals - 1) * float((((weights / total) ** 2) * (vals - mean) ** 2).sum())
        std_err = math.sqrt(var)
    else:
        std_err = float("nan")
    n_eff = float(total**2 / (weights**2).sum())
    return mean, std_err, n_eff


def _wilson(prop: float, n_eff: float, z_val: float) -> Tuple[float, float]:
    denom = 1.0 + z_val**2 / n_eff
    centre = (prop + z_val**2 / (2.0 * n_eff)) / denom
    half = z_val / denom * math.sqrt(prop * (1.0 - prop) / n_eff + z_val**2 / (4.0 * n_eff**2))
    return max(0.0, centre - half), min(1.0, centre + half)


def estimate_auto_label_accuracy(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    label_ids: Optional[Sequence[str]] = None,
    conf_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Estimate the accuracy of the automated labels from reviewed labels.

    The labels used are the automated labels (method ``automated`` or
    ``automated_edited``) that were reviewed as ``confirmed``, ``corrected``
    or ``rejected``. An automated label is correct when it was confirmed
    unchanged. Each label is weighted by ``1 / incl_prob`` of its chip (1
    where ``incl_prob`` is not set), so the estimate refers to the population
    the chips were sampled from (e.g. chips from
    :func:`~rsgispy.ml.chips.chips_from_class_sample`). Review a random
    sample (:func:`select_review_sample`) and pass its ids as ``label_ids``.

    The accuracy is the weighted share of correct labels, with the standard
    error of a weighted mean (with-replacement approximation) and a Wilson
    score interval computed with the effective sample size
    ``n_eff = (sum w)^2 / sum w^2``. For pixel targets the pixel agreement is
    also estimated: the weighted mean agreement of the confirmed (1) and
    corrected labels, with a normal interval.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param label_ids: Only these labels (Default = all reviewed labels).
    :param conf_level: Confidence level of the intervals (Default = 0.95).
    :return: A dict: ``n_labels``, ``n_confirmed``, ``n_corrected``,
             ``n_rejected``, ``n_eff``, ``accuracy``, ``accuracy_se``,
             ``accuracy_ci`` (lower, upper) and ``conf_level``; for pixel
             targets also ``n_pixel_labels``, ``pixel_agreement``,
             ``pixel_agreement_se`` and ``pixel_agreement_ci``.

    .. code:: python

        from rsgispy.ml.chips import estimate_auto_label_accuracy

        acc = estimate_auto_label_accuracy("my_chips", "mangrove", label_ids=smpl)
        print(f"{acc['accuracy']:.3f} ({acc['accuracy_ci'][0]:.3f}-{acc['accuracy_ci'][1]:.3f})")
    """
    # pylint: disable=too-many-locals
    ds = as_dataset(ds)
    tspec = ds.target_spec(target)
    if not 0.0 < conf_level < 1.0:
        raise rsgispy.RSGISPyException("conf_level must be between 0 and 1.")
    extra = ["agreement"] if tspec.is_pixel else []
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _read_labels(con, target, label_ids, columns=_label_cols(tspec, extra))
        chips = _read_where_in(con, _schema.CHIPS_LAYER, "chip_id", list(labels["chip_id"].unique()),
                               columns=["chip_id", "incl_prob"])
    if tspec.is_pixel:
        has_auto = labels["auto_label_path"].notna()
    else:
        has_auto = labels["auto_value"].notna() | labels["auto_values"].notna()
    judged = labels[has_auto & labels["status"].isin(_JUDGED)
                    & labels["method"].isin(_AUTO_METHODS)].reset_index(drop=True)
    if judged.empty:
        raise rsgispy.RSGISPyException(
            f"Target '{target}' has no reviewed automated labels (confirmed, corrected or "
            "rejected) to estimate the accuracy from."
        )
    incl = judged["chip_id"].map(chips.set_index("chip_id")["incl_prob"]).astype("float64")
    weights = np.where(incl.notna() & (incl > 0), 1.0 / incl.where(incl > 0, 1.0), 1.0)
    correct = ((judged["status"] == "confirmed") & (judged["method"] == "automated")).to_numpy()
    z_val = statistics.NormalDist().inv_cdf(1.0 - (1.0 - conf_level) / 2.0)
    acc, acc_se, n_eff = _weighted_mean(correct.astype("float64"), weights)
    counts = judged["status"].value_counts()
    out: Dict[str, Any] = {
        "n_labels": len(judged),
        "n_confirmed": int(counts.get("confirmed", 0)),
        "n_corrected": int(counts.get("corrected", 0)),
        "n_rejected": int(counts.get("rejected", 0)),
        "n_eff": n_eff,
        "accuracy": acc,
        "accuracy_se": acc_se,
        "accuracy_ci": _wilson(acc, n_eff, z_val),
        "conf_level": conf_level,
    }
    if tspec.is_pixel:
        agrs, wts = [], []
        for pos, row in enumerate(judged.itertuples(index=False)):
            if row.status == "rejected":
                continue
            if correct[pos]:
                agr = 1.0
            elif not _is_null(row.agreement):
                agr = float(row.agreement)
            else:
                agr = _label_agreement(ds, tspec, row)[1]
            if agr is not None:
                agrs.append(agr)
                wts.append(weights[pos])
        out["n_pixel_labels"] = len(agrs)
        if agrs:
            mean, std_err, _ = _weighted_mean(np.array(agrs), np.array(wts))
            half = z_val * std_err if math.isfinite(std_err) else float("nan")
            out.update(pixel_agreement=mean, pixel_agreement_se=std_err,
                       pixel_agreement_ci=(max(0.0, mean - half), min(1.0, mean + half)))
        else:
            out.update(pixel_agreement=float("nan"), pixel_agreement_se=float("nan"),
                       pixel_agreement_ci=(float("nan"), float("nan")))
    return out


# ---------------------------------------------------------------------------
# Viewing
# ---------------------------------------------------------------------------


def _name_list(name: Optional[Union[str, Sequence[str]]], default: Sequence[str]) -> List[str]:
    if name is None:
        return list(default)
    return [name] if isinstance(name, str) else list(name)


def _vrt_name(name: str, valid_on: Optional[str], code: str, step: Optional[int] = None) -> str:
    parts = [name]
    if valid_on is not None:
        parts.append(valid_on)
    if step is not None:
        parts.append(f"s{step}")
    parts.append(str(code).lower().replace(":", ""))
    return "_".join(parts) + ".vrt"


def _write_mosaics(paths_by_code: Mapping[str, List[str]], out_dir: str, name: str,
                   valid_on: Optional[str], step: Optional[int] = None) -> List[str]:
    from rsgispy.imageutils.vrt import create_mosaic_images_vrt  # pylint: disable=import-outside-toplevel

    out = []
    for code in sorted(paths_by_code):
        paths = paths_by_code[code]
        if not paths:
            continue
        vrt = os.path.join(out_dir, _vrt_name(name, valid_on, code, step))
        create_mosaic_images_vrt(paths, vrt)
        out.append(vrt)
    return out


def _input_variant_choice(rows: pd.DataFrame, n_steps: int, valid_on: Optional[str]
                          ) -> Dict[str, int]:
    """The variant to show for each chip: nearest to ``valid_on``, else the first."""
    ranges = variant_ranges(rows, n_steps)
    ranges = ranges[ranges["complete"]]
    out: Dict[str, int] = {}
    for chip_id, grp in ranges.groupby("chip_id", sort=False):
        if valid_on is None:
            out[chip_id] = int(grp["variant"].min())
            continue
        day = date_ordinal(valid_on)
        best = min(grp.itertuples(index=False), key=lambda v: (
            abs((date_ordinal(v.acq_start) + date_ordinal(v.acq_end)) / 2.0 - day), v.variant))
        out[chip_id] = int(best.variant)
    return out


def build_review_vrts(
    ds: Union[ChipDataset, PathLike],
    out_dir: PathLike,
    *,
    target: Optional[Union[str, Sequence[str]]] = None,
    input_name: Optional[Union[str, Sequence[str]]] = None,
    statuses: Any = None,
    valid_on: Optional[str] = None,
) -> List[str]:
    """
    Build VRT mosaics of the label and input chips of active chips, to view
    them in QGIS under the target layers. Chips in different native CRSs
    cannot share a mosaic, so there is one VRT per CRS, named
    ``<name>[_<valid_on>][_s<step>]_<epsg code>.vrt``.

    For a target, the mosaic holds the label files (``label_path``) of the
    labels with the given statuses; with ``valid_on``, only labels valid on
    that date. Without it, chips with several labels show the one with the
    latest period. For an input, it holds one materialised variant per
    chip: the one closest in time to ``valid_on``, else the first. Virtual
    input chips are left out (view their source rasters instead).

    :param ds: The dataset (or its folder).
    :param out_dir: Output folder (created if needed). Inside the dataset
                    folder the VRTs use relative paths, so it can be moved.
    :param target: A pixel target or a list of them.
    :param input_name: An input or a list of inputs.
                       With neither ``target`` nor ``input_name``, every
                       pixel target and every input is mosaicked.
    :param statuses: Label statuses to include (Default = all).
    :param valid_on: A date (``YYYY-MM-DD``).
    :return: The paths of the VRTs written.

    .. code:: python

        from rsgispy.ml.chips import build_review_vrts

        vrts = build_review_vrts("my_chips", "my_chips/review", target="mangrove",
                                 input_name="s2", valid_on="2020-07-01")
    """
    # pylint: disable=too-many-locals,too-many-branches
    ds = as_dataset(ds)
    day = None if valid_on is None else check_date(str(valid_on)[:10], "valid_on")
    pixel_targets = [n for n, t in ds.spec.targets.items() if t.is_pixel]
    if target is None and input_name is None:
        tnames, inames = pixel_targets, list(ds.spec.inputs)
    else:
        tnames = _name_list(target, []) if target is not None else []
        inames = _name_list(input_name, []) if input_name is not None else []
    for name in tnames:
        if not ds.target_spec(name).is_pixel:
            raise rsgispy.RSGISPyException(
                f"Target '{name}' has chip-level labels: there are no label rasters to mosaic."
            )
    for name in inames:
        ds.input_spec(name)
    status_filter = _status_list(statuses)
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        chips = _gpkg.read_table(con, _schema.CHIPS_LAYER, columns=["chip_id", "proj_code"],
                                 where="active = 1", geometry=False).set_index("chip_id")
        label_frames = {
            name: _gpkg.read_table(con, _schema.target_layer(name), geometry=False,
                                   columns=["label_id", "chip_id", "status", "valid_start",
                                            "valid_end", "label_path"],
                                   order_by="valid_start, label_id")
            for name in tnames
        }
    out: List[str] = []
    for name, labels in label_frames.items():
        labels = labels[labels["chip_id"].isin(chips.index) & labels["label_path"].notna()]
        if status_filter is not None:
            labels = labels[labels["status"].isin(status_filter)]
        if day is not None:
            labels = labels[(labels["valid_start"] <= day) & (labels["valid_end"] >= day)]
        by_code: Dict[str, List[str]] = {}
        for row in labels.itertuples(index=False):
            path = ds.resolve(row.label_path)
            if _path_exists(path):
                by_code.setdefault(chips.loc[row.chip_id, "proj_code"], []).append(path)
        out += _write_mosaics(by_code, out_dir, name, day)
    for name in inames:
        ispec = ds.input_spec(name)
        n_steps = ispec.n_steps
        rows = ds.inputs(name)
        rows = rows[rows["chip_id"].isin(chips.index)]
        prefix = f"inputs/{name}/"
        virtual = rows[~rows["path"].astype(str).str.startswith(prefix)]
        if len(virtual):
            warnings.warn(f"Input '{name}': {virtual['chip_id'].nunique()} chip(s) are virtual and "
                          "are left out of the mosaics (view their source rasters).", stacklevel=2)
        rows = rows[rows["path"].astype(str).str.startswith(prefix)]
        choice = _input_variant_choice(rows, n_steps, day)
        for step in range(n_steps):
            by_code = {}
            sel = rows[(rows["step"] == step)
                       & (rows["variant"] == rows["chip_id"].map(choice))]
            for row in sel.itertuples(index=False):
                by_code.setdefault(chips.loc[row.chip_id, "proj_code"], []).append(
                    ds.resolve(row.path))
            out += _write_mosaics(by_code, out_dir, name, day, step if n_steps > 1 else None)
    return out


# ---------------------------------------------------------------------------
# QGIS styles
# ---------------------------------------------------------------------------

STYLE_TABLE = "layer_styles"
"""The table in which QGIS looks for the styles of the layers of a GeoPackage."""

STYLE_NAME = "rsgispy"
"""Name of the styles written by :func:`write_qgis_styles`."""

STATUS_COLOURS = {
    "unchecked": "158,158,158",
    "confirmed": "46,125,50",
    "corrected": "21,101,192",
    "uncertain": "239,108,0",
    "rejected": "198,40,40",
}
"""Outline colour (RGB) of each status in the QGIS style of a target layer."""

_STYLE_LAYER = _schema.LayerDef(
    STYLE_TABLE,
    tuple(
        _schema.Column(name, sql_type)
        for name, sql_type in (
            ("f_table_catalog", "TEXT"), ("f_table_schema", "TEXT"), ("f_table_name", "TEXT"),
            ("f_geometry_column", "TEXT"), ("styleName", "TEXT"), ("styleQML", "TEXT"),
            ("styleSLD", "TEXT"), ("useAsDefault", "INTEGER"), ("description", "TEXT"),
            ("owner", "TEXT"), ("ui", "TEXT"), ("update_time", "TEXT"),
        )
    ),
    False,
    "id",
)

_TARGET_READ_ONLY = ("label_id", "chip_id", "method", "auto_source", "reviewed_at",
                     "reviewed_sha256", "edit_ids", "label_path", "auto_label_path",
                     "label_valid_frac", "agreement", "class_counts", "value_stats", "auto_value",
                     "auto_values")


def _opt(parent: Any, type_: Optional[str] = None, name: Optional[str] = None,
         value: Optional[str] = None) -> Any:
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    elem = ET.SubElement(parent, "Option")
    if name is not None:
        elem.set("name", name)
    if value is not None:
        elem.set("value", value)
    if type_ is not None:
        elem.set("type", type_)
    return elem


def _fill_symbol(parent: Any, name: str, fill: str, outline: str, width: str) -> None:
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    sym = ET.SubElement(parent, "symbol", {"type": "fill", "name": name, "alpha": "1",
                                           "clip_to_extent": "1", "force_rhr": "0"})
    lyr = ET.SubElement(sym, "layer", {"class": "SimpleFill", "enabled": "1", "locked": "0",
                                       "pass": "0"})
    opts = _opt(lyr, "Map")
    for key, val in (("color", fill), ("outline_color", outline), ("outline_style", "solid"),
                     ("outline_width", width), ("outline_width_unit", "MM"), ("style", "solid"),
                     ("joinstyle", "bevel")):
        _opt(opts, "QString", key, val)


def _field_widget(fields: Any, name: str, widget: str) -> Any:
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    fld = ET.SubElement(fields, "field", {"name": name, "configurationFlags": "NoFlag"})
    edit = ET.SubElement(fld, "editWidget", {"type": widget})
    return _opt(ET.SubElement(edit, "config"), "Map")


def _value_map(fields: Any, name: str, items: Sequence[Tuple[str, str]]) -> None:
    cfg = _field_widget(fields, name, "ValueMap")
    lst = _opt(cfg, "List", "map")
    for label, value in items:
        _opt(_opt(lst, "Map"), "QString", label, value)


def _date_widget(fields: Any, name: str, allow_null: bool) -> None:
    cfg = _field_widget(fields, name, "DateTime")
    _opt(cfg, "bool", "allow_null", "true" if allow_null else "false")
    _opt(cfg, "bool", "calendar_popup", "true")
    _opt(cfg, "QString", "display_format", "yyyy-MM-dd")
    _opt(cfg, "QString", "field_format", "yyyy-MM-dd")
    _opt(cfg, "bool", "field_iso_format", "false")


def _qml_text(root: Any) -> str:
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    ET.indent(root, space=" ")
    return ("<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n"
            + ET.tostring(root, encoding="unicode") + "\n")


def _qml_root() -> Any:
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    return ET.Element("qgis", {"version": "3.28.0", "styleCategories": "Symbology|Fields|Forms|Temporal"})


def _class_items(tspec: TargetSpec) -> List[Tuple[str, str]]:
    items = [(f"{c.name} ({c.value})", str(c.value)) for c in tspec.classes]
    if tspec.ignore_value is not None:
        items.append((f"ignore ({tspec.ignore_value:g})", f"{tspec.ignore_value:g}"))
    return items


def target_style_qml(tspec: TargetSpec) -> str:
    """
    QML of a target layer: outlines coloured by status, a status drop-down,
    date pickers for the validity period, temporal properties on
    ``valid_start`` / ``valid_end`` (so QGIS's temporal controller shows the
    labels valid on a date), ``reviewer`` defaulting to the QGIS user name on
    every change, and the columns rsgispy maintains read-only (for a derived
    target also the status, period and values, which follow the parent).
    """
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    root = _qml_root()
    temporal = ET.SubElement(root, "temporal", {
        "enabled": "1", "mode": "2", "startField": "valid_start", "endField": "valid_end",
        "limitMode": "1", "accumulate": "0", "durationUnit": "min", "fixedDuration": "0",
        "durationField": "", "startExpression": "", "endExpression": ""})
    rng = ET.SubElement(temporal, "fixedRange")
    ET.SubElement(rng, "start")
    ET.SubElement(rng, "end")
    rend = ET.SubElement(root, "renderer-v2", {"type": "categorizedSymbol", "attr": "status",
                                               "symbollevels": "0", "enableorderby": "0",
                                               "forceraster": "0", "referencescale": "-1"})
    cats = ET.SubElement(rend, "categories")
    syms = ET.SubElement(rend, "symbols")
    for idx, status in enumerate(_schema.STATUSES):
        ET.SubElement(cats, "category", {"value": status, "label": status, "symbol": str(idx),
                                         "type": "string", "render": "true"})
        _fill_symbol(syms, str(idx), "0,0,0,0", STATUS_COLOURS[status] + ",255", "0.6")
    fields = ET.SubElement(root, "fieldConfiguration")
    _value_map(fields, "status", [(s, s) for s in _schema.STATUSES])
    _date_widget(fields, "valid_start", False)
    _date_widget(fields, "valid_end", False)
    if tspec.task == "chip_classification" and tspec.classes:
        _value_map(fields, "value", _class_items(tspec))
    defaults = ET.SubElement(root, "defaults")
    ET.SubElement(defaults, "default", {"field": "reviewer", "expression": "@user_account_name",
                                        "applyOnUpdate": "1"})
    editable = ET.SubElement(root, "editable")
    read_only = set(_TARGET_READ_ONLY)
    if tspec.derived_from is not None:  # copied from the parent label
        read_only |= {"status", "valid_start", "valid_end", "value", "values"}
    for col in _schema.target_columns(tspec.task):
        if col.name in read_only:
            ET.SubElement(editable, "field", {"name": col.name, "editable": "0"})
    ET.SubElement(root, "layerGeometryType").text = "2"
    return _qml_text(root)


def edits_style_qml(ds: ChipDataset) -> str:
    """
    QML of the ``label_edits`` layer: translucent magenta polygons, a target
    drop-down (and a class drop-down for ``value`` when there is one
    segmentation target), optional date pickers for the period, and
    ``editor`` and ``created`` filled in for new edits.
    """
    import xml.etree.ElementTree as ET  # pylint: disable=import-outside-toplevel

    root = _qml_root()
    rend = ET.SubElement(root, "renderer-v2", {"type": "singleSymbol", "symbollevels": "0",
                                               "enableorderby": "0", "forceraster": "0",
                                               "referencescale": "-1"})
    _fill_symbol(ET.SubElement(rend, "symbols"), "0", "255,0,255,70", "255,0,255,255", "0.4")
    fields = ET.SubElement(root, "fieldConfiguration")
    pixel = [n for n, t in ds.spec.targets.items() if t.is_pixel and t.derived_from is None]
    _value_map(fields, "target", [(n, n) for n in pixel])
    segs = [t for t in (ds.spec.targets[n] for n in pixel) if t.task == "segmentation"]
    if len(segs) == 1 and segs[0].classes:
        _value_map(fields, "value", _class_items(segs[0]))
    _date_widget(fields, "valid_start", True)
    _date_widget(fields, "valid_end", True)
    defaults = ET.SubElement(root, "defaults")
    ET.SubElement(defaults, "default", {"field": "editor", "expression": "@user_account_name",
                                        "applyOnUpdate": "0"})
    ET.SubElement(defaults, "default", {
        "field": "created", "expression": "format_date(now(), 'yyyy-MM-dd''T''HH:mm:ss')",
        "applyOnUpdate": "0"})
    if len(pixel) == 1:
        ET.SubElement(defaults, "default", {"field": "target", "expression": f"'{pixel[0]}'",
                                            "applyOnUpdate": "0"})
    ET.SubElement(root, "layerGeometryType").text = "2"
    return _qml_text(root)


def write_qgis_styles(ds: Union[ChipDataset, PathLike]) -> List[str]:
    """
    Store QGIS styles and forms for reviewing in the index, as the default
    styles of the target layers and of ``label_edits`` (in the GeoPackage's
    ``layer_styles`` table, where QGIS looks for them when a layer is
    added):

    * target layers: outlines coloured by status, a status drop-down, date
      pickers for ``valid_start`` and ``valid_end``, temporal properties on
      the validity period (QGIS's temporal controller then shows only the
      labels valid on the chosen date), ``reviewer`` set to the QGIS user
      name whenever a label is changed, and the columns rsgispy maintains
      read-only;
    * ``label_edits``: a target drop-down (and class drop-down with one
      segmentation target), date pickers, and ``editor`` and ``created``
      filled in for new edits (``created`` in local time).

    Running it again replaces the rsgispy styles; other styles in the table
    are kept but are no longer the default. QGIS (checked with 3.44) applies
    the temporal settings when it adds a layer but leaves them switched off:
    tick *Dynamic Temporal Control* once under Layer Properties > Temporal
    (the fields are already set).

    :param ds: The dataset (or its folder).
    :return: The names of the layers styled.

    .. code:: python

        from rsgispy.ml.chips import write_qgis_styles

        write_qgis_styles("my_chips")
    """
    ds = as_dataset(ds)
    ds.require_writable()
    styles = {_schema.target_layer(name): target_style_qml(tspec)
              for name, tspec in ds.spec.targets.items()}
    styles[_schema.LABEL_EDITS_LAYER] = edits_style_qml(ds)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        exists = _gpkg.table_exists(con, STYLE_TABLE)
    if not exists:
        _gpkg.create_layer(ds.index_path, _STYLE_LAYER)
    names = list(styles)
    marks = ", ".join("?" for _ in names)
    now = review_time()
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute(f"DELETE FROM {STYLE_TABLE} WHERE styleName = ? AND f_table_name IN ({marks})",
                    [STYLE_NAME] + names)
        con.execute(f"UPDATE {STYLE_TABLE} SET useAsDefault = 0 WHERE f_table_name IN ({marks})",
                    names)
        _gpkg.insert_rows(con, STYLE_TABLE, [
            {"f_table_catalog": "", "f_table_schema": "", "f_table_name": name,
             "f_geometry_column": _schema.GEOM_COL, "styleName": STYLE_NAME, "styleQML": qml,
             "styleSLD": "", "useAsDefault": 1,
             "description": "rsgispy review style (write_qgis_styles)", "owner": "", "ui": None,
             "update_time": now}
            for name, qml in styles.items()
        ])
    return names
