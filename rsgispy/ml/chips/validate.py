"""
Checking a chip dataset against the format specification
(:func:`validate_chip_dataset`) and repairing its indexes and triggers
(:func:`repair_chip_index`).
"""

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.grid import check_native_crs, is_on_grid, make_chip_id
from rsgispy.ml.chips.pairing import pair_labels, variant_ranges
from rsgispy.ml.chips.spec import parse_version
from rsgispy.ml.chips.splits import split_leakage

__all__ = ["validate_chip_dataset", "repair_chip_index", "CHECKS"]

CHECKS: Dict[str, Tuple[str, str]] = {
    "meta": ("error", "rsgispy_meta disagrees with dataset.json (id or format version)."),
    "layer_missing": ("error", "A required layer or table is missing."),
    "layer_unknown": ("warning", "A target_<name> layer has no target in dataset.json."),
    "column_missing": ("error", "A required column is missing."),
    "column_type": ("warning", "A column has a different type from the specification."),
    "index_missing": ("error", "An rsgispy index is missing (run repair_chip_index)."),
    "trigger_missing": ("error", "An rsgispy trigger is missing (run repair_chip_index)."),
    "required_value": ("error", "A required column is empty."),
    "chip_id": ("error", "A chip id is malformed or not unique."),
    "chip_id_box": ("error", "A default-form chip id does not match its box."),
    "crs": ("error", "A native CRS is not a projected EPSG CRS in metres."),
    "grid": ("error", "A chip box is not on the grid, or its size disagrees with its box."),
    "input_res": ("error", "A chip extent is not a whole number of pixels of an input or target."),
    "split": ("error", "A split value is not train, validate or test."),
    "split_leakage": ("warning", "Active chips in different splits overlap, touch or share a "
                      "group_id (see check_split_leakage)."),
    "active": ("error", "active is not 0 or 1."),
    "input_ref": ("error", "A chip_inputs row refers to an unknown chip, input or step."),
    "acq_period": ("error", "An acquisition period is not valid (bad date, or end before start)."),
    "variant_steps": ("warning", "A variant of an input with several steps lacks some steps."),
    "label_ref": ("error", "A label refers to an unknown chip."),
    "label_id": ("error", "A label id is not <chip_id>_<k> or not unique."),
    "label_period": ("error", "A validity period is missing, reversed, malformed or overlapping."),
    "status": ("error", "A status is not one of the allowed values."),
    "method": ("error", "A method is not one of the allowed values."),
    "auto_source": ("error", "An auto source is not defined for the target."),
    "edit_ref": ("error", "A label edit refers to an unknown target or label, or has no value."),
    "corrected_path": ("error", "A corrected pixel label uses its automated label file as its "
                       "label_path."),
    "review_unsynced": ("warning", "A reviewed label has no reviewed_sha256 (run sync_reviews)."),
    "stale_review": ("warning", "With check_content: a reviewed label's content changed after "
                     "the review (run reset_stale_reviews)."),
    "confirmed_differs": ("warning", "With check_content: a confirmed label differs from its "
                          "automated label."),
    "derived_sync": ("warning", "A derived label has no parent label, or a different status or "
                     "period (run derive_chip_targets)."),
    "file_missing": ("error", "A referenced file does not exist."),
    "temporal_mismatch": ("warning", "A label of an active chip has acquisitions of a required "
                          "input, but none in its validity period."),
}
"""Check name to (level, description)."""


class _Issues:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, check: str, layer: Optional[str], item: Any, message: str,
            level: Optional[str] = None) -> None:
        self.rows.append(
            {
                "level": level or CHECKS[check][0],
                "check": check,
                "layer": layer,
                "item": None if item is None else str(item),
                "message": message,
            }
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["level", "check", "layer", "item", "message"])


_DEFAULT_ID_RE = re.compile(r"^([0-9]+)_(-?[0-9]+)_(-?[0-9]+)(?:_([0-9]+)x([0-9]+))?$")


def _isnull(val: Any) -> bool:
    return val is None or (isinstance(val, float) and np.isnan(val))


def _check_structure(con, ds: ChipDataset, issues: _Issues) -> Dict[str, bool]:
    present: Dict[str, bool] = {}
    layers = list(_schema.core_layers()) + [
        _schema.target_layer_def(name, tgt.task) for name, tgt in ds.spec.targets.items()
    ]
    for layer in layers:
        cols = _gpkg.table_columns(con, layer.name)
        present[layer.name] = bool(cols)
        if not cols:
            issues.add("layer_missing", layer.name, None, f"Layer '{layer.name}' is missing.")
            continue
        for col in layer.columns:
            if col.name not in cols:
                level = "error" if col.required else "warning"
                issues.add("column_missing", layer.name, col.name,
                           f"Column '{col.name}' is missing.", level=level)
            elif cols[col.name] != col.sql_type:
                issues.add("column_type", layer.name, col.name,
                           f"Column '{col.name}' is {cols[col.name]}, not {col.sql_type}.")
    for tbl in _gpkg.list_tables(con):
        if tbl.startswith(_schema.TARGET_PREFIX):
            name = tbl[len(_schema.TARGET_PREFIX):]
            if name not in ds.spec.targets:
                issues.add("layer_unknown", tbl, None, f"Layer '{tbl}' has no target in dataset.json.")
    indexes = set(_gpkg.list_indexes(con))
    triggers = set(_gpkg.list_triggers(con))
    want_idx = list(_schema.core_index_names())
    want_trig = list(_schema.review_log_trigger_names())
    for name in ds.spec.targets:
        if present.get(_schema.target_layer(name)):
            want_idx += _schema.target_index_names(name)
            want_trig += _schema.target_trigger_names(name)
    for idx_name in want_idx:
        if idx_name not in indexes:
            issues.add("index_missing", None, idx_name, f"Index '{idx_name}' is missing.")
    for trig_name in want_trig:
        if trig_name not in triggers:
            issues.add("trigger_missing", None, trig_name, f"Trigger '{trig_name}' is missing.")
    if present.get(_schema.META_TABLE):
        meta = _gpkg.get_meta(con)
        if meta.get("dataset_id") != ds.spec.id:
            issues.add("meta", _schema.META_TABLE, "dataset_id",
                       f"dataset_id is '{meta.get('dataset_id')}', dataset.json has '{ds.spec.id}'.")
        if meta.get("schema_version") != ds.spec.schema_version:
            issues.add("meta", _schema.META_TABLE, "schema_version",
                       f"schema_version is '{meta.get('schema_version')}', dataset.json has "
                       f"'{ds.spec.schema_version}'.")
    return present


def _required_nulls(df: pd.DataFrame, layer: str, columns: Iterable[_schema.Column], key: str,
                    issues: _Issues) -> None:
    for col in columns:
        if not col.required or col.name not in df.columns:
            continue
        nulls = df[df[col.name].isna()]
        for item in nulls[key] if key in df.columns else nulls.index:
            issues.add("required_value", layer, item, f"'{col.name}' is empty.")


def _check_chips(con, ds: ChipDataset, issues: _Issues) -> pd.DataFrame:
    # pylint: disable=too-many-locals,too-many-branches
    layer = _schema.CHIPS_LAYER
    df = _gpkg.read_table(con, layer, geometry=False)
    _required_nulls(df, layer, _schema.CHIPS_COLUMNS, "chip_id", issues)
    grid = ds.spec.grid
    dup = df["chip_id"][df["chip_id"].duplicated(keep=False)].dropna().unique()
    for chip_id in dup:
        issues.add("chip_id", layer, chip_id, f"Chip id '{chip_id}' is not unique.")
    res_checks = [(f"input '{n}'", ds.spec.input_res(n)) for n in ds.spec.inputs]
    res_checks += [(f"target '{n}'", ds.spec.target_res(n)) for n in ds.spec.targets]
    crs_ok: Dict[str, bool] = {}
    for row in df.itertuples(index=False):
        chip_id = row.chip_id
        if _isnull(chip_id):
            continue
        if not _schema.CHIP_ID_RE.match(str(chip_id)):
            issues.add("chip_id", layer, chip_id, f"Chip id '{chip_id}' does not match "
                       f"{_schema.CHIP_ID_PATTERN}.")
        code = row.proj_code
        if not _isnull(code) and code not in crs_ok:
            try:
                check_native_crs(str(code))
                crs_ok[code] = True
            except rsgispy.RSGISPyException as exc:
                crs_ok[code] = False
                issues.add("crs", layer, chip_id, str(exc))
        box = [row.proj_xmin, row.proj_ymin, row.proj_xmax, row.proj_ymax]
        if any(_isnull(v) for v in box):
            continue
        on_grid = all(is_on_grid(box[k], grid.origin[k % 2], grid.snap_dist) for k in range(4))
        w_px = (box[2] - box[0]) / grid.res
        h_px = (box[3] - box[1]) / grid.res
        size_ok = (
            not _isnull(row.width) and not _isnull(row.height)
            and abs(w_px - row.width) < 1e-6 and abs(h_px - row.height) < 1e-6
        )
        if not on_grid or not size_ok:
            issues.add("grid", layer, chip_id, f"Box {box} is not on the grid (res {grid.res:g}, snap "
                       f"{grid.snap_dist:g}) or does not match width {row.width} and height {row.height}.")
        for what, res in res_checks:
            for span in (box[2] - box[0], box[3] - box[1]):
                n_pxl = span / res
                if abs(n_pxl - round(n_pxl)) > 1e-6:
                    issues.add("input_res", layer, chip_id, f"The chip extent {span:g} is not a whole "
                               f"number of {what} pixels ({res:g}).")
                    break
        match = _DEFAULT_ID_RE.match(str(chip_id))
        if match and not _isnull(code) and str(code).upper().startswith("EPSG:"):
            if str(code)[5:] == match.group(1) and size_ok:
                want = make_chip_id(code, box[0], box[3], grid, int(row.width), int(row.height))
                if want != chip_id:
                    issues.add("chip_id_box", layer, chip_id, f"Chip id '{chip_id}' does not match its "
                               f"box (expected '{want}').")
        if not _isnull(row.split) and row.split not in _schema.SPLITS:
            issues.add("split", layer, chip_id, f"Split '{row.split}' is not one of "
                       f"{', '.join(_schema.SPLITS)}.")
        if _isnull(row.active) or int(row.active) not in (0, 1):
            issues.add("active", layer, chip_id, f"active is {row.active!r}, not 0 or 1.")
    return df


_LEAKAGE_BLOCKERS = ("layer_missing", "column_missing", "required_value", "crs")
"""Checks whose errors leave the chip boxes unusable for the leakage check."""


def _check_leakage(ds: ChipDataset, issues: _Issues) -> None:
    if any(row["check"] in _LEAKAGE_BLOCKERS and row["layer"] in (None, _schema.CHIPS_LAYER)
           for row in issues.rows):
        return
    for row in split_leakage(ds, 0.0).itertuples(index=False):
        what = f"share group '{row.group_id}'" if row.reason == "group" else row.reason
        issues.add("split_leakage", _schema.CHIPS_LAYER, row.chip_id_a,
                   f"Chips '{row.chip_id_a}' ({row.split_a}) and '{row.chip_id_b}' ({row.split_b}) "
                   f"are in different splits but {what}.")


def _valid_date(val: Any) -> bool:
    if _isnull(val) or not isinstance(val, str) or not _schema.DATE_RE.match(val):
        return False
    try:
        pd.Timestamp(val)
    except ValueError:
        return False
    return True


def _check_inputs(con, ds: ChipDataset, chip_ids: set, issues: _Issues,
                  check_files: bool) -> pd.DataFrame:
    layer = _schema.CHIP_INPUTS_TABLE
    df = _gpkg.read_table(con, layer)
    _required_nulls(df, layer, _schema.CHIP_INPUTS_COLUMNS, "chip_id", issues)
    key_cols = ["chip_id", "input", "step", "variant"]
    dups = df[df.duplicated(subset=key_cols, keep=False)]
    for row in dups.drop_duplicates(subset=key_cols).itertuples(index=False):
        issues.add("input_ref", layer, row.chip_id, f"Duplicate row for input '{row.input}' step "
                   f"{row.step} variant {row.variant}.")
    checked_paths: Dict[str, bool] = {}
    for row in df.itertuples(index=False):
        item = f"{row.chip_id}/{row.input}/{row.step}/{row.variant}"
        if row.chip_id not in chip_ids:
            issues.add("input_ref", layer, item, f"Chip '{row.chip_id}' does not exist.")
        if row.input not in ds.spec.inputs:
            issues.add("input_ref", layer, item, f"Input '{row.input}' is not defined.")
        elif not _isnull(row.step) and not 0 <= int(row.step) < ds.spec.inputs[row.input].n_steps:
            issues.add("input_ref", layer, item, f"Step {row.step} is out of range.")
        if not (_valid_date(row.acq_start) and _valid_date(row.acq_end)) or (
            str(row.acq_end) < str(row.acq_start)
        ):
            issues.add("acq_period", layer, item, f"Acquisition period {row.acq_start} to "
                       f"{row.acq_end} is not valid.")
        if check_files and not _isnull(row.path):
            path = ds.resolve(row.path)
            if path not in checked_paths:
                checked_paths[path] = _path_exists(path)
            if not checked_paths[path]:
                issues.add("file_missing", layer, item, f"'{row.path}' does not exist.")
    for name, inp in ds.spec.inputs.items():
        if inp.n_steps < 2:
            continue
        ranges = variant_ranges(df[df["input"] == name], inp.n_steps)
        for row in ranges[~ranges["complete"]].itertuples(index=False):
            issues.add("variant_steps", layer, f"{row.chip_id}/{name}/{row.variant}",
                       f"Variant {row.variant} of input '{name}' lacks some of its "
                       f"{inp.n_steps} steps.")
    return df


def _path_exists(path: Optional[str]) -> bool:
    if path is None:
        return False
    if "://" in path or path.startswith("/vsi"):
        return True
    return os.path.exists(path)


def _check_targets(con, ds: ChipDataset, present: Dict[str, bool], chip_ids: set,
                   issues: _Issues, check_files: bool) -> Dict[str, pd.DataFrame]:
    # pylint: disable=too-many-locals,too-many-branches
    out: Dict[str, pd.DataFrame] = {}
    for name, tgt in ds.spec.targets.items():
        layer = _schema.target_layer(name)
        if not present.get(layer):
            continue
        df = _gpkg.read_table(con, layer, geometry=False)
        out[name] = df
        cols = _schema.target_columns(tgt.task)
        _required_nulls(df, layer, cols, "label_id", issues)
        for label_id in df["label_id"][df["label_id"].duplicated(keep=False)].dropna().unique():
            issues.add("label_id", layer, label_id, f"Label id '{label_id}' is not unique.")
        for row in df.itertuples(index=False):
            label_id = row.label_id
            if row.chip_id not in chip_ids:
                issues.add("label_ref", layer, label_id, f"Chip '{row.chip_id}' does not exist.")
            elif not _isnull(label_id) and not re.fullmatch(
                re.escape(str(row.chip_id)) + r"_[1-9][0-9]*", str(label_id)
            ):
                issues.add("label_id", layer, label_id, f"Label id '{label_id}' is not "
                           f"'{row.chip_id}_<k>'.")
            if row.status not in _schema.STATUSES:
                issues.add("status", layer, label_id, f"Status {row.status!r} is not allowed.")
            if row.method not in _schema.METHODS:
                issues.add("method", layer, label_id, f"Method {row.method!r} is not allowed.")
            if not _isnull(row.auto_source) and row.auto_source not in tgt.auto_sources:
                issues.add("auto_source", layer, label_id, f"Auto source '{row.auto_source}' is not "
                           f"defined for target '{name}'.")
            if not (_valid_date(row.valid_start) and _valid_date(row.valid_end)):
                issues.add("label_period", layer, label_id, f"Validity period {row.valid_start} to "
                           f"{row.valid_end} is missing or malformed.")
            elif row.valid_end < row.valid_start:
                issues.add("label_period", layer, label_id, f"valid_end {row.valid_end} is before "
                           f"valid_start {row.valid_start}.")
            if check_files and tgt.is_pixel:
                for col in ("label_path", "auto_label_path"):
                    val = getattr(row, col, None)
                    if not _isnull(val) and not _path_exists(ds.resolve(val)):
                        issues.add("file_missing", layer, label_id, f"{col} '{val}' does not exist.")
        valid = df[df["valid_start"].map(_valid_date) & df["valid_end"].map(_valid_date)]
        for chip_id, grp in valid.groupby("chip_id"):
            if len(grp) < 2:
                continue
            grp = grp.sort_values("valid_start")
            starts = grp["valid_start"].tolist()
            ends = grp["valid_end"].tolist()
            ids = grp["label_id"].tolist()
            for k in range(1, len(grp)):
                if starts[k] <= max(ends[:k]):
                    issues.add("label_period", layer, ids[k], f"The validity period of '{ids[k]}' "
                               f"overlaps another label of chip '{chip_id}'.")
    return out


def _check_edits(con, ds: ChipDataset, targets: Dict[str, pd.DataFrame], issues: _Issues) -> None:
    layer = _schema.LABEL_EDITS_LAYER
    df = _gpkg.read_table(con, layer, geometry=False,
                          columns=[_schema.LABEL_EDITS_FID] + [c.name for c in _schema.LABEL_EDITS_COLUMNS])
    for row in df.itertuples(index=False):
        edit_id = getattr(row, _schema.LABEL_EDITS_FID)
        if row.target not in ds.spec.targets:
            issues.add("edit_ref", layer, edit_id, f"Target '{row.target}' is not defined.")
            continue
        if _isnull(row.value):
            issues.add("edit_ref", layer, edit_id, "The edit has no value.")
        if not _isnull(row.label_id):
            labels = targets.get(row.target)
            if labels is not None and row.label_id not in set(labels["label_id"]):
                issues.add("edit_ref", layer, edit_id, f"Label '{row.label_id}' does not exist.",
                           level="warning")


def _check_reviews(ds: ChipDataset, targets: Dict[str, pd.DataFrame], issues: _Issues) -> None:
    """Review rules that need no file reading."""
    for name, df in targets.items():
        tgt = ds.spec.targets[name]
        layer = _schema.target_layer(name)
        if tgt.derived_from is not None:
            parent = targets.get(tgt.derived_from.target)
            if parent is None:
                continue
            par = parent.set_index("label_id")[["status", "valid_start", "valid_end"]]
            for row in df.itertuples(index=False):
                if row.label_id not in par.index:
                    issues.add("derived_sync", layer, row.label_id,
                               f"Parent label '{row.label_id}' of target "
                               f"'{tgt.derived_from.target}' does not exist.")
                    continue
                prow = par.loc[row.label_id]
                if (row.status, row.valid_start, row.valid_end) != (
                        prow["status"], prow["valid_start"], prow["valid_end"]):
                    issues.add("derived_sync", layer, row.label_id,
                               "The status or validity period differs from the parent label's.")
            continue
        for row in df.itertuples(index=False):
            if row.status in _schema.STATUSES and row.status != "unchecked" and _isnull(
                    row.reviewed_sha256):
                issues.add("review_unsynced", layer, row.label_id,
                           f"Label '{row.label_id}' is {row.status} but has no reviewed_sha256.")
            if (tgt.is_pixel and row.status == "corrected" and not _isnull(row.auto_label_path)
                    and row.label_path == row.auto_label_path):
                issues.add("corrected_path", layer, row.label_id,
                           f"Label '{row.label_id}' is corrected but its label_path is the "
                           "automated label.")


def _check_review_content(ds: ChipDataset, targets: Dict[str, pd.DataFrame],
                          issues: _Issues) -> None:
    """Review rules that read the labels' content."""
    # pylint: disable=import-outside-toplevel
    from rsgispy.ml.chips.labels import read_label_array
    from rsgispy.ml.chips.review import _chip_agreement, _path_exists, find_stale_reviews

    for name, df in targets.items():
        tgt = ds.spec.targets[name]
        if tgt.derived_from is not None:
            continue
        layer = _schema.target_layer(name)
        for row in find_stale_reviews(ds, name).itertuples(index=False):
            issues.add("stale_review", layer, row.label_id,
                       f"Label '{row.label_id}' changed after it was reviewed ({row.status}).")
        confirmed = df[(df["status"] == "confirmed") & (df["method"] != "manual")]
        for row in confirmed.itertuples(index=False):
            if tgt.is_pixel:
                if _isnull(row.auto_label_path) or row.label_path == row.auto_label_path:
                    continue
                paths = [ds.resolve(row.label_path), ds.resolve(row.auto_label_path)]
                if not all(_path_exists(p) for p in paths):
                    continue
                label, auto = (read_label_array(p) for p in paths)
                differs = label.shape != auto.shape or not np.array_equal(label, auto)
            else:
                differs = _chip_agreement(row, tgt) == 0.0
            if differs:
                issues.add("confirmed_differs", layer, row.label_id,
                           f"Label '{row.label_id}' is confirmed but differs from its automated "
                           "label.")


def _temporal_mismatches(ds: ChipDataset, inputs: pd.DataFrame, active: set,
                         targets: Dict[str, pd.DataFrame]) -> Dict[str, List[str]]:
    """Target to the labels of active chips with no matching acquisition of a required input."""
    out: Dict[str, List[str]] = {}
    req = ds.spec.required_inputs
    if not req:
        return out
    ranges = {name: variant_ranges(inputs[inputs["input"] == name], ds.spec.inputs[name].n_steps)
              for name in req}
    for name, df in targets.items():
        labels = df[df["chip_id"].isin(active)]
        labels = labels[labels["valid_start"].map(_valid_date) & labels["valid_end"].map(_valid_date)]
        labels = labels[labels["valid_end"] >= labels["valid_start"]]
        flagged: set = set()
        for inp in req:
            # only chips that have acquisitions of the input: a chip with none
            # has no imagery yet, which is not a mismatch of dates
            have = set(ranges[inp].loc[ranges[inp]["complete"], "chip_id"])
            cands = labels[labels["chip_id"].isin(have)]
            if cands.empty:
                continue
            pairs = pair_labels(cands[["label_id", "chip_id", "valid_start", "valid_end"]],
                                ranges, [inp], variants="nearest",
                                max_time_gap=ds.spec.targets[name].max_time_gap)
            flagged |= set(cands["label_id"]) - set(pairs["label_id"])
        out[name] = sorted(flagged)
    return out


def _write_flags(ds: ChipDataset, flagged: Dict[str, List[str]], flag: str) -> None:
    """Add ``flag`` to the qa_flags of the flagged labels and remove it from the others."""
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        for name, label_ids in flagged.items():
            layer = _schema.target_layer(name)
            rows = _gpkg.read_table(con, layer, columns=["label_id", "qa_flags"], geometry=False)
            bad = set(label_ids)
            updates = []
            for row in rows.itertuples(index=False):
                flags = [] if _isnull(row.qa_flags) else [
                    f.strip() for f in str(row.qa_flags).split(",") if f.strip()]
                has = flag in flags
                if row.label_id in bad and not has:
                    flags.append(flag)
                elif row.label_id not in bad and has:
                    flags = [f for f in flags if f != flag]
                else:
                    continue
                updates.append({"label_id": row.label_id, "qa_flags": ",".join(flags) or None})
            _gpkg.update_rows(con, layer, "label_id", updates)


def validate_chip_dataset(
    ds: Union[ChipDataset, PathLike],
    *,
    check_files: bool = True,
    check_content: bool = False,
    update_flags: bool = False,
) -> pd.DataFrame:
    """
    Check a chip dataset against the format specification
    (:doc:`/formats/chip_dataset`).

    The checks cover the structure (layers, columns, indexes and triggers),
    the chip ids and the grid, references between layers, validity periods
    and, with ``check_files``, that referenced files exist. Each problem is
    one row; an empty table means the dataset is valid. The checks are
    listed in :data:`CHECKS`.

    :param ds: The dataset (or its folder).
    :param check_files: Check that referenced files exist (Default = ``True``).
    :param check_content: Also read the labels' content to find stale
                          reviews and confirmed labels that differ from their
                          automated labels (Default = ``False``).
    :param update_flags: Write the ``temporal_mismatch`` QA flag into the
                         ``qa_flags`` of the labels found, and remove it from
                         the others (Default = ``False``).
    :return: A DataFrame with the columns ``level`` (``error`` or
             ``warning``), ``check``, ``layer``, ``item`` and ``message``.

    .. code:: python

        from rsgispy.ml.chips import validate_chip_dataset

        issues = validate_chip_dataset("my_chips")
        print(issues[issues["level"] == "error"])
    """
    ds = as_dataset(ds)
    issues = _Issues()
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        present = _check_structure(con, ds, issues)
        chip_ids: set = set()
        if present.get(_schema.CHIPS_LAYER):
            chips = _check_chips(con, ds, issues)
            chip_ids = set(chips["chip_id"].dropna())
        inputs = None
        if present.get(_schema.CHIP_INPUTS_TABLE):
            inputs = _check_inputs(con, ds, chip_ids, issues, check_files)
        targets = _check_targets(con, ds, present, chip_ids, issues, check_files)
        if present.get(_schema.LABEL_EDITS_LAYER):
            _check_edits(con, ds, targets, issues)
    if present.get(_schema.CHIPS_LAYER):
        _check_leakage(ds, issues)
    _check_reviews(ds, targets, issues)
    if check_content:
        _check_review_content(ds, targets, issues)
    flagged: Dict[str, List[str]] = {}
    if inputs is not None and present.get(_schema.CHIPS_LAYER):
        active = set(chips.loc[chips["active"] == 1, "chip_id"])
        flagged = _temporal_mismatches(ds, inputs, active, targets)
        for name, label_ids in flagged.items():
            for label_id in label_ids:
                issues.add("temporal_mismatch", _schema.target_layer(name), label_id,
                           f"Label '{label_id}' has no matching acquisition of the required "
                           f"input(s) {', '.join(ds.spec.required_inputs)}.")
    if update_flags:
        ds.require_writable()
        _write_flags(ds, flagged, "temporal_mismatch")
    return issues.frame()


def repair_chip_index(ds: Union[ChipDataset, PathLike]) -> None:
    """
    Repair the chip index after a tool rewrote layers (e.g. QGIS "Save as"):
    re-create missing layers (empty), the rsgispy indexes and triggers, and
    the ``rsgispy_meta`` rows. Data are not changed.

    :param ds: The dataset (or its folder).

    .. code:: python

        from rsgispy.ml.chips import repair_chip_index, validate_chip_dataset

        repair_chip_index("my_chips")
        assert validate_chip_dataset("my_chips").query("check == 'trigger_missing'").empty
    """
    ds = as_dataset(ds)
    ds.require_writable()
    parse_version(ds.spec.schema_version)
    layers = list(_schema.core_layers()) + [
        _schema.target_layer_def(name, tgt.task) for name, tgt in ds.spec.targets.items()
    ]
    with _gpkg.open_index(ds.index_path) as con:
        missing = [layer for layer in layers if not _gpkg.table_exists(con, layer.name)]
        if missing:
            with _gpkg.transaction(con):
                for layer in missing:
                    _gpkg.unregister_table(con, layer.name)
    for layer in missing:
        _gpkg.create_layer(ds.index_path, layer, crs=ds.spec.index_crs if layer.geometry else None)
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.create_core_objects(con, replace=True)
        for name in ds.spec.targets:
            _gpkg.create_target_objects(con, name, replace=True)
        _gpkg.set_meta(
            con,
            {
                "schema_version": ds.spec.schema_version,
                "dataset_id": ds.spec.id,
                "dataset_version": ds.spec.version,
            },
        )
