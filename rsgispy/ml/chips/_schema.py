"""
The rsgispy chip dataset format, version 1.0.0, as data.

This module is the single source of truth for the format: the vocabularies,
the name rules, the columns of every layer of ``chips.gpkg``, the fields of
``dataset.json`` (from which its JSON Schema is generated) and the SQL of the
indexes and triggers. The format specification in the documentation
(``docs/formats/chip_dataset.rst``) and the files generated from this module
(:func:`rsgispy.ml.chips.write_format_files`) are kept in step with it by
tests.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

SCHEMA_VERSION = "1.0.0"
"""Version of the chip dataset format written by this version of rsgispy."""

DATASET_TYPE = "rsgispy_chip_dataset"
"""Value of the ``type`` field of ``dataset.json``."""

INDEX_FILE = "chips.gpkg"
SPEC_FILE = "dataset.json"
DEFAULT_INDEX_CRS = "EPSG:4326"
DEFAULT_BLOCK_CRS = "EPSG:6933"

TASKS = (
    "segmentation",
    "pixel_regression",
    "chip_classification",
    "chip_multilabel",
    "chip_regression",
)
"""Target tasks supported by format version 1."""
RESERVED_TASKS = ("detection",)
PIXEL_TASKS = ("segmentation", "pixel_regression")
CHIP_TASKS = ("chip_classification", "chip_multilabel", "chip_regression")
CATEGORICAL_TASKS = ("segmentation", "chip_classification", "chip_multilabel")

STATUSES = ("unchecked", "confirmed", "corrected", "uncertain", "rejected")
"""Review status values of a label."""
DEFAULT_ACCEPTED_STATUSES = ("confirmed", "corrected")
METHODS = ("automated", "manual", "automated_edited", "derived")
"""How a label was made."""
SPLITS = ("train", "validate", "test")
SPLIT_METHODS = ("spatial_block", "random", "manual")
SAMPLING_DESIGNS = ("systematic", "simple_random", "stratified_random", "purposive")
DERIVED_METHODS = (
    "majority",
    "presence",
    "class_fraction",
    "class_fractions",
    "mean",
    "median",
)
VARIANT_POLICIES = ("all", "random", "nearest")
RESAMPLING_METHODS = (
    "nearest",
    "bilinear",
    "cubic",
    "cubic_spline",
    "lanczos",
    "average",
    "mode",
    "max",
    "min",
    "med",
    "q1",
    "q3",
    "sum",
    "rms",
)
DTYPES = (
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
    "float32",
    "float64",
)
QA_FLAGS = ("cloud", "nodata", "misregistration", "duplicate", "temporal_mismatch")
"""QA flags written by rsgispy. Other flags may be used."""

NAME_PATTERN = r"^[a-z][a-z0-9_]{0,30}$"
"""Input and target names (used in layer and file names)."""
DATASET_ID_PATTERN = r"^[a-z0-9_-]+$"
CHIP_ID_PATTERN = r"^[A-Za-z0-9_-]+$"
"""Chip ids (no dots: they are used in WebDataset sample keys)."""
SEMVER_PATTERN = r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
DATE_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
COLOUR_PATTERN = r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$"

NAME_RE = re.compile(NAME_PATTERN)
DATASET_ID_RE = re.compile(DATASET_ID_PATTERN)
CHIP_ID_RE = re.compile(CHIP_ID_PATTERN)
SEMVER_RE = re.compile(SEMVER_PATTERN)
DATE_RE = re.compile(DATE_PATTERN)
COLOUR_RE = re.compile(COLOUR_PATTERN)

# Tags written into chip GeoTIFFs.
TAG_DATASET_ID = "RSGISPY_DATASET_ID"
TAG_CHIP_ID = "RSGISPY_CHIP_ID"
TAG_INPUT = "RSGISPY_INPUT"
TAG_STEP = "RSGISPY_STEP"
TAG_VARIANT = "RSGISPY_VARIANT"
TAG_TARGET = "RSGISPY_TARGET"
TAG_LABEL_ID = "RSGISPY_LABEL_ID"

# Layer and table names.
CHIPS_LAYER = "chips"
CHIP_INPUTS_TABLE = "chip_inputs"
LABEL_EDITS_LAYER = "label_edits"
REVIEW_LOG_TABLE = "review_log"
META_TABLE = "rsgispy_meta"
TARGET_PREFIX = "target_"
OBJECTS_PREFIX = "objects_"
GEOM_COL = "geom"
FID_COL = "fid"
GEOMETRY_TYPE = "MULTIPOLYGON"

META_KEYS = ("schema_version", "dataset_id", "dataset_version")

SQL_TYPES = ("TEXT", "REAL", "INTEGER", "DATE")

_NO_DEFAULT = object()


@dataclass(frozen=True)
class Column:
    """A column of a layer or table of ``chips.gpkg``."""

    name: str
    sql_type: str
    required: bool = False
    meaning: str = ""
    default: Any = None


def _c(name: str, sql_type: str, required: bool, meaning: str, default: Any = None) -> Column:
    return Column(name, sql_type, required, meaning, default)


CHIPS_COLUMNS: Tuple[Column, ...] = (
    _c("chip_id", "TEXT", True, "Chip id; unique."),
    _c("proj_code", "TEXT", True, "Native CRS of the chip, e.g. ``EPSG:32750``."),
    _c("proj_xmin", "REAL", True, "Native box: minimum x, snapped to the grid."),
    _c("proj_ymin", "REAL", True, "Native box: minimum y, snapped to the grid."),
    _c("proj_xmax", "REAL", True, "Native box: maximum x, snapped to the grid."),
    _c("proj_ymax", "REAL", True, "Native box: maximum y, snapped to the grid."),
    _c("width", "INTEGER", True, "Width in pixels at ``grid.res``."),
    _c("height", "INTEGER", True, "Height in pixels at ``grid.res``."),
    _c("split", "TEXT", False, "``train``, ``validate`` or ``test``; NULL if not assigned."),
    _c("fold", "INTEGER", False, "Cross-validation fold."),
    _c("group_id", "TEXT", False, "Spatial block or group; all chips of a group share a split."),
    _c("stratum", "TEXT", False, "Sampling stratum."),
    _c("incl_prob", "REAL", False, "Inclusion probability under the sampling design."),
    _c("region", "TEXT", False, "Reporting unit, such as a country or ecoregion."),
    _c("valid_frac", "REAL", False, "Valid fraction of the chip: the lowest, over the required "
       "inputs, of the best variant's ``valid_frac``."),
    _c("qa_flags", "TEXT", False, "Comma-separated QA flags."),
    _c("active", "INTEGER", True, "1 = in use; 0 excludes the chip from every target.", 1),
    _c("exclude_reason", "TEXT", False, "Why the chip is inactive."),
    _c("created", "TEXT", True, "When the chip was added (ISO 8601, UTC)."),
    _c("notes", "TEXT", False, "Free text."),
)

CHIP_INPUTS_COLUMNS: Tuple[Column, ...] = (
    _c("chip_id", "TEXT", True, "The chip."),
    _c("input", "TEXT", True, "Input name (a key of ``inputs`` in ``dataset.json``)."),
    _c("step", "INTEGER", True, "Time step, from 0.", 0),
    _c("variant", "INTEGER", True, "Acquisition number, from 0.", 0),
    _c("acq_start", "DATE", True, "First acquisition date."),
    _c("acq_end", "DATE", True, "Last acquisition date."),
    _c("path", "TEXT", True, "The raster the reader uses."),
    _c("source_path", "TEXT", True, "The scene, mosaic or composite the data come from."),
    _c("source_id", "TEXT", False, "Scene or STAC item id(s)."),
    _c("source_version", "TEXT", False, "Processing baseline or collection version."),
    _c("resampled", "INTEGER", False, "1 if the data were warped onto the chip grid."),
    _c("valid_frac", "REAL", False, "Share of the chip's pixels that are valid."),
    _c("cloud_frac", "REAL", False, "Share of the chip's pixels whose quality value is a "
       "``cloud_values`` value."),
    _c("data_sha256", "TEXT", False, "Array hash of the data bands as read (without the quality band)."),
)

TARGET_COMMON_COLUMNS: Tuple[Column, ...] = (
    _c("label_id", "TEXT", True, "Label id, ``<chip_id>_<k>``; unique within the layer."),
    _c("chip_id", "TEXT", True, "The chip."),
    _c("valid_start", "DATE", True, "First date on which the label is valid (inclusive)."),
    _c("valid_end", "DATE", True, "Last date on which the label is valid (inclusive)."),
    _c("method", "TEXT", True, "``automated``, ``manual``, ``automated_edited`` or ``derived``."),
    _c("auto_source", "TEXT", False, "Key in the target's ``auto_sources``."),
    _c("status", "TEXT", True, "Review status.", "unchecked"),
    _c("reviewer", "TEXT", False, "Who reviewed the label."),
    _c("reviewed_at", "TEXT", False, "When the label was last reviewed (ISO 8601, UTC)."),
    _c("review_notes", "TEXT", False, "Reviewer's notes."),
    _c("reviewed_sha256", "TEXT", False, "Content hash of the label at review time."),
    _c("edit_ids", "TEXT", False, "JSON list of the ``label_edits`` applied."),
    _c("qa_flags", "TEXT", False, "Comma-separated QA flags, e.g. ``temporal_mismatch``."),
    _c("priority", "REAL", False, "Review order; higher goes first."),
    _c("weight", "REAL", False, "Sample weight.", 1.0),
)

TARGET_PIXEL_COLUMNS: Tuple[Column, ...] = (
    _c("label_path", "TEXT", True, "The label raster used for training."),
    _c("auto_label_path", "TEXT", False, "The automated label raster; never changed."),
    _c("weight_path", "TEXT", False, "Reserved: a per-pixel weight or uncertainty raster."),
    _c("label_valid_frac", "REAL", False, "Share of pixels that are neither nodata nor ``ignore_value``."),
    _c("agreement", "REAL", False, "Agreement with the automated label: the share of the pixels "
       "valid in either that are valid in both and equal (within ``agreement_tolerance`` for "
       "continuous targets)."),
)
TARGET_SEGMENTATION_COLUMNS: Tuple[Column, ...] = (
    _c("class_counts", "TEXT", False, "JSON object: pixel count of each class value."),
)
TARGET_PIXEL_REGRESSION_COLUMNS: Tuple[Column, ...] = (
    _c("value_stats", "TEXT", False, "JSON list: min, max, mean and std of each band."),
)
TARGET_CHIP_COLUMNS: Tuple[Column, ...] = (
    _c("value", "REAL", False, "Class value, or a single regression value."),
    _c("auto_value", "REAL", False, "The automated ``value``; never changed."),
    _c("values", "TEXT", False, "JSON list: the classes (multi-label) or the outputs."),
    _c("auto_values", "TEXT", False, "The automated ``values``; never changed."),
)

LABEL_EDITS_COLUMNS: Tuple[Column, ...] = (
    _c("target", "TEXT", True, "Target name."),
    _c("value", "REAL", True, "The new label value (``ignore_value`` blanks the area out)."),
    _c("label_id", "TEXT", False, "Apply the edit to this label only."),
    _c("valid_start", "DATE", False, "Apply the edit only to labels whose period overlaps this one."),
    _c("valid_end", "DATE", False, "End of that period."),
    _c("editor", "TEXT", False, "Who drew the edit."),
    _c("created", "TEXT", False, "When the edit was drawn (ISO 8601, UTC); edits apply in this order."),
    _c("notes", "TEXT", False, "Free text."),
)

REVIEW_LOG_COLUMNS: Tuple[Column, ...] = (
    _c("target", "TEXT", True, "Target name."),
    _c("label_id", "TEXT", True, "The label."),
    _c("chip_id", "TEXT", True, "The chip."),
    _c("old_status", "TEXT", False, "Status before the change."),
    _c("new_status", "TEXT", False, "Status after the change."),
    _c("valid_start", "DATE", False, "Validity period after the change: start."),
    _c("valid_end", "DATE", False, "Validity period after the change: end."),
    _c("reviewer", "TEXT", False, "The reviewer recorded on the label."),
    _c("logged_at", "TEXT", True, "When the change was made (ISO 8601, UTC)."),
    _c("reviewed_sha256", "TEXT", False, "Content hash recorded on the label."),
    _c("notes", "TEXT", False, "The review notes recorded on the label."),
)

META_COLUMNS: Tuple[Column, ...] = (
    _c("key", "TEXT", True, "Key: ``schema_version``, ``dataset_id`` or ``dataset_version``."),
    _c("value", "TEXT", True, "Value."),
)

# FID column names: the label_edits and review_log ids are their feature ids.
LABEL_EDITS_FID = "edit_id"
REVIEW_LOG_FID = "log_id"


def target_layer(name: str) -> str:
    """Return the layer name of a target: ``target_<name>``."""
    return f"{TARGET_PREFIX}{name}"


def input_chip_relpath(input_name: str, chip_id: str, step: int, variant: int) -> str:
    """Path of an extracted input chip: ``inputs/<input>/<chip_id>_s<step>_v<variant>.tif``."""
    return f"inputs/{input_name}/{chip_id}_s{int(step)}_v{int(variant)}.tif"


def label_relpath(target: str, label_id: str, *, final: bool = False) -> str:
    """Path of a label chip: ``labels/<target>/auto/<label_id>.tif`` (or ``final/``)."""
    return f"labels/{target}/{'final' if final else 'auto'}/{label_id}.tif"


def target_columns(task: str) -> Tuple[Column, ...]:
    """
    Return the columns of a ``target_<name>`` layer for a task (excluding the
    feature id and geometry).
    """
    if task == "segmentation":
        return TARGET_COMMON_COLUMNS + TARGET_PIXEL_COLUMNS + TARGET_SEGMENTATION_COLUMNS
    if task == "pixel_regression":
        return TARGET_COMMON_COLUMNS + TARGET_PIXEL_COLUMNS + TARGET_PIXEL_REGRESSION_COLUMNS
    if task in CHIP_TASKS:
        return TARGET_COMMON_COLUMNS + TARGET_CHIP_COLUMNS
    raise ValueError(f"Unknown task '{task}'.")


@dataclass(frozen=True)
class LayerDef:
    """A layer or table of ``chips.gpkg``."""

    name: str
    columns: Tuple[Column, ...]
    geometry: bool
    fid: str = FID_COL


def core_layers() -> Tuple[LayerDef, ...]:
    """The layers every chip dataset has, whatever its targets."""
    return (
        LayerDef(CHIPS_LAYER, CHIPS_COLUMNS, True),
        LayerDef(CHIP_INPUTS_TABLE, CHIP_INPUTS_COLUMNS, False),
        LayerDef(LABEL_EDITS_LAYER, LABEL_EDITS_COLUMNS, True, LABEL_EDITS_FID),
        LayerDef(REVIEW_LOG_TABLE, REVIEW_LOG_COLUMNS, False, REVIEW_LOG_FID),
        LayerDef(META_TABLE, META_COLUMNS, False),
    )


def target_layer_def(name: str, task: str) -> LayerDef:
    """The layer definition of a target."""
    return LayerDef(target_layer(name), target_columns(task), True)


# ---------------------------------------------------------------------------
# SQL: quoting, indexes and triggers
# ---------------------------------------------------------------------------


def quote_ident(name: str) -> str:
    """Quote an SQL identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def _sql_str(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def create_table_sql(layer: LayerDef) -> str:
    """
    The ``CREATE TABLE`` statement of a layer, as GDAL writes it. Layers are
    created through GDAL, which also registers them in ``gpkg_contents``
    (and ``gpkg_geometry_columns``) and builds the R-tree spatial index.
    """
    cols = [f"{quote_ident(layer.fid)} INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL"]
    if layer.geometry:
        cols.append(f"{quote_ident(GEOM_COL)} {GEOMETRY_TYPE}")
    cols.extend(f"{quote_ident(col.name)} {col.sql_type}" for col in layer.columns)
    return f"CREATE TABLE {quote_ident(layer.name)} ( " + ", ".join(cols) + ")"


def index_name(table: str, suffix: str) -> str:
    """Name of an rsgispy index or trigger."""
    return f"rsgispy_{table}_{suffix}"


def core_index_sql() -> List[str]:
    """``CREATE INDEX`` statements of the core layers."""
    return [
        f"CREATE UNIQUE INDEX IF NOT EXISTS {quote_ident(index_name(CHIPS_LAYER, 'chip_id'))} "
        f"ON {quote_ident(CHIPS_LAYER)} (chip_id)",
        f"CREATE UNIQUE INDEX IF NOT EXISTS {quote_ident(index_name(CHIP_INPUTS_TABLE, 'key'))} "
        f"ON {quote_ident(CHIP_INPUTS_TABLE)} (chip_id, input, step, variant)",
        f"CREATE INDEX IF NOT EXISTS {quote_ident(index_name(LABEL_EDITS_LAYER, 'target'))} "
        f"ON {quote_ident(LABEL_EDITS_LAYER)} (target)",
        f"CREATE INDEX IF NOT EXISTS {quote_ident(index_name(REVIEW_LOG_TABLE, 'label'))} "
        f"ON {quote_ident(REVIEW_LOG_TABLE)} (target, label_id)",
        f"CREATE UNIQUE INDEX IF NOT EXISTS {quote_ident(index_name(META_TABLE, 'key'))} "
        f"ON {quote_ident(META_TABLE)} (key)",
    ]


def target_index_sql(name: str) -> List[str]:
    """``CREATE INDEX`` statements of a target layer."""
    tbl = target_layer(name)
    q_tbl = quote_ident(tbl)
    return [
        f"CREATE UNIQUE INDEX IF NOT EXISTS {quote_ident(index_name(tbl, 'label_id'))} "
        f"ON {q_tbl} (label_id)",
        f"CREATE INDEX IF NOT EXISTS {quote_ident(index_name(tbl, 'chip_id'))} "
        f"ON {q_tbl} (chip_id)",
        f"CREATE INDEX IF NOT EXISTS {quote_ident(index_name(tbl, 'status'))} "
        f"ON {q_tbl} (status)",
    ]


_NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"


def target_trigger_names(name: str) -> List[str]:
    """Names of the rsgispy triggers of a target layer."""
    tbl = target_layer(name)
    return [
        index_name(tbl, "log"),
        index_name(tbl, "check_insert"),
        index_name(tbl, "check_update"),
    ]


def _check_body(tbl: str, is_update: bool) -> str:
    q_tbl = quote_ident(tbl)
    statuses = ", ".join(_sql_str(s) for s in STATUSES)
    not_self = " AND o.fid <> NEW.fid" if is_update else ""
    return (
        "BEGIN\n"
        f"  SELECT RAISE(ABORT, 'rsgispy: unknown status (allowed: {', '.join(STATUSES)})')\n"
        f"    WHERE NEW.status IS NULL OR NEW.status NOT IN ({statuses});\n"
        "  SELECT RAISE(ABORT, 'rsgispy: valid_start and valid_end are required')\n"
        "    WHERE NEW.valid_start IS NULL OR NEW.valid_end IS NULL;\n"
        "  SELECT RAISE(ABORT, 'rsgispy: valid_start and valid_end must be YYYY-MM-DD dates')\n"
        "    WHERE date(NEW.valid_start) IS NOT NEW.valid_start\n"
        "       OR date(NEW.valid_end) IS NOT NEW.valid_end;\n"
        "  SELECT RAISE(ABORT, 'rsgispy: valid_end is before valid_start')\n"
        "    WHERE NEW.valid_end < NEW.valid_start;\n"
        "  SELECT RAISE(ABORT, 'rsgispy: the validity period overlaps another label of the same chip')\n"
        f"    WHERE EXISTS (SELECT 1 FROM {q_tbl} AS o\n"
        f"                  WHERE o.chip_id = NEW.chip_id{not_self}\n"
        "                    AND o.valid_start <= NEW.valid_end\n"
        "                    AND NEW.valid_start <= o.valid_end);\n"
        "END"
    )


def target_trigger_sql(name: str) -> List[str]:
    """
    ``CREATE TRIGGER`` statements of a target layer: the logging trigger and
    the two checking triggers. They use core SQLite only, so they also run
    when labels are edited in QGIS or any other GeoPackage client.

    An update that changes the status or period without setting
    ``reviewed_at`` (e.g. a QGIS save) gets ``reviewed_at`` set to the
    current time; if it changed the status, its ``reviewed_sha256`` is
    cleared, because the tool did not record the content it reviewed
    (:func:`~rsgispy.ml.chips.sync_reviews` fills it in). rsgispy's own
    updates set ``reviewed_at`` and ``reviewed_sha256`` together.
    """
    tbl = target_layer(name)
    q_tbl = quote_ident(tbl)
    log_name, ins_name, upd_name = target_trigger_names(name)
    log_sql = (
        f"CREATE TRIGGER {quote_ident(log_name)}\n"
        f"AFTER UPDATE OF status, valid_start, valid_end ON {q_tbl}\n"
        "WHEN OLD.status IS NOT NEW.status\n"
        "  OR OLD.valid_start IS NOT NEW.valid_start\n"
        "  OR OLD.valid_end IS NOT NEW.valid_end\n"
        "BEGIN\n"
        f"  INSERT INTO {quote_ident(REVIEW_LOG_TABLE)} (target, label_id, chip_id, old_status,\n"
        "    new_status, valid_start, valid_end, reviewer, logged_at, reviewed_sha256, notes)\n"
        f"  VALUES ({_sql_str(name)}, NEW.label_id, NEW.chip_id, OLD.status, NEW.status,\n"
        f"    NEW.valid_start, NEW.valid_end, NEW.reviewer, {_NOW_SQL},\n"
        "    CASE WHEN OLD.status IS NOT NEW.status AND NEW.reviewed_at IS OLD.reviewed_at\n"
        "         THEN NULL ELSE NEW.reviewed_sha256 END,\n"
        "    NEW.review_notes);\n"
        f"  UPDATE {q_tbl} SET reviewed_at = {_NOW_SQL},\n"
        "    reviewed_sha256 = CASE WHEN OLD.status IS NOT NEW.status THEN NULL\n"
        "                           ELSE reviewed_sha256 END\n"
        "    WHERE fid = NEW.fid AND NEW.reviewed_at IS OLD.reviewed_at;\n"
        "END"
    )
    ins_sql = (
        f"CREATE TRIGGER {quote_ident(ins_name)}\n"
        f"BEFORE INSERT ON {q_tbl}\n" + _check_body(tbl, False)
    )
    upd_sql = (
        f"CREATE TRIGGER {quote_ident(upd_name)}\n"
        f"BEFORE UPDATE OF status, valid_start, valid_end, chip_id ON {q_tbl}\n"
        + _check_body(tbl, True)
    )
    return [log_sql, ins_sql, upd_sql]


def review_log_trigger_names() -> List[str]:
    """Names of the triggers that keep ``review_log`` append-only."""
    return [index_name(REVIEW_LOG_TABLE, "no_update"), index_name(REVIEW_LOG_TABLE, "no_delete")]


def review_log_trigger_sql() -> List[str]:
    """``CREATE TRIGGER`` statements that keep ``review_log`` append-only."""
    upd_name, del_name = review_log_trigger_names()
    q_tbl = quote_ident(REVIEW_LOG_TABLE)
    return [
        f"CREATE TRIGGER {quote_ident(upd_name)}\nBEFORE UPDATE ON {q_tbl}\n"
        "BEGIN\n  SELECT RAISE(ABORT, 'rsgispy: review_log is append-only');\nEND",
        f"CREATE TRIGGER {quote_ident(del_name)}\nBEFORE DELETE ON {q_tbl}\n"
        "BEGIN\n  SELECT RAISE(ABORT, 'rsgispy: review_log is append-only');\nEND",
    ]


def target_index_names(name: str) -> List[str]:
    """Names of the rsgispy indexes of a target layer."""
    tbl = target_layer(name)
    return [index_name(tbl, "label_id"), index_name(tbl, "chip_id"), index_name(tbl, "status")]


def core_index_names() -> List[str]:
    """Names of the rsgispy indexes of the core layers."""
    return [
        index_name(CHIPS_LAYER, "chip_id"),
        index_name(CHIP_INPUTS_TABLE, "key"),
        index_name(LABEL_EDITS_LAYER, "target"),
        index_name(REVIEW_LOG_TABLE, "label"),
        index_name(META_TABLE, "key"),
    ]


EXAMPLE_TARGETS = (("mangrove", "segmentation"), ("mangrove_fraction", "chip_regression"))
"""Targets of the documented example dataset, used to generate the SQL file."""


def chips_gpkg_sql(targets: Sequence[Tuple[str, str]] = EXAMPLE_TARGETS) -> str:
    """
    Return the SQL of the tables, indexes and triggers of a ``chips.gpkg``,
    as published in the format specification (``chips_gpkg.sql``).

    :param targets: ``(name, task)`` of the targets to include (Default = the
                    example dataset's ``mangrove`` segmentation and
                    ``mangrove_fraction`` chip-regression targets).
    """
    out = [
        f"-- rsgispy chip dataset format {SCHEMA_VERSION}: tables, indexes and triggers of chips.gpkg.",
        "-- Generated by rsgispy.ml.chips.write_format_files(); do not edit by hand.",
        "--",
        "-- The tables are created through GDAL, which also registers them in",
        "-- gpkg_contents (and the geometry columns in gpkg_geometry_columns) and",
        "-- builds the R-tree spatial index of each geometry column. Tables without",
        "-- geometry are registered with data_type 'attributes'.",
        "-- One target_<name> layer exists for each target; the target names here",
        "-- are those of the example dataset (a segmentation and a chip-regression",
        "-- target).",
        "",
    ]
    for layer in core_layers():
        out.append(create_table_sql(layer) + ";")
        out.append("")
    for name, task in targets:
        out.append(f"-- target_{name}: task {task}")
        out.append(create_table_sql(target_layer_def(name, task)) + ";")
        out.append("")
    out.append("-- Indexes")
    out.extend(sql + ";" for sql in core_index_sql())
    for name, _task in targets:
        out.extend(sql + ";" for sql in target_index_sql(name))
    out.append("")
    out.append("-- review_log is append-only")
    for sql in review_log_trigger_sql():
        out.append(sql + ";")
        out.append("")
    for name, _task in targets:
        out.append(f"-- Logging and checking triggers of target_{name}")
        for sql in target_trigger_sql(name):
            out.append(sql + ";")
            out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# dataset.json fields and JSON Schema
# ---------------------------------------------------------------------------

JsonType = Union[str, Tuple[str, ...]]


@dataclass(frozen=True)
class JsonField:
    """A field of an object in ``dataset.json`` (or a training-pack file)."""

    name: str
    json_type: JsonType
    required: bool = False
    meaning: str = ""
    default: Any = _NO_DEFAULT
    keywords: Mapping[str, Any] = field(default_factory=dict)

    @property
    def has_default(self) -> bool:
        """Whether the field has a default value."""
        return self.default is not _NO_DEFAULT


def _f(
    name: str,
    json_type: JsonType,
    req: bool = False,
    meaning: str = "",
    default: Any = _NO_DEFAULT,
    **keywords: Any,
) -> JsonField:
    return JsonField(name, json_type, req, meaning, default, dict(keywords))


_DATE = {"pattern": DATE_PATTERN, "format": "date"}

DATASET_FIELDS: Tuple[JsonField, ...] = (
    _f("type", "string", True, f'Always ``"{DATASET_TYPE}"``.', const=DATASET_TYPE),
    _f("schema_version", "string", True, "Version of this format (semver).", pattern=SEMVER_PATTERN),
    _f("id", "string", True, "Dataset id.", pattern=DATASET_ID_PATTERN),
    _f("title", "string", False, "Short title."),
    _f("description", "string", False, "Description."),
    _f("version", "string", True, "Dataset version (semver).", pattern=SEMVER_PATTERN),
    _f("created", "string", True, "When the dataset was created (ISO 8601, UTC).", format="date-time"),
    _f("updated", "string", True, "When ``dataset.json`` was last written (ISO 8601, UTC).", format="date-time"),
    _f("license", "string", False, "SPDX licence id of the dataset."),
    _f("citation", ("string", "object"), False, "How to cite the dataset."),
    _f("providers", "array", False, "Providers, as STAC provider objects.", items={"type": "object"}),
    _f("keywords", "array", False, "Keywords.", items={"type": "string"}),
    _f("index", "string", True, "File name of the chip index.", INDEX_FILE),
    _f("index_crs", "string", True, "CRS of the index geometries.", DEFAULT_INDEX_CRS),
    _f("grid", "object", True, "The pixel grid.", **{"$ref": "#/$defs/grid"}),
    _f(
        "inputs",
        "object",
        True,
        "Input name to input spec.",
        propertyNames={"pattern": NAME_PATTERN},
        additionalProperties={"$ref": "#/$defs/input"},
    ),
    _f(
        "targets",
        "object",
        True,
        "Target name to target spec.",
        propertyNames={"pattern": NAME_PATTERN},
        additionalProperties={"$ref": "#/$defs/target"},
    ),
    _f("split", "object", False, "How the splits were assigned.", **{"$ref": "#/$defs/split"}),
    _f("sampling", "object", False, "The sampling design.", **{"$ref": "#/$defs/sampling"}),
    _f(
        "accepted_statuses",
        "array",
        True,
        "Statuses used for training by default.",
        list(DEFAULT_ACCEPTED_STATUSES),
        items={"enum": list(STATUSES)},
        uniqueItems=True,
    ),
    _f(
        "stats",
        "object",
        False,
        "Name to path of a normalisation statistics file.",
        additionalProperties={"type": "string"},
    ),
    _f("history", "array", False, "Change log.", items={"$ref": "#/$defs/history_entry"}),
    _f(
        "provenance",
        "object",
        True,
        "rsgispy version and the parameters used to create the dataset.",
        required=["rsgispy_version"],
        properties={"rsgispy_version": {"type": "string"}},
    ),
    _f("user", "object", False, "Free-form user fields."),
)

GRID_FIELDS: Tuple[JsonField, ...] = (
    _f("res", "number", True, "Pixel size in native CRS units (metres).", exclusiveMinimum=0),
    _f(
        "origin",
        "array",
        False,
        "``[x, y]`` grid origin.",
        [0.0, 0.0],
        items={"type": "number"},
        minItems=2,
        maxItems=2,
    ),
    _f("snap", "number", False, "Chip corners are multiples of this distance from the origin "
       "(a whole multiple of ``res``). Default ``res``.", exclusiveMinimum=0),
    _f("chip_width", "integer", True, "Default chip width in pixels.", minimum=1),
    _f("chip_height", "integer", True, "Default chip height in pixels.", minimum=1),
    _f("halo", "integer", False, "Reserved: context pixels around inputs.", 0, minimum=0),
)

BAND_FIELDS: Tuple[JsonField, ...] = (
    _f("name", "string", True, "Band name."),
    _f("common_name", "string", False, "STAC common name, e.g. ``red``."),
    _f("description", "string", False, "Description."),
    _f("center_wavelength", "number", False, "Centre wavelength (micrometres)."),
    _f("full_width_half_max", "number", False, "Full width at half maximum (micrometres)."),
    _f("unit", "string", False, "Unit of the (scaled) values."),
    _f("scale", "number", False, "Scale applied to stored values: ``value * scale + offset``."),
    _f("offset", "number", False, "Offset applied after the scale."),
    _f("nodata", "number", False, "Band nodata value (overrides the input's)."),
)

MASK_FIELDS: Tuple[JsonField, ...] = (
    _f("band", "string", True, "Name of the quality band (one of the input's ``bands``)."),
    _f(
        "invalid_values",
        "array",
        False,
        "Quality-band values that mark a pixel invalid.",
        [],
        items={"type": "number"},
    ),
    _f(
        "cloud_values",
        "array",
        False,
        "Quality-band values counted in ``cloud_frac``.",
        items={"type": "number"},
    ),
)

INPUT_FIELDS: Tuple[JsonField, ...] = (
    _f("description", "string", False, "Description."),
    _f("collection", "string", False, "Source collection, e.g. a STAC collection id."),
    _f("license", "string", False, "SPDX licence id of the input data."),
    _f("res", "number", False, "Pixel size of this input. Default ``grid.res``.", exclusiveMinimum=0),
    _f("resampling", "string", False, "Resampling used when a source is warped.", "nearest",
       enum=list(RESAMPLING_METHODS)),
    _f("dtype", "string", False, "Stored data type.", enum=list(DTYPES)),
    _f("nodata", "number", False, "Stored nodata value."),
    _f("bands", "array", True, "The bands, in the order of the source rasters.",
       items={"$ref": "#/$defs/band"}, minItems=1),
    _f("mask", "object", False, "Optional quality band.", **{"$ref": "#/$defs/mask"}),
    _f(
        "steps",
        ("integer", "array"),
        False,
        "Number of time steps, or a list of step names.",
        1,
        minimum=1,
        items={"type": "string"},
        minItems=1,
    ),
    _f("required", "boolean", False, "Whether a chip is invalid without this input.", True),
)

CLASS_FIELDS: Tuple[JsonField, ...] = (
    _f("value", "integer", True, "Class value."),
    _f("name", "string", True, "Class name."),
    _f("colour", "string", False, "Colour, ``#rrggbb`` or ``#rrggbbaa``.", pattern=COLOUR_PATTERN),
    _f("description", "string", False, "Description."),
)

AUTO_SOURCE_FIELDS: Tuple[JsonField, ...] = (
    _f("uri", "string", True, "The source raster (path, URI or GDAL virtual file system path)."),
    _f("title", "string", False, "Title."),
    _f("version", "string", False, "Product version."),
    _f("valid_start", "string", False, "Default validity period of labels from this source: start.", **_DATE),
    _f("valid_end", "string", False, "Default validity period: end.", **_DATE),
    _f("license", "string", False, "SPDX licence id of the source."),
    _f("band", "integer", False, "Band of the source raster to read.", 1, minimum=1),
    _f(
        "class_map",
        "object",
        False,
        "Source value (as a string) to target value; ``\"*\"`` maps unlisted values.",
        additionalProperties={"type": ["number", "null"]},
    ),
)

DERIVED_FIELDS: Tuple[JsonField, ...] = (
    _f("target", "string", True, "The pixel target the label is computed from.", pattern=NAME_PATTERN),
    _f("method", "string", True, "How the label is computed.", enum=list(DERIVED_METHODS)),
    _f("class", "integer", False, "The class for ``class_fraction``."),
    _f("threshold", "number", False, "Minimum class fraction for ``presence``.", minimum=0),
)

TARGET_FIELDS: Tuple[JsonField, ...] = (
    _f("task", "string", True, "The task.", enum=list(TASKS)),
    _f("description", "string", False, "Description."),
    _f("classes", "array", False, "Classes of a categorical task.", items={"$ref": "#/$defs/class"}),
    _f("ignore_value", "number", False, "Label value meaning: not labelled, ignore in the loss."),
    _f("dtype", "string", False, "Stored data type of label rasters.", enum=list(DTYPES)),
    _f("nodata", "number", False, "Nodata value of label rasters."),
    _f("unit", "string", False, "Unit of regression values."),
    _f("valid_range", "array", False, "``[min, max]`` of valid values.", items={"type": "number"},
       minItems=2, maxItems=2),
    _f("scale", "number", False, "Scale of stored values."),
    _f("offset", "number", False, "Offset of stored values."),
    _f("res", "number", False, "Label resolution. Default ``grid.res``.", exclusiveMinimum=0),
    _f("resampling", "string", False, "Resampling used when a source is warped.", "nearest",
       enum=list(RESAMPLING_METHODS)),
    _f("n_outputs", "integer", False, "Number of bands (pixel regression) or values (chip regression).",
       1, minimum=1),
    _f("max_time_gap", "integer", False, "Days an acquisition may fall outside a label's period.",
       0, minimum=0),
    _f("auto_sources", "object", False, "Name to auto source.",
       additionalProperties={"$ref": "#/$defs/auto_source"}),
    _f("derived_from", "object", False, "How a chip-level label is computed from a pixel target.",
       **{"$ref": "#/$defs/derived_from"}),
    _f("agreement_tolerance", "number", False, "Continuous targets: the difference still counted as "
       "agreement.", minimum=0),
)

SPLIT_FIELDS: Tuple[JsonField, ...] = (
    _f("method", "string", True, "How splits were assigned.", enum=list(SPLIT_METHODS)),
    _f("block_size", "number", False, "Block size in metres in ``block_crs``.", exclusiveMinimum=0),
    _f("block_crs", "string", False, "CRS of the blocks.", DEFAULT_BLOCK_CRS),
    _f("ratios", "object", False, "Split name to share of the chips.",
       propertyNames={"enum": list(SPLITS)}, additionalProperties={"type": "number", "minimum": 0}),
    _f("n_folds", "integer", False, "Number of cross-validation folds.", minimum=2),
    _f("stratify_target", "string", False, "Target used to stratify the split.", pattern=NAME_PATTERN),
    _f("buffer", "number", False, "Distance (metres) within which chips are grouped.", 0.0, minimum=0),
    _f("rnd_seed", "integer", False, "Random seed."),
)

SAMPLING_FIELDS: Tuple[JsonField, ...] = (
    _f("design", "string", True, "The sampling design.", enum=list(SAMPLING_DESIGNS)),
    _f("strata_source", "string", False, "What the strata were taken from."),
    _f("description", "string", False, "Description."),
)

HISTORY_FIELDS: Tuple[JsonField, ...] = (
    _f("version", "string", True, "Dataset version.", pattern=SEMVER_PATTERN),
    _f("date", "string", True, "Release date.", **_DATE),
    _f("notes", "string", False, "What changed."),
)

SPEC_FIELD_TABLES: Dict[str, Tuple[JsonField, ...]] = {
    "dataset": DATASET_FIELDS,
    "grid": GRID_FIELDS,
    "input": INPUT_FIELDS,
    "band": BAND_FIELDS,
    "mask": MASK_FIELDS,
    "target": TARGET_FIELDS,
    "class": CLASS_FIELDS,
    "auto_source": AUTO_SOURCE_FIELDS,
    "derived_from": DERIVED_FIELDS,
    "split": SPLIT_FIELDS,
    "sampling": SAMPLING_FIELDS,
    "history_entry": HISTORY_FIELDS,
}
"""``dataset.json`` field tables, by object (``dataset`` is the top level)."""

NORM_STATS_TYPE = "rsgispy_chip_norm_stats"
"""The ``type`` of a normalisation statistics file."""

NORM_STATS_FIELDS: Tuple[JsonField, ...] = (
    _f("type", "string", True, f'Always ``"{NORM_STATS_TYPE}"``.', const=NORM_STATS_TYPE),
    _f("schema_version", "string", True, "Version of the chip dataset format.", pattern=SEMVER_PATTERN),
    _f("dataset_id", "string", True, "Id of the dataset.", pattern=DATASET_ID_PATTERN),
    _f("dataset_version", "string", True, "Version of the dataset.", pattern=SEMVER_PATTERN),
    _f("created", "string", True, "When the statistics were computed (ISO 8601, UTC).", format="date-time"),
    _f("input", "string", True, "The input.", pattern=NAME_PATTERN),
    _f("apply_scale", "boolean", True, "Whether the bands' ``scale`` and ``offset`` were applied "
       "before the statistics were computed."),
    _f("selection", "object", True, "How the chip images were selected.",
       **{"$ref": "#/$defs/selection"}),
    _f("n_chips", "integer", True, "Number of chips read.", minimum=1),
    _f("n_images", "integer", True, "Number of chip images read: one per chip and variant.", minimum=1),
    _f("images_sha256", "string", True, "SHA-256 of the image keys (``<chip_id>_v<variant>``), "
       "sorted, one per line.", pattern="^[0-9a-f]{64}$"),
    _f("percentiles", "array", True, "The percentiles computed.",
       items={"type": "number", "minimum": 0, "maximum": 100}),
    _f("bands", "array", True, "Statistics of each data band, in the input's band order.",
       items={"$ref": "#/$defs/band"}, minItems=1),
    _f(
        "provenance",
        "object",
        True,
        "rsgispy version and the function that wrote the file.",
        required=["rsgispy_version"],
        properties={"rsgispy_version": {"type": "string"}},
    ),
)

NORM_STATS_SELECTION_FIELDS: Tuple[JsonField, ...] = (
    _f("target", "string", False, "Target whose labels chose the images (none: every complete "
       "variant of the chips).", pattern=NAME_PATTERN),
    _f("splits", "array", False, "Splits of the chips (none: every chip).",
       items={"enum": list(SPLITS)}),
    _f("statuses", "array", False, "Statuses of the labels (none: every status).",
       items={"enum": list(STATUSES)}),
    _f("variants", "string", True, "Variant policy.", enum=list(VARIANT_POLICIES)),
    _f("max_chips", "integer", False, "Most chips read.", minimum=1),
    _f("max_pxls", "integer", False, "Most pixels kept for the percentiles, median and MAD.", minimum=1),
    _f("rnd_seed", "integer", False, "Random seed."),
)

NORM_STATS_BAND_FIELDS: Tuple[JsonField, ...] = (
    _f("name", "string", True, "Band name."),
    _f("count", "integer", True, "Number of valid pixels (over every time step).", minimum=1),
    _f("min", "number", True, "Minimum."),
    _f("max", "number", True, "Maximum."),
    _f("mean", "number", True, "Mean."),
    _f("std", "number", True, "Standard deviation (of the population: ``ddof`` = 0).", minimum=0),
    _f("n_sampled", "integer", True, "Number of pixels used for ``percentile_values``, ``median`` "
       "and ``mad``.", minimum=1),
    _f("percentile_values", "array", True, "Value at each of ``percentiles``.",
       items={"type": "number"}),
    _f("median", "number", True, "Median."),
    _f("mad", "number", True, "Median absolute deviation from the median (not scaled).", minimum=0),
)

NORM_STATS_FIELD_TABLES: Dict[str, Tuple[JsonField, ...]] = {
    "norm_stats": NORM_STATS_FIELDS,
    "selection": NORM_STATS_SELECTION_FIELDS,
    "band": NORM_STATS_BAND_FIELDS,
}
"""Normalisation statistics file field tables, by object (``norm_stats`` is the top level)."""

# ---------------------------------------------------------------------------
# Training packs (docs/formats/training_pack.rst)
# ---------------------------------------------------------------------------

PACK_TYPE = "rsgispy_training_pack"
"""The ``type`` of a training pack's ``manifest.json``."""
PACK_VERSION = "1.0.0"
"""Version of the training pack format this rsgispy writes."""
PACK_ENCODINGS = ("webdataset", "zarr")
"""Encodings of a training pack."""
PACK_SPLITS = SPLITS + ("unassigned",)
"""Splits of a pack, in order: the dataset's, then ``unassigned`` (chips with no split)."""
PACK_MANIFEST_FILE = "manifest.json"
PACK_SAMPLES_DIR = "samples"
PACK_SHARDS_DIR = "shards"
PACK_ZARR_DIR = "pack.zarr"
SAMPLE_KEY_PATTERN = r"^[A-Za-z0-9_-]+$"
"""Sample keys (``<label_id>_v<variant>``): no dots, as WebDataset needs."""
SHA256_PATTERN = r"^[0-9a-f]{64}$"

_SHA256 = {"pattern": SHA256_PATTERN}

PACK_MANIFEST_FIELDS: Tuple[JsonField, ...] = (
    _f("type", "string", True, f'Always ``"{PACK_TYPE}"``.', const=PACK_TYPE),
    _f("pack_version", "string", True, "Version of the training pack format (semver).",
       pattern=SEMVER_PATTERN),
    _f("encoding", "string", True, "``webdataset`` (tar shards) or ``zarr`` (a Zarr v3 group).",
       enum=list(PACK_ENCODINGS)),
    _f("created", "string", True, "When the pack was written (ISO 8601, UTC).", format="date-time"),
    _f("rsgispy_version", "string", True, "Version of rsgispy that wrote the pack."),
    _f("dataset", "object", True, "The chip dataset the samples come from.",
       **{"$ref": "#/$defs/dataset"}),
    _f("target", "object", True, "The target of the labels.", **{"$ref": "#/$defs/target"}),
    _f("inputs", "object", True, "Input name to its description, for each input in the pack.",
       additionalProperties={"$ref": "#/$defs/input"}, minProperties=1),
    _f("apply_scale", "boolean", True, "Whether the ``scale`` and ``offset`` of the input bands, "
       "and of a regression target, were applied before writing."),
    _f("selection", "object", True, "How the samples were selected.",
       **{"$ref": "#/$defs/selection"}),
    _f("stats", "object", True, "Input name to the normalisation statistics recorded with the "
       "pack, as ``calc_norm_stats`` writes them. They are not applied to the arrays.",
       additionalProperties={"type": "object"}),
    _f("splits", "object", True, "Split name to its description, for each split with samples.",
       additionalProperties={"$ref": "#/$defs/split"}, propertyNames={"enum": list(PACK_SPLITS)},
       minProperties=1),
    _f("files", "array", True, "Every file of the pack except ``manifest.json``, sorted by path.",
       items={"$ref": "#/$defs/file"}),
)

PACK_DATASET_FIELDS: Tuple[JsonField, ...] = (
    _f("id", "string", True, "Dataset id.", pattern=DATASET_ID_PATTERN),
    _f("version", "string", True, "Dataset version.", pattern=SEMVER_PATTERN),
    _f("schema_version", "string", True, "Version of the chip dataset format.", pattern=SEMVER_PATTERN),
    _f("title", "string", False, "Dataset title."),
    _f("license", "string", False, "SPDX licence id of the dataset."),
)

PACK_TARGET_FIELDS: Tuple[JsonField, ...] = (
    _f("name", "string", True, "Target name.", pattern=NAME_PATTERN),
    _f("spec", "object", True, "The target as described in the dataset's ``dataset.json`` "
       "(task, classes, ignore value, nodata, unit, scale and offset)."),
    _f("dtype", "string", True, "Data type of the label arrays: those of pixel tasks, and in a "
       "Zarr pack the ``label`` array of chip tasks (``int64`` classes, ``uint8`` multi-hot, "
       "``float64`` values).", enum=list(DTYPES)),
    _f("shape", "array", False, "Shape of one sample's label when it is the same for every "
       "sample: ``[h, w]`` or ``[n_outputs, h, w]``; ``[]``, ``[n_classes]`` or ``[n_outputs]`` "
       "for chip tasks. None when the sizes differ.", items={"type": "integer", "minimum": 0}),
    _f("res", "number", True, "Pixel size of the labels (the ``transform`` of a sample).",
       exclusiveMinimum=0),
    _f("scaled", "boolean", True, "Whether the target's ``scale`` and ``offset`` were applied to "
       "the labels."),
)

PACK_INPUT_FIELDS: Tuple[JsonField, ...] = (
    _f("bands", "array", True, "Data band names, in array order (quality bands are not written).",
       items={"type": "string"}, minItems=1),
    _f("dtype", "string", True, "Data type of the arrays (``float32`` when scaled).",
       enum=list(DTYPES)),
    _f("scaled", "boolean", True, "Whether the bands' ``scale`` and ``offset`` were applied. "
       "Scaled arrays hold NaN where pixels are not valid."),
    _f("scale", "array", True, "Each band's ``scale`` (none: 1).", items={"type": ["number", "null"]}),
    _f("offset", "array", True, "Each band's ``offset`` (none: 0).",
       items={"type": ["number", "null"]}),
    _f("nodata", "number", False, "The input's nodata value in the dataset."),
    _f("steps", "integer", True, "Number of time steps; more than one adds a leading step axis.",
       minimum=1),
    _f("res", "number", True, "Pixel size.", exclusiveMinimum=0),
    _f("shape", "array", False, "Shape of one sample's array when it is the same for every "
       "sample: ``[bands, h, w]``, or ``[steps, bands, h, w]``. None when the sizes differ.",
       items={"type": "integer", "minimum": 1}),
)

PACK_SELECTION_FIELDS: Tuple[JsonField, ...] = (
    _f("inputs", "array", True, "The inputs, in order; the first chooses the variants and the "
       "sample keys.", items={"type": "string", "pattern": NAME_PATTERN}, minItems=1),
    _f("variants", "string", True, "Variant policy.", enum=list(VARIANT_POLICIES)),
    _f("splits", "array", False, "Splits selected (none: every chip).", items={"enum": list(SPLITS)}),
    _f("statuses", "array", False, "Statuses selected (none: every status).",
       items={"enum": list(STATUSES)}),
    _f("filters", "object", True, "Other selection options: ``valid_on``, ``valid_between``, "
       "``active_only``, ``min_valid_frac`` and ``exclude_qa_flags``."),
    _f("shuffle", "boolean", True, "Whether the samples were shuffled before writing."),
    _f("rnd_seed", "integer", False, "Seed of the variant draws and of the shuffle."),
)

PACK_SPLIT_FIELDS: Tuple[JsonField, ...] = (
    _f("n_samples", "integer", True, "Number of samples.", minimum=1),
    _f("sample_table", "string", True, "Path of the sample table, e.g. ``samples/train.jsonl``."),
    _f("sample_table_sha256", "string", True, "SHA-256 of the sample table.", **_SHA256),
    _f("shards", "array", False, "WebDataset: the tar shards, in order.", items={"type": "string"},
       minItems=1),
    _f("shard_pattern", "string", False, "WebDataset: the shards as a brace pattern for the "
       "``webdataset`` library, e.g. ``shards/train-{000000..000041}.tar``."),
    _f("group", "string", False, "Zarr: path of the split's group, e.g. ``pack.zarr/train``."),
)

PACK_FILE_FIELDS: Tuple[JsonField, ...] = (
    _f("path", "string", True, "Path relative to the pack folder, with ``/`` separators."),
    _f("size", "integer", True, "Size in bytes.", minimum=0),
    _f("sha256", "string", True, "SHA-256 of the file.", **_SHA256),
)

PACK_MANIFEST_FIELD_TABLES: Dict[str, Tuple[JsonField, ...]] = {
    "manifest": PACK_MANIFEST_FIELDS,
    "dataset": PACK_DATASET_FIELDS,
    "target": PACK_TARGET_FIELDS,
    "input": PACK_INPUT_FIELDS,
    "selection": PACK_SELECTION_FIELDS,
    "split": PACK_SPLIT_FIELDS,
    "file": PACK_FILE_FIELDS,
}
"""Training pack ``manifest.json`` field tables, by object (``manifest`` is the top level)."""

PACK_SAMPLE_FIELDS: Tuple[JsonField, ...] = (
    _f("sample_key", "string", True, "``<label_id>_v<variant>``, with the variant of the first "
       "input.", pattern=SAMPLE_KEY_PATTERN),
    _f("index", "integer", True, "Position in the split, from 0: the line of the sample table "
       "and, in a Zarr pack, the row of every array.", minimum=0),
    _f("chip_id", "string", True, "The chip.", pattern=CHIP_ID_PATTERN),
    _f("label_id", "string", True, "The label.", pattern=CHIP_ID_PATTERN),
    _f("valid_start", "string", True, "First date on which the label is valid.", **_DATE),
    _f("valid_end", "string", True, "Last date on which the label is valid.", **_DATE),
    _f("split", "string", False, "The chip's split (none: not assigned).", enum=list(SPLITS)),
    _f("fold", "integer", False, "The chip's cross-validation fold."),
    _f("status", "string", True, "The label's review status.", enum=list(STATUSES)),
    _f("weight", "number", False, "The label's sample weight."),
    _f("proj_code", "string", True, "Native CRS of the chip, e.g. ``EPSG:32750``."),
    _f("bbox", "array", True, "The chip's box in its native CRS: ``[xmin, ymin, xmax, ymax]``.",
       items={"type": "number"}, minItems=4, maxItems=4),
    _f("inputs", "object", True, "Input name to the acquisition used.",
       additionalProperties={"$ref": "#/$defs/sample_input"}, minProperties=1),
    _f("shard", "string", False, "WebDataset: the tar shard holding the sample."),
    _f("members", "array", False, "WebDataset: the sample's tar members, in order.",
       items={"type": "string"}, minItems=1),
)

PACK_SAMPLE_INPUT_FIELDS: Tuple[JsonField, ...] = (
    _f("variant", "integer", True, "Variant (acquisition) of the input.", minimum=0),
    _f("acq_start", "string", True, "First acquisition date.", **_DATE),
    _f("acq_end", "string", True, "Last acquisition date.", **_DATE),
)

PACK_SAMPLE_FIELD_TABLES: Dict[str, Tuple[JsonField, ...]] = {
    "sample": PACK_SAMPLE_FIELDS,
    "sample_input": PACK_SAMPLE_INPUT_FIELDS,
}
"""Training pack sample record field tables, by object (``sample`` is the top level)."""

GPKG_COLUMN_TABLES: Dict[str, Tuple[Column, ...]] = {
    "chips": CHIPS_COLUMNS,
    "chip_inputs": CHIP_INPUTS_COLUMNS,
    "target_common": TARGET_COMMON_COLUMNS,
    "target_pixel": TARGET_PIXEL_COLUMNS + TARGET_SEGMENTATION_COLUMNS + TARGET_PIXEL_REGRESSION_COLUMNS,
    "target_chip": TARGET_CHIP_COLUMNS,
    "label_edits": LABEL_EDITS_COLUMNS,
    "review_log": REVIEW_LOG_COLUMNS,
    "rsgispy_meta": META_COLUMNS,
}
"""``chips.gpkg`` column tables, by layer, as documented."""


def _field_schema(fld: JsonField, nullable: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    kw = dict(fld.keywords)
    ref = kw.pop("$ref", None)
    if ref is not None:
        if nullable:
            out["anyOf"] = [{"$ref": ref}, {"type": "null"}]
        else:
            out["$ref"] = ref
    else:
        types = [fld.json_type] if isinstance(fld.json_type, str) else list(fld.json_type)
        if nullable:
            types = types + ["null"]
            if "enum" in kw and None not in kw["enum"]:
                kw["enum"] = list(kw["enum"]) + [None]
        out["type"] = types[0] if len(types) == 1 else types
        out.update(kw)
    if fld.meaning:
        out["description"] = re.sub(r"``([^`]*)``", r"\1", fld.meaning)
    if fld.has_default:
        out["default"] = fld.default
    return out


def object_schema(fields: Sequence[JsonField], *, title: Optional[str] = None) -> Dict[str, Any]:
    """Build the JSON Schema of an object from its fields."""
    out: Dict[str, Any] = {"type": "object"}
    if title:
        out["title"] = title
    req = [fld.name for fld in fields if fld.required]
    if req:
        out["required"] = req
    out["properties"] = {
        fld.name: _field_schema(fld, nullable=not fld.required) for fld in fields
    }
    out["additionalProperties"] = True
    return out


def dataset_json_schema() -> Dict[str, Any]:
    """
    Return the JSON Schema (draft 2020-12) of ``dataset.json``.

    .. code:: python

        import json
        from rsgispy.ml.chips import dataset_json_schema

        print(json.dumps(dataset_json_schema(), indent=2)[:200])
    """
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"rsgispy chip dataset description (dataset.json), format {SCHEMA_VERSION}",
        "description": (
            "Describes everything that is the same for every chip of an rsgispy chip "
            "dataset. Unknown fields are allowed and must be kept by writers."
        ),
    }
    schema.update(object_schema(DATASET_FIELDS))
    schema["$defs"] = {
        name: object_schema(fields)
        for name, fields in SPEC_FIELD_TABLES.items()
        if name != "dataset"
    }
    return schema


def norm_stats_json_schema() -> Dict[str, Any]:
    """
    Return the JSON Schema (draft 2020-12) of a normalisation statistics file
    (``stats/<name>.json``, written by
    :func:`~rsgispy.ml.chips.calc_norm_stats`).

    .. code:: python

        from rsgispy.ml.chips._schema import norm_stats_json_schema

        schema = norm_stats_json_schema()
    """
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"rsgispy chip dataset normalisation statistics, format {SCHEMA_VERSION}",
        "description": (
            "Per-band statistics of one input of an rsgispy chip dataset, over a recorded "
            "selection of chip images. Unknown fields are allowed and must be kept by writers."
        ),
    }
    schema.update(object_schema(NORM_STATS_FIELDS))
    schema["$defs"] = {
        name: object_schema(fields)
        for name, fields in NORM_STATS_FIELD_TABLES.items()
        if name != "norm_stats"
    }
    return schema


def _pack_schema(title: str, description: str, tables: Mapping[str, Tuple[JsonField, ...]],
                 top: str) -> Dict[str, Any]:
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        "description": description,
    }
    schema.update(object_schema(tables[top]))
    schema["$defs"] = {name: object_schema(fields) for name, fields in tables.items() if name != top}
    return schema


def manifest_json_schema() -> Dict[str, Any]:
    """
    Return the JSON Schema (draft 2020-12) of a training pack's
    ``manifest.json`` (written by
    :func:`~rsgispy.ml.chips.export_training_pack`).

    .. code:: python

        from rsgispy.ml.chips._schema import manifest_json_schema

        schema = manifest_json_schema()
    """
    return _pack_schema(
        f"rsgispy training pack manifest (manifest.json), format {PACK_VERSION}",
        "Describes an rsgispy training pack: where its samples came from, how they are encoded, "
        "and every file with its size and SHA-256. Unknown fields are allowed.",
        PACK_MANIFEST_FIELD_TABLES, "manifest",
    )


def sample_json_schema() -> Dict[str, Any]:
    """
    Return the JSON Schema (draft 2020-12) of one sample record of a training
    pack (a line of ``samples/<split>.jsonl``, and the ``<key>.json`` member
    of a WebDataset shard).

    .. code:: python

        from rsgispy.ml.chips._schema import sample_json_schema

        schema = sample_json_schema()
    """
    return _pack_schema(
        f"rsgispy training pack sample record, format {PACK_VERSION}",
        "One sample of an rsgispy training pack: its label, the acquisition of each input, and "
        "where it is stored. Unknown fields are allowed.",
        PACK_SAMPLE_FIELD_TABLES, "sample",
    )


def to_json_text(data: Any) -> str:
    """Serialise data as the format files are written (2-space indent, UTF-8)."""
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
