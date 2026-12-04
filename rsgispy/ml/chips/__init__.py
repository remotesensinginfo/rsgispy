"""
Training-chip datasets for CNNs (:mod:`rsgispy.ml.chips`).

A chip dataset is a folder holding a description file (``dataset.json``), a
chip index (``chips.gpkg``) and, optionally, chip rasters. For each chip the
index records its extent in its native CRS, the input imagery to read (with
acquisition dates), the reference label of each target with the period the
label is valid for, and whether each label has been checked. One format
supports semantic segmentation, pixel regression, chip classification
(single and multi-label) and chip regression. Labels can be reviewed and
corrected in QGIS with no plugin.

The format is specified in :doc:`/formats/chip_dataset`.

* Format: :func:`dataset_json_schema`, :func:`write_format_files` and the
  spec classes (:class:`DatasetSpec`, :class:`GridSpec`,
  :class:`InputSpec`, :class:`TargetSpec`, …).
* Datasets: :func:`create_chip_dataset`, :func:`open_chip_dataset`,
  :func:`add_input`, :func:`add_target`, :func:`target_spec_from_class_img`
  and the :class:`ChipDataset` handle.
* Chips: :func:`add_chips`, :func:`chips_from_aoi`,
  :func:`chips_from_points`, :func:`chips_from_polygons` and
  :func:`chips_from_class_sample`.
* Inputs and labels: :func:`assign_input_sources`,
  :func:`extract_input_chips`, :func:`extract_auto_labels`,
  :func:`import_labels`, :func:`derive_chip_targets`, and for parallel and
  HPC runs :func:`write_chip_records` and :func:`collect_chip_records`.
* Selecting and reading: :func:`select_chips`, :func:`select_labels`,
  :func:`select_samples`, :func:`read_chip`, :func:`read_sample` and
  :func:`iter_samples`; the pairing rules are in
  :mod:`rsgispy.ml.chips.pairing`.
* Splits and statistics: :func:`assign_splits`, :func:`check_split_leakage`,
  :func:`calc_norm_stats`, :func:`read_norm_stats` and
  :func:`norm_stats_to_scaler`.
* Training: :class:`TorchChipDataset` (needs ``torch``; imported when first
  used).
* Training packs (:doc:`/formats/training_pack`): :func:`export_training_pack`
  (WebDataset tar shards or Zarr v3), :func:`open_training_pack` and the
  :class:`TrainingPack` handle, :func:`iter_training_pack`,
  :func:`validate_training_pack` and :class:`TorchPackDataset` (needs
  ``torch``).
* Other exports: :func:`export_geoparquet` (the chips or the labels of a
  target as GeoParquet; needs ``pyarrow``) and :func:`export_stac` (a static
  STAC catalogue with the label, ml-aoi and projection extensions).
* Review: :func:`set_review_status`, :func:`set_label_validity`,
  :func:`sync_reviews`, :func:`apply_label_edits`,
  :func:`calc_label_agreement`, :func:`reset_stale_reviews`,
  :func:`review_summary`, :func:`select_review_sample`,
  :func:`estimate_auto_label_accuracy`, :func:`build_review_vrts` and
  :func:`write_qgis_styles`.
* Content hashes: :func:`array_sha256`, :func:`value_sha256` and
  :func:`file_sha256`.
* Checks: :func:`validate_chip_dataset` and :func:`repair_chip_index`.
"""

from rsgispy.ml.chips._hash import array_sha256, file_sha256, value_sha256
from rsgispy.ml.chips._schema import SCHEMA_VERSION, dataset_json_schema
from rsgispy.ml.chips.create import (
    add_chips,
    chips_from_aoi,
    chips_from_class_sample,
    chips_from_points,
    chips_from_polygons,
)
from rsgispy.ml.chips.dataset import (
    ChipDataset,
    add_input,
    add_target,
    create_chip_dataset,
    open_chip_dataset,
    target_spec_from_class_img,
    write_format_files,
)
from rsgispy.ml.chips.spec import (
    AutoSource,
    BandInfo,
    ClassDef,
    DatasetSpec,
    DerivedRule,
    GridSpec,
    InputSpec,
    SamplingSpec,
    SplitSpec,
    TargetSpec,
    read_dataset_spec,
    write_dataset_spec,
)
from rsgispy.ml.chips.export import export_geoparquet, export_stac
from rsgispy.ml.chips.extract import (
    assign_input_sources,
    collect_chip_records,
    extract_auto_labels,
    extract_input_chips,
    import_labels,
    write_chip_records,
)
from rsgispy.ml.chips.labels import derive_chip_targets
from rsgispy.ml.chips.packs import (
    TrainingPack,
    export_training_pack,
    iter_training_pack,
    open_training_pack,
    validate_training_pack,
)
from rsgispy.ml.chips.reader import (
    iter_samples,
    read_chip,
    read_sample,
    select_chips,
    select_labels,
    select_samples,
)
from rsgispy.ml.chips.review import (
    apply_label_edits,
    build_review_vrts,
    calc_label_agreement,
    estimate_auto_label_accuracy,
    reset_stale_reviews,
    review_summary,
    select_review_sample,
    set_label_validity,
    set_review_status,
    sync_reviews,
    write_qgis_styles,
)
from rsgispy.ml.chips.splits import assign_splits, check_split_leakage
from rsgispy.ml.chips.stats import calc_norm_stats, norm_stats_to_scaler, read_norm_stats
from rsgispy.ml.chips.validate import repair_chip_index, validate_chip_dataset

_LAZY = {"TorchChipDataset": "rsgispy.ml.chips.torch", "TorchPackDataset": "rsgispy.ml.chips.torch"}
"""Names imported when first used (so ``torch`` is not imported with the package)."""


def __getattr__(name):
    if name in _LAZY:
        import importlib  # pylint: disable=import-outside-toplevel

        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SCHEMA_VERSION",
    "dataset_json_schema",
    "write_format_files",
    "GridSpec",
    "BandInfo",
    "InputSpec",
    "ClassDef",
    "AutoSource",
    "DerivedRule",
    "TargetSpec",
    "SplitSpec",
    "SamplingSpec",
    "DatasetSpec",
    "read_dataset_spec",
    "write_dataset_spec",
    "ChipDataset",
    "create_chip_dataset",
    "open_chip_dataset",
    "add_input",
    "add_target",
    "target_spec_from_class_img",
    "add_chips",
    "chips_from_aoi",
    "chips_from_points",
    "chips_from_polygons",
    "chips_from_class_sample",
    "assign_input_sources",
    "extract_input_chips",
    "extract_auto_labels",
    "import_labels",
    "derive_chip_targets",
    "write_chip_records",
    "collect_chip_records",
    "select_chips",
    "select_labels",
    "select_samples",
    "read_chip",
    "read_sample",
    "iter_samples",
    "assign_splits",
    "check_split_leakage",
    "calc_norm_stats",
    "read_norm_stats",
    "norm_stats_to_scaler",
    "TorchChipDataset",
    "export_training_pack",
    "open_training_pack",
    "iter_training_pack",
    "validate_training_pack",
    "TrainingPack",
    "TorchPackDataset",
    "export_geoparquet",
    "export_stac",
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
    "array_sha256",
    "value_sha256",
    "file_sha256",
    "validate_chip_dataset",
    "repair_chip_index",
]
