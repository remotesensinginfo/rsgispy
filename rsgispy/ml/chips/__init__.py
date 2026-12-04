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
  :func:`chips_from_points` and :func:`chips_from_polygons`.
* Checks: :func:`validate_chip_dataset` and :func:`repair_chip_index`.
"""

from rsgispy.ml.chips._schema import SCHEMA_VERSION, dataset_json_schema
from rsgispy.ml.chips.create import (
    add_chips,
    chips_from_aoi,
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
from rsgispy.ml.chips.validate import repair_chip_index, validate_chip_dataset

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
    "validate_chip_dataset",
    "repair_chip_index",
]
