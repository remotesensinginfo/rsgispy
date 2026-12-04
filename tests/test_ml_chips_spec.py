"""Tests for the dataset.json spec classes of rsgispy.ml.chips."""

import json
import warnings

import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _schema
from rsgispy.ml.chips.spec import (
    DatasetSpec,
    GridSpec,
    InputSpec,
    TargetSpec,
    load_dataset_spec,
    read_dataset_spec,
    write_dataset_spec,
)

from chips_scene import EXAMPLE_DATASET_JSON, basic_spec


def _example():
    with open(EXAMPLE_DATASET_JSON, encoding="utf-8") as fp:
        return json.load(fp)


def test_example_round_trips():
    data = _example()
    spec = DatasetSpec.from_dict(data)
    out = spec.to_dict()
    again = DatasetSpec.from_dict(out)
    assert again == spec
    assert out["id"] == "gmw_mangrove_chips"
    assert list(out["inputs"]) == ["s2", "s1", "palsar"]
    assert spec.inputs["s1"].step_names == ["dry", "wet"]
    assert spec.inputs["s1"].n_steps == 2
    assert spec.required_inputs == ["s2"]
    mangrove = spec.targets["mangrove"]
    assert mangrove.is_pixel and mangrove.is_categorical
    assert mangrove.class_values == [0, 1]
    assert mangrove.auto_sources["gmw_v3_2010"].valid_end == "2010-12-31"
    assert mangrove.auto_sources["gmw_v4_2020"].class_map == {"1": 1, "*": 0}
    frac = spec.targets["mangrove_fraction"]
    assert frac.derived_from.method == "class_fraction"
    assert frac.derived_from.class_value == 1
    assert spec.targets["canopy_height"].max_time_gap == 180
    assert spec.split.block_crs == "EPSG:6933"
    assert spec.grid.snap_dist == 60.0
    # Every field written by to_dict is a field of the example (no invented fields).
    for key in out:
        assert key in data


def test_unknown_fields_are_kept(tmp_path):
    data = _example()
    data["x_custom"] = {"a": 1}
    data["grid"]["x_grid"] = 2
    data["inputs"]["s2"]["x_input"] = "keep"
    data["inputs"]["s2"]["bands"][0]["x_band"] = 3
    data["targets"]["mangrove"]["x_target"] = [1, 2]
    data["targets"]["mangrove"]["classes"][0]["x_class"] = True
    data["targets"]["mangrove"]["auto_sources"]["gmw_v3_2010"]["x_src"] = "s"
    spec = DatasetSpec.from_dict(data)
    path = str(tmp_path / "dataset.json")
    write_dataset_spec(spec, path)
    back = read_dataset_spec(path).to_dict()
    assert back["x_custom"] == {"a": 1}
    assert back["grid"]["x_grid"] == 2
    assert back["inputs"]["s2"]["x_input"] == "keep"
    assert back["inputs"]["s2"]["bands"][0]["x_band"] == 3
    assert back["targets"]["mangrove"]["x_target"] == [1, 2]
    assert back["targets"]["mangrove"]["classes"][0]["x_class"] is True
    assert back["targets"]["mangrove"]["auto_sources"]["gmw_v3_2010"]["x_src"] == "s"


def test_load_dataset_spec_fills_housekeeping_fields():
    spec = load_dataset_spec(basic_spec())
    assert spec.schema_version == _schema.SCHEMA_VERSION
    assert spec.index == "chips.gpkg"
    assert spec.index_crs == "EPSG:4326"
    assert spec.accepted_statuses == ("confirmed", "corrected")
    assert spec.provenance["rsgispy_version"] == rsgispy.__version__
    assert spec.created is not None


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda d: d.update(id="Bad Id"), "id"),
        (lambda d: d["inputs"].update({"S2": d["inputs"]["s2"]}), "name"),
        (lambda d: d["targets"]["water"].update(task="detection"), "reserved"),
        (lambda d: d["targets"]["water"].update(task="segmentationx"), "task"),
        (lambda d: d["targets"]["water"].update(classes=[]), "classes"),
        (lambda d: d["targets"]["water"].update(ignore_value=1), "ignore_value"),
        (lambda d: d["grid"].update(snap=15.0), "snap"),
        (lambda d: d["grid"].update(chip_width=0), "chip_width"),
        (lambda d: d["inputs"]["s2"].update(res=30.0), "whole number"),
        (lambda d: d["inputs"]["s2"].update(mask={"band": "SCL"}), "mask"),
        (lambda d: d["inputs"]["s2"].update(resampling="bogus"), "resampling"),
        (lambda d: d["targets"]["water"].update(
            auto_sources={"src": {"uri": "a.tif", "valid_start": "2020-01-01"}}), "both"),
        (lambda d: d["targets"]["water"].update(
            auto_sources={"src": {"uri": "a.tif", "valid_start": "2020-02-30",
                                  "valid_end": "2020-03-01"}}), "date"),
        (lambda d: d["targets"]["water"].update(
            auto_sources={"src": {"uri": "a.tif", "valid_start": "2021-01-01",
                                  "valid_end": "2020-03-01"}}), "before"),
        (lambda d: d["targets"].update(frac={"task": "chip_regression", "derived_from": {
            "target": "nothere", "method": "class_fraction", "class": 1}}), "does not exist"),
        (lambda d: d["targets"].update(frac={"task": "chip_regression", "derived_from": {
            "target": "water", "method": "class_fraction"}}), "class"),
        (lambda d: d["targets"].update(frac={"task": "chip_classification", "derived_from": {
            "target": "water", "method": "class_fraction", "class": 1}}), "gives a chip_regression"),
        (lambda d: d["targets"].update(frac={"task": "chip_regression", "derived_from": {
            "target": "water", "method": "mean"}}), "pixel_regression"),
        (lambda d: d.update(accepted_statuses=["confirmed", "maybe"]), "accepted_statuses"),
    ],
)
def test_invalid_specs_are_refused(mutate, match):
    data = basic_spec()
    mutate(data)
    with pytest.raises(rsgispy.RSGISPyException, match=match):
        load_dataset_spec(data)


def test_schema_versions():
    data = _example()
    data["schema_version"] = "2.0.0"
    with pytest.raises(rsgispy.RSGISPyException, match="format 1.x"):
        DatasetSpec.from_dict(data)
    data["schema_version"] = "1.9.0"
    with pytest.warns(UserWarning, match="newer"):
        spec = DatasetSpec.from_dict(data)
    assert spec.schema_version == "1.9.0"
    data["type"] = "something_else"
    with pytest.raises(rsgispy.RSGISPyException, match="type"):
        DatasetSpec.from_dict(data)


def test_dataclass_defaults():
    grid = GridSpec(10.0, 32, 16)
    assert grid.snap_dist == 10.0 and grid.origin == (0.0, 0.0)
    inp = InputSpec(bands=["B1", "B2", "QA"], mask={"band": "QA", "invalid_values": [1]})
    assert inp.data_band_names == ["B1", "B2"]
    assert inp.data_band_idxs == [0, 1]
    assert inp.mask_band == "QA"
    seg = TargetSpec("segmentation", classes=[{"value": 0, "name": "a"}, {"value": 300, "name": "b"}])
    assert seg.storage_dtype == "uint16"
    assert TargetSpec("pixel_regression").storage_dtype == "float32"
    with pytest.raises(rsgispy.RSGISPyException):
        GridSpec(-1.0, 10, 10)


def test_json_schema_validates_example_and_written_specs():
    jsonschema = pytest.importorskip("jsonschema")
    schema = chips.dataset_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(_example())
    validator.validate(load_dataset_spec(basic_spec()).to_dict())
    bad = _example()
    bad["targets"]["mangrove"]["task"] = "detection"
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)
    bad = _example()
    del bad["grid"]
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)


def test_warning_free_round_trip():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DatasetSpec.from_dict(_example())
