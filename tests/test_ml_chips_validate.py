"""Tests for validate_chip_dataset and repair_chip_index (rsgispy.ml.chips)."""

import sqlite3

import pandas as pd
import pytest

from rsgispy.ml import chips
from rsgispy.ml.chips import _gpkg, _schema

from chips_scene import basic_spec, box_row, label_row


@pytest.fixture
def dataset(tmp_path):
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), basic_spec())
    chips.add_chips(ds, pd.DataFrame([
        box_row("EPSG:32630", 400000, 5800160),
        box_row("EPSG:32630", 400160, 5800160),
    ]))
    return ds


def _con(ds):
    con = sqlite3.connect(ds.index_path, isolation_level=None)
    _gpkg.register_gpkg_functions(con)
    return con


def _checks(ds, **kwargs):
    issues = chips.validate_chip_dataset(ds, **kwargs)
    return set(issues["check"]), issues


def test_valid_dataset_has_no_issues(dataset):
    chip_id = "32630_40000_580016"
    geom = dataset.chips().geometry.iloc[0]
    with _gpkg.open_index(dataset.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, "target_water", [label_row(chip_id, 1, "2020-01-01", "2020-12-31")],
                          geoms=[geom])
    issues = chips.validate_chip_dataset(dataset, check_files=False)
    assert issues.empty, issues
    # The label file does not exist.
    checks, issues = _checks(dataset)
    assert checks == {"file_missing"}
    assert issues.iloc[0]["item"] == f"{chip_id}_1"


def test_broken_chips_are_caught(dataset):
    con = _con(dataset)
    # Drop the unique index so that a duplicate can be written, as a careless tool might.
    con.execute("DROP INDEX rsgispy_chips_chip_id")
    con.execute("INSERT INTO chips (chip_id, proj_code, proj_xmin, proj_ymin, proj_xmax, proj_ymax, "
                "width, height, active, created) SELECT chip_id, proj_code, proj_xmin, proj_ymin, "
                "proj_xmax, proj_ymax, width, height, active, created FROM chips LIMIT 1")
    con.execute("UPDATE chips SET proj_xmin = proj_xmin + 3 WHERE chip_id = '32630_40016_580016'")
    con.execute("INSERT INTO chips (chip_id, proj_code, proj_xmin, proj_ymin, proj_xmax, proj_ymax, "
                "width, height, active, created, split) VALUES ('32630_99_99', 'EPSG:32630', 400320, "
                "5800000, 400480, 5800160, 16, 16, 2, '2026-01-01T00:00:00Z', 'training')")
    con.execute("INSERT INTO chips (chip_id, proj_code, proj_xmin, proj_ymin, proj_xmax, proj_ymax, "
                "width, height, active, created) VALUES ('bad.id', 'EPSG:4326', 0, 0, 160, 160, 16, "
                "16, 1, NULL)")
    con.close()
    checks, issues = _checks(dataset)
    assert {"index_missing", "chip_id", "grid", "chip_id_box", "split", "active", "crs",
            "required_value"} <= checks
    assert "32630_99_99" in set(issues.loc[issues["check"] == "chip_id_box", "item"])
    assert "bad.id" in set(issues.loc[issues["check"] == "chip_id", "item"])
    assert "32630_40016_580016" in set(issues.loc[issues["check"] == "grid", "item"])


def test_broken_labels_and_inputs_are_caught(dataset):
    chip_id = "32630_40000_580016"
    con = _con(dataset)
    # Drop the checking triggers, as QGIS "Save as" would, and write bad rows.
    _gpkg.drop_triggers(con, _schema.target_trigger_names("water"))
    rows = [
        label_row(chip_id, 1, "2020-01-01", "2020-12-31"),
        label_row(chip_id, 2, "2020-06-01", "2021-12-31", status="perhaps"),
        label_row("32630_40016_580016", 1, "2021-01-01", "2020-12-31", method="guess"),
        label_row("32630_1_1", 1, "2020-01-01", "2020-12-31", auto_source="nope"),
        label_row("32630_40016_580016", 7, "2023-01-01", "2023-12-31", label_id="weird"),
    ]
    _gpkg.insert_rows(con, "target_water", rows)
    _gpkg.insert_rows(con, "chip_inputs", [
        {"chip_id": chip_id, "input": "s2", "step": 0, "variant": 0, "acq_start": "2020-01-01",
         "acq_end": "2020-01-01", "path": "a.tif", "source_path": "a.tif"},
        {"chip_id": "nochip", "input": "s9", "step": 3, "variant": 0, "acq_start": "2020-02-01",
         "acq_end": "2020-01-01", "path": "a.tif", "source_path": "a.tif"},
    ])
    _gpkg.insert_rows(con, "label_edits", [
        {"target": "nothere", "value": 1},
        {"target": "water", "value": None},
        {"target": "water", "value": 0, "label_id": "missing_label"},
    ])
    con.close()
    checks, issues = _checks(dataset, check_files=False)
    assert {"trigger_missing", "label_period", "status", "method", "label_ref", "auto_source",
            "label_id", "input_ref", "acq_period", "edit_ref"} <= checks
    overlaps = issues[(issues["check"] == "label_period") & issues["message"].str.contains("overlaps")]
    assert list(overlaps["item"]) == [f"{chip_id}_2"]
    assert issues.loc[issues["check"] == "edit_ref", "level"].tolist().count("warning") == 1


def test_missing_layer_and_meta(dataset):
    con = _con(dataset)
    con.execute("DROP TABLE review_log")
    con.execute("UPDATE rsgispy_meta SET value = 'other' WHERE key = 'dataset_id'")
    con.close()
    checks, _issues = _checks(dataset)
    assert {"layer_missing", "meta"} <= checks
    chips.repair_chip_index(dataset)
    assert chips.validate_chip_dataset(dataset).empty


def test_repair_restores_triggers_and_indexes(dataset):
    con = _con(dataset)
    _gpkg.drop_triggers(con, _schema.target_trigger_names("water"))
    _gpkg.drop_triggers(con, _schema.review_log_trigger_names())
    con.execute("DROP INDEX rsgispy_target_water_label_id")
    con.close()
    checks, _issues = _checks(dataset)
    assert checks == {"trigger_missing", "index_missing"}
    chips.repair_chip_index(dataset)
    assert chips.validate_chip_dataset(dataset).empty
    # The restored triggers work.
    chip_id = "32630_40000_580016"
    geom = dataset.chips().geometry.iloc[0]
    with _gpkg.open_index(dataset.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, "target_water", [label_row(chip_id, 1, "2020-01-01", "2020-12-31")],
                          geoms=[geom])
    con = _con(dataset)
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE target_water SET status = 'maybe'")
    con.close()


def test_unknown_target_layer_is_a_warning(dataset):
    _gpkg.create_layer(dataset.index_path, _schema.target_layer_def("ghost", "chip_regression"),
                       crs="EPSG:4326")
    checks, issues = _checks(dataset)
    assert checks == {"layer_unknown"}
    assert set(issues["level"]) == {"warning"}
