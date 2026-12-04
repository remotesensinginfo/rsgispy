"""Tests for chip dataset creation, the chip index and its triggers."""

import os
import sqlite3

import pandas as pd
import pytest

import rsgispy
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


def _raw_con(ds):
    """A plain sqlite3 connection, with the GeoPackage functions GDAL provides."""
    con = sqlite3.connect(ds.index_path, isolation_level=None)
    _gpkg.register_gpkg_functions(con)
    return con


def _insert_labels(ds, rows, target="water"):
    chips_gdf = ds.chips().set_index("chip_id")
    geoms = [chips_gdf.geometry[r["chip_id"]] for r in rows]
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.target_layer(target), rows, geoms=geoms)


def test_create_and_open(dataset, tmp_path):
    assert os.path.isfile(dataset.spec_path)
    assert os.path.isfile(dataset.index_path)
    again = chips.open_chip_dataset(dataset.dataset_dir)
    assert again.spec == dataset.spec
    assert chips.open_chip_dataset(dataset.spec_path).dataset_dir == dataset.dataset_dir
    with pytest.raises(rsgispy.RSGISPyException, match="already"):
        chips.create_chip_dataset(dataset.dataset_dir, basic_spec())
    ds2 = chips.create_chip_dataset(dataset.dataset_dir, basic_spec(), overwrite=True)
    assert len(ds2.chips()) == 0
    with pytest.raises(rsgispy.RSGISPyException, match="not a chip dataset"):
        chips.open_chip_dataset(str(tmp_path / "nothing"))


def test_layers_columns_and_registration(dataset):
    with _gpkg.open_index(dataset.index_path, readonly=True) as con:
        contents = dict(con.execute("SELECT table_name, data_type FROM gpkg_contents").fetchall())
        assert contents["chips"] == "features"
        assert contents["target_water"] == "features"
        assert contents["label_edits"] == "features"
        assert contents["chip_inputs"] == "attributes"
        assert contents["review_log"] == "attributes"
        assert contents["rsgispy_meta"] == "attributes"
        layers = list(_schema.core_layers()) + [_schema.target_layer_def("water", "segmentation")]
        for layer in layers:
            sql = con.execute(
                "SELECT sql FROM sqlite_master WHERE name = ?", (layer.name,)
            ).fetchone()[0]
            assert sql == _schema.create_table_sql(layer)
        geom_types = dict(con.execute(
            "SELECT table_name, geometry_type_name FROM gpkg_geometry_columns").fetchall())
        assert geom_types["chips"] == "MULTIPOLYGON"
        assert _gpkg.get_meta(con) == {
            "schema_version": _schema.SCHEMA_VERSION,
            "dataset_id": "test_chips",
            "dataset_version": "1.0.0",
        }
        triggers = set(_gpkg.list_triggers(con))
        assert set(_schema.target_trigger_names("water")) <= triggers
        assert set(_schema.review_log_trigger_names()) <= triggers
        assert set(_schema.target_index_names("water")) <= set(_gpkg.list_indexes(con))
        assert any(t.startswith("rtree_chips_geom") for t in triggers)


def test_date_columns_read_by_gdal_as_dates(dataset):
    pyogrio = pytest.importorskip("pyogrio")
    _insert_labels(dataset, [label_row("32630_40000_580016", 1, "2020-01-01", "2020-12-31")])
    gdf = pyogrio.read_dataframe(dataset.index_path, layer="target_water")
    assert str(gdf["valid_start"].dtype).startswith("datetime64")
    assert gdf["valid_start"].iloc[0] == pd.Timestamp("2020-01-01")


def test_qgis_style_update_logs_exactly_once(dataset):
    chip_id = "32630_40000_580016"
    _insert_labels(dataset, [label_row(chip_id, 1, "2020-01-01", "2020-12-31")])
    con = _raw_con(dataset)
    cols = [c for c in _gpkg.table_columns(con, "target_water") if c != "fid"]
    q_cols = ", ".join(_schema.quote_ident(c) for c in cols)
    row = dict(zip(cols, con.execute(f"SELECT {q_cols} FROM target_water").fetchone(), strict=True))
    set_sql = ", ".join(f"{_schema.quote_ident(c)} = ?" for c in cols)

    def full_update(values):
        con.execute(f"UPDATE target_water SET {set_sql} WHERE label_id = ?",
                    [values[c] for c in cols] + [values["label_id"]])

    def n_log():
        return con.execute("SELECT COUNT(*) FROM review_log").fetchone()[0]

    # Saving a feature without changes rewrites every column: nothing is logged.
    full_update(row)
    assert n_log() == 0
    # A status change made like a QGIS save is logged once, with reviewed_at set.
    row["status"] = "confirmed"
    row["reviewer"] = "pfb"
    row["review_notes"] = "looks right"
    full_update(row)
    assert n_log() == 1
    log = dataset.review_log("water").iloc[0]
    assert log["old_status"] == "unchecked" and log["new_status"] == "confirmed"
    assert log["reviewer"] == "pfb" and log["notes"] == "looks right"
    assert log["label_id"] == f"{chip_id}_1" and log["chip_id"] == chip_id
    assert log["valid_start"] == "2020-01-01" and log["valid_end"] == "2020-12-31"
    reviewed_at = con.execute("SELECT reviewed_at FROM target_water").fetchone()[0]
    assert reviewed_at is not None and reviewed_at.endswith("Z")
    # Saving again, unchanged, logs nothing more.
    row["reviewed_at"] = reviewed_at
    full_update(row)
    assert n_log() == 1
    # Changing status and period in one save logs one entry.
    row["status"] = "uncertain"
    row["valid_start"] = "2019-06-01"
    full_update(row)
    assert n_log() == 2
    log = dataset.review_log("water").iloc[-1]
    assert log["valid_start"] == "2019-06-01" and log["new_status"] == "uncertain"
    # A period-only change is logged too.
    con.execute("UPDATE target_water SET valid_end = '2021-03-01'")
    assert n_log() == 3
    # Other columns are not logged.
    con.execute("UPDATE target_water SET priority = 2.0, review_notes = 'x'")
    assert n_log() == 3
    con.close()


@pytest.mark.parametrize(
    "sql, params, match",
    [
        ("UPDATE target_water SET status = ? WHERE label_id = ?", ["maybe", "32630_40000_580016_1"],
         "unknown status"),
        ("UPDATE target_water SET status = NULL WHERE label_id = ?", ["32630_40000_580016_1"],
         "unknown status"),
        ("UPDATE target_water SET valid_end = ? WHERE label_id = ?", ["2019-12-31", "32630_40000_580016_1"],
         "before valid_start"),
        ("UPDATE target_water SET valid_end = ? WHERE label_id = ?", ["2020-13-01", "32630_40000_580016_1"],
         "YYYY-MM-DD"),
        ("UPDATE target_water SET valid_end = ? WHERE label_id = ?", ["2020-02-30", "32630_40000_580016_1"],
         "YYYY-MM-DD"),
        ("UPDATE target_water SET valid_start = NULL WHERE label_id = ?", ["32630_40000_580016_1"],
         "required"),
        ("UPDATE target_water SET valid_end = ? WHERE label_id = ?", ["2021-02-01", "32630_40000_580016_1"],
         "overlaps"),
        ("UPDATE target_water SET valid_start = ? WHERE label_id = ?", ["2020-06-01", "32630_40000_580016_2"],
         "overlaps"),
    ],
)
def test_triggers_reject_bad_updates(dataset, sql, params, match):
    chip_id = "32630_40000_580016"
    _insert_labels(dataset, [
        label_row(chip_id, 1, "2020-01-01", "2020-12-31"),
        label_row(chip_id, 2, "2021-01-01", "2021-12-31"),
        label_row("32630_40016_580016", 1, "2020-01-01", "2020-12-31"),
    ])
    con = _raw_con(dataset)
    with pytest.raises(sqlite3.IntegrityError, match=match):
        con.execute(sql, params)
    # Nothing changed and nothing was logged.
    assert con.execute("SELECT COUNT(*) FROM review_log").fetchone()[0] == 0
    con.close()


def test_triggers_reject_bad_inserts(dataset):
    chip_id = "32630_40000_580016"
    _insert_labels(dataset, [label_row(chip_id, 1, "2007-01-01", "2010-05-30")])
    # Touching periods are allowed: 2010-05-31 starts the day after.
    _insert_labels(dataset, [label_row(chip_id, 2, "2010-05-31", "2020-12-31")])
    with pytest.raises(sqlite3.IntegrityError, match="overlaps"):
        _insert_labels(dataset, [label_row(chip_id, 3, "2020-12-31", "2021-12-31")])
    with pytest.raises(sqlite3.IntegrityError, match="before"):
        _insert_labels(dataset, [label_row(chip_id, 3, "2023-12-31", "2022-01-01")])
    with pytest.raises(sqlite3.IntegrityError, match="unknown status"):
        _insert_labels(dataset, [label_row(chip_id, 3, "2023-01-01", "2023-12-31", status="ok")])
    # Another chip may use the same period.
    _insert_labels(dataset, [label_row("32630_40016_580016", 1, "2007-01-01", "2010-05-30")])
    assert len(dataset.target("water")) == 3


def test_review_log_is_append_only(dataset):
    chip_id = "32630_40000_580016"
    _insert_labels(dataset, [label_row(chip_id, 1, "2020-01-01", "2020-12-31")])
    con = _raw_con(dataset)
    con.execute("UPDATE target_water SET status = 'rejected'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("UPDATE review_log SET new_status = 'confirmed'")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        con.execute("DELETE FROM review_log")
    con.close()


def test_add_input_and_target(dataset):
    chips.add_input(dataset, "s1", {"bands": [{"name": "VV"}, {"name": "VH"}], "required": False,
                                    "steps": ["dry", "wet"]})
    chips.add_target(dataset, "water_fraction", {
        "task": "chip_regression",
        "derived_from": {"target": "water", "method": "class_fraction", "class": 1}})
    again = chips.open_chip_dataset(dataset.dataset_dir)
    assert again.spec.inputs["s1"].n_steps == 2
    assert again.spec.targets["water_fraction"].derived_from.class_value == 1
    with _gpkg.open_index(dataset.index_path, readonly=True) as con:
        cols = _gpkg.table_columns(con, "target_water_fraction")
        assert {"value", "auto_value", "values", "auto_values"} <= set(cols)
        assert "label_path" not in cols
        assert set(_schema.target_trigger_names("water_fraction")) <= set(_gpkg.list_triggers(con))
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        chips.add_input(dataset, "s1", {"bands": ["VV"]})
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        chips.add_target(dataset, "water", {"task": "chip_regression"})
    assert chips.validate_chip_dataset(dataset).empty


def test_target_spec_from_class_img(tmp_path):
    from rsgispy.imageutils.colourtable import set_thematic_classes
    from conftest import write_raster
    import numpy as np

    img = write_raster(str(tmp_path / "cls.tif"), np.array([[0, 1], [2, 1]], dtype="uint8"),
                       nodata=0)
    set_thematic_classes(img, {1: ("mangrove", "#1b7837"), 2: ("water", (31, 120, 180))},
                         calc_stats=False)
    tgt = chips.target_spec_from_class_img(img, ignore_value=255)
    assert tgt.task == "segmentation"
    assert [(c.value, c.name, c.colour) for c in tgt.classes] == [
        (1, "mangrove", "#1b7837"), (2, "water", "#1f78b4")]
    assert tgt.dtype == "uint8" and tgt.nodata == 0.0 and tgt.ignore_value == 255
    blank = write_raster(str(tmp_path / "blank.tif"), np.zeros((2, 2), dtype="uint8"))
    with pytest.raises(rsgispy.RSGISPyException, match="no class names"):
        chips.target_spec_from_class_img(blank)


def test_newer_minor_version_is_read_only(dataset):
    import json
    with open(dataset.spec_path, encoding="utf-8") as fp:
        data = json.load(fp)
    data["schema_version"] = "1.5.0"
    with open(dataset.spec_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp)
    with pytest.warns(UserWarning, match="newer"):
        ds = chips.open_chip_dataset(dataset.dataset_dir)
    assert not ds.writable
    assert len(ds.chips()) == 2
    with pytest.raises(rsgispy.RSGISPyException, match="only reads"):
        chips.add_chips(ds, pd.DataFrame([box_row("EPSG:32630", 401000, 5800160)]))
