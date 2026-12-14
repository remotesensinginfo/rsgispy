"""Tests for reviewing labels: statuses, periods, edits, stale reviews, summaries and styles."""

import json
import math
import os
import sqlite3
import statistics
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyproj
import pytest
import rasterio
import shapely
from shapely.geometry import MultiPolygon
from shapely.geometry import box as sbox

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _gpkg, _hash, _schema
from rsgispy.ml.chips.review import _proportional_alloc

from chips_scene import WATER_CLASSES, basic_spec, box_row
from conftest import write_raster

CODE = "EPSG:32630"
X0, Y0 = 400000.0, 5800320.0
"""Top-left corner of the synthetic class rasters (UTM 30N): 48 x 48 px of 10 m."""

Z95 = 1.959963984540054


def _class_raster(tmp_path, name):
    """Class 0 in the left half (columns 0-23), class 1 in the right half."""
    arr = np.zeros((48, 48), dtype="uint8")
    arr[:, 24:] = 1
    return str(write_raster(tmp_path / name, arr, nodata=255, crs=CODE, origin=(X0, Y0),
                            pixel_size=10.0, dtype="uint8"))


def _spec(tmp_path):
    spec = basic_spec()
    sources = {
        "y2019": {"uri": _class_raster(tmp_path, "w2019.tif"), "valid_start": "2019-01-01",
                  "valid_end": "2019-12-31"},
        "y2020": {"uri": _class_raster(tmp_path, "w2020.tif"), "valid_start": "2020-01-01",
                  "valid_end": "2020-12-31"},
    }
    spec["targets"]["water"]["auto_sources"] = sources
    spec["targets"]["water_frac"] = {"task": "chip_regression",
                                     "derived_from": {"target": "water", "method": "class_fraction",
                                                      "class": 1}}
    spec["targets"]["water_cls"] = {"task": "chip_classification", "classes": WATER_CLASSES,
                                    "auto_sources": {"y2020": dict(sources["y2020"])}}
    return spec


@pytest.fixture
def ds(tmp_path):
    """Chips A, B (train) and C (test, 10 m clear of B), each with a 2019 and a 2020 water label."""
    out = chips.create_chip_dataset(str(tmp_path / "ds"), _spec(tmp_path))
    chips.add_chips(out, pd.DataFrame([
        box_row(CODE, X0, Y0, split="train"),
        box_row(CODE, X0 + 160, Y0, split="train"),
        box_row(CODE, X0 + 320, Y0 - 170, split="test"),
    ]))
    for src in ("y2019", "y2020"):
        chips.extract_auto_labels(out, "water", src, use_pbar=False)
    return out


def _ids(ds):
    """Chip ids in index order (A, B, C)."""
    return list(ds.chips()["chip_id"])


def _label(ds, label_id, target="water"):
    return ds.target(target).set_index("label_id").loc[label_id]


def _file_array(ds, rel):
    with rasterio.open(ds.resolve(rel)) as src:
        return src.read()


def _add_edit(ds, utm_box, value, *, label_id=None, valid_start=None, valid_end=None,
              created=None, editor="alice", target="water", code=CODE):
    """Insert a label edit drawn as a box in UTM; returns its edit_id."""
    to_ll = pyproj.Transformer.from_crs(code, "EPSG:4326", always_xy=True)
    geom = MultiPolygon([shapely.transform(sbox(*utm_box),
                                           lambda xy: np.column_stack(to_ll.transform(xy[:, 0], xy[:, 1])))])
    row = {"target": target, "value": float(value), "label_id": label_id,
           "valid_start": valid_start, "valid_end": valid_end, "editor": editor,
           "created": created}
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.LABEL_EDITS_LAYER, [row], geoms=[geom])
        return con.execute("SELECT max(edit_id) FROM label_edits").fetchone()[0]


def _sql(ds, sql, params=()):
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute(sql, params)


def _issues(ds, check, **kwargs):
    df = chips.validate_chip_dataset(ds, **kwargs)
    return list(df.loc[df["check"] == check, "item"])


# ---------------------------------------------------------------------------
# Status, period and hashes
# ---------------------------------------------------------------------------


def test_set_review_status_records_hash_and_log(ds):
    a_id = _ids(ds)[0]
    lid = f"{a_id}_1"
    assert chips.set_review_status(ds, "water", lid, "confirmed", reviewer="pfb", notes="ok") == 1
    row = _label(ds, lid)
    assert row["status"] == "confirmed" and row["reviewer"] == "pfb" and row["review_notes"] == "ok"
    assert row["reviewed_sha256"] == _hash.array_sha256(_file_array(ds, row["label_path"]))
    assert row["reviewed_at"].endswith("Z")
    log = ds.review_log("water")
    assert len(log) == 1
    assert log.iloc[0]["new_status"] == "confirmed"
    assert log.iloc[0]["reviewed_sha256"] == row["reviewed_sha256"]
    # reviewing again with the same status updates the review but logs nothing
    chips.set_review_status(ds, "water", [lid], "confirmed", reviewer="second")
    assert _label(ds, lid)["reviewer"] == "second" and len(ds.review_log("water")) == 1
    # unchecked clears the hash
    chips.set_review_status(ds, "water", lid, "unchecked")
    assert pd.isna(_label(ds, lid)["reviewed_sha256"])
    with pytest.raises(rsgispy.RSGISPyException, match="needs its own file"):
        chips.set_review_status(ds, "water", lid, "corrected")
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown status"):
        chips.set_review_status(ds, "water", lid, "fine")
    with pytest.raises(rsgispy.RSGISPyException, match="not in target"):
        chips.set_review_status(ds, "water", "nope_1", "confirmed")
    with pytest.raises(rsgispy.RSGISPyException, match="derived"):
        chips.set_review_status(ds, "water_frac", lid, "confirmed")


def test_period_change_does_not_make_review_stale(ds):
    a_id = _ids(ds)[0]
    first, second = f"{a_id}_1", f"{a_id}_2"
    chips.set_review_status(ds, "water", [first, second], "confirmed")
    # overlapping the next label is refused before anything is written
    with pytest.raises(rsgispy.RSGISPyException, match="would overlap"):
        chips.set_label_validity(ds, "water", second, valid_start="2019-06-01")
    assert chips.set_label_validity(ds, "water", first, valid_end="2019-05-30", notes="cleared") == 1
    assert chips.set_label_validity(ds, "water", second, valid_start="2019-05-31") == 1
    assert (_label(ds, first)["valid_start"], _label(ds, first)["valid_end"]) == (
        "2019-01-01", "2019-05-30")
    assert _label(ds, second)["valid_start"] == "2019-05-31"
    # unchanged periods are not written again
    assert chips.set_label_validity(ds, "water", first, valid_end="2019-05-30") == 0
    log = ds.review_log("water")
    assert list(log["new_status"]) == ["confirmed", "confirmed", "confirmed", "confirmed"]
    assert list(log["valid_end"])[-2:] == ["2019-05-30", "2020-12-31"]
    assert log.iloc[2]["notes"] == "cleared"
    # the reviews are still current
    assert chips.reset_stale_reviews(ds, "water") == []
    assert _issues(ds, "stale_review", check_content=True) == []
    with pytest.raises(rsgispy.RSGISPyException, match="before valid_start"):
        chips.set_label_validity(ds, "water", first, valid_end="2018-01-01")


def test_stale_review_detected_and_reset(ds):
    a_id = _ids(ds)[0]
    lid = f"{a_id}_1"
    chips.set_review_status(ds, "water", lid, "confirmed", reviewer="pfb")
    path = ds.resolve(_label(ds, lid)["label_path"])
    with rasterio.open(path, "r+") as dst:
        arr = dst.read(1)
        arr[0, 0] = 1
        dst.write(arr, 1)
    assert _issues(ds, "stale_review") == []  # content checks only on request
    assert _issues(ds, "stale_review", check_content=True) == [lid]
    assert chips.reset_stale_reviews(ds, "water", reviewer="bot") == [lid]
    row = _label(ds, lid)
    assert row["status"] == "unchecked" and pd.isna(row["reviewed_sha256"])
    assert row["reviewer"] == "bot" and "changed after it was reviewed" in row["review_notes"]
    assert ds.review_log("water").iloc[-1]["new_status"] == "unchecked"
    assert _issues(ds, "stale_review", check_content=True) == []


def test_external_status_change_clears_hash_and_sync_fills_it(ds):
    a_id = _ids(ds)[0]
    lid = f"{a_id}_1"
    chips.set_review_status(ds, "water", lid, "confirmed", reviewer="pfb")
    sha = _label(ds, lid)["reviewed_sha256"]
    layer = _schema.target_layer("water")
    con = _gpkg.connect(ds.index_path)
    try:
        cols = [c for c in _gpkg.table_columns(con, layer) if c not in ("fid", "geom")]
        set_sql = ", ".join(f"{c} = ?" for c in cols)

        def save(**changes):  # like a QGIS save: the row is read, then every column written
            row = dict(zip(cols, con.execute(f"SELECT {', '.join(cols)} FROM {layer} "
                                             "WHERE label_id = ?", [lid]).fetchone(), strict=True))
            row.update(changes)
            con.execute(f"UPDATE {layer} SET {set_sql} WHERE label_id = ?",
                        [row[c] for c in cols] + [lid])

        # a period-only change keeps the hash
        save(valid_end="2019-11-30")
        assert _label(ds, lid)["reviewed_sha256"] == sha
        # a status change from another tool clears it, in the label and the log
        save(status="uncertain")
    finally:
        con.close()
    assert pd.isna(_label(ds, lid)["reviewed_sha256"])
    log = ds.review_log("water")
    assert log.iloc[-1]["new_status"] == "uncertain" and pd.isna(log.iloc[-1]["reviewed_sha256"])
    assert log.iloc[-2]["reviewed_sha256"] == sha
    assert _issues(ds, "review_unsynced") == [lid]
    assert chips.sync_reviews(ds, reviewer="qgis") == 1
    assert _label(ds, lid)["reviewed_sha256"] == sha
    assert _label(ds, lid)["reviewer"] == "pfb"  # kept: it was set
    assert _issues(ds, "review_unsynced") == []
    assert chips.sync_reviews(ds) == 0


# ---------------------------------------------------------------------------
# Label edits
# ---------------------------------------------------------------------------


def _left_half(cx, cy):
    """Columns 0-7 of the chip with top-left (cx, cy), all rows (with a margin)."""
    return (cx - 20, cy - 180, cx + 80, cy + 20)


def _top_left_quarter(cx, cy):
    return (cx - 20, cy - 80, cx + 80, cy + 20)


@pytest.fixture
def edited(ds):
    """Edits of every scope applied to the water labels; returns the edit ids."""
    e1 = _add_edit(ds, _left_half(X0, Y0), 1, created="2026-01-01T00:00:01")
    e2 = _add_edit(ds, _top_left_quarter(X0, Y0), 0, label_id=f"{_ids(ds)[0]}_2",
                   created="2026-01-01T00:00:02", editor="bob")
    # the whole of chip B, touching chip A; only the 2019 labels
    e3 = _add_edit(ds, (X0 + 160, Y0 - 160, X0 + 320, Y0), 255, valid_start="2019-06-01",
                   valid_end="2019-06-30", created="2026-01-01T00:00:03")
    e4 = _add_edit(ds, _left_half(X0, Y0), 0, created="2025-12-31T00:00:00")
    return {"e1": e1, "e2": e2, "e3": e3, "e4": e4}


def test_apply_label_edits_scope_and_order(ds, edited):
    a_id, b_id, c_id = _ids(ds)
    changed = chips.apply_label_edits(ds, "water", use_pbar=False)
    assert changed == [f"{a_id}_1", f"{b_id}_1", f"{a_id}_2"]
    e1, e2, e3, e4 = (edited[k] for k in ("e1", "e2", "e3", "e4"))
    # A, 2019: the untargeted edits, the later one (e1) winning
    a1 = _label(ds, f"{a_id}_1")
    expect = np.zeros((1, 16, 16), dtype="uint8")
    expect[:, :, :8] = 1
    np.testing.assert_array_equal(_file_array(ds, a1["label_path"]), expect)
    assert a1["label_path"] == f"labels/water/final/{a_id}_1.tif"
    assert json.loads(a1["edit_ids"]) == [e4, e1]
    assert (a1["method"], a1["status"], a1["reviewer"]) == ("automated_edited", "corrected", "alice")
    assert a1["agreement"] == pytest.approx(0.5)
    assert a1["reviewed_sha256"] == _hash.array_sha256(expect)
    assert json.loads(a1["class_counts"]) == {"0": 128, "1": 128}
    # A, 2020: also the label's own edit (e2)
    a2 = _label(ds, f"{a_id}_2")
    expect[:, :8, :8] = 0
    np.testing.assert_array_equal(_file_array(ds, a2["label_path"]), expect)
    assert json.loads(a2["edit_ids"]) == [e4, e1, e2]
    assert a2["reviewer"] == "alice, bob"
    assert a2["agreement"] == pytest.approx(0.75)
    # B, 2019: blanked out with the ignore value by the period edit
    b1 = _label(ds, f"{b_id}_1")
    assert (_file_array(ds, b1["label_path"]) == 255).all()
    assert json.loads(b1["edit_ids"]) == [e3]
    assert b1["label_valid_frac"] == 0.0 and json.loads(b1["class_counts"]) == {}
    assert b1["agreement"] == pytest.approx(0.0)
    # B 2020 and C are untouched; the automated files are never changed
    for lid in (f"{b_id}_2", f"{c_id}_1", f"{c_id}_2"):
        row = _label(ds, lid)
        assert row["status"] == "unchecked" and row["label_path"] == row["auto_label_path"]
    assert (_file_array(ds, a1["auto_label_path"]) == 0).all()
    assert _issues(ds, "stale_review", check_content=True) == []
    assert chips.validate_chip_dataset(ds, check_content=True).empty
    # running again changes nothing
    log_len = len(ds.review_log("water"))
    assert chips.apply_label_edits(ds, "water", use_pbar=False) == []
    assert len(ds.review_log("water")) == log_len
    # without its edit, B 2019 goes back to its automated label
    _sql(ds, "DELETE FROM label_edits WHERE edit_id = ?", [e3])
    assert chips.apply_label_edits(ds, "water", use_pbar=False) == [f"{b_id}_1"]
    b1 = _label(ds, f"{b_id}_1")
    assert b1["label_path"] == b1["auto_label_path"] and pd.isna(b1["edit_ids"])
    assert (b1["method"], b1["status"]) == ("automated", "unchecked")
    assert os.path.isfile(ds.resolve(f"labels/water/final/{b_id}_1.tif"))


def test_apply_label_edits_in_parallel_matches_serial(ds, edited, tmp_path):
    del edited
    changed = chips.apply_label_edits(ds, "water", n_jobs=2, use_pbar=False)
    assert len(changed) == 3
    a1 = _label(ds, f"{_ids(ds)[0]}_1")
    assert a1["agreement"] == pytest.approx(0.5) and a1["status"] == "corrected"


def test_ignore_value_edit_on_part_of_a_label(ds):
    c_id = _ids(ds)[2]
    cx, cy = X0 + 320, Y0 - 170
    _add_edit(ds, _top_left_quarter(cx, cy), 255, label_id=f"{c_id}_2")
    assert chips.apply_label_edits(ds, "water", label_ids=[f"{c_id}_2"], use_pbar=False) == [
        f"{c_id}_2"]
    row = _label(ds, f"{c_id}_2")
    arr = _file_array(ds, row["label_path"])
    assert (arr[0, :8, :8] == 255).all() and (arr[0, 8:, :] == 1).all()
    assert row["label_valid_frac"] == pytest.approx(0.75)
    assert json.loads(row["class_counts"]) == {"1": 192}
    assert row["agreement"] == pytest.approx(0.75)


def test_apply_label_edits_edit_masks(ds, tmp_path):
    """Edits of a masked value change only the pixels where the input band has an allowed value."""
    a_id, b_id, _ = _ids(ds)
    data = np.ones((2, 48, 48), dtype="uint16")
    data[0, 8:, :] = 2  # B04: 1 in the top 8 rows, 2 below
    path = str(write_raster(tmp_path / "s2.tif", data, nodata=0, crs=CODE, origin=(X0, Y0),
                            pixel_size=10.0, dtype="uint16"))
    chips.assign_input_sources(ds, "s2", [path], dates={path: "2019-07-01"})
    chips.extract_input_chips(ds, "s2", chip_ids=[a_id], use_pbar=False)
    lid = f"{a_id}_1"
    e1 = _add_edit(ds, _left_half(X0, Y0), 1, label_id=lid, created="2026-01-01T00:00:01")
    e2 = _add_edit(ds, _left_half(X0, Y0), 255, label_id=lid, created="2026-01-01T00:00:02")
    with pytest.raises(rsgispy.RSGISPyException, match="no band 'B03'"):
        chips.apply_label_edits(ds, "water", edit_masks={1: ("s2", "B03", [1])}, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="unknown input"):
        chips.apply_label_edits(ds, "water", edit_masks={1: ("s1", "VV", [1])}, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="not a class value"):
        chips.apply_label_edits(ds, "water", edit_masks={9: ("s2", "B04", [1])}, use_pbar=False)
    masks = {1: ("s2", "B04", [1]), 255: ("s2", "B04", 3)}
    assert chips.apply_label_edits(ds, "water", label_ids=[lid], edit_masks=masks,
                                   use_pbar=False) == [lid]
    row = _label(ds, lid)
    expect = np.zeros((1, 16, 16), dtype="uint8")
    expect[:, :8, :8] = 1  # class 1 only where B04 is 1; the 255 edit changes nothing
    np.testing.assert_array_equal(_file_array(ds, row["label_path"]), expect)
    assert json.loads(row["edit_ids"]) == [e1]
    del e2
    # without the masks the edits cover the whole left half
    assert chips.apply_label_edits(ds, "water", label_ids=[lid], use_pbar=False) == [lid]
    assert (_file_array(ds, _label(ds, lid)["label_path"])[0, :, :8] == 255).all()
    # every chip with an edit needs the input
    _add_edit(ds, (X0 + 160, Y0 - 160, X0 + 320, Y0), 1, label_id=f"{b_id}_1")
    _sql(ds, "DELETE FROM chip_inputs WHERE chip_id = ?", [b_id])
    with pytest.raises(rsgispy.RSGISPyException, match="no input to mask"):
        chips.apply_label_edits(ds, "water", edit_masks=masks, use_pbar=False)


def test_apply_label_edits_refusals_and_skips(ds):
    a_id, b_id, c_id = _ids(ds)
    bad = _add_edit(ds, _left_half(X0, Y0), 7, label_id=f"{a_id}_1")
    with pytest.raises(rsgispy.RSGISPyException, match=f"edit {bad} value 7"):
        chips.apply_label_edits(ds, "water", use_pbar=False)
    _sql(ds, "DELETE FROM label_edits")
    with pytest.raises(rsgispy.RSGISPyException, match="pixel targets"):
        chips.apply_label_edits(ds, "water_cls", use_pbar=False)
    # a rejected label is left as it is
    chips.set_review_status(ds, "water", f"{c_id}_1", "rejected")
    _add_edit(ds, (X0 + 320, Y0 - 330, X0 + 480, Y0 - 170), 0, label_id=f"{c_id}_1")
    with pytest.warns(UserWarning, match="rejected"):
        assert chips.apply_label_edits(ds, "water", use_pbar=False) == []
    # so is a label corrected by hand
    rel = f"labels/water/final/{b_id}_1.tif"
    os.makedirs(os.path.dirname(ds.resolve(rel)), exist_ok=True)
    arr = _file_array(ds, _label(ds, f"{b_id}_1")["label_path"])
    arr[:, 0, 0] = 1
    write_raster(ds.resolve(rel), arr, nodata=255, crs=CODE, origin=(X0 + 160, Y0),
                 pixel_size=10.0, dtype="uint8")
    _sql(ds, f"UPDATE {_schema.target_layer('water')} SET label_path = ? WHERE label_id = ?",
         [rel, f"{b_id}_1"])
    chips.set_review_status(ds, "water", f"{b_id}_1", "corrected")
    _add_edit(ds, (X0 + 160, Y0 - 160, X0 + 320, Y0), 1, label_id=f"{b_id}_1")
    with pytest.warns(UserWarning) as record:
        assert chips.apply_label_edits(ds, "water", use_pbar=False) == []
    messages = " ".join(str(w.message) for w in record)
    assert "corrected by hand" in messages and "rejected" in messages
    assert _file_array(ds, rel)[0, 0, 1] == 0


def test_calc_label_agreement(ds, edited):
    del edited
    a_id, b_id, _ = _ids(ds)
    chips.apply_label_edits(ds, "water", use_pbar=False)
    _sql(ds, f"UPDATE {_schema.target_layer('water')} SET agreement = NULL")
    agr = chips.calc_label_agreement(ds, "water").set_index("label_id")
    assert agr.loc[f"{a_id}_1", "agreement"] == pytest.approx(0.5)
    assert agr.loc[f"{a_id}_2", "agreement"] == pytest.approx(0.75)
    assert agr.loc[f"{b_id}_1", "agreement"] == pytest.approx(0.0)
    assert agr.loc[f"{b_id}_1", "n_pxls"] == 256
    assert agr.loc[f"{b_id}_2", "agreement"] == pytest.approx(1.0)
    assert _label(ds, f"{a_id}_2")["agreement"] == pytest.approx(0.75)  # written back
    # chip targets: 1 when the value is the automated one
    chips.extract_auto_labels(ds, "water_cls", "y2020", use_pbar=False)
    lid = f"{a_id}_1"
    _sql(ds, f"UPDATE {_schema.target_layer('water_cls')} SET value = 1 WHERE label_id = ?", [lid])
    cls = chips.calc_label_agreement(ds, "water_cls").set_index("label_id")["agreement"]
    assert cls[lid] == 0.0 and cls.drop(lid).eq(1.0).all()


# ---------------------------------------------------------------------------
# Summaries, samples and accuracy
# ---------------------------------------------------------------------------


def test_review_summary_counts(ds, edited):
    del edited
    chips.apply_label_edits(ds, "water", use_pbar=False)
    a_id, b_id, c_id = _ids(ds)
    chips.set_review_status(ds, "water", [f"{b_id}_2", f"{c_id}_1"], "confirmed")
    chips.set_review_status(ds, "water", f"{c_id}_2", "uncertain")
    out = chips.review_summary(ds, "water").set_index("split")
    assert list(out.loc["train", ["unchecked", "confirmed", "corrected", "uncertain", "rejected"]]) \
        == [0, 1, 3, 0, 0]
    assert list(out.loc["test", ["confirmed", "uncertain", "n_labels", "n_reviewed", "n_accepted"]]) \
        == [1, 1, 2, 2, 1]
    assert out.loc["train", "n_accepted"] == 4
    assert out.loc["train", "auto_accuracy"] == pytest.approx(0.25)
    assert out.loc["test", "auto_accuracy"] == pytest.approx(1.0)
    # inactive chips are left out; by=() gives one row per target
    _sql(ds, "UPDATE chips SET active = 0 WHERE chip_id = ?", [c_id])
    total = chips.review_summary(ds, by=())
    assert list(total["target"]) == ["water"]
    assert total.iloc[0]["n_labels"] == 4
    by_method = chips.review_summary(ds, "water", by=["split", "method"])
    assert set(by_method["method"]) == {"automated", "automated_edited"}
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown column"):
        chips.review_summary(ds, "water", by="nope")


def test_proportional_allocation():
    assert _proportional_alloc([6, 2], 4) == [3, 1]
    assert _proportional_alloc([5, 3, 2], 5) == [3, 1, 1]
    assert _proportional_alloc([1, 1], 5) == [1, 1]
    assert sum(_proportional_alloc([7, 5, 3, 1], 9)) == 9


def test_select_review_sample(tmp_path):
    out = chips.create_chip_dataset(str(tmp_path / "ds"), _spec(tmp_path))
    rows = [box_row(CODE, X0 + 160 * i, Y0 - 160 * j, stratum="a" if i < 2 else "b")
            for j in range(3) for i in range(3)]
    chips.add_chips(out, pd.DataFrame(rows))
    chips.extract_auto_labels(out, "water", "y2020", use_pbar=False)
    first = chips.select_review_sample(out, "water", 4, rnd_seed=7)
    assert len(first) == 4 and first == chips.select_review_sample(out, "water", 4, rnd_seed=7)
    order = list(out.target("water")["label_id"])
    assert first == sorted(first, key=order.index)
    strat = chips.select_review_sample(out, "water", 3, strata_col="stratum", rnd_seed=1,
                                       priority=1)
    strata = out.chips().set_index("chip_id")["stratum"]
    picked = [strata[lid.rsplit("_", 1)[0]] for lid in strat]
    assert sorted(picked) == ["a", "a", "b"]  # 6 and 3 labels: 2 and 1
    prio = out.target("water").set_index("label_id")["priority"]
    assert set(prio[prio == 1].index) == set(strat)
    # statuses filter: none are confirmed yet
    with pytest.warns(UserWarning, match="no labels"):
        assert chips.select_review_sample(out, "water", 2, statuses="confirmed") == []
    assert len(chips.select_review_sample(out, "water", 50, statuses="all")) == 9


def test_estimate_accuracy_matches_hand_calculation(tmp_path):
    out = chips.create_chip_dataset(str(tmp_path / "ds"), _spec(tmp_path))
    probs = [0.5, 0.25, 0.5, 1.0, 0.2, 0.1]
    rows = [box_row(CODE, X0 + 160 * (k % 3), Y0 - 160 * (k // 3), incl_prob=p)
            for k, p in enumerate(probs)]
    chips.add_chips(out, pd.DataFrame(rows))
    chips.extract_auto_labels(out, "water_cls", "y2020", use_pbar=False)
    lab = list(out.target("water_cls")["label_id"])
    chips.set_review_status(out, "water_cls", [lab[0], lab[1], lab[5]], "confirmed")
    layer = _schema.target_layer("water_cls")
    _sql(out, f"UPDATE {layer} SET value = 1 - auto_value WHERE label_id = ?", [lab[2]])
    chips.set_review_status(out, "water_cls", lab[2], "corrected")
    chips.set_review_status(out, "water_cls", lab[3], "rejected")
    chips.set_review_status(out, "water_cls", lab[4], "uncertain")
    est = chips.estimate_auto_label_accuracy(out, "water_cls")
    # by hand: weights 2, 4, 2, 1, 10 (the uncertain label is left out); correct 1, 1, 0, 0, 1
    w_sum, p_hat = 19.0, 16.0 / 19.0
    var = 5 / 4 * (4 * 9 + 16 * 9 + 4 * 256 + 1 * 256 + 100 * 9) / 19.0**4
    n_eff = 19.0**2 / 125.0
    denom = 1 + Z95**2 / n_eff
    centre = (p_hat + Z95**2 / (2 * n_eff)) / denom
    half = Z95 / denom * math.sqrt(p_hat * (1 - p_hat) / n_eff + Z95**2 / (4 * n_eff**2))
    assert est["n_labels"] == 5 and est["n_confirmed"] == 3
    assert (est["n_corrected"], est["n_rejected"]) == (1, 1)
    assert est["accuracy"] == pytest.approx(p_hat)
    assert est["accuracy_se"] == pytest.approx(math.sqrt(var))
    assert est["n_eff"] == pytest.approx(n_eff)
    assert est["accuracy_ci"] == pytest.approx((centre - half, centre + half))
    assert w_sum == pytest.approx(sum(1 / p for i, p in enumerate(probs) if i != 4))
    # a subset, at another level
    sub = chips.estimate_auto_label_accuracy(out, "water_cls", label_ids=lab[:2], conf_level=0.9)
    assert sub["accuracy"] == 1.0 and sub["conf_level"] == 0.9
    with pytest.raises(rsgispy.RSGISPyException, match="no reviewed automated labels"):
        chips.estimate_auto_label_accuracy(out, "water_cls", label_ids=[lab[4]])


def test_estimate_pixel_agreement(ds, edited):
    del edited
    chips.apply_label_edits(ds, "water", use_pbar=False)
    _, b_id, c_id = _ids(ds)
    chips.set_review_status(ds, "water", [f"{b_id}_2", f"{c_id}_1", f"{c_id}_2"], "confirmed")
    est = chips.estimate_auto_label_accuracy(ds, "water")
    agrs = np.array([0.5, 0.75, 0.0, 1.0, 1.0, 1.0])
    assert est["accuracy"] == pytest.approx(0.5) and est["n_labels"] == 6
    assert est["pixel_agreement"] == pytest.approx(agrs.mean())
    assert est["pixel_agreement_se"] == pytest.approx(agrs.std(ddof=1) / math.sqrt(6))
    lo, hi = est["pixel_agreement_ci"]
    assert lo == pytest.approx(agrs.mean() - Z95 * agrs.std(ddof=1) / math.sqrt(6))
    assert hi == pytest.approx(min(1.0, agrs.mean() + Z95 * agrs.std(ddof=1) / math.sqrt(6)))
    assert statistics.NormalDist().inv_cdf(0.975) == pytest.approx(Z95)


# ---------------------------------------------------------------------------
# Viewing and QGIS styles
# ---------------------------------------------------------------------------


def test_build_review_vrts(ds, edited, tmp_path):
    del edited
    chips.apply_label_edits(ds, "water", use_pbar=False)
    a_id = _ids(ds)[0]
    # a chip in another UTM zone, with a label imported from its own raster
    other = "EPSG:32631"
    chips.add_chips(ds, pd.DataFrame([box_row(other, 500000.0, 5800000.0)]))
    o_id = [c for c in _ids(ds) if c.startswith("32631")][0]
    lab = write_raster(tmp_path / "other.tif", np.ones((16, 16), dtype="uint8"), nodata=255,
                       crs=other, origin=(500000.0, 5800000.0), pixel_size=10.0, dtype="uint8")
    chips.import_labels(ds, "water", {o_id: str(lab)}, valid_start="2019-01-01",
                        valid_end="2019-12-31")
    out_dir = os.path.join(ds.dataset_dir, "review")
    vrts = chips.build_review_vrts(ds, out_dir, target="water", valid_on="2019-03-01")
    assert [os.path.basename(v) for v in vrts] == ["water_2019-03-01_epsg32630.vrt",
                                                   "water_2019-03-01_epsg32631.vrt"]
    with rasterio.open(vrts[0]) as src:
        assert (src.width, src.height) == (48, 33)
        win = src.read(1, window=((0, 16), (0, 16)))
    np.testing.assert_array_equal(win, _file_array(ds, f"labels/water/final/{a_id}_1.tif")[0])
    assert "relativeToVRT=\"1\"" in open(vrts[0], encoding="utf-8").read()
    corrected = chips.build_review_vrts(ds, out_dir, target="water", statuses="corrected")
    with rasterio.open(corrected[0]) as src:
        assert (src.width, src.height) == (32, 16)  # chips A and B only
    with pytest.raises(rsgispy.RSGISPyException, match="chip-level labels"):
        chips.build_review_vrts(ds, out_dir, target="water_cls")


def test_build_review_vrts_inputs(tmp_path):
    out = chips.create_chip_dataset(str(tmp_path / "ds"), _spec(tmp_path))
    chips.add_chips(out, pd.DataFrame([box_row(CODE, X0, Y0), box_row(CODE, X0 + 160, Y0)]))
    ids = list(out.chips()["chip_id"])
    data = np.arange(1, 2 * 48 * 48 + 1, dtype="uint16").reshape(2, 48, 48)
    paths = []
    for year in (2019, 2021):
        paths.append(str(write_raster(tmp_path / f"s2_{year}.tif", data + year, nodata=0, crs=CODE,
                                      origin=(X0, Y0), pixel_size=10.0, dtype="uint16")))
    chips.assign_input_sources(out, "s2", paths, dates={paths[0]: "2019-07-01",
                                                        paths[1]: "2021-07-01"})
    chips.extract_input_chips(out, "s2", chip_ids=[ids[0]], use_pbar=False)
    chips.extract_input_chips(out, "s2", chip_ids=[ids[1]], materialise=False, use_pbar=False)
    with pytest.warns(UserWarning, match="virtual"):
        vrts = chips.build_review_vrts(out, tmp_path / "review", input_name="s2",
                                       valid_on="2021-01-01")
    assert [os.path.basename(v) for v in vrts] == ["s2_2021-01-01_epsg32630.vrt"]
    with rasterio.open(vrts[0]) as src:
        assert src.count == 2 and (src.width, src.height) == (16, 16)
        np.testing.assert_array_equal(src.read(), data[:, :16, :16] + 2021)


def test_write_qgis_styles(ds):
    _sql(ds, "SELECT 1")
    names = chips.write_qgis_styles(ds)
    assert names == ["target_water", "target_water_frac", "target_water_cls", "label_edits"]
    con = sqlite3.connect(ds.index_path)
    try:
        assert con.execute("SELECT data_type FROM gpkg_contents WHERE table_name = 'layer_styles'"
                           ).fetchone() == ("attributes",)
        # a user's own style is kept but is no longer the default
        con.execute("INSERT INTO layer_styles (f_table_name, f_geometry_column, styleName, "
                    "styleQML, useAsDefault) VALUES ('target_water', 'geom', 'mine', '<qgis/>', 1)")
        con.commit()
    finally:
        con.close()
    chips.write_qgis_styles(ds)
    con = sqlite3.connect(ds.index_path)
    try:
        rows = con.execute("SELECT f_table_name, styleName, useAsDefault, styleQML FROM layer_styles "
                           "ORDER BY id").fetchall()
    finally:
        con.close()
    assert [(r[0], r[1], r[2]) for r in rows] == [
        ("target_water", "mine", 0), ("target_water", "rsgispy", 1),
        ("target_water_frac", "rsgispy", 1), ("target_water_cls", "rsgispy", 1),
        ("label_edits", "rsgispy", 1)]
    qml = ET.fromstring(rows[1][3].split("\n", 1)[1])
    assert [c.get("value") for c in qml.find("renderer-v2/categories")] == list(_schema.STATUSES)
    assert qml.find("renderer-v2").get("attr") == "status"
    temporal = qml.find("temporal")
    assert (temporal.get("startField"), temporal.get("endField"), temporal.get("mode")) == (
        "valid_start", "valid_end", "2")
    widgets = {f.get("name"): f.find("editWidget").get("type")
               for f in qml.find("fieldConfiguration")}
    assert widgets == {"status": "ValueMap", "valid_start": "DateTime", "valid_end": "DateTime"}
    assert qml.find("defaults/default").attrib == {"field": "reviewer",
                                                   "expression": "@user_account_name",
                                                   "applyOnUpdate": "1"}
    read_only = {f.get("name") for f in qml.find("editable")}
    assert {"label_id", "reviewed_sha256", "auto_label_path"} <= read_only
    assert "status" not in read_only
    frac_qml = ET.fromstring(rows[2][3].split("\n", 1)[1])
    assert {"status", "valid_start", "value"} <= {f.get("name") for f in frac_qml.find("editable")}
    cls_qml = ET.fromstring(rows[3][3].split("\n", 1)[1])
    value_map = [o.attrib for o in cls_qml.iter("Option") if o.get("type") == "QString"]
    assert {"name": "water (1)", "value": "1", "type": "QString"} in value_map
    # the dataset is still valid and readable by GDAL
    assert chips.validate_chip_dataset(ds).empty
    import pyogrio

    assert "layer_styles" in [lyr[0] for lyr in pyogrio.list_layers(ds.index_path)]


# ---------------------------------------------------------------------------
# Checks and imports
# ---------------------------------------------------------------------------


def test_review_checks(ds):
    a_id, b_id, c_id = _ids(ds)
    layer = _schema.target_layer("water")
    # corrected with the automated label file
    _sql(ds, f"UPDATE {layer} SET status = 'corrected', reviewed_at = 'x', reviewed_sha256 = 'y' "
             "WHERE label_id = ?", [f"{a_id}_1"])
    assert _issues(ds, "corrected_path") == [f"{a_id}_1"]
    # confirmed but different from the automated label
    rel = f"labels/water/final/{b_id}_1.tif"
    os.makedirs(os.path.dirname(ds.resolve(rel)), exist_ok=True)
    write_raster(ds.resolve(rel), np.ones((16, 16), dtype="uint8"), nodata=255, crs=CODE,
                 origin=(X0 + 160, Y0), pixel_size=10.0, dtype="uint8")
    _sql(ds, f"UPDATE {layer} SET label_path = ? WHERE label_id = ?", [rel, f"{b_id}_1"])
    chips.set_review_status(ds, "water", f"{b_id}_1", "confirmed")
    assert _issues(ds, "confirmed_differs") == []
    assert _issues(ds, "confirmed_differs", check_content=True) == [f"{b_id}_1"]
    # derived labels follow their parents
    assert chips.derive_chip_targets(ds, "water_frac") == 6
    assert _issues(ds, "derived_sync") == []
    chips.set_review_status(ds, "water", f"{c_id}_1", "confirmed")
    assert _issues(ds, "derived_sync") == [f"{c_id}_1"]
    chips.derive_chip_targets(ds, "water_frac")
    assert _issues(ds, "derived_sync") == []


def test_imported_reviewed_labels_record_their_hash(ds, tmp_path):
    chips.extract_auto_labels(ds, "water_cls", "y2020", use_pbar=False)
    a_id = _ids(ds)[0]
    _sql(ds, f"DELETE FROM {_schema.target_layer('water_cls')} WHERE chip_id = ?", [a_id])
    n = chips.import_labels(ds, "water_cls", [{"chip_id": a_id, "value": 1, "status": "confirmed",
                                               "reviewer": "field"}],
                            valid_start="2021-01-01", valid_end="2021-12-31")
    assert n == 1
    row = ds.target("water_cls", "chip_id = ?", [a_id]).iloc[0]
    assert row["reviewed_sha256"] == _hash.value_sha256(1, categorical=True)
    assert row["reviewed_at"].endswith("Z") and row["reviewer"] == "field"
    assert _issues(ds, "review_unsynced") == []
