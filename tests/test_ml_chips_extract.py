"""Tests for attaching sources, extracting input chips and labels, and index records."""

import json
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import rasterio

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _schema

from chips_scene import basic_spec, box_row, rng_image
from conftest import write_raster

CODE = "EPSG:32630"
X0, Y0 = 400000.0, 5800320.0
"""Top-left corner of the synthetic scenes (UTM 30N)."""


def _spec(**overrides):
    spec = basic_spec(**overrides)
    spec["inputs"]["s2"]["bands"] = [{"name": "B04"}, {"name": "B08"}]
    return spec


def _add_chips(ds):
    chips.add_chips(ds, pd.DataFrame([
        box_row(CODE, X0, Y0),
        box_row(CODE, X0 + 160, Y0),
        box_row(CODE, X0 + 320, Y0 - 160),
    ]))
    return list(ds.chips()["chip_id"])


@pytest.fixture
def scene(tmp_path):
    """A 10 m two-band scene (48 x 48 px) with one nodata pixel in the first chip."""
    data = rng_image((2, 48, 48), seed=1)
    data[:, 3, 5] = 0
    path = write_raster(tmp_path / "s2_2020.tif", data, nodata=0, crs=CODE, origin=(X0, Y0),
                        pixel_size=10.0, dtype="uint16")
    return str(path), data


@pytest.fixture
def ds(tmp_path):
    out = chips.create_chip_dataset(str(tmp_path / "ds"), _spec())
    _add_chips(out)
    return out


# ---------------------------------------------------------------------------
# assign_input_sources
# ---------------------------------------------------------------------------


def test_assign_mosaic_to_every_chip(ds, scene):
    n = chips.assign_input_sources(ds, "s2", scene[0], dates=("2020-06-01", "2020-06-03"))
    assert n == 3
    rows = ds.inputs("s2")
    assert list(rows["variant"]) == [0, 0, 0]
    assert set(rows["acq_start"]) == {"2020-06-01"} and set(rows["acq_end"]) == {"2020-06-03"}
    assert (rows["path"] == rows["source_path"]).all()
    # a source already attached is not added again
    assert chips.assign_input_sources(ds, "s2", scene[0], dates=("2020-06-01", "2020-06-03")) == 0


def test_assign_scenes_by_footprint_and_variants(ds, tmp_path):
    left = write_raster(tmp_path / "left.tif", rng_image((2, 16, 32), seed=2), nodata=0, crs=CODE,
                        origin=(X0, Y0), pixel_size=10.0, tags={"start_datetime": "2019-07-01T10:00:00Z",
                                                               "end_datetime": "2019-07-01T10:00:00Z"})
    later = write_raster(tmp_path / "later.tif", rng_image((2, 16, 16), seed=3), nodata=0, crs=CODE,
                         origin=(X0, Y0), pixel_size=10.0)
    ids = list(ds.chips()["chip_id"])
    n = chips.assign_input_sources(ds, "s2", [str(later), str(left)],
                                   dates={str(later): "2021-01-05"})
    rows = ds.inputs("s2").sort_values(["chip_id", "variant"])
    # left covers chips 0 and 1, later covers chip 0 only; chip 2 gets nothing
    assert n == 3
    first = rows[rows["chip_id"] == ids[0]]
    assert list(first["acq_start"]) == ["2019-07-01", "2021-01-05"]  # variants in date order
    assert list(first["variant"]) == [0, 1]
    assert set(rows["chip_id"]) == {ids[0], ids[1]}
    # dates from tags, the dict, or nothing: an error
    with pytest.raises(rsgispy.RSGISPyException, match="No acquisition dates"):
        chips.assign_input_sources(ds, "s2", str(later), chip_ids=[ids[0]])


def test_assign_callable_and_match_target(ds, scene):
    ids = list(ds.chips()["chip_id"])

    def per_chip(chip):
        return [{"path": scene[0], "acq_start": f"{y}-07-01", "acq_end": f"{y}-07-31",
                 "source_id": f"S2_{y}"} for y in (2018, 2019, 2020)]

    _insert_label(ds, ids[0], 1, "2019-01-01", "2019-12-31")
    n = chips.assign_input_sources(ds, "s2", per_chip, match_target="water")
    rows = ds.inputs("s2")
    assert n == 1
    assert rows.iloc[0]["acq_start"] == "2019-07-01" and rows.iloc[0]["source_id"] == "S2_2019"
    assert rows.iloc[0]["chip_id"] == ids[0]


def _insert_label(ds, chip_id, k, vs, ve, target="water", **extra):
    from rsgispy.ml.chips import _gpkg

    geom = ds.chips().set_index("chip_id").geometry[chip_id]
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "automated", "status": "confirmed", "weight": 1.0}
    row.update(extra)
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.target_layer(target), [row], geoms=[geom])


# ---------------------------------------------------------------------------
# extract_input_chips
# ---------------------------------------------------------------------------


def test_virtual_and_materialised_reads_are_equal(ds, scene):
    path, data = scene
    chips.assign_input_sources(ds, "s2", path, dates="2020-06-01")
    ids = list(ds.chips()["chip_id"])
    virt = chips.extract_input_chips(ds, "s2", materialise=False, use_pbar=False)
    assert len(virt) == 3 and (virt["path"] == path).all()
    before = {cid: chips.read_chip(ds, cid, apply_scale=False) for cid in ids}
    mat = chips.extract_input_chips(ds, "s2", use_pbar=False)
    rows = ds.inputs("s2").set_index("chip_id")
    for cid in ids:
        assert rows.loc[cid, "path"] == f"inputs/s2/{cid}_s0_v0.tif"
        assert os.path.isfile(ds.resolve(rows.loc[cid, "path"]))
        after = chips.read_chip(ds, cid, apply_scale=False)
        np.testing.assert_array_equal(before[cid]["inputs"]["s2"], after["inputs"]["s2"])
        np.testing.assert_array_equal(before[cid]["valid"]["s2"], after["valid"]["s2"])
        assert after["inputs"]["s2"].dtype == np.uint16
    assert list(virt["data_sha256"]) == list(mat["data_sha256"])
    assert list(virt["valid_frac"]) == list(mat["valid_frac"])
    # the chip is the source window, unchanged
    first = chips.read_chip(ds, ids[0], apply_scale=False)
    np.testing.assert_array_equal(first["inputs"]["s2"], data[:, 0:16, 0:16])
    assert rows.loc[ids[0], "valid_frac"] == pytest.approx(255 / 256)
    assert rows.loc[ids[0], "resampled"] == 0
    assert rows.loc[ids[0], "data_sha256"] == chips.array_sha256(data[:, 0:16, 0:16])
    # the chip file carries its identity
    with rasterio.open(ds.resolve(rows.loc[ids[0], "path"])) as src:
        tags = src.tags()
        assert tags["RSGISPY_CHIP_ID"] == ids[0] and tags["RSGISPY_INPUT"] == "s2"
        assert tags["RSGISPY_STEP"] == "0" and tags["RSGISPY_VARIANT"] == "0"
        assert src.descriptions == ("B04", "B08")
    # chips.valid_frac: s2 is the only required input
    chip_fracs = ds.chips().set_index("chip_id")["valid_frac"]
    assert chip_fracs[ids[0]] == pytest.approx(255 / 256)
    # nothing left to do
    assert len(chips.extract_input_chips(ds, "s2", use_pbar=False)) == 0
    assert len(chips.extract_input_chips(ds, "s2", overwrite=True, use_pbar=False)) == 3


def test_warped_source_reads_the_same_virtual_and_materialised(ds, tmp_path):
    # a source in UTM zone 31N must be warped onto the zone 30 chips
    import pyproj

    trans = pyproj.Transformer.from_crs(CODE, "EPSG:32631", always_xy=True)
    x31, y31 = trans.transform(X0 - 200, Y0 + 200)
    data = rng_image((2, 120, 120), seed=4)
    src = write_raster(tmp_path / "z31.tif", data, nodata=0, crs="EPSG:32631",
                       origin=(round(x31, -1) - 400, round(y31, -1) + 400), pixel_size=10.0)
    chips.assign_input_sources(ds, "s2", str(src), dates="2020-06-01")
    ids = list(ds.chips()["chip_id"])
    virt = {cid: chips.read_chip(ds, cid, apply_scale=False) for cid in ids}
    recs = chips.extract_input_chips(ds, "s2", use_pbar=False)
    assert set(recs["resampled"]) == {1}
    for cid in ids:
        mat = chips.read_chip(ds, cid, apply_scale=False)
        np.testing.assert_array_equal(virt[cid]["inputs"]["s2"], mat["inputs"]["s2"])
        assert mat["inputs"]["s2"].shape == (2, 16, 16)


def test_inputs_at_10m_and_20m(tmp_path):
    spec = _spec()
    spec["inputs"]["swir"] = {"bands": ["B11", "B12"], "res": 20.0, "dtype": "uint16", "nodata": 0,
                              "resampling": "average", "required": False}
    spec["inputs"]["swir20"] = {"bands": ["B11", "B12"], "res": 20.0, "dtype": "uint16", "nodata": 0,
                                "required": False}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    ids = _add_chips(ds)
    ten = rng_image((2, 48, 48), seed=5, low=100, high=200)
    twenty = rng_image((2, 24, 24), seed=6)
    p10 = write_raster(tmp_path / "swir10.tif", ten, nodata=0, crs=CODE, origin=(X0, Y0), pixel_size=10.0)
    p20 = write_raster(tmp_path / "swir20.tif", twenty, nodata=0, crs=CODE, origin=(X0, Y0), pixel_size=20.0)
    chips.assign_input_sources(ds, "swir", str(p10), dates="2020-06-01")
    chips.assign_input_sources(ds, "swir20", str(p20), dates="2020-06-01")
    recs = chips.extract_input_chips(ds, use_pbar=False)
    rows = recs.set_index(["chip_id", "input"])
    assert rows.loc[(ids[0], "swir20"), "resampled"] == 0
    assert rows.loc[(ids[0], "swir"), "resampled"] == 1
    chip = chips.read_chip(ds, ids[1], inputs=["swir", "swir20"], apply_scale=False)
    assert chip["inputs"]["swir"].shape == (2, 8, 8)
    np.testing.assert_array_equal(chip["inputs"]["swir20"], twenty[:, 0:8, 8:16])
    means = ten[:, 0:16, 16:32].reshape(2, 8, 2, 8, 2).mean(axis=(2, 4))
    assert np.abs(chip["inputs"]["swir"].astype(float) - means).max() <= 1.0
    with rasterio.open(ds.resolve(f"inputs/swir/{ids[1]}_s0_v0.tif")) as src:
        assert src.res == (20.0, 20.0) and (src.width, src.height) == (8, 8)


def test_quality_mask_and_scale(tmp_path):
    spec = _spec()
    spec["inputs"]["s2"] = {
        "bands": [{"name": "B04", "scale": 0.0001, "offset": -0.1}, {"name": "SCL"}],
        "dtype": "uint16", "nodata": 0,
        "mask": {"band": "SCL", "invalid_values": [1], "cloud_values": [9]},
    }
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    ids = _add_chips(ds)
    data = rng_image((2, 48, 48), seed=7, low=1000, high=2000)
    data[1] = 4
    data[1, 0:4, 0:16] = 9   # cloud: 64 pixels, still valid
    data[1, 4:6, 0:16] = 1   # invalid quality: 32 pixels
    data[0, 15, 15] = 0      # nodata: 1 pixel
    path = write_raster(tmp_path / "q.tif", data, nodata=0, crs=CODE, origin=(X0, Y0), pixel_size=10.0)
    chips.assign_input_sources(ds, "s2", str(path), dates="2020-06-01")
    recs = chips.extract_input_chips(ds, "s2", chip_ids=[ids[0]], use_pbar=False).iloc[0]
    assert recs["valid_frac"] == pytest.approx((256 - 32 - 1) / 256)
    assert recs["cloud_frac"] == pytest.approx(64 / 256)
    raw = chips.read_chip(ds, ids[0], apply_scale=False)
    assert raw["inputs"]["s2"].shape == (1, 16, 16)  # the quality band is not returned
    assert raw["valid"]["s2"].sum() == 256 - 33
    scaled = chips.read_chip(ds, ids[0])["inputs"]["s2"]
    assert scaled.dtype == np.float32
    expect = data[0, 0:16, 0:16] * 0.0001 - 0.1
    ok = raw["valid"]["s2"]
    np.testing.assert_allclose(scaled[0][ok], expect[ok], rtol=1e-6)
    assert np.isnan(scaled[0][~ok]).all()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def _class_image(tmp_path):
    vals = np.zeros((48, 48), dtype="uint8")
    vals[0:8, 0:16] = 1
    vals[8:10, 0:16] = 2      # e.g. cloud in the source product: maps to nodata
    vals[0:16, 16:32] = 1
    return str(write_raster(tmp_path / "water_map.tif", vals, nodata=0, crs=CODE, origin=(X0, Y0),
                            pixel_size=10.0)), vals


def _label_spec(tmp_path, cls_path):
    spec = _spec()
    spec["targets"]["water"]["auto_sources"] = {
        "jrc": {"uri": cls_path, "valid_start": "2020-01-01", "valid_end": "2020-12-31",
                "class_map": {"1": 1, "2": None, "*": 0}},
    }
    return spec


def test_extract_auto_labels(tmp_path):
    cls_path, vals = _class_image(tmp_path)
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), _label_spec(tmp_path, cls_path))
    ids = _add_chips(ds)
    # chip 2 already has a label whose period overlaps the source's: it is skipped
    chips.import_labels(ds, "water", {ids[2]: cls_path}, valid_start="2020-06-01",
                        valid_end="2020-06-30")
    with pytest.warns(UserWarning, match="overlaps"):
        chips.extract_auto_labels(ds, "water", "jrc", chip_ids=[ids[2]], use_pbar=False)
    assert len(ds.target("water")) == 1
    recs = chips.extract_auto_labels(ds, "water", "jrc", chip_ids=ids[:2], use_pbar=False)
    assert list(recs["op"]) == ["insert"] * 2
    labels = ds.target("water").set_index("chip_id")
    lab = labels.loc[ids[0]]
    assert lab["label_id"] == f"{ids[0]}_1"
    assert (lab["valid_start"], lab["valid_end"]) == ("2020-01-01", "2020-12-31")
    assert lab["method"] == "automated" and lab["status"] == "unchecked" and lab["auto_source"] == "jrc"
    assert lab["label_path"] == lab["auto_label_path"] == f"labels/water/auto/{ids[0]}_1.tif"
    expect = np.where(vals == 1, 1, np.where(vals == 2, 255, 0))[0:16, 0:16]
    with rasterio.open(ds.resolve(lab["label_path"])) as src:
        arr = src.read(1)
        assert src.dtypes[0] == "uint8" and src.nodata == 255
        assert src.colormap(1)[1][:3] == (31, 120, 180)
        assert src.tags()["RSGISPY_LABEL_ID"] == f"{ids[0]}_1"
        assert src.tags()["RSGISPY_TARGET"] == "water"
    np.testing.assert_array_equal(arr, expect)
    assert lab["label_valid_frac"] == pytest.approx(224 / 256)
    assert json.loads(lab["class_counts"]) == {"0": 96, "1": 128}
    # a second run adds nothing; overwrite extracts again in place, keeping the period
    assert len(chips.extract_auto_labels(ds, "water", "jrc", chip_ids=ids[:2], use_pbar=False)) == 0
    from rsgispy.ml.chips import _gpkg

    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute('UPDATE "target_water" SET valid_start = ? WHERE label_id = ?',
                    ("2019-01-01", f"{ids[0]}_1"))
    again = chips.extract_auto_labels(ds, "water", "jrc", chip_ids=ids[:2], overwrite=True,
                                      use_pbar=False)
    assert set(again["op"]) == {"update"} and len(ds.target("water")) == 3
    assert ds.target("water").set_index("label_id").loc[f"{ids[0]}_1", "valid_start"] == "2019-01-01"


def test_auto_labels_need_a_period(tmp_path):
    cls_path, _ = _class_image(tmp_path)
    spec = _label_spec(tmp_path, cls_path)
    del spec["targets"]["water"]["auto_sources"]["jrc"]["valid_start"]
    del spec["targets"]["water"]["auto_sources"]["jrc"]["valid_end"]
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    _add_chips(ds)
    with pytest.raises(rsgispy.RSGISPyException, match="validity period"):
        chips.extract_auto_labels(ds, "water", "jrc", use_pbar=False)
    recs = chips.extract_auto_labels(ds, "water", "jrc", valid_start="2016-01-01",
                                     valid_end="2016-12-31", use_pbar=False)
    assert set(recs["valid_start"]) == {"2016-01-01"}


def test_chip_target_from_auto_source(tmp_path):
    cls_path, _ = _class_image(tmp_path)
    spec = _spec()
    spec["targets"] = {"water_cls": {
        "task": "chip_classification", "classes": [{"value": 0, "name": "dry"}, {"value": 1, "name": "wet"}],
        "nodata": 255, "auto_sources": {"jrc": {"uri": cls_path, "valid_start": "2020-01-01",
                                                "valid_end": "2020-12-31",
                                                "class_map": {"1": 1, "2": None, "*": 0}}}}}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    ids = _add_chips(ds)
    chips.extract_auto_labels(ds, "water_cls", "jrc", use_pbar=False)
    labels = ds.target("water_cls").set_index("chip_id")
    # chip 0: 128 wet, 96 dry (32 nodata) -> wet; chip 1: all wet; chip 2: all dry
    assert list(labels.loc[ids, "value"]) == [1.0, 1.0, 0.0]
    assert list(labels.loc[ids, "auto_value"]) == [1.0, 1.0, 0.0]


def test_import_labels(ds, tmp_path):
    ids = list(ds.chips()["chip_id"])
    lab = np.zeros((48, 48), dtype="uint8")
    lab[0:4] = 1
    big = write_raster(tmp_path / "digitised.tif", lab, nodata=255, crs=CODE, origin=(X0, Y0),
                       pixel_size=10.0)
    n = chips.import_labels(ds, "water", pd.DataFrame({"chip_id": ids[:2], "path": [str(big)] * 2}),
                            valid_start="2021-03-14", valid_end="2021-03-14")
    assert n == 2
    labels = ds.target("water").set_index("chip_id")
    assert labels.loc[ids[0], "label_path"] == f"labels/water/final/{ids[0]}_1.tif"
    assert pd.isna(labels.loc[ids[0], "auto_label_path"])
    assert labels.loc[ids[0], "method"] == "manual"
    assert json.loads(labels.loc[ids[0], "class_counts"]) == {"0": 192, "1": 64}
    # overlapping periods are refused before anything is written
    with pytest.raises(rsgispy.RSGISPyException, match="overlaps"):
        chips.import_labels(ds, "water", {ids[0]: str(big)}, valid_start="2021-01-01",
                            valid_end="2021-12-31")
    assert len(ds.target("water")) == 2
    # the next label of a chip gets the next number
    chips.import_labels(ds, "water", {ids[0]: str(big)}, valid_start="2022-01-01",
                        valid_end="2022-12-31", status="confirmed")
    again = ds.target("water", where="chip_id = ?", params=[ids[0]])
    assert sorted(again["label_id"]) == [f"{ids[0]}_1", f"{ids[0]}_2"]
    assert set(again["status"]) == {"unchecked", "confirmed"}


def test_import_chip_labels(tmp_path):
    spec = _spec()
    spec["targets"] = {
        "kind": {"task": "chip_multilabel", "classes": [{"value": 1, "name": "a"}, {"value": 2, "name": "b"},
                                                        {"value": 3, "name": "c"}]},
        "height": {"task": "chip_regression", "n_outputs": 2},
    }
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    ids = _add_chips(ds)
    chips.import_labels(ds, "kind", [{"chip_id": ids[0], "values": [3, 1]}],
                        valid_start="2020-01-01", valid_end="2020-12-31")
    assert json.loads(ds.target("kind").iloc[0]["values"]) == [1, 3]
    with pytest.raises(rsgispy.RSGISPyException, match="not a class"):
        chips.import_labels(ds, "kind", [{"chip_id": ids[1], "values": [4]}],
                            valid_start="2020-01-01", valid_end="2020-12-31")
    chips.import_labels(ds, "height", {ids[0]: [12.5, 3.0]}, valid_start="2020-01-01",
                        valid_end="2020-12-31", method="automated")
    row = ds.target("height").iloc[0]
    assert json.loads(row["values"]) == [12.5, 3.0] and json.loads(row["auto_values"]) == [12.5, 3.0]


def test_derive_chip_targets(tmp_path):
    cls_path, vals = _class_image(tmp_path)
    spec = _label_spec(tmp_path, cls_path)
    spec["targets"]["water_frac"] = {"task": "chip_regression",
                                     "derived_from": {"target": "water", "method": "class_fraction",
                                                      "class": 1}}
    spec["targets"]["water_major"] = {"task": "chip_classification",
                                      "derived_from": {"target": "water", "method": "majority"}}
    spec["targets"]["water_present"] = {"task": "chip_multilabel",
                                        "derived_from": {"target": "water", "method": "presence",
                                                         "threshold": 0.6}}
    spec["targets"]["water_fracs"] = {"task": "chip_regression", "n_outputs": 2,
                                      "derived_from": {"target": "water", "method": "class_fractions"}}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    ids = _add_chips(ds)
    chips.extract_auto_labels(ds, "water", "jrc", use_pbar=False)
    for name in ("water_frac", "water_major", "water_present", "water_fracs"):
        assert chips.derive_chip_targets(ds, name) == 3
    frac = ds.target("water_frac").set_index("label_id")
    first = f"{ids[0]}_1"
    assert frac.loc[first, "value"] == pytest.approx(128 / 224)
    assert frac.loc[first, "auto_value"] == pytest.approx(128 / 224)
    assert frac.loc[first, "method"] == "derived"
    assert frac.loc[first, "valid_start"] == "2020-01-01"
    assert ds.target("water_major").set_index("label_id").loc[first, "value"] == 1.0
    present = ds.target("water_present").set_index("label_id")["values"].map(json.loads)
    assert present[first] == [] and present[f"{ids[1]}_1"] == [1]
    fracs = json.loads(ds.target("water_fracs").set_index("label_id").loc[first, "values"])
    assert fracs == pytest.approx([96 / 224, 128 / 224])
    # the derived label follows its parent's status and period
    from rsgispy.ml.chips import _gpkg

    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute('UPDATE "target_water" SET status = ?, valid_end = ? WHERE label_id = ?',
                    ("confirmed", "2020-06-30", first))
    chips.derive_chip_targets(ds, "water_frac", label_ids=[first])
    row = ds.target("water_frac").set_index("label_id").loc[first]
    assert (row["status"], row["valid_end"]) == ("confirmed", "2020-06-30")
    assert len(ds.target("water_frac")) == 3


# ---------------------------------------------------------------------------
# Parallel runs and records
# ---------------------------------------------------------------------------


def _table(ds, layer, keys):
    from rsgispy.ml.chips import _gpkg

    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        df = _gpkg.read_table(con, layer, geometry=False)
    return df.sort_values(keys).reset_index(drop=True)


def _make(tmp_path, name, cls_path, src):
    ds = chips.create_chip_dataset(str(tmp_path / name), _label_spec(tmp_path, cls_path))
    _add_chips(ds)
    chips.assign_input_sources(ds, "s2", src, dates="2020-06-01")
    return ds


def test_serial_parallel_and_collected_runs_agree(tmp_path, scene):
    cls_path, _ = _class_image(tmp_path)
    serial = _make(tmp_path, "serial", cls_path, scene[0])
    chips.extract_input_chips(serial, use_pbar=False)
    chips.extract_auto_labels(serial, "water", "jrc", use_pbar=False)

    para = _make(tmp_path, "para", cls_path, scene[0])
    chips.extract_input_chips(para, n_jobs=2, use_pbar=False)
    chips.extract_auto_labels(para, "water", "jrc", n_jobs=2, use_pbar=False)

    coll = _make(tmp_path, "coll", cls_path, scene[0])
    ids = list(coll.chips()["chip_id"])
    rec_dir = tmp_path / "records"
    for job, batch in enumerate([ids[:2], ids[2:]]):
        recs = chips.extract_input_chips(coll, chip_ids=batch, write_index=False, use_pbar=False)
        chips.write_chip_records(recs, rec_dir / f"inputs_{job}.json")
        recs = chips.extract_auto_labels(coll, "water", "jrc", chip_ids=batch, write_index=False,
                                         use_pbar=False)
        chips.write_chip_records(recs, rec_dir / f"labels_{job}.json")
    assert coll.inputs()["data_sha256"].isna().all()
    assert len(coll.target("water")) == 0
    assert chips.collect_chip_records(coll, str(rec_dir / "*.json")) == 6

    for layer, keys in ((_schema.CHIP_INPUTS_TABLE, ["chip_id", "input", "step", "variant"]),
                        ("target_water", ["label_id"]), ("chips", ["chip_id"])):
        ref = _table(serial, layer, keys).drop(columns=["created"], errors="ignore")
        for other in (para, coll):
            pd.testing.assert_frame_equal(ref, _table(other, layer, keys).drop(columns=["created"],
                                                                                errors="ignore"))


def test_collect_refuses_stale_records(tmp_path, scene):
    cls_path, _ = _class_image(tmp_path)
    ds = _make(tmp_path, "ds", cls_path, scene[0])
    recs = chips.extract_auto_labels(ds, "water", "jrc", write_index=False, use_pbar=False)
    out = chips.write_chip_records(recs, tmp_path / "labels.json")
    assert chips.collect_chip_records(ds, out) == 3
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        chips.collect_chip_records(ds, out)
    assert len(ds.target("water")) == 3


def test_records_parquet_round_trip(tmp_path, scene):
    pytest.importorskip("pyarrow")
    cls_path, _ = _class_image(tmp_path)
    ds = _make(tmp_path, "ds", cls_path, scene[0])
    recs = chips.extract_input_chips(ds, write_index=False, use_pbar=False)
    out = chips.write_chip_records(recs, tmp_path / "inputs.parquet")
    assert chips.collect_chip_records(ds, [out]) == 3
    assert ds.inputs()["data_sha256"].notna().all()


def test_class_map_function():
    from rsgispy.ml.chips.extract import apply_class_map

    arr = np.array([[[0, 1, 2, 3]]])
    np.testing.assert_array_equal(apply_class_map(arr, {"1": 1, "2": None, "*": 0}, 255),
                                  [[[0, 1, 255, 0]]])
    np.testing.assert_array_equal(apply_class_map(arr, {"3": 7}, None), [[[0, 1, 2, 7]]])
    with pytest.raises(rsgispy.RSGISPyException, match="no nodata"):
        apply_class_map(arr, {"1": None}, None)


def test_warnings_free_extraction(ds, scene):
    chips.assign_input_sources(ds, "s2", scene[0], dates="2020-06-01")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chips.extract_input_chips(ds, use_pbar=False)
