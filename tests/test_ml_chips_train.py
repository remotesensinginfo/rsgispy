"""
Tests for rsgispy.ml.chips training support: splits without leakage,
normalisation statistics (and FeatureScalers built from them), iterating
over samples and the PyTorch dataset.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.scaling import FeatureScaler

from chips_scene import basic_spec, box_row, rng_image
from conftest import write_raster

CODE = "EPSG:32750"
X0, Y0 = 402560.0, 9012480.0
UTM30 = "EPSG:32630"
PALSAR_YEARS = (2007, 2008, 2009, 2010)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _insert_labels(ds, target, rows):
    geoms = ds.chips().set_index("chip_id").geometry
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.target_layer(target), rows,
                          geoms=[geoms[r["chip_id"]] for r in rows])


def _seg_label(chip_id, k, vs, ve, status, **extra):
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "automated", "status": status, "weight": 1.0,
           "label_path": f"labels/mangrove/auto/{chip_id}_{k}.tif"}
    row.update(extra)
    return row


def _chip_label(chip_id, k, vs, ve, status, **extra):
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "manual", "status": status, "weight": 1.0}
    row.update(extra)
    return row


def _grid_dataset(tmp_path, n_x=12, n_y=12, step=200.0, name="ds", **chip_extra):
    """Chips of 160 m on a regular grid (gaps of step - 160 m), no rasters."""
    ds = chips.create_chip_dataset(str(tmp_path / name), basic_spec())
    rows = [box_row(UTM30, 400000.0 + step * i, 5800000.0 - step * j, **chip_extra)
            for i in range(n_x) for j in range(n_y)]
    chips.add_chips(ds, pd.DataFrame(rows))
    return ds


def _no_leaks(ds):
    leaks = chips.check_split_leakage(ds)
    assert leaks.empty, leaks


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def test_spatial_block_splits(tmp_path):
    ds = _grid_dataset(tmp_path)
    summary = chips.assign_splits(ds, block_size=600.0, rnd_seed=1)
    assert list(summary["split"]) == ["train", "validate", "test"]
    assert summary["n_chips"].sum() == 144
    for row in summary.itertuples(index=False):
        assert abs(row.share - row.target_share) < 0.08, summary
    found = ds.chips()
    assert found["split"].notna().all() and found["group_id"].notna().all()
    # every chip of a group shares its split, and a block is one group
    assert (found.groupby("group_id")["split"].nunique() == 1).all()
    assert found["group_id"].nunique() == summary["n_groups"].sum()
    _no_leaks(ds)
    spec = chips.open_chip_dataset(ds.dataset_dir).spec.split
    assert spec.method == "spatial_block" and spec.block_size == 600.0
    assert spec.block_crs == "EPSG:6933" and spec.rnd_seed == 1
    assert spec.ratios == {"train": 0.7, "validate": 0.15, "test": 0.15}
    # reproducible, and another seed gives another assignment
    again = chips.assign_splits(ds, block_size=600.0, rnd_seed=1, overwrite=True)
    pd.testing.assert_frame_equal(summary, again)
    pd.testing.assert_series_equal(found["split"], ds.chips()["split"])
    chips.assign_splits(ds, block_size=600.0, rnd_seed=2, overwrite=True)
    assert not found["split"].equals(ds.chips()["split"])


def test_default_block_size_is_ten_chips(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=3, n_y=3)
    chips.assign_splits(ds, rnd_seed=0)
    assert ds.spec.split.block_size == pytest.approx(1600.0)


def test_neighbouring_chips_share_a_group(tmp_path):
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), basic_spec())
    # a chain of overlapping chips (80 m steps) across many 500 m blocks
    chain = [box_row(UTM30, 400000.0 + 80.0 * k, 5800000.0) for k in range(30)]
    # two chips that only touch, far from the chain
    pair = [box_row(UTM30, 410000.0, 5800000.0), box_row(UTM30, 410160.0, 5800000.0)]
    # isolated chips, so the splits are not empty
    lone = [box_row(UTM30, 420000.0 + 1000.0 * k, 5800000.0) for k in range(20)]
    chips.add_chips(ds, pd.DataFrame(chain + pair + lone))
    chips.assign_splits(ds, block_size=500.0, rnd_seed=3)
    found = ds.chips().set_index("chip_id")
    assert len(found) == 52
    chain_rows = found[(found["proj_ymax"] == 5800000.0) & (found["proj_xmin"] < 410000.0)]
    assert len(chain_rows) == 30
    assert chain_rows["group_id"].nunique() == 1 and chain_rows["split"].nunique() == 1
    pair_rows = found[found["proj_xmin"].isin([410000.0, 410160.0])]
    assert pair_rows["group_id"].nunique() == 1 and pair_rows["split"].nunique() == 1
    # the chain spans several blocks but is one group
    assert found["group_id"].nunique() == 22
    _no_leaks(ds)


def test_groups_across_utm_zones_and_the_antimeridian(tmp_path):
    spec = basic_spec()
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    rows = [
        # overlapping chips either side of the UTM 30/31 boundary (0 deg E, 50 deg N)
        box_row("EPSG:32630", 714900.0, 5543000.0),
        box_row("EPSG:32631", 284940.0, 5543000.0),
        # a chip across the antimeridian (zone 60 S) and one overlapping it from zone 1 S
        box_row("EPSG:32760", 819380.0, 8118080.0),
        box_row("EPSG:32701", 180560.0, 8118080.0),
    ]
    rows += [box_row("EPSG:32630", 600000.0 + 1000.0 * k, 5543000.0) for k in range(12)]
    chips.add_chips(ds, pd.DataFrame(rows))
    gdf = ds.chips()
    from rsgispy.ml.chips.splits import neighbour_pairs  # pylint: disable=import-outside-toplevel

    i, j, dist, overlap = neighbour_pairs(gdf.sort_values("chip_id").reset_index(drop=True))
    assert len(i) == 2 and (dist == 0).all() and overlap.all()
    chips.assign_splits(ds, method="random", rnd_seed=0)
    found = ds.chips().set_index("chip_id")
    assert found["group_id"].nunique() == 14
    zone = found[found["proj_code"].isin(["EPSG:32631"]) | (found["proj_xmin"] == 714900.0)]
    assert zone["group_id"].nunique() == 1 and zone["split"].nunique() == 1
    pacific = found[found["proj_code"].isin(["EPSG:32760", "EPSG:32701"])]
    assert pacific["group_id"].nunique() == 1 and pacific["split"].nunique() == 1
    _no_leaks(ds)


def test_buffer_groups_nearby_chips(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=6, n_y=1, step=200.0)
    chips.assign_splits(ds, method="random", buffer=50.0, rnd_seed=0)
    assert ds.chips()["group_id"].nunique() == 1
    chips.assign_splits(ds, method="random", buffer=30.0, rnd_seed=0, overwrite=True)
    assert ds.chips()["group_id"].nunique() == 6


def test_stratified_splits_spread_rare_classes(tmp_path):
    spec = basic_spec()
    spec["targets"]["mangrove"] = {"task": "segmentation", "nodata": 255,
                                   "classes": [{"value": 0, "name": "other"},
                                               {"value": 1, "name": "mangrove"}]}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    rows = [box_row(UTM30, 400000.0 + 1000.0 * i, 5800000.0) for i in range(60)]
    chips.add_chips(ds, pd.DataFrame(rows))
    ids = list(ds.chips().sort_values("proj_xmin")["chip_id"])
    rare = set(ids[:10])
    labels = [_seg_label(cid, 1, "2020-01-01", "2020-12-31", "unchecked",
                         class_counts=json.dumps({"0": 200, "1": 56} if cid in rare else {"0": 256}))
              for cid in ids]
    _insert_labels(ds, "mangrove", labels)
    chips.assign_splits(ds, method="random", stratify_target="mangrove", rnd_seed=5)
    found = ds.chips().set_index("chip_id")
    per_split = found.loc[sorted(rare), "split"].value_counts()
    assert per_split.get("train", 0) == 7
    assert per_split.get("validate", 0) + per_split.get("test", 0) == 3
    assert per_split.get("validate", 0) >= 1 and per_split.get("test", 0) >= 1
    assert ds.spec.split.stratify_target == "mangrove"
    # all the labels of a chip share its split
    labs = chips.select_labels(ds, "mangrove", statuses="all")
    assert (labs.set_index("chip_id")["split"] == found.loc[labs["chip_id"], "split"]).all()


def test_stratified_by_a_continuous_target(tmp_path):
    spec = basic_spec()
    spec["targets"]["height"] = {"task": "chip_regression"}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    rows = [box_row(UTM30, 400000.0 + 1000.0 * i, 5800000.0) for i in range(40)]
    chips.add_chips(ds, pd.DataFrame(rows))
    ids = list(ds.chips().sort_values("proj_xmin")["chip_id"])
    _insert_labels(ds, "height", [_chip_label(cid, 1, "2020-01-01", "2020-12-31", "confirmed",
                                              value=float(k)) for k, cid in enumerate(ids)])
    chips.assign_splits(ds, method="random", ratios={"train": 0.5, "test": 0.5},
                        stratify_target="height", rnd_seed=1)
    found = ds.chips().set_index("chip_id")
    # each quartile of heights is split evenly
    for quart in range(4):
        q_ids = ids[quart * 10:(quart + 1) * 10]
        assert (found.loc[q_ids, "split"] == "train").sum() == 5


def test_folds(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=10, n_y=10, step=1000.0)
    summary = chips.assign_splits(ds, method="random", ratios={"train": 0.8, "test": 0.2},
                                  n_folds=4, rnd_seed=0)
    assert list(summary["split"]) == ["train", "test"]
    found = ds.chips()
    assert found.loc[found["split"] == "test", "fold"].isna().all()
    folds = found.loc[found["split"] == "train", "fold"]
    assert folds.notna().all()
    assert sorted(folds.astype(int).value_counts()) == [20, 20, 20, 20]
    assert ds.spec.split.n_folds == 4


def test_new_chips_keep_existing_splits(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=8, n_y=8, step=1000.0)
    chips.assign_splits(ds, method="random", rnd_seed=4)
    before = ds.chips().set_index("chip_id")["split"]
    # a new chip touching an existing one, and new isolated chips
    anchor = ds.chips().sort_values("chip_id").iloc[0]
    chips.add_chips(ds, pd.DataFrame([box_row(UTM30, anchor["proj_xmax"], anchor["proj_ymax"])]
                                     + [box_row(UTM30, 500000.0 + 1000.0 * k, 5800000.0)
                                        for k in range(10)]))
    chips.assign_splits(ds, method="random", rnd_seed=9)
    after = ds.chips().set_index("chip_id")["split"]
    assert (after[before.index] == before).all()
    assert after.notna().all()
    touching = after.drop(before.index)
    new_id = [cid for cid in touching.index if cid.startswith("32630_4")]
    assert len(new_id) == 1 and after[new_id[0]] == before[anchor["chip_id"]]
    _no_leaks(ds)
    # overwrite re-assigns everything
    chips.assign_splits(ds, method="random", rnd_seed=9, overwrite=True)
    assert not ds.chips().set_index("chip_id")["split"].equals(after)


def test_manual_splits_and_leakage(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=4, n_y=1, step=160.0, split="train")
    with pytest.raises(rsgispy.RSGISPyException, match="manual"):
        chips.assign_splits(ds, method="manual", ratios={"train": 1.0})
    summary = chips.assign_splits(ds, method="manual")
    assert list(summary["split"]) == ["train"] and summary["n_groups"].iloc[0] == 1
    assert ds.spec.split.method == "manual"
    ids = sorted(ds.chips()["chip_id"])
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.update_rows(con, _schema.CHIPS_LAYER, "chip_id", [{"chip_id": ids[1], "split": "test"}])
    leaks = chips.check_split_leakage(ds)
    touch = leaks[leaks["reason"] == "touch"]
    assert sorted(touch["chip_id_b"].tolist() + touch["chip_id_a"].tolist()) == sorted(
        [ids[0], ids[1], ids[1], ids[2]])
    group = leaks[leaks["reason"] == "group"]
    assert len(group) == 1 and group["split_a"].iloc[0] == "train" and group["split_b"].iloc[0] == "test"
    issues = chips.validate_chip_dataset(ds)
    assert set(issues.loc[issues["check"] == "split_leakage", "level"]) == {"warning"}
    assert (issues["check"] == "split_leakage").sum() == len(leaks)
    with pytest.warns(UserWarning, match="different splits"):
        chips.assign_splits(ds, method="manual")


def test_leakage_buffer_and_overlap(tmp_path):
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), basic_spec())
    chips.add_chips(ds, pd.DataFrame([
        box_row(UTM30, 400000.0, 5800000.0, split="train"),
        box_row(UTM30, 400080.0, 5800000.0, split="test"),       # overlaps the first
        box_row(UTM30, 400400.0, 5800000.0, split="validate"),   # 160 m from the second
    ]))
    leaks = chips.check_split_leakage(ds)
    assert list(leaks["reason"]) == ["overlap"] and list(leaks["distance"]) == [0.0]
    near = chips.check_split_leakage(ds, buffer=200.0)
    assert sorted(near["reason"]) == ["near", "overlap"]
    assert near.loc[near["reason"] == "near", "distance"].iloc[0] == pytest.approx(160.0)


def test_split_errors(tmp_path):
    ds = _grid_dataset(tmp_path, n_x=2, n_y=1)
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown split method"):
        chips.assign_splits(ds, method="kmeans")
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown split 'training'"):
        chips.assign_splits(ds, ratios={"training": 1.0})
    with pytest.raises(rsgispy.RSGISPyException, match="must not all be zero"):
        chips.assign_splits(ds, ratios={"train": 0.0})
    with pytest.raises(rsgispy.RSGISPyException, match="n_folds"):
        chips.assign_splits(ds, n_folds=1)
    with pytest.raises(rsgispy.RSGISPyException, match="buffer"):
        chips.check_split_leakage(ds, buffer=-1)
    with pytest.raises(rsgispy.RSGISPyException, match="projected"):
        chips.assign_splits(ds, block_crs="EPSG:4326")


# ---------------------------------------------------------------------------
# A scene with imagery and labels
# ---------------------------------------------------------------------------


def _scene_spec():
    spec = basic_spec()
    spec["inputs"]["s2"]["bands"] = [
        {"name": "B04", "common_name": "red", "scale": 0.0001, "offset": -0.1},
        {"name": "B08", "common_name": "nir", "scale": 0.0001, "offset": -0.1},
    ]
    spec["inputs"]["palsar"] = {"bands": ["HH", "HV"], "dtype": "uint16", "nodata": 0, "required": False}
    spec["targets"]["mangrove"] = {
        "task": "segmentation",
        "classes": [{"value": 0, "name": "other"}, {"value": 1, "name": "mangrove"}],
        "nodata": 255, "ignore_value": 254,
    }
    spec["targets"]["kind"] = {"task": "chip_classification",
                               "classes": [{"value": 0, "name": "a"}, {"value": 1, "name": "b"},
                                           {"value": 2, "name": "c"}]}
    spec["targets"]["tags"] = {"task": "chip_multilabel",
                               "classes": [{"value": 1, "name": "x"}, {"value": 2, "name": "y"},
                                           {"value": 4, "name": "z"}]}
    spec["targets"]["height"] = {"task": "chip_regression", "n_outputs": 2}
    return spec


SCENE_SPLITS = ("train", "train", "train", "test")
SECOND_STATUS = ("corrected", "unchecked", "confirmed", "confirmed")


@pytest.fixture
def scene(tmp_path):
    """Four chips, annual PALSAR mosaics 2007-2010, one S2 image and two labels per chip."""
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), _scene_spec())
    boxes = [(X0 + 320.0 * (k % 2), Y0 - 320.0 * (k // 2)) for k in range(4)]
    chips.add_chips(ds, pd.DataFrame([box_row(CODE, x, y, split=s)
                                      for (x, y), s in zip(boxes, SCENE_SPLITS, strict=True)]))
    ids = list(ds.chips().sort_values(["proj_ymax", "proj_xmin"], ascending=[False, True])["chip_id"])
    for year in PALSAR_YEARS:
        data = rng_image((2, 48, 48), seed=year)
        data[:, 3:6, 2:9] = 0  # nodata pixels inside chip 1
        img = write_raster(tmp_path / f"palsar_{year}.tif", data, nodata=0, crs=CODE, origin=(X0, Y0),
                           pixel_size=10.0)
        chips.assign_input_sources(ds, "palsar", str(img), dates=(f"{year}-06-01", f"{year}-10-31"))
    s2 = rng_image((2, 48, 48), seed=99, low=500, high=4000)
    s2[:, 40:44, 40:44] = 0
    s2_img = write_raster(tmp_path / "s2_2019.tif", s2, nodata=0, crs=CODE, origin=(X0, Y0),
                          pixel_size=10.0)
    chips.assign_input_sources(ds, "s2", str(s2_img), dates="2019-07-01")
    seg, kind, tags, height = [], [], [], []
    for k, cid in enumerate(ids):
        seg += [_seg_label(cid, 1, "2007-01-01", "2010-05-30", "confirmed"),
                _seg_label(cid, 2, "2010-05-31", "2020-12-31", SECOND_STATUS[k])]
        kind.append(_chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed", value=k % 3))
        tags.append(_chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed",
                                values=json.dumps([4, 1] if k % 2 else [2])))
        height.append(_chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed",
                                  values=json.dumps([float(k), 10.0 + k])))
    _insert_labels(ds, "mangrove", seg)
    _insert_labels(ds, "kind", kind)
    _insert_labels(ds, "tags", tags)
    _insert_labels(ds, "height", height)
    lab = np.zeros((16, 16), dtype="uint8")
    lab[:8] = 1
    lab[0, :4] = 255
    lab[1, :2] = 254
    for k, cid in enumerate(ids):
        x, y = boxes[k]
        for n in (1, 2):
            chips.extract.write_label_file(ds, "mangrove", f"{cid}_{n}", cid, lab[None],
                                           _schema.label_relpath("mangrove", f"{cid}_{n}"), CODE,
                                           (x, y - 160.0, x + 160.0, y))
    return ds, ids


def _pixels(ds, name, images, apply_scale=True):
    """Valid pixel values (bands, n) of the images, read with read_chip."""
    vals = []
    for chip_id, variant in images:
        out = chips.read_chip(ds, chip_id, inputs=name, variants=variant, apply_scale=apply_scale)
        vals.append(out["inputs"][name][:, out["valid"][name]].astype(float))
    return np.concatenate(vals, axis=1)


def _train_palsar_images(ids):
    """The (chip, variant) images of the accepted train labels of the scene."""
    images = []
    for k in range(3):
        images += [(ids[k], v) for v in (0, 1, 2)]
        if SECOND_STATUS[k] in ("confirmed", "corrected"):
            images.append((ids[k], 3))
    return sorted(images)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_norm_stats_match_numpy(scene):
    ds, ids = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", percentiles=(2, 25, 75, 98),
                                  use_pbar=False)
    images = _train_palsar_images(ids)
    vals = _pixels(ds, "palsar", images)
    assert vals.shape[1] < 11 * 256  # some pixels are nodata
    assert stats["n_images"] == len(images) == 11 and stats["n_chips"] == 3
    keys = "\n".join(f"{c}_v{v}" for c, v in images)
    import hashlib  # pylint: disable=import-outside-toplevel

    assert stats["images_sha256"] == hashlib.sha256(keys.encode()).hexdigest()
    assert stats["selection"] == {"target": "mangrove", "splits": ["train"],
                                  "statuses": ["confirmed", "corrected"], "variants": "all",
                                  "max_chips": None, "max_pxls": None, "rnd_seed": None}
    assert stats["input"] == "palsar" and stats["apply_scale"] is True
    assert stats["dataset_id"] == ds.spec.id and stats["dataset_version"] == ds.spec.version
    for k, band in enumerate(stats["bands"]):
        assert band["name"] == ["HH", "HV"][k]
        assert band["count"] == vals.shape[1] == band["n_sampled"]
        assert band["min"] == vals[k].min() and band["max"] == vals[k].max()
        np.testing.assert_allclose(band["mean"], np.mean(vals[k]), rtol=1e-12)
        np.testing.assert_allclose(band["std"], np.std(vals[k]), rtol=1e-12)
        np.testing.assert_array_equal(band["percentile_values"],
                                      np.percentile(vals[k], [2, 25, 75, 98]))
        assert band["median"] == np.median(vals[k])
        assert band["mad"] == np.median(np.abs(vals[k] - np.median(vals[k])))


def test_norm_stats_without_target_and_sampling(scene):
    ds, ids = scene
    stats = chips.calc_norm_stats(ds, "palsar", splits=None, use_pbar=False)
    assert stats["n_images"] == 16 and stats["n_chips"] == 4
    vals = _pixels(ds, "palsar", [(c, v) for c in sorted(ids) for v in range(4)])
    np.testing.assert_allclose(stats["bands"][0]["mean"], vals[0].mean(), rtol=1e-12)
    rand = chips.calc_norm_stats(ds, "palsar", splits=None, variants="random", rnd_seed=1,
                                 use_pbar=False)
    assert rand["n_images"] == 4
    sub = chips.calc_norm_stats(ds, "palsar", splits=None, max_chips=2, max_pxls=500, rnd_seed=3,
                                use_pbar=False)
    assert sub["n_chips"] == 2 and sub["bands"][0]["n_sampled"] == 500
    again = chips.calc_norm_stats(ds, "palsar", splits=None, max_chips=2, max_pxls=500, rnd_seed=3,
                                  use_pbar=False)
    assert sub["bands"] == again["bands"] and sub["images_sha256"] == again["images_sha256"]
    # the moments still use every pixel of the chips read
    assert sub["bands"][0]["count"] > 500
    with pytest.raises(rsgispy.RSGISPyException, match="nearest"):
        chips.calc_norm_stats(ds, "palsar", variants="nearest", use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="give a target"):
        chips.calc_norm_stats(ds, "palsar", statuses="all", use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="No chip images"):
        chips.calc_norm_stats(ds, "palsar", splits="validate", use_pbar=False)


def test_norm_stats_scaling(scene):
    ds, ids = scene
    scaled = chips.calc_norm_stats(ds, "s2", splits=None, use_pbar=False)
    raw = chips.calc_norm_stats(ds, "s2", splits=None, apply_scale=False, use_pbar=False)
    assert scaled["apply_scale"] and not raw["apply_scale"]
    for b_s, b_r in zip(scaled["bands"], raw["bands"], strict=True):
        assert b_s["count"] == b_r["count"] == 4 * 256 - 16
        np.testing.assert_allclose(b_s["mean"], b_r["mean"] * 0.0001 - 0.1, rtol=1e-5)
        np.testing.assert_allclose(b_s["std"], b_r["std"] * 0.0001, rtol=1e-4)


def test_norm_stats_file_and_schema(scene):
    ds, ids = scene
    out = os.path.join(ds.dataset_dir, "stats", "palsar_train.json")
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", out_file=out, use_pbar=False)
    assert chips.open_chip_dataset(ds.dataset_dir).spec.stats == {"palsar_train": "stats/palsar_train.json"}
    assert chips.read_norm_stats("palsar_train", ds=ds.dataset_dir) == stats
    assert chips.read_norm_stats(out) == stats
    with pytest.raises(rsgispy.RSGISPyException, match="names in dataset.json: palsar_train"):
        chips.read_norm_stats("s2_train", ds=ds)
    with pytest.raises(rsgispy.RSGISPyException, match="not a normalisation statistics"):
        chips.read_norm_stats({"type": "other"})
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(_schema.norm_stats_json_schema()).validate(stats)


@pytest.mark.parametrize("method", ["zscore", "cumulative", "robust_zscore", "linear", "stdev",
                                    "standard_scaler", "minmax_scaler", "maxabs_scaler",
                                    "robust_scaler"])
def test_scaler_from_stats_matches_fit(scene, method):
    if method.endswith("_scaler"):
        pytest.importorskip("sklearn")
    ds, ids = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", percentiles=(2, 25, 75, 98),
                                  use_pbar=False)
    vals = _pixels(ds, "palsar", _train_palsar_images(ids)).T
    built = chips.norm_stats_to_scaler(stats, method=method)
    fitted = FeatureScaler(method=method).fit(vals)
    assert built.feature_names_in_ == ["HH", "HV"]
    test_x = np.vstack([vals[::7], [[0.0, 5000.0]]])
    np.testing.assert_allclose(built.transform(test_x), fitted.transform(test_x), rtol=1e-9, atol=1e-9)
    # the scaler survives a JSON round trip
    np.testing.assert_allclose(FeatureScaler.from_dict(json.loads(json.dumps(built.to_dict())))
                               .transform(test_x), built.transform(test_x))


def test_scaler_from_stats_errors(scene):
    ds, _ = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="no 25th percentile"):
        chips.norm_stats_to_scaler(stats, method="robust_scaler")
    with pytest.raises(rsgispy.RSGISPyException, match="cannot be built"):
        chips.norm_stats_to_scaler(stats, method="quantile_transformer")
    scaler = chips.norm_stats_to_scaler(stats, method="cumulative", lower_pct=2, upper_pct=98)
    assert scaler.band_params_[0]["stretch_min"] == stats["bands"][0]["percentile_values"][0]


# ---------------------------------------------------------------------------
# Iterating over samples
# ---------------------------------------------------------------------------


def test_iter_samples_match_read_sample(scene):
    ds, ids = scene
    samples = chips.select_samples(ds, "mangrove", inputs=["palsar"], splits="train")
    read = list(chips.iter_samples(ds, "mangrove", inputs=["palsar"], splits="train"))
    assert [s["sample_key"] for s in read] == list(samples["sample_key"])
    for smpl in read:
        ref = chips.read_sample(ds, "mangrove", smpl["label_id"], inputs=["palsar"],
                                variants=smpl["variants"])
        np.testing.assert_array_equal(smpl["inputs"]["palsar"], ref["inputs"]["palsar"])
        np.testing.assert_array_equal(smpl["valid"]["palsar"], ref["valid"]["palsar"])
        np.testing.assert_array_equal(smpl["label"], ref["label"])
        assert smpl["meta"]["acq"] == ref["meta"]["acq"] and smpl["meta"]["split"] == "train"
    mixed = [s["sample_key"] for s in chips.iter_samples(ds, "mangrove", inputs=["palsar"],
                                                         splits="train", shuffle=True, rnd_seed=4)]
    again = [s["sample_key"] for s in chips.iter_samples(ds, "mangrove", inputs=["palsar"],
                                                         splits="train", shuffle=True, rnd_seed=4)]
    assert mixed == again and sorted(mixed) == sorted(samples["sample_key"])
    assert mixed != list(samples["sample_key"])
    first = next(chips.iter_samples(ds, "kind", inputs=["palsar"], variants="nearest",
                                    valid_on="2009-01-01"))
    assert isinstance(first["label"], int)


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def test_torch_chip_dataset(scene):
    torch = pytest.importorskip("torch")
    ds, ids = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", use_pbar=False)
    tds = chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], stats=stats, rnd_seed=1)
    assert isinstance(tds, torch.utils.data.Dataset)
    assert len(tds) == 5
    assert len(chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], variants="all")) == 11
    assert len(chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], variants="nearest")) == 5
    item = tds[0]
    x, valid = item["inputs"]["palsar"], item["valid"]["palsar"]
    assert x.dtype == torch.float32 and tuple(x.shape) == (2, 16, 16)
    assert valid.dtype == torch.bool and tuple(valid.shape) == (16, 16)
    variant = int(item["sample_key"].rsplit("_v", 1)[1])
    raw = chips.read_chip(ds, item["chip_id"], inputs="palsar", variants=variant)
    mean = np.array([b["mean"] for b in stats["bands"]])[:, None, None]
    std = np.array([b["std"] for b in stats["bands"]])[:, None, None]
    want = np.where(raw["valid"]["palsar"], (raw["inputs"]["palsar"] - mean) / std, 0.0)
    np.testing.assert_allclose(x.numpy(), want, rtol=1e-5, atol=1e-5)
    label, lvalid = item["label"], item["label_valid"]
    assert label.dtype == torch.int64 and tuple(label.shape) == (16, 16)
    # nodata (255) becomes the ignore value (254); both are not valid
    assert int(label[0, 0]) == 254 and int(label[1, 0]) == 254 and int(label[5, 5]) == 1
    assert not bool(lvalid[0, 0]) and not bool(lvalid[1, 0]) and bool(lvalid[5, 5])
    assert item["weight"].dtype == torch.float32 and float(item["weight"]) == 1.0
    # the variant draws are reproducible and vary between reads
    again = chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], rnd_seed=1)
    multi = [k for k in range(len(again)) if len(again._cands[k]) > 1][0]
    assert len({again[multi]["sample_key"] for _ in range(12)}) > 1
    a_ds = chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], rnd_seed=7)
    b_ds = chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], rnd_seed=7)
    assert [a_ds[k % 5]["sample_key"] for k in range(20)] == [b_ds[k % 5]["sample_key"]
                                                              for k in range(20)]
    # batches, pickling (for DataLoader workers) and transforms
    loader = torch.utils.data.DataLoader(tds, batch_size=2)
    batch = next(iter(loader))
    assert tuple(batch["inputs"]["palsar"].shape) == (2, 2, 16, 16) and len(batch["sample_key"]) == 2
    copy = pickle.loads(pickle.dumps(tds))
    assert copy[3]["label_id"] == tds[3]["label_id"]
    pairs = chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"],
                                   transform=lambda s: (s["inputs"]["palsar"], s["label"]))
    x_t, y_t = pairs[0]
    assert tuple(x_t.shape) == (2, 16, 16) and tuple(y_t.shape) == (16, 16)


def test_torch_chip_targets(scene):
    torch = pytest.importorskip("torch")
    ds, ids = scene
    kind = chips.TorchChipDataset(ds, "kind", inputs=["palsar"], variants="nearest", splits=None)
    items = {it["chip_id"]: it for it in (kind[k] for k in range(len(kind)))}
    assert items[ids[1]]["label"].dtype == torch.int64 and int(items[ids[1]]["label"]) == 1
    assert "label_valid" not in items[ids[1]]
    tags = chips.TorchChipDataset(ds, "tags", inputs=["palsar"], variants="nearest", splits=None)
    hot = {it["chip_id"]: it["label"].tolist() for it in (tags[k] for k in range(len(tags)))}
    assert hot[ids[0]] == [0.0, 1.0, 0.0] and hot[ids[1]] == [1.0, 0.0, 1.0]
    height = chips.TorchChipDataset(ds, "height", inputs=["palsar"], variants="nearest", splits=None)
    vals = {it["chip_id"]: it["label"].tolist() for it in (height[k] for k in range(len(height)))}
    assert vals[ids[2]] == [2.0, 12.0]


def test_torch_chip_dataset_checks(scene, monkeypatch):
    pytest.importorskip("torch")
    ds, _ = scene
    raw = chips.calc_norm_stats(ds, "palsar", target="mangrove", apply_scale=False, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="apply_scale=False"):
        chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], stats=raw)
    s2 = chips.calc_norm_stats(ds, "s2", splits=None, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="not read"):
        chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], stats=s2)
    with pytest.raises(rsgispy.RSGISPyException, match="variants must be"):
        chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], variants="latest")
    from rsgispy.ml.chips import torch as chips_torch  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(chips_torch, "HAVE_TORCH", False)
    with pytest.raises(rsgispy.RSGISPyException, match=r"rsgispy\[torch\]"):
        chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"])
