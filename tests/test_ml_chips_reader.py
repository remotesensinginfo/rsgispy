"""Tests for pairing acquisitions with labels, selecting samples and reading them."""

import hashlib

import numpy as np
import pandas as pd
import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.chips.pairing import acq_matches, pair_labels, variant_ranges

from chips_scene import basic_spec, box_row, rng_image
from conftest import write_raster

CODE = "EPSG:32750"
X0, Y0 = 402560.0, 9012480.0

PALSAR_YEARS = (2007, 2008, 2009, 2010)


def _spec():
    spec = basic_spec()
    spec["inputs"]["palsar"] = {"bands": ["HH", "HV"], "dtype": "uint16", "nodata": 0, "required": False}
    spec["targets"]["mangrove"] = {
        "task": "segmentation",
        "classes": [{"value": 0, "name": "other"}, {"value": 1, "name": "mangrove"}],
        "nodata": 255, "ignore_value": 255,
    }
    return spec


def _insert_labels(ds, rows, target="mangrove"):
    geoms = ds.chips().set_index("chip_id").geometry
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.target_layer(target), rows,
                          geoms=[geoms[r["chip_id"]] for r in rows])


def _label(chip_id, k, vs, ve, status, **extra):
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "automated", "status": status, "weight": 1.0,
           "label_path": f"labels/mangrove/auto/{chip_id}_{k}.tif"}
    row.update(extra)
    return row


@pytest.fixture
def example(tmp_path):
    """The example of the format specification (Section "Pairing ... Example")."""
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), _spec())
    chips.add_chips(ds, pd.DataFrame([box_row(CODE, X0, Y0)]))
    chip_id = ds.chips()["chip_id"].iloc[0]
    _insert_labels(ds, [
        _label(chip_id, 1, "2007-01-01", "2010-05-30", "confirmed", auto_source=None),
        _label(chip_id, 2, "2010-05-31", "2020-12-31", "corrected"),
    ])
    for year in PALSAR_YEARS:
        img = write_raster(tmp_path / f"palsar_{year}.tif", rng_image((2, 16, 16), seed=year),
                           nodata=0, crs=CODE, origin=(X0, Y0), pixel_size=10.0)
        chips.assign_input_sources(ds, "palsar", str(img), dates=(f"{year}-06-01", f"{year}-10-31"))
    s2 = write_raster(tmp_path / "s2_2019.tif", rng_image((2, 16, 16), seed=1), nodata=0, crs=CODE,
                      origin=(X0, Y0), pixel_size=10.0)
    chips.assign_input_sources(ds, "s2", str(s2), dates="2019-07-01")
    lab = np.zeros((16, 16), dtype="uint8")
    lab[:8] = 1
    for k in (1, 2):
        chips.extract.write_label_file(ds, "mangrove", f"{chip_id}_{k}", chip_id, lab[None],
                                       _schema.label_relpath("mangrove", f"{chip_id}_{k}"), CODE,
                                       (X0, Y0 - 160, X0 + 160, Y0))
    return ds, chip_id


def test_acq_matches():
    assert acq_matches("2007-01-01", "2010-05-30", "2009-06-01", "2009-10-31")
    assert not acq_matches("2007-01-01", "2010-05-30", "2010-06-01", "2010-10-31")
    assert not acq_matches("2007-01-01", "2010-05-30", "2010-06-01", "2010-10-31", 153)
    assert acq_matches("2007-01-01", "2010-05-30", "2010-06-01", "2010-10-31", 154)
    assert acq_matches("2021-03-14", "2021-03-14", "2021-03-14", "2021-03-14")


def test_spec_example_samples(example):
    ds, chip_id = example
    samples = chips.select_samples(ds, "mangrove", inputs=["palsar"])
    by_label = samples.groupby("label_id")["palsar_variant"].apply(list).to_dict()
    assert by_label == {f"{chip_id}_1": [0, 1, 2], f"{chip_id}_2": [3]}
    assert list(samples["sample_key"]) == [f"{chip_id}_1_v0", f"{chip_id}_1_v1", f"{chip_id}_1_v2",
                                           f"{chip_id}_2_v3"]
    assert list(samples["palsar_acq_start"]) == [f"{y}-06-01" for y in PALSAR_YEARS]
    # the default inputs are the required ones (s2): label 1 has no sample
    default = chips.select_samples(ds, "mangrove")
    assert list(default["label_id"]) == [f"{chip_id}_2"]
    assert list(default["s2_acq_start"]) == ["2019-07-01"]
    # ... and is flagged temporal_mismatch
    issues = chips.validate_chip_dataset(ds)
    flagged = issues[issues["check"] == "temporal_mismatch"]
    assert list(flagged["item"]) == [f"{chip_id}_1"]
    assert set(flagged["level"]) == {"warning"}


def test_max_time_gap_widens_the_match(example):
    ds, chip_id = example
    spec = ds.spec.to_dict()
    spec["targets"]["mangrove"]["max_time_gap"] = 154
    ds.spec = chips.DatasetSpec.from_dict(spec)
    ds.save_spec()
    samples = chips.select_samples(ds, "mangrove", inputs=["palsar"])
    by_label = samples.groupby("label_id")["palsar_variant"].apply(list).to_dict()
    assert by_label == {f"{chip_id}_1": [0, 1, 2, 3], f"{chip_id}_2": [3]}


def test_variant_policies_are_reproducible(example):
    ds, chip_id = example
    nearest = chips.select_samples(ds, "mangrove", inputs=["palsar"], variants="nearest")
    # middle of 2007-01-01..2010-05-30 is 2008-09-14: the 2008 acquisition
    assert list(nearest["palsar_variant"]) == [1, 3]
    first = chips.select_samples(ds, "mangrove", inputs=["palsar"], variants="random", rnd_seed=7)
    again = chips.select_samples(ds, "mangrove", inputs=["palsar"], variants="random", rnd_seed=7)
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 2
    draws = {tuple(chips.select_samples(ds, "mangrove", inputs=["palsar"], variants="random",
                                        rnd_seed=seed)["palsar_variant"]) for seed in range(20)}
    assert len(draws) > 1
    with pytest.raises(rsgispy.RSGISPyException, match="variants must be"):
        chips.select_samples(ds, "mangrove", inputs=["palsar"], variants="latest")


def test_other_inputs_follow_the_first(example, tmp_path):
    ds, chip_id = example
    spec = ds.spec.to_dict()
    spec["inputs"]["s1"] = {"bands": ["VV"], "dtype": "uint16", "nodata": 0, "required": False}
    ds.spec = chips.DatasetSpec.from_dict(spec)
    ds.save_spec()
    for year in (2007, 2009):
        img = write_raster(tmp_path / f"s1_{year}.tif", rng_image((1, 16, 16), seed=year), nodata=0,
                           crs=CODE, origin=(X0, Y0), pixel_size=10.0)
        chips.assign_input_sources(ds, "s1", str(img), dates=f"{year}-07-01")
    samples = chips.select_samples(ds, "mangrove", inputs=["palsar", "s1"])
    assert list(samples["palsar_variant"]) == [0, 1, 2]
    # 2008's middle (2008-08-16) is nearer 2009-07-01 than 2007-07-01
    assert list(samples["s1_acq_start"]) == ["2007-07-01", "2009-07-01", "2009-07-01"]


def test_pair_labels_ties_go_to_the_lower_variant():
    labels = pd.DataFrame({"label_id": ["c_1"], "chip_id": ["c"], "valid_start": ["2020-01-01"],
                           "valid_end": ["2020-12-31"]})
    first = pd.DataFrame({"chip_id": ["c"], "variant": [0], "acq_start": ["2020-07-01"],
                          "acq_end": ["2020-07-01"], "complete": [True]})
    other = pd.DataFrame({"chip_id": ["c", "c"], "variant": [0, 1], "acq_start": ["2020-06-21", "2020-07-11"],
                          "acq_end": ["2020-06-21", "2020-07-11"], "complete": [True, True]})
    out = pair_labels(labels, {"a": first, "b": other}, ["a", "b"])
    assert list(out["b_variant"]) == [0]


def test_variant_ranges_of_steps():
    rows = pd.DataFrame({"chip_id": ["c"] * 3, "input": ["x"] * 3, "step": [0, 1, 0],
                         "variant": [0, 0, 1], "acq_start": ["2020-01-01", "2020-07-01", "2021-01-01"],
                         "acq_end": ["2020-01-31", "2020-07-31", "2021-01-31"]})
    ranges = variant_ranges(rows, 2)
    assert list(ranges["complete"]) == [True, False]
    assert (ranges.iloc[0]["acq_start"], ranges.iloc[0]["acq_end"]) == ("2020-01-01", "2020-07-31")


def test_select_labels_and_chips(example):
    ds, chip_id = example
    assert len(chips.select_labels(ds, "mangrove")) == 2
    assert len(chips.select_labels(ds, "mangrove", statuses="confirmed")) == 1
    assert list(chips.select_labels(ds, "mangrove", valid_on="2010-05-31")["label_id"]) == [f"{chip_id}_2"]
    between = chips.select_labels(ds, "mangrove", valid_between=("2010-01-01", "2010-12-31"))
    assert len(between) == 2
    assert "proj_code" in between.columns and "split" in between.columns
    assert len(chips.select_labels(ds, "mangrove", splits="train")) == 0
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown selection"):
        chips.select_labels(ds, "mangrove", min_cover=0.5)
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute("UPDATE chips SET split = 'train', qa_flags = 'cloud'")
    assert len(chips.select_chips(ds, splits="train")) == 1
    assert len(chips.select_chips(ds, exclude_qa_flags=["cloud"])) == 0
    assert len(chips.select_chips(ds, min_valid_frac=0.5)) == 0  # valid_frac unknown


def test_read_sample(example):
    ds, chip_id = example
    smpl = chips.read_sample(ds, "mangrove", f"{chip_id}_1", inputs=["palsar"])
    assert smpl["variants"] == {"palsar": 1}
    assert smpl["inputs"]["palsar"].shape == (2, 16, 16)
    assert smpl["valid"]["palsar"].shape == (16, 16) and smpl["valid"]["palsar"].all()
    assert smpl["label"].shape == (16, 16) and smpl["label"][:8].min() == 1
    assert smpl["meta"]["acq"]["palsar"] == {"acq_start": "2008-06-01", "acq_end": "2008-10-31"}
    assert smpl["meta"]["status"] == "confirmed" and smpl["valid_end"] == "2010-05-30"
    assert smpl["meta"]["transform"] == (10.0, 0.0, X0, 0.0, -10.0, Y0)
    explicit = chips.read_sample(ds, "mangrove", f"{chip_id}_1", inputs=["palsar"], variants=2)
    assert explicit["variants"] == {"palsar": 2}
    with pytest.raises(rsgispy.RSGISPyException, match="no matching acquisition"):
        chips.read_sample(ds, "mangrove", f"{chip_id}_1", inputs=["palsar"], variants=3)
    with pytest.raises(rsgispy.RSGISPyException, match="no matching acquisition"):
        chips.read_sample(ds, "mangrove", f"{chip_id}_1")
    forced = chips.read_sample(ds, "mangrove", f"{chip_id}_1", variants={"s2": 0})
    assert forced["variants"] == {"s2": 0}
    chip = chips.read_chip(ds, chip_id, inputs="palsar", variants=3)
    np.testing.assert_array_equal(chip["inputs"]["palsar"], rng_image((2, 16, 16), seed=2010))


def test_variant_steps_are_checked(tmp_path):
    spec = _spec()
    spec["inputs"]["season"] = {"bands": ["B1"], "steps": ["dry", "wet"], "required": False}
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    chips.add_chips(ds, pd.DataFrame([box_row(CODE, X0, Y0)]))
    img = write_raster(tmp_path / "dry.tif", rng_image((1, 16, 16), seed=3), crs=CODE, origin=(X0, Y0),
                       pixel_size=10.0)
    chips.assign_input_sources(ds, "season", str(img), step=0, dates="2020-01-15")
    issues = chips.validate_chip_dataset(ds)
    assert "variant_steps" in set(issues["check"])
    chips.assign_input_sources(ds, "season", str(img), step=1, dates="2020-07-15")
    chip = chips.read_chip(ds, ds.chips()["chip_id"].iloc[0], inputs="season")
    assert chip["inputs"]["season"].shape == (2, 1, 16, 16)
    assert chip["valid"]["season"].shape == (2, 16, 16)
    assert chip["meta"]["acq"]["season"] == {"acq_start": "2020-01-15", "acq_end": "2020-07-15"}
    assert "variant_steps" not in set(chips.validate_chip_dataset(ds)["check"])


def test_temporal_mismatch_flags(example):
    ds, chip_id = example
    chips.validate_chip_dataset(ds, update_flags=True)
    flags = ds.target("mangrove").set_index("label_id")["qa_flags"]
    assert flags[f"{chip_id}_1"] == "temporal_mismatch" and pd.isna(flags[f"{chip_id}_2"])
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        con.execute("UPDATE target_mangrove SET qa_flags = 'cloud,temporal_mismatch' WHERE label_id = ?",
                    (f"{chip_id}_1",))
        con.execute("UPDATE chip_inputs SET acq_start = '2008-07-01', acq_end = '2008-07-01' "
                    "WHERE input = 's2'")
    chips.validate_chip_dataset(ds, update_flags=True)
    flags = ds.target("mangrove").set_index("label_id")["qa_flags"]
    assert flags[f"{chip_id}_1"] == "cloud" and flags[f"{chip_id}_2"] == "temporal_mismatch"


def test_content_hashes():
    arr = np.arange(6, dtype="<u2").reshape(2, 3)
    expect = hashlib.sha256(b"uint16;2,3;" + arr.tobytes()).hexdigest()
    assert chips.array_sha256(arr) == expect
    assert chips.array_sha256(arr.astype(">u2")) == expect
    assert chips.array_sha256(np.asfortranarray(arr)) == expect
    assert chips.value_sha256(0.25) == hashlib.sha256(b'{"value":0.25}').hexdigest()
    assert chips.value_sha256(1.0) == hashlib.sha256(b'{"value":1.0}').hexdigest()
    assert chips.value_sha256(3.0, categorical=True) == hashlib.sha256(b'{"value":3}').hexdigest()
    assert chips.value_sha256([3, 1], categorical=True, sort=True) == hashlib.sha256(
        b'{"values":[1,3]}').hexdigest()
    with pytest.raises(rsgispy.RSGISPyException):
        chips.value_sha256(1.5, categorical=True)


def test_file_hash(tmp_path):
    path = tmp_path / "x.txt"
    path.write_bytes(b"abc")
    assert chips.file_sha256(str(path)) == hashlib.sha256(b"abc").hexdigest()


def test_chips_from_class_sample(tmp_path):
    vals = np.zeros((200, 200), dtype="uint8")
    vals[150:200, 150:200] = 1
    vals[0:10, 0:10] = 9
    img = write_raster(tmp_path / "cls.tif", vals, nodata=9, crs="EPSG:32630",
                       origin=(400000.0, 5802000.0), pixel_size=10.0)
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), basic_spec())
    with _no_check():
        n = chips.chips_from_class_sample(ds, str(img), 10, rnd_seed=3)
    gdf = ds.chips()
    assert 0 < n == len(gdf) <= 10
    assert set(gdf["stratum"]) <= {"0", "1"}
    n_cls = {"0": 200 * 200 - 2500 - 100, "1": 2500}
    for row in gdf.itertuples():
        assert row.incl_prob == pytest.approx(5 / n_cls[row.stratum])
    assert ds.spec.sampling.design == "stratified_random"
    assert chips.open_chip_dataset(ds.dataset_dir).spec.sampling.strata_source == "cls.tif"
    # the same seed gives the same chips
    ds2 = chips.create_chip_dataset(str(tmp_path / "ds2"), basic_spec())
    with _no_check():
        chips.chips_from_class_sample(ds2, str(img), 10, rnd_seed=3)
    assert sorted(ds2.chips()["chip_id"]) == sorted(gdf["chip_id"])
    ds3 = chips.create_chip_dataset(str(tmp_path / "ds3"), basic_spec())
    with _no_check():
        chips.chips_from_class_sample(ds3, str(img), 4, classes=[1], rnd_seed=3)
    assert set(ds3.chips()["stratum"]) == {"1"}


class _no_check:
    """Ignore the duplicate-chip warning of close sample points."""

    def __enter__(self):
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", UserWarning)
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)

