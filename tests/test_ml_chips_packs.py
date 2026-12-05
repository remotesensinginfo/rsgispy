"""
Tests for rsgispy.ml.chips training packs: WebDataset and Zarr encodings that
read back to the samples read_sample gives, the manifest and its checks, and
the PyTorch dataset over a pack.

Every test runs twice: with rsgispy's own implementation of the encodings, and
with the ``webdataset`` library and zarr-python (skipped if they are not
installed).
"""

import json
import os
import pathlib
import pickle
import re
import shutil
import tarfile
import types

import numpy as np
import pandas as pd
import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _libs, _schema

from chips_scene import CODE, PALSAR_YEARS, X0, Y0, box_row, build_train_scene, chip_label, insert_labels

FMTS = ("webdataset", "zarr")
META_KEYS = ("proj_code", "bbox", "split", "transforms", "acq", "status", "weight", "transform")


@pytest.fixture(autouse=True, params=["rsgispy", "libraries"])
def pack_impl(request, monkeypatch):
    """The implementation that writes and reads packs: rsgispy's own, or the libraries."""
    for name, (_, var) in _libs.LIBRARIES.items():
        if request.param == "rsgispy":
            monkeypatch.setenv(var, "1")
        else:
            monkeypatch.delenv(var, raising=False)
            if _libs.library(name) is None:
                minimum = ".".join(str(v) for v in _libs.LIBRARIES[name][0])
                pytest.skip(f"{name} {minimum} or later is not installed")
    return request.param


@pytest.fixture
def scene(tmp_path):
    return build_train_scene(tmp_path)


def _export(ds, out, **kwargs):
    kwargs.setdefault("use_pbar", False)
    kwargs.setdefault("rnd_seed", 5)
    return chips.export_training_pack(ds, str(out), **kwargs)


def _same_sample(got, ref):
    for key in ("chip_id", "label_id", "valid_start", "valid_end", "variants"):
        assert got[key] == ref[key], key
    assert sorted(got["inputs"]) == sorted(ref["inputs"])
    for name, arr in ref["inputs"].items():
        assert got["inputs"][name].dtype == arr.dtype
        np.testing.assert_array_equal(got["inputs"][name], arr)
        np.testing.assert_array_equal(got["valid"][name], ref["valid"][name])
        assert got["valid"][name].dtype == bool
    if isinstance(ref["label"], np.ndarray):
        assert got["label"].dtype == ref["label"].dtype
        np.testing.assert_array_equal(got["label"], ref["label"])
    else:
        assert got["label"] == ref["label"]
    for key in META_KEYS:
        assert got["meta"][key] == ref["meta"][key], key


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FMTS)
def test_pack_reads_back_what_read_sample_gives(scene, tmp_path, fmt):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt=fmt, shard_size=3)
    pack = chips.open_training_pack(path)
    assert pack.encoding == fmt and pack.splits == ["train", "test"]
    assert pack.n_samples("train") == 11 and pack.n_samples("test") == 4
    want = chips.select_samples(ds, "mangrove", inputs=["palsar"])
    stored = [r["sample_key"] for s in pack.splits for r in pack.sample_records(s)]
    assert sorted(stored) == sorted(want["sample_key"])
    for split in pack.splits:
        streamed = list(chips.iter_training_pack(path, split))
        assert [s["sample_key"] for s in streamed] == [r["sample_key"] for r in pack.sample_records(split)]
        for idx, smpl in enumerate(streamed):
            ref = chips.read_sample(ds, "mangrove", smpl["label_id"], inputs=["palsar"],
                                    variants=smpl["variants"], apply_scale=False)
            _same_sample(smpl, ref)
            _same_sample(pack.read_sample(split, idx), ref)
            assert smpl["meta"]["split"] == split
    pack.close()


def test_both_encodings_give_the_same_samples(scene, tmp_path):
    ds, _ = scene
    paths = {fmt: _export(ds, tmp_path / fmt, target="mangrove", inputs=["palsar", "s2"], fmt=fmt)
             for fmt in FMTS}
    packs = {fmt: chips.open_training_pack(p) for fmt, p in paths.items()}
    assert packs["zarr"].splits == packs["webdataset"].splits == ["train", "test"]
    for split in packs["zarr"].splits:
        zarr_smpls = list(packs["zarr"].iter_samples(split))
        wds_smpls = list(packs["webdataset"].iter_samples(split))
        assert [s["sample_key"] for s in zarr_smpls] == [s["sample_key"] for s in wds_smpls]
        for z_smpl, w_smpl in zip(zarr_smpls, wds_smpls, strict=True):
            _same_sample(z_smpl, w_smpl)
            # read with scaling: as read_sample does by default
            ref = chips.read_sample(ds, "mangrove", z_smpl["label_id"], inputs=["palsar", "s2"],
                                    variants=z_smpl["variants"])
            idx = [s["sample_key"] for s in zarr_smpls].index(z_smpl["sample_key"])
            for fmt in FMTS:
                scaled = packs[fmt].read_sample(split, idx, apply_scale=True)
                assert scaled["inputs"]["s2"].dtype == np.float32
                _same_sample(scaled, ref)
    # stored unscaled: s2 keeps its dtype; the scale is recorded
    info = packs["zarr"].manifest["inputs"]["s2"]
    assert info["dtype"] == "uint16" and info["scaled"] is False and info["scale"] == [0.0001, 0.0001]
    assert info["shape"] == [2, 16, 16] and packs["zarr"].manifest["apply_scale"] is False


def test_pack_written_scaled(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar", "s2"], apply_scale=True)
    pack = chips.open_training_pack(path)
    assert pack.manifest["inputs"]["s2"]["scaled"] and pack.manifest["inputs"]["s2"]["dtype"] == "float32"
    # an input with no scale or offset is not changed by apply_scale
    assert not pack.manifest["inputs"]["palsar"]["scaled"]
    smpl = pack.read_sample("train", 0)
    ref = chips.read_sample(ds, "mangrove", smpl["label_id"], inputs=["palsar", "s2"], variants=smpl["variants"])
    _same_sample(smpl, ref)
    with pytest.raises(rsgispy.RSGISPyException, match="apply_scale=True"):
        pack.read_sample("train", 0, apply_scale=False)


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("target", ["kind", "tags", "height"])
def test_chip_targets_round_trip(scene, tmp_path, fmt, target):
    ds, ids = scene
    path = _export(ds, tmp_path / "pack", target=target, inputs=["palsar"], variants="nearest", fmt=fmt)
    pack = chips.open_training_pack(path)
    smpls = {s["chip_id"]: s for split in pack.splits for s in pack.iter_samples(split)}
    assert sorted(smpls) == sorted(ids)
    for smpl in smpls.values():
        ref = chips.read_sample(ds, target, smpl["label_id"], inputs=["palsar"], apply_scale=False)
        _same_sample(smpl, ref)
    assert smpls[ids[1]]["label"] == {"kind": 1, "tags": [1, 4], "height": [1.0, 11.0]}[target]
    want = {"kind": ("int64", []), "tags": ("uint8", [3]), "height": ("float64", [2])}[target]
    assert (pack.manifest["target"]["dtype"], pack.manifest["target"]["shape"]) == want


def test_pack_is_read_without_the_dataset(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt="zarr")
    before = [s["sample_key"] for s in chips.iter_training_pack(path, "test")]
    shutil.rmtree(ds.dataset_dir)
    moved = shutil.move(path, str(tmp_path / "copied"))
    after = list(chips.iter_training_pack(moved, "test"))
    assert [s["sample_key"] for s in after] == before
    assert chips.validate_training_pack(moved).empty


def test_shuffle_and_order(scene, tmp_path):
    ds, _ = scene
    a = _export(ds, tmp_path / "a", target="mangrove", inputs=["palsar"], rnd_seed=1)
    b = _export(ds, tmp_path / "b", target="mangrove", inputs=["palsar"], rnd_seed=1)
    c = _export(ds, tmp_path / "c", target="mangrove", inputs=["palsar"], rnd_seed=2)
    d = _export(ds, tmp_path / "d", target="mangrove", inputs=["palsar"], shuffle=False)
    keys = {k: [r["sample_key"] for r in chips.open_training_pack(p).sample_records("train")]
            for k, p in zip("abcd", (a, b, c, d), strict=True)}
    assert keys["a"] == keys["b"] and keys["a"] != keys["c"] and sorted(keys["a"]) == sorted(keys["c"])
    want = chips.select_samples(ds, "mangrove", inputs=["palsar"], splits="train")
    assert keys["d"] == list(want["sample_key"])
    pack = chips.open_training_pack(a)
    mixed = [s["sample_key"] for s in pack.iter_samples("train", shuffle=True, rnd_seed=3)]
    again = [s["sample_key"] for s in pack.iter_samples("train", shuffle=True, rnd_seed=3)]
    assert mixed == again and sorted(mixed) == sorted(keys["a"]) and mixed != keys["a"]
    table = pack.samples("train")
    assert list(table["index"]) == list(range(11)) and table["sample_key"].is_unique


def test_parallel_export_matches_serial(scene, tmp_path, pack_impl):
    ds, _ = scene
    serial = _export(ds, tmp_path / "serial", target="mangrove", inputs=["palsar"], fmt="zarr")
    parallel = _export(ds, tmp_path / "parallel", target="mangrove", inputs=["palsar"], fmt="zarr", n_jobs=2)
    packs = [chips.open_training_pack(p) for p in (serial, parallel)]
    files = [{f["path"]: (f["size"], f["sha256"]) for f in pack.manifest["files"]} for pack in packs]
    if pack_impl == "libraries":
        # zarr-python's gzip records the time of writing in each compressed
        # chunk, so the chunk files match in size and content but not in bytes
        files = [{rel: (size, None if "/c/" in rel else sha) for rel, (size, sha) in found.items()}
                 for found in files]
    assert files[0] == files[1]
    for split in packs[0].splits:
        for got, ref in zip(packs[1].iter_samples(split), packs[0].iter_samples(split), strict=True):
            _same_sample(got, ref)


# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------


def test_webdataset_layout(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_size=4)
    pack = chips.open_training_pack(path)
    info = pack.split_info("train")
    assert info["shards"] == [f"shards/train-{k:06d}.tar" for k in range(3)]
    assert info["shard_pattern"] == "shards/train-{000000..000002}.tar"
    assert pack.split_info("test")["shard_pattern"] == "shards/test-000000.tar"
    records = pack.sample_records("train")
    # group the members as the webdataset library does: key = name up to the first dot
    found = []
    for rel in info["shards"]:
        with tarfile.open(pack.path(rel)) as tar:
            for member in tar.getmembers():
                assert member.isfile() and member.mode == 0o444
                key, ext = re.match(r"^((?:.*/|)[^.]+)[.]([^/]*)$", member.name).groups()
                if not found or found[-1][0] != key:
                    found.append((key, rel, []))
                found[-1][2].append(ext)
                if ext == "json":
                    rec = json.loads(tar.extractfile(member).read())
                    assert rec == records[len(found) - 1]
    assert [k for k, _, _ in found] == [r["sample_key"] for r in records]
    assert all(rel == r["shard"] for (_, rel, _), r in zip(found, records, strict=True))
    assert found[0][2] == ["palsar.npy", "palsar.valid.npy", "label.npy", "json"]
    assert "." not in records[0]["sample_key"]


def test_webdataset_shard_max_bytes(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_max_bytes=5000)
    pack = chips.open_training_pack(path)
    shards = pack.split_info("train")["shards"]
    assert 1 < len(shards) <= 11
    assert all(os.path.getsize(pack.path(s)) <= 5000 + 10240 for s in shards)
    assert sum(1 for _ in pack.iter_samples("train")) == 11


def test_webdataset_library_reads_the_shards(scene, tmp_path):
    wds = pytest.importorskip("webdataset")
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_size=4)
    pack = chips.open_training_pack(path)
    info = pack.split_info("train")
    # file: URLs with / separators, as webdataset reads a Windows drive letter
    # as a URL scheme
    urls = ["file:" + pathlib.Path(pack.path(s)).as_posix() for s in info["shards"]]
    dataset = wds.WebDataset(urls, shardshuffle=False).decode()
    got = list(dataset)
    records = pack.sample_records("train")
    assert [s["__key__"] for s in got] == [r["sample_key"] for r in records]
    for smpl, rec in zip(got, records, strict=True):
        ours = pack.read_sample("train", rec["index"])
        np.testing.assert_array_equal(smpl["palsar.npy"], ours["inputs"]["palsar"])
        np.testing.assert_array_equal(smpl["label.npy"], ours["label"])
        assert smpl["json"]["label_id"] == rec["label_id"]


def test_zarr_layout(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt="zarr", shard_size=4)
    pack = chips.open_training_pack(path)
    assert pack.split_info("train")["group"] == "pack.zarr/train"
    with open(os.path.join(path, "pack.zarr", "train", "inputs", "palsar", "zarr.json"), encoding="utf-8") as fp:
        meta = json.load(fp)
    assert meta["zarr_format"] == 3 and meta["shape"] == [11, 2, 16, 16] and meta["data_type"] == "uint16"
    assert meta["chunk_grid"]["configuration"]["chunk_shape"] == [4, 2, 16, 16]
    assert meta["codecs"][0]["name"] == "sharding_indexed"
    assert meta["codecs"][0]["configuration"]["chunk_shape"] == [1, 2, 16, 16]
    assert meta["dimension_names"] == ["sample", "palsar_band", "palsar_y", "palsar_x"]
    assert meta["attributes"]["bands"] == ["HH", "HV"]
    shards = sorted(os.listdir(os.path.join(path, "pack.zarr", "train", "inputs", "palsar", "c")))
    assert shards == ["0", "1", "2"]
    weight = chips._zarr.ArrayReader(os.path.join(path, "pack.zarr", "train", "weight")).read_all()
    assert weight.dtype == np.float32 and weight.tolist() == [1.0] * 11


def test_zarr_python_and_xarray_read_the_pack(scene, tmp_path):
    zarr = pytest.importorskip("zarr", minversion="3")
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar", "s2"], fmt="zarr", shard_size=4)
    pack = chips.open_training_pack(path)
    root = zarr.open_group(os.path.join(path, "pack.zarr"), mode="r")
    for idx in range(pack.n_samples("train")):
        ours = pack.read_sample("train", idx)
        np.testing.assert_array_equal(root["train/inputs/palsar"][idx], ours["inputs"]["palsar"])
        np.testing.assert_array_equal(root["train/valid/s2"][idx].astype(bool), ours["valid"]["s2"])
        np.testing.assert_array_equal(root["train/label"][idx], ours["label"])
    assert root["train/inputs/s2"].attrs["scale"] == [0.0001, 0.0001]
    xr = pytest.importorskip("xarray")
    inputs = xr.open_zarr(os.path.join(path, "pack.zarr"), group="train/inputs", consolidated=False,
                          mask_and_scale=False)
    assert inputs["palsar"].dims == ("sample", "palsar_band", "palsar_y", "palsar_x")
    np.testing.assert_array_equal(inputs["s2"].values[0], pack.read_sample("train", 0)["inputs"]["s2"])


def _mixed_sizes(ds):
    """Add a 32 x 32 chip (no split) with PALSAR and a 'kind' label."""
    chips.add_chips(ds, pd.DataFrame([box_row(CODE, X0 + 160.0, Y0 - 160.0, size_px=32)]))
    big = [c for c in ds.chips()["chip_id"] if c.endswith("_32x32")][0]
    tmp = os.path.dirname(ds.dataset_dir)
    for year in PALSAR_YEARS:
        chips.assign_input_sources(ds, "palsar", os.path.join(tmp, f"palsar_{year}.tif"),
                                   dates=(f"{year}-06-01", f"{year}-10-31"), chip_ids=[big])
    insert_labels(ds, "kind", [chip_label(big, 1, "2007-01-01", "2020-12-31", "confirmed", value=2)])
    return big


def test_mixed_chip_sizes(scene, tmp_path):
    ds, _ = scene
    big = _mixed_sizes(ds)
    with pytest.raises(rsgispy.RSGISPyException, match="same size.*fmt='webdataset'"):
        _export(ds, tmp_path / "zarr", target="kind", inputs=["palsar"], variants="nearest", fmt="zarr")
    assert not os.path.exists(tmp_path / "zarr")
    path = _export(ds, tmp_path / "wds", target="kind", inputs=["palsar"], variants="nearest")
    pack = chips.open_training_pack(path)
    assert pack.splits == ["train", "test", "unassigned"]
    assert pack.manifest["inputs"]["palsar"]["shape"] is None
    smpl = pack.read_sample("unassigned", 0)
    assert smpl["chip_id"] == big and smpl["inputs"]["palsar"].shape == (2, 32, 32)
    assert smpl["meta"]["split"] is None and smpl["label"] == 2
    assert chips.validate_training_pack(path).empty


# ---------------------------------------------------------------------------
# Manifest and checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FMTS)
def test_manifest(scene, tmp_path, fmt):
    ds, _ = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", use_pbar=False)
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt=fmt, stats=stats,
                   valid_between=("2007-01-01", "2012-12-31"))
    with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fp:
        manifest = json.load(fp)
    assert manifest["type"] == _schema.PACK_TYPE and manifest["pack_version"] == _schema.PACK_VERSION
    assert manifest["encoding"] == fmt and manifest["dataset"]["id"] == ds.spec.id
    assert manifest["target"]["name"] == "mangrove" and manifest["target"]["spec"]["task"] == "segmentation"
    assert manifest["target"]["dtype"] == "uint8" and manifest["target"]["shape"] == [16, 16]
    assert manifest["selection"]["statuses"] == ["confirmed", "corrected"]
    assert manifest["selection"]["filters"] == {"valid_between": ["2007-01-01", "2012-12-31"]}
    assert manifest["stats"]["palsar"] == stats
    listed = {f["path"]: f for f in manifest["files"]}
    on_disk = {os.path.relpath(os.path.join(r, f), path).replace(os.sep, "/")
               for r, _, fs in os.walk(path) for f in fs} - {"manifest.json"}
    assert set(listed) == on_disk
    for rel, entry in listed.items():
        assert entry["size"] == os.path.getsize(os.path.join(path, rel))
        assert entry["sha256"] == chips.file_sha256(os.path.join(path, rel))
    for split, info in manifest["splits"].items():
        assert info["sample_table"] == f"samples/{split}.jsonl"
        assert info["sample_table_sha256"] == listed[info["sample_table"]]["sha256"]
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(_schema.manifest_json_schema()).validate(manifest)
    sample_schema = jsonschema.Draft202012Validator(_schema.sample_json_schema())
    pack = chips.open_training_pack(path)
    for split in pack.splits:
        for rec in pack.sample_records(split):
            sample_schema.validate(rec)


def test_validate_training_pack(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_size=4)
    assert chips.validate_training_pack(path).empty
    shard = os.path.join(path, "shards", "train-000001.tar")
    data = bytearray(open(shard, "rb").read())
    data[700] ^= 0xFF
    with open(shard, "wb") as fp:
        fp.write(bytes(data))
    issues = chips.validate_training_pack(path)
    assert list(issues["check"]) == ["file_hash"] and issues["file"].iloc[0] == "shards/train-000001.tar"
    assert chips.validate_training_pack(path, check_hashes=False).empty
    with open(os.path.join(path, "notes.txt"), "w", encoding="utf-8") as fp:
        fp.write("extra")
    os.remove(os.path.join(path, "shards", "test-000000.tar"))
    with open(os.path.join(path, "samples", "train.jsonl"), "a", encoding="utf-8") as fp:
        fp.write("{}\n")
    found = chips.validate_training_pack(path, check_hashes=False)
    assert set(found["check"]) == {"file_missing", "file_size", "file_unlisted", "sample_table"}
    assert set(found.loc[found["check"] == "file_unlisted", "level"]) == {"warning"}
    os.remove(os.path.join(path, "manifest.json"))
    assert list(chips.validate_training_pack(path)["check"]) == ["manifest"]


def test_validate_zarr_rows(scene, tmp_path):
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt="zarr")
    meta_file = os.path.join(path, "pack.zarr", "test", "label", "zarr.json")
    with open(meta_file, encoding="utf-8") as fp:
        meta = json.load(fp)
    meta["shape"][0] = 3
    with open(meta_file, "w", encoding="utf-8") as fp:
        json.dump(meta, fp)
    found = chips.validate_training_pack(path, check_hashes=False)
    assert set(found["check"]) == {"file_size", "storage"}


def test_export_errors_and_overwrite(scene, tmp_path):
    ds, _ = scene
    with pytest.raises(rsgispy.RSGISPyException, match="fmt must be"):
        _export(ds, tmp_path / "x", target="mangrove", fmt="hdf5")
    with pytest.raises(rsgispy.RSGISPyException, match="WebDataset packs only"):
        _export(ds, tmp_path / "x", target="mangrove", fmt="zarr", shard_max_bytes=10)
    with pytest.raises(rsgispy.RSGISPyException, match="No samples"):
        _export(ds, tmp_path / "x", target="mangrove", inputs=["palsar"], valid_on="1990-01-01")
    with pytest.raises(rsgispy.RSGISPyException, match="Unknown selection option"):
        _export(ds, tmp_path / "x", target="mangrove", inputs=["palsar"], valid_from="2000-01-01")
    assert not os.path.exists(tmp_path / "x")
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], splits="test")
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"])
    _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], overwrite=True)
    assert chips.open_training_pack(path).splits == ["train", "test"]
    assert [p for p in os.listdir(tmp_path) if p.startswith("pack")] == ["pack"]
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(rsgispy.RSGISPyException, match="not a training pack"):
        _export(ds, other, target="mangrove", inputs=["palsar"], overwrite=True)
    with pytest.raises(rsgispy.RSGISPyException, match="no split 'validate'"):
        chips.open_training_pack(path).n_samples("validate")


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def _items_by_key(dataset):
    return {item["sample_key"]: item for item in (dataset[k] for k in range(len(dataset)))}


def test_torch_pack_dataset_zarr(scene, tmp_path):
    torch = pytest.importorskip("torch")
    ds, _ = scene
    stats = chips.calc_norm_stats(ds, "palsar", target="mangrove", use_pbar=False)
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt="zarr", stats=stats)
    tds = chips.TorchPackDataset(path, "train", stats="pack")
    assert isinstance(tds, chips.TorchPackDataset) and not isinstance(tds, torch.utils.data.IterableDataset)
    assert len(tds) == 11
    ref = _items_by_key(chips.TorchChipDataset(ds, "mangrove", inputs=["palsar"], variants="all", stats=stats))
    got = _items_by_key(tds)
    assert sorted(got) == sorted(ref)
    for key, item in got.items():
        for name in ("label", "label_valid", "weight"):
            assert torch.equal(item[name], ref[key][name]), name
        assert torch.allclose(item["inputs"]["palsar"], ref[key]["inputs"]["palsar"])
        assert torch.equal(item["valid"]["palsar"], ref[key]["valid"]["palsar"])
    loader = torch.utils.data.DataLoader(tds, batch_size=4, shuffle=True)
    assert tuple(next(iter(loader))["inputs"]["palsar"].shape) == (4, 2, 16, 16)
    copy = pickle.loads(pickle.dumps(tds))
    assert copy[2]["sample_key"] == tds[2]["sample_key"]


def test_torch_pack_dataset_chip_targets(scene, tmp_path):
    torch = pytest.importorskip("torch")
    ds, ids = scene
    for target in ("kind", "tags", "height"):
        path = _export(ds, tmp_path / target, target=target, inputs=["palsar"], variants="nearest", fmt="zarr")
        got = _items_by_key(chips.TorchPackDataset(path, "train"))
        ref = _items_by_key(chips.TorchChipDataset(ds, target, inputs=["palsar"], variants="nearest"))
        assert sorted(got) == sorted(ref)
        for key, item in got.items():
            assert torch.equal(item["label"], ref[key]["label"]), target


def test_torch_pack_dataset_webdataset(scene, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_size=2)
    pack = chips.open_training_pack(path)
    want = sorted(r["sample_key"] for r in pack.sample_records("train"))
    tds = chips.TorchPackDataset(path, "train", rnd_seed=1, shuffle_buffer=3)
    assert isinstance(tds, chips.TorchPackDataset) and isinstance(tds, torch.utils.data.IterableDataset)
    assert len(tds) == 11
    first = [item["sample_key"] for item in tds]
    assert sorted(first) == want and first == [item["sample_key"] for item in tds]
    tds.set_epoch(1)
    assert sorted(item["sample_key"] for item in tds) == want
    assert [item["sample_key"] for item in tds] != first
    plain = chips.TorchPackDataset(path, "train", shuffle_buffer=0)
    assert [item["sample_key"] for item in plain] == [r["sample_key"] for r in pack.sample_records("train")]
    # readers share the shards (6 shards), or the samples when there are more readers than shards
    from rsgispy.ml.chips import torch as chips_torch  # pylint: disable=import-outside-toplevel

    for n_workers in (2, 4, 8):
        seen = []
        for worker in range(n_workers):
            info = types.SimpleNamespace(num_workers=n_workers, id=worker, seed=100 + worker)
            monkeypatch.setattr(chips_torch.torch.utils.data, "get_worker_info", lambda info=info: info)
            seen += [item["sample_key"] for item in tds]
        assert sorted(seen) == want, n_workers
    monkeypatch.undo()
    with pytest.raises(TypeError):
        tds[0]  # pylint: disable=pointless-statement


def test_torch_pack_dataset_dataloader_workers(scene, tmp_path):
    torch = pytest.importorskip("torch")
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], shard_size=2)
    tds = chips.TorchPackDataset(path, "train", rnd_seed=2, shuffle_buffer=4)
    loader = torch.utils.data.DataLoader(tds, batch_size=None, num_workers=2)
    keys = [item["sample_key"] for item in loader]
    want = sorted(r["sample_key"] for r in chips.open_training_pack(path).sample_records("train"))
    assert sorted(keys) == want


def test_torch_pack_dataset_checks(scene, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    ds, _ = scene
    path = _export(ds, tmp_path / "pack", target="mangrove", inputs=["palsar"], fmt="zarr")
    with pytest.raises(rsgispy.RSGISPyException, match="no normalisation statistics"):
        chips.TorchPackDataset(path, "train", stats="pack")
    raw = chips.calc_norm_stats(ds, "palsar", target="mangrove", apply_scale=False, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="apply_scale=False"):
        chips.TorchPackDataset(path, "train", stats=raw)
    assert len(chips.TorchPackDataset(path, "train", stats=raw, apply_scale=False)) == 11
    from rsgispy.ml.chips import torch as chips_torch  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(chips_torch, "HAVE_TORCH", False)
    with pytest.raises(rsgispy.RSGISPyException, match=r"rsgispy\[torch\]"):
        chips.TorchPackDataset(path, "train")
