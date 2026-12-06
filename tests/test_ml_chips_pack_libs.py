"""
Tests for the optional libraries of training packs (rsgispy.ml.chips._libs):
when the ``webdataset`` library and zarr-python are used, and that packs
written by them and by rsgispy's own implementation are the same packs.
"""

import json
import os
import sys
import types

import numpy as np
import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _libs, _zarr, packs

from chips_scene import build_train_scene

FMTS = ("webdataset", "zarr")


@pytest.fixture
def scene(tmp_path):
    return build_train_scene(tmp_path)


def _use(monkeypatch, own):
    """Use rsgispy's own implementation (``own``) or the libraries, which must be installed."""
    for name, (_, var) in _libs.LIBRARIES.items():
        if own:
            monkeypatch.setenv(var, "1")
        else:
            monkeypatch.delenv(var, raising=False)
            if _libs.library(name) is None:
                pytest.skip(f"{name} is not installed")


def _export(ds, out, fmt, **kwargs):
    return chips.export_training_pack(ds, str(out), target="mangrove", inputs=["palsar", "s2"], fmt=fmt,
                                      shard_size=4, use_pbar=False, rnd_seed=5, **kwargs)


def _exports(ds, tmp_path, monkeypatch, fmt):
    """The pack written by rsgispy's own implementation (key True) and by the library (False)."""
    paths = {}
    for own in (True, False):
        _use(monkeypatch, own)
        paths[own] = _export(ds, tmp_path / f"own_{own}", fmt)
    return paths


def _tree(path):
    """The files of a pack: relative path to bytes."""
    found = {}
    for root, _, fnames in os.walk(path):
        for fname in fnames:
            full = os.path.join(root, fname)
            with open(full, "rb") as fp:
                found[os.path.relpath(full, path).replace(os.sep, "/")] = fp.read()
    return found


def _metadata(data):
    """A zarr.json, less what the writers may write differently and mean the same by."""
    meta = json.loads(data)
    if meta.get("storage_transformers") == []:
        del meta["storage_transformers"]
    one_byte = meta.get("node_type") == "array" and np.dtype(meta["data_type"]).itemsize == 1

    def walk(codecs):
        for codec in codecs:
            if codec["name"] == "bytes" and one_byte:
                codec.pop("configuration", None)  # the byte order of one-byte values
            elif codec["name"] == "sharding_indexed":
                walk(codec["configuration"]["codecs"])

    walk(meta.get("codecs", []))
    return meta


def _same(got, want):
    assert got["sample_key"] == want["sample_key"]
    for part in ("inputs", "valid"):
        assert sorted(got[part]) == sorted(want[part])
        for name, arr in want[part].items():
            assert got[part][name].dtype == arr.dtype
            np.testing.assert_array_equal(got[part][name], arr)
    assert type(got["label"]) is type(want["label"])
    np.testing.assert_array_equal(got["label"], want["label"])
    assert got["meta"] == want["meta"]


# ---------------------------------------------------------------------------
# Choosing the implementation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version, want", [
    ("3.4.2", (3, 4, 2)), ("1.0.2rc1", (1, 0, 2)), ("3.10", (3, 10)), (" 2 ", (2,)), ("dev", (0,)), (None, (0,)),
])
def test_version_tuple(version, want):
    assert _libs.version_tuple(version) == want


def test_usable():
    def module(version):
        return types.SimpleNamespace(__version__=version)

    assert _libs.usable(module("3.4"), (3, 4)) and _libs.usable(module("3.10.1"), (3, 4))
    assert _libs.usable(module("3.4"), (3, 4, 0)) and _libs.usable(module("1.0.2"), (1, 0, 2))
    assert not _libs.usable(module("3.3.9"), (3, 4)) and not _libs.usable(module("1.0.1"), (1, 0, 2))
    assert not _libs.usable(types.SimpleNamespace(), (1,))


@pytest.mark.parametrize("name", sorted(_libs.LIBRARIES))
def test_environment_variable_turns_a_library_off(monkeypatch, name):
    var = _libs.LIBRARIES[name][1]
    monkeypatch.delenv(var, raising=False)
    module = _libs.library(name)
    if module is not None:
        assert module.__name__ == name
    for value in ("1", "true", "YES", " on "):
        monkeypatch.setenv(var, value)
        assert _libs.library(name) is None, value
    for value in ("", "0", "false", "No", "off"):
        monkeypatch.setenv(var, value)
        assert _libs.library(name) is module, value


def test_missing_broken_or_old_library_is_not_used(monkeypatch, tmp_path):
    monkeypatch.setattr(_libs, "_LOADED", {})
    for name, minimum in [("rsgispy_no_lib", (1,)), ("rsgispy_broken_lib", (1,)), ("rsgispy_old_lib", (1, 0)),
                          ("rsgispy_new_lib", (1, 0))]:
        monkeypatch.setitem(_libs.LIBRARIES, name, (minimum, f"RSGISPY_DISABLE_{name.upper()}"))
    # an import that fails with an error other than ImportError
    (tmp_path / "rsgispy_broken_lib.py").write_text("raise RuntimeError('broken')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name, version in [("rsgispy_old_lib", "0.9.1"), ("rsgispy_new_lib", "1.2")]:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__name__=name, __version__=version))
    assert _libs.library("rsgispy_no_lib") is None
    assert _libs.library("rsgispy_broken_lib") is None
    assert _libs.library("rsgispy_old_lib") is None
    assert _libs.library("rsgispy_new_lib").__version__ == "1.2"
    assert _libs._LOADED["rsgispy_old_lib"] is None  # pylint: disable=protected-access


# ---------------------------------------------------------------------------
# The same packs either way
# ---------------------------------------------------------------------------


def test_webdataset_library_writes_the_same_bytes(scene, tmp_path, monkeypatch):
    ds, _ = scene
    monkeypatch.setattr(packs, "utc_now_iso", lambda: "2026-01-02T03:04:05Z")
    paths = _exports(ds, tmp_path, monkeypatch, "webdataset")
    trees = {own: _tree(path) for own, path in paths.items()}
    pack = chips.open_training_pack(paths[True])
    shards = [rel for split in pack.splits for rel in pack.split_info(split)["shards"]]
    assert sorted(trees[True]) == sorted(["manifest.json", "samples/test.jsonl", "samples/train.jsonl"] + shards)
    assert trees[True] == trees[False]


def test_zarr_python_writes_the_same_store(scene, tmp_path, monkeypatch):
    ds, _ = scene
    monkeypatch.setattr(packs, "utc_now_iso", lambda: "2026-01-02T03:04:05Z")
    paths = _exports(ds, tmp_path, monkeypatch, "zarr")
    trees = {own: _tree(path) for own, path in paths.items()}
    # the manifests differ only in the sizes and hashes of the files
    manifests = {own: json.loads(tree.pop("manifest.json")) for own, tree in trees.items()}
    listed = {own: sorted(f["path"] for f in manifest.pop("files")) for own, manifest in manifests.items()}
    assert listed[True] == listed[False] == sorted(trees[True]) == sorted(trees[False])
    assert manifests[True] == manifests[False]
    for rel, data in trees[True].items():
        other = trees[False][rel]
        if rel.endswith("/zarr.json"):
            assert _metadata(data) == _metadata(other), rel
        elif "/c/" in rel:
            # zarr-python's gzip records the time of writing, so the chunks differ in their headers
            assert len(data) == len(other), rel
        else:
            assert data == other, rel
    zarr = _libs.library("zarr")
    for split in ("train", "test"):
        for name in ("inputs/palsar", "inputs/s2", "valid/palsar", "valid/s2", "label", "weight"):
            arrays = [reader(os.path.join(path, "pack.zarr", split, name)).read_all()
                      for path in paths.values()
                      for reader in (_zarr.ArrayReader, lambda p: _zarr.LibArrayReader(zarr, p))]
            for arr in arrays[1:]:
                assert arr.dtype == arrays[0].dtype and arr.shape == arrays[0].shape
                np.testing.assert_array_equal(arr, arrays[0])


@pytest.mark.parametrize("fmt", FMTS)
def test_each_implementation_reads_the_other(scene, tmp_path, monkeypatch, fmt):
    ds, _ = scene
    paths = _exports(ds, tmp_path, monkeypatch, fmt)
    ref, n_samples = {}, None
    for path in paths.values():
        for reader_own in (True, False):
            _use(monkeypatch, reader_own)
            assert chips.validate_training_pack(path).empty
            pack = chips.open_training_pack(path)
            n_samples = sum(pack.n_samples(split) for split in pack.splits)
            for split in pack.splits:
                streamed = list(pack.iter_samples(split))
                assert len(streamed) == pack.n_samples(split)
                for idx, smpl in enumerate(streamed):
                    want = ref.setdefault((split, idx), smpl)
                    _same(smpl, want)
                    _same(pack.read_sample(split, idx), want)
            pack.close()
    assert len(ref) == n_samples > 0


def test_lib_array_writer_checks_its_rows(tmp_path, monkeypatch):
    _use(monkeypatch, False)
    zarr = _libs.library("zarr")
    files = packs._FileLog(str(tmp_path))  # pylint: disable=protected-access
    writer = _zarr.create_array(files, "a", 3, (2,), np.uint16, 2, sharded=True, fill_value=0,
                                attributes={"x": 1}, dimension_names=["sample", "v"], lib=zarr)
    assert isinstance(writer, _zarr.LibArrayWriter)
    with pytest.raises(rsgispy.RSGISPyException, match="shape"):
        writer.append(np.zeros(3, np.uint16))
    with pytest.raises(rsgispy.RSGISPyException, match="data type"):
        writer.append(np.zeros(2, np.int32))
    writer.append(np.array([1, 2], np.uint16))
    with pytest.raises(rsgispy.RSGISPyException, match="1 of 3 rows"):
        writer.close()
    writer.append(np.array([3, 4], np.uint16))
    writer.append(np.array([5, 6], np.uint16))
    with pytest.raises(rsgispy.RSGISPyException, match="already has 3 rows"):
        writer.append(np.array([7, 8], np.uint16))
    writer.close()
    assert sorted(files.entries) == ["a/c/0/0", "a/c/1/0", "a/zarr.json"]
    for rel, (size, sha) in files.entries.items():
        assert size == os.path.getsize(files.path(rel)) and sha == chips.file_sha256(files.path(rel))
    reader = _zarr.ArrayReader(files.path("a"))
    assert reader.attrs == {"x": 1} and reader.dimension_names == ["sample", "v"]
    np.testing.assert_array_equal(reader.read_all(), [[1, 2], [3, 4], [5, 6]])
    lib_reader = _zarr.open_array(files.path("a"), zarr)
    assert isinstance(lib_reader, _zarr.LibArrayReader) and len(lib_reader) == 3
    np.testing.assert_array_equal(lib_reader.read_row(2), [5, 6])
    with pytest.raises(IndexError):
        lib_reader.read_row(3)
