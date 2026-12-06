"""
Training packs (:doc:`/formats/training_pack`): frozen, self-describing copies
of a selection of samples, for training without the chip dataset.

* :func:`export_training_pack` writes a pack as WebDataset tar shards
  (``fmt="webdataset"``) or as a Zarr v3 group (``fmt="zarr"``). rsgispy
  writes and reads them with the ``webdataset`` library and zarr-python when
  these are installed, and otherwise with its own implementation, which needs
  only the standard library and numpy (set ``RSGISPY_DISABLE_WEBDATASET`` or
  ``RSGISPY_DISABLE_ZARR`` to ``1`` to use it although a library is
  installed). Either way the files are the same format, which xarray can also
  read.
* :func:`open_training_pack` opens a pack as a :class:`TrainingPack`, and
  :func:`iter_training_pack` reads the samples of a split as
  :func:`~rsgispy.ml.chips.read_sample` returns them.
* :func:`validate_training_pack` checks a pack against its manifest.

:class:`~rsgispy.ml.chips.TorchPackDataset` reads a pack in PyTorch.
"""

import io
import json
import os
import posixpath
import shutil
import tarfile
import uuid
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _libs, _raster, _schema, _zarr
from rsgispy.ml.chips._hash import HashingWriter, file_sha256
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.extract import _n_workers, _worker_dataset, chip_box
from rsgispy.ml.chips.labels import label_valid_mask
from rsgispy.ml.chips.reader import (
    input_names,
    read_sample_rows,
    resolve_statuses,
    sample_tables,
    select_samples,
)
from rsgispy.ml.chips.spec import TargetSpec, parse_version, utc_now_iso
from rsgispy.ml.chips.stats import read_norm_stats

__all__ = [
    "TrainingPack",
    "export_training_pack",
    "open_training_pack",
    "iter_training_pack",
    "validate_training_pack",
    "PACK_CHECKS",
]

PACK_CHECKS: Dict[str, Tuple[str, str]] = {
    "manifest": ("error", "manifest.json is missing or unreadable, or is not a training pack manifest "
                 "this rsgispy reads."),
    "file_missing": ("error", "A file listed in the manifest does not exist."),
    "file_size": ("error", "A file's size differs from the manifest."),
    "file_hash": ("error", "With check_hashes: a file's SHA-256 differs from the manifest."),
    "file_unlisted": ("warning", "A file in the pack folder is not listed in the manifest."),
    "sample_table": ("error", "A sample table is missing or malformed, or disagrees with the manifest "
                     "(number of samples, positions, keys or SHA-256)."),
    "storage": ("error", "The stored samples disagree with the sample table: tar members missing or "
                "in another shard, or Zarr arrays with the wrong number of rows."),
}
"""Check name to (level, description), for :func:`validate_training_pack`."""

_SCALED_TASKS = ("pixel_regression", "chip_regression")
_LABEL_FILTERS = ("valid_on", "valid_between", "active_only", "min_valid_frac", "exclude_qa_flags")
_TAR_FORMAT = tarfile.PAX_FORMAT
_TAR_BLOCK = 512


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _isnull(val: Any) -> bool:
    return val is None or (isinstance(val, float) and np.isnan(val))


def _num(val: Any) -> Optional[float]:
    return None if _isnull(val) else float(val)


def _int(val: Any) -> Optional[int]:
    return None if _isnull(val) else int(val)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def _load_npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def _line(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _rel_path(root: str, rel: str) -> str:
    return os.path.join(root, *rel.split("/"))


def _brace_pattern(shards: Sequence[str]) -> str:
    """A ``webdataset`` brace pattern for numbered shards (``<split>-NNNNNN.tar``)."""
    if len(shards) == 1:
        return shards[0]
    first, last = shards[0], shards[-1]
    stem, num_first = first[: -len("000000.tar")], first[-len("000000.tar"): -len(".tar")]
    num_last = last[-len("000000.tar"): -len(".tar")]
    return f"{stem}{{{num_first}..{num_last}}}.tar"


class _FileLog:
    """Files written under a folder, with their sizes and SHA-256 (for the manifest)."""

    def __init__(self, root: str) -> None:
        self.root = root
        self.entries: Dict[str, Tuple[int, str]] = {}

    def path(self, rel: str) -> str:
        """The full path of the relative path ``rel``."""
        return _rel_path(self.root, rel)

    def open(self, rel: str) -> "_LoggedWriter":
        """Open a new file at the relative path ``rel``."""
        path = self.path(rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return _LoggedWriter(self, rel, path)

    def add_file(self, rel: str) -> None:
        """Log a file that a library wrote (zarr-python)."""
        path = self.path(rel)
        self.entries[rel] = (os.path.getsize(path), file_sha256(path))

    def write_bytes(self, rel: str, data: bytes) -> None:
        """Write a whole file."""
        out = self.open(rel)
        out.write(data)
        out.close()

    def records(self) -> List[Dict[str, Any]]:
        """The ``files`` of the manifest, sorted by path."""
        return [{"path": rel, "size": size, "sha256": sha}
                for rel, (size, sha) in sorted(self.entries.items())]


class _LoggedWriter(HashingWriter):
    def __init__(self, log: _FileLog, rel: str, path: str) -> None:
        super().__init__(path)
        self._log = log
        self._rel = rel

    def close(self) -> Tuple[int, str]:
        size, sha = super().close()
        self._log.entries[self._rel] = (size, sha)
        return size, sha


# ---------------------------------------------------------------------------
# Labels and scaling
# ---------------------------------------------------------------------------


def _chip_label(tspec: TargetSpec, label: Any) -> Any:
    """A chip label as packs store it: an int, a sorted list of ints, a float or a list of floats."""
    if tspec.task == "chip_classification":
        return int(label)
    if tspec.task == "chip_multilabel":
        return sorted(int(v) for v in label)
    vals = [float(v) for v in (label if isinstance(label, (list, tuple, np.ndarray)) else [label])]
    if len(vals) != tspec.n_outputs:
        raise rsgispy.RSGISPyException(
            f"A label has {len(vals)} value(s); the target has n_outputs = {tspec.n_outputs}."
        )
    return vals[0] if tspec.n_outputs == 1 else vals


def _input_scaled(ispec: Any, apply_scale: bool) -> bool:
    bands = [ispec.bands[i] for i in ispec.data_band_idxs]
    return bool(apply_scale) and any(b.scale is not None or b.offset is not None for b in bands)


def _target_scaled(tspec: TargetSpec, apply_scale: bool) -> bool:
    return (bool(apply_scale) and tspec.task in _SCALED_TASKS
            and (tspec.scale is not None or tspec.offset is not None))


def _scale_image(arr: np.ndarray, valid: np.ndarray, scales: Sequence[Optional[float]],
                 offsets: Sequence[Optional[float]]) -> np.ndarray:
    """Apply band scales and offsets as :func:`~rsgispy.ml.chips.read_sample` does."""
    if arr.ndim == 4:
        return np.stack([_scale_image(a, v, scales, offsets) for a, v in zip(arr, valid, strict=True)])
    out = arr.astype("float64")
    for idx, (scale, offset) in enumerate(zip(scales, offsets, strict=True)):
        out[idx] = out[idx] * (1.0 if scale is None else float(scale)) + (
            0.0 if offset is None else float(offset))
    out[:, ~valid] = np.nan
    return out.astype("float32")


def _scale_label(label: Any, tspec: TargetSpec) -> Any:
    """Apply a regression target's scale and offset as :func:`~rsgispy.ml.chips.read_sample` does."""
    scale = 1.0 if tspec.scale is None else tspec.scale
    offset = 0.0 if tspec.offset is None else tspec.offset
    if tspec.task == "pixel_regression":
        arr = np.asarray(label)
        arr3 = arr[None] if arr.ndim == 2 else arr
        valid = label_valid_mask(arr3, tspec.nodata, tspec.ignore_value)
        out = arr3.astype("float32") * scale + offset
        out[:, ~valid] = np.nan
        return out[0] if arr.ndim == 2 else out
    if isinstance(label, list):
        return [float(v) * scale + offset for v in label]
    return float(label) * scale + offset


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _read_batch(args: Tuple[Dict[str, Any], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Worker: read a batch of samples."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel

    common, batch = args
    ds = _worker_dataset(common)
    out = []
    with _raster.RasterCache() as cache:
        for task in batch:
            out.append(read_sample_rows(ds, common["target"], common["names"],
                                        SimpleNamespace(**task["lab"]), SimpleNamespace(**task["chip"]),
                                        task["rows"], task["chosen"], common["apply_scale"], cache))
    return out


def _read_samples(ds: ChipDataset, common: Dict[str, Any], tasks: List[Dict[str, Any]], lab_rows: Any,
                  chip_rows: Any, in_rows: Any, n_jobs: int) -> Iterator[Dict[str, Any]]:
    """Read the samples in order; with several workers, a few batches ahead."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    n_workers = _n_workers(n_jobs)
    if n_workers == 1:
        with _raster.RasterCache() as cache:
            for task in tasks:
                yield read_sample_rows(ds, common["target"], common["names"], lab_rows[task["label_id"]],
                                       chip_rows[task["chip_id"]], in_rows[task["chip_id"]], task["chosen"],
                                       common["apply_scale"], cache)
        return
    size = max(1, min(32, -(-len(tasks) // (n_workers * 4))))
    batches = []
    for start in range(0, len(tasks), size):
        batch = []
        for task in tasks[start:start + size]:
            batch.append({"lab": vars(lab_rows[task["label_id"]]), "chip": vars(chip_rows[task["chip_id"]]),
                          "rows": in_rows[task["chip_id"]], "chosen": task["chosen"]})
        batches.append(batch)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        pending: deque = deque()
        todo = iter(batches)
        for batch in todo:
            pending.append(executor.submit(_read_batch, (common, batch)))
            if len(pending) >= n_workers * 2:
                break
        while pending:
            result = pending.popleft().result()
            nxt = next(todo, None)
            if nxt is not None:
                pending.append(executor.submit(_read_batch, (common, nxt)))
            yield from result


def _tar_size(name: str, size: int) -> int:
    info = tarfile.TarInfo(name)
    info.size = size
    header = len(info.tobuf(_TAR_FORMAT, "utf-8", "surrogateescape"))
    return header + -(-size // _TAR_BLOCK) * _TAR_BLOCK


class _WdsSplitWriter:
    """
    Write a split as tar shards, with the ``webdataset`` library's
    ``TarWriter`` if ``wds`` (its module) is given, else with :mod:`tarfile`.
    Both write the same bytes.
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, files: _FileLog, split: str, shard_size: int, shard_max_bytes: Optional[int],
                 mtime: int, wds: Any = None) -> None:
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.files = files
        self.split = split
        self.shard_size = shard_size
        self.shard_max_bytes = shard_max_bytes
        self.mtime = mtime
        self.wds = wds
        self.shards: List[str] = []
        self._fp: Optional[_LoggedWriter] = None
        self._tar: Any = None
        self._n = 0
        self._bytes = 0

    def _open_tar(self, fp: _LoggedWriter) -> Any:
        if self.wds is None:
            return tarfile.open(fileobj=fp, mode="w", format=_TAR_FORMAT)
        # members as the specification has them; one member per write keeps their order
        return self.wds.TarWriter(fp, user="", group="", mode=0o444, compress=False, encoder=False,
                                  mtime=self.mtime, format="PAX_FORMAT")

    def _add_member(self, key: str, name: str, data: bytes) -> None:
        if self.wds is not None:
            self._tar.write({"__key__": key, name[len(key) + 1:]: data})
            return
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mtime = self.mtime
        info.mode = 0o444
        info.uname = info.gname = ""
        self._tar.addfile(info, io.BytesIO(data))

    def _next_shard(self) -> str:
        return f"{_schema.PACK_SHARDS_DIR}/{self.split}-{len(self.shards):06d}.tar"

    def _close_shard(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._fp.close()
            self._tar, self._fp = None, None

    def add(self, rec: Dict[str, Any], members: List[Tuple[str, bytes]]) -> None:
        """Add a sample: its data members (the record member is added last)."""
        names = [name for name, _ in members] + [f"{rec['sample_key']}.json"]
        size = sum(_tar_size(name, len(data)) for name, data in members)
        rec.update(shard=self.shards[-1] if self._tar is not None else self._next_shard(), members=names)
        size += _tar_size(names[-1], len(_line(rec)))
        if self._tar is not None and (
            self._n >= self.shard_size
            or (self.shard_max_bytes is not None and self._bytes + size > self.shard_max_bytes)
        ):
            self._close_shard()
        if self._tar is None:
            rel = self._next_shard()
            self.shards.append(rel)
            self._fp = self.files.open(rel)
            self._tar = self._open_tar(self._fp)
            self._n, self._bytes = 0, 0
            rec["shard"] = rel
        for name, data in members + [(names[-1], _line(rec))]:
            self._add_member(rec["sample_key"], name, data)
        self._n += 1
        self._bytes += size

    def close(self) -> Dict[str, Any]:
        """Finish the split; returns its manifest entry (without the sample table)."""
        self._close_shard()
        return {"shards": list(self.shards), "shard_pattern": _brace_pattern(self.shards)}


def _sample_members(rec: Dict[str, Any], smpl: Dict[str, Any], names: Sequence[str],
                    tspec: TargetSpec) -> List[Tuple[str, bytes]]:
    key = rec["sample_key"]
    members = []
    for name in names:
        members.append((f"{key}.{name}.npy", _npy_bytes(smpl["inputs"][name])))
        members.append((f"{key}.{name}.valid.npy", _npy_bytes(np.asarray(smpl["valid"][name], dtype=np.uint8))))
    if tspec.is_pixel:
        members.append((f"{key}.label.npy", _npy_bytes(np.asarray(smpl["label"]))))
    else:
        value = _chip_label(tspec, smpl["label"])
        members.append((f"{key}.label.json", _line({"values" if isinstance(value, list) else "value": value})))
    return members


def _dim_names(name: str, shape: Sequence[int], steps: bool) -> List[str]:
    dims = ["sample"] + ([f"{name}_step"] if steps else []) + [f"{name}_band", f"{name}_y", f"{name}_x"]
    return dims[: len(shape) + 1]


class _ZarrSplitWriter:
    """
    Write a split as a group of a Zarr v3 store, with zarr-python if ``lib``
    (its module) is given; arrays are created at the first sample.
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, files: _FileLog, split: str, n_rows: int, shard_size: int, names: Sequence[str],
                 info: Mapping[str, Any], lib: Any = None) -> None:
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.files = files
        self.group = f"{_schema.PACK_ZARR_DIR}/{split}"
        self.n_rows = n_rows
        self.rows = min(shard_size, n_rows)
        self.names = list(names)
        self.info = info
        self.lib = lib
        self.arrays: Dict[str, Any] = {}
        _zarr.create_group(files, self.group, {"split": split, "n_samples": n_rows}, lib)
        _zarr.create_group(files, f"{self.group}/inputs", lib=lib)
        _zarr.create_group(files, f"{self.group}/valid", lib=lib)

    def _array(self, rel: str, shape: Sequence[int], dtype: Any, sharded: bool, fill_value: Any,
               attributes: Mapping[str, Any], dimension_names: Sequence[str]) -> Any:
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        return _zarr.create_array(self.files, f"{self.group}/{rel}", self.n_rows, shape, dtype, self.rows,
                                  sharded=sharded, fill_value=fill_value, attributes=attributes,
                                  dimension_names=dimension_names, lib=self.lib)

    def _create(self, smpl: Dict[str, Any], label: np.ndarray) -> None:
        tspec: TargetSpec = self.info["tspec"]
        for name in self.names:
            arr = np.asarray(smpl["inputs"][name])
            ispec = self.info["ispecs"][name]
            steps = ispec.n_steps > 1
            scaled = self.info["inputs"][name]["scaled"]
            nodata = self.info["inputs"][name]["nodata"]
            fill = np.nan if arr.dtype.kind == "f" and (scaled or nodata is None) else (nodata or 0)
            attrs = {k: self.info["inputs"][name][k] for k in ("bands", "scale", "offset", "nodata", "scaled")}
            attrs["input"] = name
            self.arrays[f"inputs/{name}"] = self._array(f"inputs/{name}", arr.shape, arr.dtype, True, fill, attrs,
                                                        _dim_names(name, arr.shape, steps))
            vshape = np.asarray(smpl["valid"][name]).shape
            vdims = ["sample"] + ([f"{name}_step"] if steps else []) + [f"{name}_y", f"{name}_x"]
            self.arrays[f"valid/{name}"] = self._array(f"valid/{name}", vshape, np.uint8, True, 0,
                                                       {"input": name, "meaning": "1 = valid pixel"}, vdims)
        lattrs = {"target": self.info["target"], "task": tspec.task,
                  "classes": [c.value for c in tspec.classes] if tspec.classes else None,
                  "nodata": _num(tspec.nodata), "ignore_value": _num(tspec.ignore_value), "unit": tspec.unit,
                  "scaled": self.info["target_scaled"]}
        if tspec.is_pixel:
            dims = ["sample", "y", "x"] if label.ndim == 2 else ["sample", "output", "y", "x"]
            fill = np.nan if label.dtype.kind == "f" else (tspec.nodata if tspec.nodata is not None else 0)
            self.arrays["label"] = self._array("label", label.shape, label.dtype, True, fill, lattrs, dims)
        else:
            dims = ["sample"] + (["class" if tspec.task == "chip_multilabel" else "output"] if label.ndim else [])
            fill = np.nan if label.dtype.kind == "f" else 0
            self.arrays["label"] = self._array("label", label.shape, label.dtype, False, fill, lattrs, dims)
        self.arrays["weight"] = self._array("weight", (), np.float32, False, np.nan, {"meaning": "sample weight"},
                                            ["sample"])

    def _label_array(self, smpl: Dict[str, Any]) -> np.ndarray:
        tspec: TargetSpec = self.info["tspec"]
        if tspec.is_pixel:
            return np.asarray(smpl["label"])
        value = _chip_label(tspec, smpl["label"])
        if tspec.task == "chip_classification":
            return np.asarray(value, dtype=np.int64)
        if tspec.task == "chip_multilabel":
            pos = {v: k for k, v in enumerate(tspec.class_values)}
            unknown = [v for v in value if v not in pos]
            if unknown:
                raise rsgispy.RSGISPyException(
                    f"Label '{smpl['label_id']}' has the value {unknown[0]}, which is not one of the "
                    "target's classes; a Zarr pack stores multi-label targets as multi-hot vectors."
                )
            hot = np.zeros(len(pos), dtype=np.uint8)
            hot[[pos[v] for v in value]] = 1
            return hot
        return np.asarray(value, dtype=np.float64)

    def add(self, rec: Dict[str, Any], smpl: Dict[str, Any]) -> None:
        """Add the next sample."""
        label = self._label_array(smpl)
        if not self.arrays:
            self._create(smpl, label)
        for name in self.names:
            self.arrays[f"inputs/{name}"].append(np.asarray(smpl["inputs"][name]))
            self.arrays[f"valid/{name}"].append(np.asarray(smpl["valid"][name], dtype=np.uint8))
        self.arrays["label"].append(label)
        weight = rec.get("weight")
        self.arrays["weight"].append(np.float32(np.nan if weight is None else weight))

    def close(self) -> Dict[str, Any]:
        """Finish the split; returns its manifest entry (without the sample table)."""
        for arr in self.arrays.values():
            arr.close()
        return {"group": self.group}


def _sample_shapes(ds: ChipDataset, target: str, names: Sequence[str], chips: Mapping[str, Any]
                   ) -> Dict[str, Dict[str, Tuple[int, ...]]]:
    """Chip id to the shape of each input's array and of the label (pixel tasks)."""
    tspec = ds.spec.targets[target]
    out = {}
    for chip_id, chip in chips.items():
        box = chip_box(chip)
        shapes = {}
        for name in names:
            ispec = ds.spec.inputs[name]
            n_rows, n_cols = _raster.box_shape(box, ds.spec.input_res(name))
            lead = (ispec.n_steps,) if ispec.n_steps > 1 else ()
            shapes[name] = lead + (len(ispec.data_band_idxs), n_rows, n_cols)
        if tspec.is_pixel:
            n_rows, n_cols = _raster.box_shape(box, ds.spec.target_res(target))
            lead = (tspec.n_outputs,) if tspec.task == "pixel_regression" and tspec.n_outputs > 1 else ()
            shapes["label"] = lead + (n_rows, n_cols)
        out[chip_id] = shapes
    return out


def _uniform(shapes: Mapping[str, Mapping[str, Tuple[int, ...]]], key: str) -> Optional[List[int]]:
    found = {s[key] for s in shapes.values()}
    return list(next(iter(found))) if len(found) == 1 else None


def _pack_stats(ds: ChipDataset, stats: Any, names: Sequence[str]) -> Dict[str, Any]:
    if stats is None:
        return {}
    items = list(stats) if isinstance(stats, (list, tuple)) else [stats]
    out: Dict[str, Any] = {}
    for item in items:
        data = read_norm_stats(item, ds)
        name = data["input"]
        if name not in names:
            raise rsgispy.RSGISPyException(
                f"The statistics are of input '{name}', which is not in the pack (inputs: {', '.join(names)})."
            )
        n_bands = len(ds.spec.inputs[name].data_band_idxs)
        if len(data["bands"]) != n_bands:
            raise rsgispy.RSGISPyException(
                f"The statistics of input '{name}' have {len(data['bands'])} band(s); the input has {n_bands}."
            )
        if name in out:
            raise rsgispy.RSGISPyException(f"Two sets of statistics were given for input '{name}'.")
        out[name] = data
    return out


def _is_pack(path: str) -> bool:
    manifest = os.path.join(path, _schema.PACK_MANIFEST_FILE)
    try:
        with open(manifest, encoding="utf-8") as fp:
            return json.load(fp).get("type") == _schema.PACK_TYPE
    except (OSError, ValueError, AttributeError):
        return False


def _check_out_dir(out_dir: str, overwrite: bool) -> None:
    if not os.path.exists(out_dir):
        return
    if not os.path.isdir(out_dir):
        raise rsgispy.RSGISPyException(f"'{out_dir}' exists and is not a folder.")
    if not os.listdir(out_dir):
        return
    if not overwrite:
        raise rsgispy.RSGISPyException(
            f"'{out_dir}' already exists; use overwrite=True to replace a training pack."
        )
    if not _is_pack(out_dir):
        raise rsgispy.RSGISPyException(
            f"'{out_dir}' is not empty and is not a training pack, so it is not replaced."
        )


def _swap_in(tmp_dir: str, out_dir: str) -> None:
    old = None
    if os.path.exists(out_dir):
        old = f"{out_dir}.old-{uuid.uuid4().hex[:8]}"
        os.replace(out_dir, old)
    os.replace(tmp_dir, out_dir)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _json_filters(filters: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, val in filters.items():
        if isinstance(val, tuple):
            val = list(val)
        out[key] = val
    return out


def export_training_pack(
    ds: Union[ChipDataset, PathLike],
    out_dir: PathLike,
    *,
    target: str,
    fmt: str = "webdataset",
    inputs: Optional[Union[str, Sequence[str]]] = None,
    variants: str = "all",
    splits: Optional[Union[str, Sequence[str]]] = None,
    statuses: Optional[Union[str, Sequence[str]]] = None,
    shard_size: int = 1000,
    shard_max_bytes: Optional[int] = None,
    apply_scale: bool = False,
    shuffle: bool = True,
    stats: Any = None,
    rnd_seed: Optional[int] = None,
    n_jobs: int = 1,
    overwrite: bool = False,
    use_pbar: bool = True,
    **label_filters: Any,
) -> str:
    """
    Write a training pack: a frozen, self-describing copy of the samples of
    :func:`~rsgispy.ml.chips.select_samples`, which can be copied to an HPC
    system or to object storage and read without the dataset
    (:doc:`/formats/training_pack`).

    With ``fmt="webdataset"`` (Default) each split is written as POSIX tar
    shards, read in sequence (by rsgispy, the ``webdataset`` library or any
    tar reader); chips can differ in size. With ``fmt="zarr"`` the pack is a
    Zarr v3 group with a sub-group per split, which allows random access
    (rsgispy, zarr-python or xarray); every chip of an input must be the same
    size.

    rsgispy writes the shards with the ``webdataset`` library and the Zarr
    store with zarr-python when they are installed (``pip install
    rsgispy[chips]``), and otherwise with its own implementation; the files
    follow the same specification either way. Set ``RSGISPY_DISABLE_WEBDATASET``
    or ``RSGISPY_DISABLE_ZARR`` to ``1`` to use rsgispy's own although the
    library is installed. zarr-python writes each shard in one piece, so it
    holds the samples of a shard in memory for each array: lower
    ``shard_size`` to use less memory. rsgispy's own Zarr writer writes each
    sample as it comes.

    Arrays keep the dataset's data types unless ``apply_scale`` is set. The
    samples of chips with no split go into a split called ``unassigned``.
    The pack is written to a temporary folder and moved into place when
    complete.

    :param ds: The dataset (or its folder).
    :param out_dir: Output folder of the pack (normally
                    ``<dataset>/exports/<name>``).
    :param target: The target.
    :param fmt: ``"webdataset"`` (Default) or ``"zarr"``.
    :param inputs: Inputs; the first chooses the variants (Default = the
                   required inputs).
    :param variants: ``"all"`` (Default), ``"random"`` or ``"nearest"`` (see
                     :func:`~rsgispy.ml.chips.select_samples`).
    :param splits: Splits of the chips (Default = every chip).
    :param statuses: Statuses of the labels (Default = the dataset's
                     ``accepted_statuses``; ``"all"`` for every status).
    :param shard_size: Samples per tar shard or per Zarr shard (Default =
                       1000).
    :param shard_max_bytes: WebDataset only: also start a new shard before
                            one would grow past this size.
    :param apply_scale: Apply the bands' ``scale`` and ``offset`` (and those
                        of a regression target) before writing (Default =
                        ``False``: store the values as in the dataset).
    :param shuffle: Shuffle the samples before writing, with ``rnd_seed``
                    (Default = ``True``).
    :param stats: Normalisation statistics to record in the manifest (not
                  applied): a dict, a file, a name in ``dataset.json``, or a
                  list of these (one per input).
    :param rnd_seed: Seed of the variant draws and of the shuffle.
    :param n_jobs: Worker processes that read the samples; ``-1`` uses every
                   core (Default = 1). The pack does not depend on it.
    :param overwrite: Replace an existing training pack at ``out_dir``.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :param label_filters: Other options of
                          :func:`~rsgispy.ml.chips.select_labels`
                          (``valid_on``, ``valid_between``, ``active_only``,
                          ``min_valid_frac``, ``exclude_qa_flags``).
    :return: The pack folder.

    .. code:: python

        from rsgispy.ml.chips import export_training_pack

        pack = export_training_pack("my_chips", "my_chips/exports/mangrove_v1",
                                    target="mangrove", inputs=["s2"], stats="s2_train",
                                    rnd_seed=42, n_jobs=8)
    """
    # pylint: disable=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
    ds = as_dataset(ds)
    tspec = ds.target_spec(target)
    if fmt not in _schema.PACK_ENCODINGS:
        raise rsgispy.RSGISPyException(
            f"fmt must be one of {', '.join(_schema.PACK_ENCODINGS)} (got {fmt!r})."
        )
    names = input_names(ds, inputs)
    if fmt == "webdataset" and "label" in names:
        raise rsgispy.RSGISPyException(
            "An input named 'label' cannot be written to a WebDataset pack: its members would have "
            "the names of the label's. Write a Zarr pack, or rename the input."
        )
    if int(shard_size) < 1:
        raise rsgispy.RSGISPyException("shard_size must be at least 1.")
    if shard_max_bytes is not None:
        if fmt != "webdataset":
            raise rsgispy.RSGISPyException("shard_max_bytes applies to WebDataset packs only.")
        if int(shard_max_bytes) < 1:
            raise rsgispy.RSGISPyException("shard_max_bytes must be at least 1.")
    unknown = sorted(set(label_filters) - set(_LABEL_FILTERS))
    if unknown:
        raise rsgispy.RSGISPyException(f"Unknown selection option(s): {', '.join(unknown)}.")
    out_dir = os.path.abspath(os.fspath(out_dir))
    _check_out_dir(out_dir, overwrite)

    samples = select_samples(ds, target, inputs=names, variants=variants, statuses=statuses, splits=splits,
                             rnd_seed=rnd_seed, **label_filters)
    if samples.empty:
        raise rsgispy.RSGISPyException(
            f"No samples of target '{target}' were selected (check the splits, statuses, filters and "
            "that the labels have matching acquisitions)."
        )
    if shuffle and len(samples) > 1:
        samples = samples.iloc[np.random.default_rng(rnd_seed).permutation(len(samples))]
        samples = samples.reset_index(drop=True)
    lab_rows, chip_rows, in_rows = sample_tables(ds, target, samples)
    pack_split = [s if isinstance(s, str) and s else "unassigned" for s in samples["split"]]
    order = {sp: [k for k, s in enumerate(pack_split) if s == sp] for sp in _schema.PACK_SPLITS}
    order = {sp: idx for sp, idx in order.items() if idx}
    shapes = _sample_shapes(ds, target, names, chip_rows)
    if fmt == "zarr":
        for key in names + (["label"] if tspec.is_pixel else []):
            if _uniform(shapes, key) is None:
                found = sorted({tuple(s[key]) for s in shapes.values()})
                what = f"input '{key}'" if key != "label" else f"target '{target}'"
                raise rsgispy.RSGISPyException(
                    f"A Zarr pack needs every chip of the same size, but the {what} has arrays of "
                    f"{len(found)} shapes ({found[0]}, {found[1]}, …). Write a WebDataset pack "
                    "(fmt='webdataset'), or select chips of one size."
                )
    stats_map = _pack_stats(ds, stats, names)

    target_scaled = _target_scaled(tspec, apply_scale)
    in_info: Dict[str, Dict[str, Any]] = {}
    for name in names:
        ispec = ds.spec.inputs[name]
        bands = [ispec.bands[i] for i in ispec.data_band_idxs]
        in_info[name] = {
            "bands": [b.name for b in bands], "dtype": None, "scaled": _input_scaled(ispec, apply_scale),
            "scale": [b.scale for b in bands], "offset": [b.offset for b in bands],
            "nodata": _num(ispec.nodata), "steps": ispec.n_steps, "res": ds.spec.input_res(name),
            "shape": _uniform(shapes, name),
        }
    label_dtype = {"chip_classification": "int64", "chip_multilabel": "uint8",
                   "chip_regression": "float64"}.get(tspec.task)
    if tspec.is_pixel:
        label_shape = _uniform(shapes, "label")
    elif tspec.task == "chip_multilabel":
        label_shape = [len(tspec.classes)]
    else:
        label_shape = [tspec.n_outputs] if tspec.task == "chip_regression" and tspec.n_outputs > 1 else []
    info = {"tspec": tspec, "target": target, "target_scaled": target_scaled, "inputs": in_info,
            "ispecs": {n: ds.spec.inputs[n] for n in names}}

    created = utc_now_iso()
    mtime = int(pd.Timestamp(created).timestamp())
    # the library that writes the encoding (None: rsgispy's own), chosen once for the whole pack
    lib = _libs.library("webdataset" if fmt == "webdataset" else "zarr")
    tmp_dir = f"{out_dir}.tmp-{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_dir)
    try:
        files = _FileLog(tmp_dir)
        if fmt == "zarr":
            _zarr.create_group(files, _schema.PACK_ZARR_DIR,
                               {"type": _schema.PACK_TYPE, "pack_version": _schema.PACK_VERSION,
                                "target": target, "inputs": list(names)}, lib)
        common = {"dataset_dir": ds.dataset_dir, "spec": ds.spec.to_dict(), "target": target, "names": names,
                  "apply_scale": bool(apply_scale)}
        tasks, task_split = [], []
        srows = samples.to_dict("records")
        for split, idx in order.items():
            for k in idx:
                srow = srows[k]
                tasks.append({"label_id": srow["label_id"], "chip_id": srow["chip_id"],
                              "sample_key": srow["sample_key"],
                              "chosen": {n: int(srow[f"{n}_variant"]) for n in names}})
                task_split.append(split)
        split_info: Dict[str, Dict[str, Any]] = {}
        records: List[Dict[str, Any]] = []
        writer: Any = None
        pbar = rsgispy.get_tqdm()(total=len(tasks), disable=not use_pbar)
        try:
            stream = _read_samples(ds, common, tasks, lab_rows, chip_rows, in_rows, n_jobs)
            for pos, (task, smpl) in enumerate(zip(tasks, stream, strict=True)):
                split = task_split[pos]
                if writer is None or (pos and task_split[pos - 1] != split):
                    if writer is not None:
                        _finish_split(files, task_split[pos - 1], writer, records, split_info)
                    records = []
                    writer = (_WdsSplitWriter(files, split, int(shard_size), shard_max_bytes, mtime, lib)
                              if fmt == "webdataset" else
                              _ZarrSplitWriter(files, split, len(order[split]), int(shard_size), names, info,
                                               lib))
                for name in names:
                    dtype = np.asarray(smpl["inputs"][name]).dtype.name
                    if in_info[name]["dtype"] is None:
                        in_info[name]["dtype"] = dtype
                    elif in_info[name]["dtype"] != dtype:
                        raise rsgispy.RSGISPyException(
                            f"Input '{name}' was read as {in_info[name]['dtype']} for one sample and as "
                            f"{dtype} for another; set the input's dtype in dataset.json."
                        )
                if tspec.is_pixel:
                    dtype = np.asarray(smpl["label"]).dtype.name
                    if label_dtype is None:
                        label_dtype = dtype
                    elif label_dtype != dtype:
                        raise rsgispy.RSGISPyException(
                            f"The labels of target '{target}' were read as {label_dtype} and as {dtype}."
                        )
                rec = _record(task, smpl, len(records), lab_rows[task["label_id"]], chip_rows[task["chip_id"]],
                              names)
                if fmt == "webdataset":
                    writer.add(rec, _sample_members(rec, smpl, names, tspec))
                else:
                    writer.add(rec, smpl)
                records.append(rec)
                pbar.update(1)
            if writer is not None:
                _finish_split(files, task_split[-1], writer, records, split_info)
        finally:
            pbar.close()
        manifest = {
            "type": _schema.PACK_TYPE,
            "pack_version": _schema.PACK_VERSION,
            "encoding": fmt,
            "created": created,
            "rsgispy_version": rsgispy.__version__,
            "dataset": {k: v for k, v in (("id", ds.spec.id), ("version", ds.spec.version),
                                          ("schema_version", ds.spec.schema_version),
                                          ("title", ds.spec.title), ("license", ds.spec.license))
                        if v is not None},
            "target": {"name": target, "spec": tspec.to_dict(), "dtype": label_dtype, "shape": label_shape,
                       "res": ds.spec.target_res(target), "scaled": target_scaled},
            "inputs": in_info,
            "apply_scale": bool(apply_scale),
            "selection": {
                "inputs": list(names), "variants": variants,
                "splits": None if splits is None else ([splits] if isinstance(splits, str) else list(splits)),
                "statuses": resolve_statuses(ds, statuses), "filters": _json_filters(label_filters),
                "shuffle": bool(shuffle), "rnd_seed": None if rnd_seed is None else int(rnd_seed),
            },
            "stats": stats_map,
            "splits": split_info,
            "files": files.records(),
        }
        with open(os.path.join(tmp_dir, _schema.PACK_MANIFEST_FILE), "wb") as fp:
            fp.write(_zarr.json_bytes(manifest))
        _swap_in(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return out_dir


def _record(task: Mapping[str, Any], smpl: Mapping[str, Any], index: int, lab: Any, chip: Any,
            names: Sequence[str]) -> Dict[str, Any]:
    """The sample-table record of a sample."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    split = chip.split if isinstance(chip.split, str) and chip.split else None
    return {
        "sample_key": str(task["sample_key"]),
        "index": int(index),
        "chip_id": str(lab.chip_id),
        "label_id": str(lab.label_id),
        "valid_start": str(lab.valid_start),
        "valid_end": str(lab.valid_end),
        "split": split,
        "fold": _int(getattr(chip, "fold", None)),
        "status": str(lab.status),
        "weight": _num(lab.weight),
        "proj_code": str(chip.proj_code),
        "bbox": [float(v) for v in chip_box(chip)],
        "inputs": {
            name: {"variant": int(smpl["variants"][name]), "acq_start": smpl["meta"]["acq"][name]["acq_start"],
                   "acq_end": smpl["meta"]["acq"][name]["acq_end"]}
            for name in names
        },
    }


def _finish_split(files: _FileLog, split: str, writer: Any, records: List[Dict[str, Any]],
                  split_info: Dict[str, Dict[str, Any]]) -> None:
    entry = writer.close()
    rel = f"{_schema.PACK_SAMPLES_DIR}/{split}.jsonl"
    files.write_bytes(rel, b"".join(_line(rec) + b"\n" for rec in records))
    split_info[split] = {"n_samples": len(records), "sample_table": rel,
                         "sample_table_sha256": files.entries[rel][1], **entry}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _read_manifest(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fp:
        manifest = json.load(fp)
    if not isinstance(manifest, dict) or manifest.get("type") != _schema.PACK_TYPE:
        raise rsgispy.RSGISPyException(f"'{path}' is not a training pack manifest.")
    version = parse_version(str(manifest.get("pack_version", "")))
    known = parse_version(_schema.PACK_VERSION)
    if version[0] != known[0]:
        raise rsgispy.RSGISPyException(
            f"The training pack is format version {manifest['pack_version']}; this rsgispy reads "
            f"{known[0]}.x."
        )
    if version[1] > known[1]:
        warnings.warn(f"The training pack is format version {manifest['pack_version']}, newer than "
                      f"{_schema.PACK_VERSION}; fields this rsgispy does not know are ignored.", stacklevel=3)
    for key in ("encoding", "target", "inputs", "selection", "splits", "files"):
        if key not in manifest:
            raise rsgispy.RSGISPyException(f"The training pack manifest has no '{key}'.")
    if manifest["encoding"] not in _schema.PACK_ENCODINGS:
        raise rsgispy.RSGISPyException(f"Unknown training pack encoding '{manifest['encoding']}'.")
    return manifest


class TrainingPack:
    """
    A handle on a training pack written by :func:`export_training_pack`
    (:doc:`/formats/training_pack`): its manifest, its splits and their
    sample tables, and the samples themselves. It needs nothing from the
    dataset the pack came from.

    Like :func:`export_training_pack`, it reads with the ``webdataset``
    library and zarr-python when they are installed and otherwise with
    rsgispy's own implementation. Reading one sample of a WebDataset pack by
    its position (:meth:`read_sample`) always uses :mod:`tarfile`, as the
    ``webdataset`` library reads shards only in sequence.

    :param pack_dir: The pack folder.

    .. code:: python

        from rsgispy.ml.chips import open_training_pack

        pack = open_training_pack("my_chips/exports/mangrove_v1")
        print(pack.encoding, {s: pack.n_samples(s) for s in pack.splits})
        smpl = pack.read_sample("train", 0)
    """

    def __init__(self, pack_dir: PathLike) -> None:
        self.pack_dir = os.path.abspath(os.fspath(pack_dir))
        path = os.path.join(self.pack_dir, _schema.PACK_MANIFEST_FILE)
        if not os.path.isfile(path):
            raise rsgispy.RSGISPyException(f"'{self.pack_dir}' is not a training pack: it has no manifest.json.")
        self.manifest: Dict[str, Any] = _read_manifest(path)
        self.encoding: str = self.manifest["encoding"]
        self.target: str = self.manifest["target"]["name"]
        self.target_spec = TargetSpec.from_dict(self.manifest["target"]["spec"])
        self.inputs: List[str] = list(self.manifest["selection"]["inputs"])
        self.splits: List[str] = list(self.manifest["splits"])
        self._records: Dict[str, List[Dict[str, Any]]] = {}
        self._tars: Dict[str, tarfile.TarFile] = {}
        self._members: Dict[str, Dict[str, tarfile.TarInfo]] = {}
        self._arrays: Dict[Tuple[str, str], Any] = {}  # an ArrayReader or a LibArrayReader

    def __repr__(self) -> str:
        return f"TrainingPack('{self.pack_dir}', encoding='{self.encoding}', splits={self.splits})"

    def __enter__(self) -> "TrainingPack":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state.update(_tars={}, _members={}, _arrays={})
        return state

    def close(self) -> None:
        """Close the open tar shards."""
        for tar in self._tars.values():
            tar.close()
        self._tars.clear()
        self._members.clear()
        self._arrays.clear()

    def path(self, rel: str) -> str:
        """The full path of a file of the pack, from its path in the manifest."""
        return _rel_path(self.pack_dir, rel)

    def split_info(self, split: str) -> Dict[str, Any]:
        """The manifest entry of a split."""
        if split not in self.manifest["splits"]:
            raise rsgispy.RSGISPyException(
                f"The pack has no split '{split}' (splits: {', '.join(self.splits) or 'none'})."
            )
        return self.manifest["splits"][split]

    def n_samples(self, split: str) -> int:
        """Number of samples in a split."""
        return int(self.split_info(split)["n_samples"])

    def sample_records(self, split: str) -> List[Dict[str, Any]]:
        """The sample table of a split: one record per sample, in stored order."""
        if split not in self._records:
            info = self.split_info(split)
            with open(self.path(info["sample_table"]), encoding="utf-8") as fp:
                self._records[split] = [json.loads(line) for line in fp if line.strip()]
        return self._records[split]

    def samples(self, split: str) -> pd.DataFrame:
        """The sample table of a split as a DataFrame (``inputs`` holds dicts)."""
        return pd.DataFrame(self.sample_records(split))

    # -- decoding ---------------------------------------------------------

    def _check_apply_scale(self, apply_scale: Optional[bool]) -> None:
        if apply_scale is False and (self.manifest["target"]["scaled"]
                                     or any(i["scaled"] for i in self.manifest["inputs"].values())):
            raise rsgispy.RSGISPyException(
                "The pack was written with apply_scale=True, so it cannot be read unscaled."
            )

    def _sample(self, rec: Mapping[str, Any], inputs: Dict[str, np.ndarray], valid: Dict[str, np.ndarray],
                label: Any, apply_scale: Optional[bool]) -> Dict[str, Any]:
        # pylint: disable=too-many-arguments,too-many-positional-arguments
        if apply_scale:
            for name in self.inputs:
                info = self.manifest["inputs"][name]
                if not info["scaled"] and any(v is not None for v in info["scale"] + info["offset"]):
                    inputs[name] = _scale_image(inputs[name], valid[name], info["scale"], info["offset"])
            tspec = self.target_spec
            if (not self.manifest["target"]["scaled"] and tspec.task in _SCALED_TASKS
                    and (tspec.scale is not None or tspec.offset is not None)):
                label = _scale_label(label, tspec)
        box = tuple(float(v) for v in rec["bbox"])
        meta = {
            "proj_code": rec["proj_code"],
            "bbox": list(box),
            "split": rec.get("split"),
            "transforms": {n: tuple(_raster.box_transform(box, self.manifest["inputs"][n]["res"]))[:6]
                           for n in self.inputs},
            "acq": {n: {"acq_start": rec["inputs"][n]["acq_start"], "acq_end": rec["inputs"][n]["acq_end"]}
                    for n in self.inputs},
            "status": rec["status"],
            "weight": rec.get("weight"),
            "transform": tuple(_raster.box_transform(box, self.manifest["target"]["res"]))[:6],
        }
        return {
            "chip_id": rec["chip_id"], "label_id": rec["label_id"], "valid_start": rec["valid_start"],
            "valid_end": rec["valid_end"], "inputs": inputs,
            "variants": {n: int(rec["inputs"][n]["variant"]) for n in self.inputs}, "valid": valid,
            "label": label, "meta": meta, "sample_key": rec["sample_key"],
        }

    def _from_members(self, rec: Mapping[str, Any], data: Mapping[str, bytes],
                      apply_scale: Optional[bool]) -> Dict[str, Any]:
        try:
            inputs = {n: _load_npy(data[f"{n}.npy"]) for n in self.inputs}
            valid = {n: _load_npy(data[f"{n}.valid.npy"]).astype(bool) for n in self.inputs}
            if self.target_spec.is_pixel:
                label = _load_npy(data["label.npy"])
            else:
                obj = json.loads(data["label.json"])
                label = obj["value"] if "value" in obj else obj["values"]
        except KeyError as exc:
            raise rsgispy.RSGISPyException(
                f"Sample '{rec['sample_key']}' has no member '{exc.args[0]}' in its shard."
            ) from exc
        return self._sample(rec, inputs, valid, label, apply_scale)

    def _array(self, split: str, name: str) -> Any:
        if (split, name) not in self._arrays:
            group = self.split_info(split)["group"]
            self._arrays[(split, name)] = _zarr.open_array(self.path(f"{group}/{name}"), _libs.library("zarr"))
        return self._arrays[(split, name)]

    def _zarr_label(self, raw: np.ndarray) -> Any:
        task = self.target_spec.task
        if self.target_spec.is_pixel:
            return raw
        if task == "chip_classification":
            return int(raw)
        if task == "chip_multilabel":
            return sorted(int(v) for v, hot in zip(self.target_spec.class_values, raw, strict=True) if hot)
        return float(raw) if raw.ndim == 0 else [float(v) for v in raw]

    def _tar_member(self, rel: str, name: str) -> bytes:
        if rel not in self._tars:
            if len(self._tars) >= 8:
                self.close()
            tar = tarfile.open(self.path(rel), mode="r:")  # pylint: disable=consider-using-with
            self._tars[rel] = tar
            self._members[rel] = {m.name: m for m in tar.getmembers()}
        member = self._members[rel].get(name)
        if member is None:
            raise rsgispy.RSGISPyException(f"Shard '{rel}' has no member '{name}'.")
        return self._tars[rel].extractfile(member).read()

    def _wds_shard(self, wds: Any, path: str, apply_scale: Optional[bool]) -> Iterator[Dict[str, Any]]:
        """Stream the samples of a shard with the ``webdataset`` library (``wds``, its module)."""
        with open(path, "rb") as fp:
            members = ({**member, "__url__": path} for member in wds.tariterators.tar_file_iterator(fp))
            for smpl in wds.tariterators.group_by_keys(members, lcase=False):
                data = {k: v for k, v in smpl.items() if not k.startswith("__")}
                yield self._from_members(json.loads(data.pop("json")), data, apply_scale)

    # -- public reading ---------------------------------------------------

    def read_sample(self, split: str, index: int, *, apply_scale: Optional[bool] = None) -> Dict[str, Any]:
        """
        Read one sample of a split by its position (random access).

        :param split: The split.
        :param index: Position in the split (from 0; negative counts from the
                      end).
        :param apply_scale: ``None`` (Default) returns the arrays as stored;
                            ``True`` applies the bands' ``scale`` and
                            ``offset`` (and a regression target's) if the
                            pack was written without them, as
                            :func:`~rsgispy.ml.chips.read_sample` does.
        :return: The sample, as :func:`~rsgispy.ml.chips.read_sample` returns
                 it, with the ``sample_key`` added.

        .. code:: python

            from rsgispy.ml.chips import open_training_pack

            smpl = open_training_pack("my_chips/exports/mangrove_v1").read_sample("train", 0)
            x, y = smpl["inputs"]["s2"], smpl["label"]
        """
        self._check_apply_scale(apply_scale)
        records = self.sample_records(split)
        n_smpls = len(records)
        if index < 0:
            index += n_smpls
        if not 0 <= index < n_smpls:
            raise IndexError(f"Index {index} is out of range ({n_smpls} samples in '{split}').")
        rec = records[index]
        if self.encoding == "webdataset":
            key = rec["sample_key"]
            data = {name[len(key) + 1:]: self._tar_member(rec["shard"], name) for name in rec["members"]}
            return self._from_members(rec, data, apply_scale)
        inputs = {n: self._array(split, f"inputs/{n}").read_row(index) for n in self.inputs}
        valid = {n: self._array(split, f"valid/{n}").read_row(index).astype(bool) for n in self.inputs}
        label = self._zarr_label(self._array(split, "label").read_row(index))
        return self._sample(rec, inputs, valid, label, apply_scale)

    def iter_shards(self, split: str, shards: Optional[Sequence[int]] = None, *,
                    apply_scale: Optional[bool] = None) -> Iterator[Dict[str, Any]]:
        """
        Stream the samples of WebDataset shards in order, reading each shard
        once from start to end.

        :param split: The split.
        :param shards: Positions of the shards in the split's list (Default =
                       every shard, in order).
        :param apply_scale: See :meth:`read_sample`.
        :return: An iterator of samples.

        .. code:: python

            from rsgispy.ml.chips import open_training_pack

            pack = open_training_pack("my_chips/exports/mangrove_v1")
            for smpl in pack.iter_shards("train", [0, 1]):
                print(smpl["sample_key"])
        """
        if self.encoding != "webdataset":
            raise rsgispy.RSGISPyException("iter_shards reads WebDataset packs; this pack is Zarr.")
        self._check_apply_scale(apply_scale)
        shard_list = self.split_info(split)["shards"]
        wds = _libs.library("webdataset")
        for k in range(len(shard_list)) if shards is None else shards:
            if wds is not None:
                yield from self._wds_shard(wds, self.path(shard_list[int(k)]), apply_scale)
                continue
            with tarfile.open(self.path(shard_list[int(k)]), mode="r|") as tar:
                key, data = None, {}
                for member in tar:
                    if not member.isfile():
                        continue
                    base = posixpath.basename(member.name)
                    mkey, _, ext = base.partition(".")
                    if mkey != key and data:
                        yield self._from_members(json.loads(data.pop("json")), data, apply_scale)
                        data = {}
                    key = mkey
                    data[ext] = tar.extractfile(member).read()
                if data:
                    yield self._from_members(json.loads(data.pop("json")), data, apply_scale)

    def iter_samples(self, split: str, *, shuffle: bool = False, rnd_seed: Optional[int] = None,
                     apply_scale: Optional[bool] = None) -> Iterator[Dict[str, Any]]:
        """
        Read the samples of a split one at a time.

        :param split: The split.
        :param shuffle: Read them in a random order (by random access); the
                        Default (``False``) reads them in stored order (which
                        was shuffled when the pack was written).
        :param rnd_seed: Seed of the shuffle.
        :param apply_scale: See :meth:`read_sample`.
        :return: An iterator of samples.

        .. code:: python

            from rsgispy.ml.chips import open_training_pack

            for smpl in open_training_pack("my_chips/exports/mangrove_v1").iter_samples("validate"):
                x, y = smpl["inputs"]["s2"], smpl["label"]
        """
        n_smpls = self.n_samples(split)
        if shuffle:
            for idx in np.random.default_rng(rnd_seed).permutation(n_smpls):
                yield self.read_sample(split, int(idx), apply_scale=apply_scale)
        elif self.encoding == "webdataset":
            yield from self.iter_shards(split, apply_scale=apply_scale)
        else:
            for idx in range(n_smpls):
                yield self.read_sample(split, idx, apply_scale=apply_scale)


def open_training_pack(pack_dir: PathLike) -> TrainingPack:
    """
    Open a training pack written by :func:`export_training_pack`.

    :param pack_dir: The pack folder.
    :return: A :class:`TrainingPack`.

    .. code:: python

        from rsgispy.ml.chips import open_training_pack

        pack = open_training_pack("my_chips/exports/mangrove_v1")
        train = pack.samples("train")
    """
    return TrainingPack(pack_dir)


def iter_training_pack(
    pack_dir: Union[TrainingPack, PathLike],
    split: str,
    *,
    shuffle: bool = False,
    rnd_seed: Optional[int] = None,
    apply_scale: Optional[bool] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Read the samples of a split of a training pack, as
    :func:`~rsgispy.ml.chips.read_sample` returns them (with the
    ``sample_key`` added).

    :param pack_dir: The pack folder (or an open :class:`TrainingPack`).
    :param split: The split.
    :param shuffle: Read in a random order (Default = ``False``: stored order).
    :param rnd_seed: Seed of the shuffle.
    :param apply_scale: See :meth:`TrainingPack.read_sample`.
    :return: An iterator of samples.

    .. code:: python

        from rsgispy.ml.chips import iter_training_pack

        for smpl in iter_training_pack("my_chips/exports/mangrove_v1", "train"):
            x, y = smpl["inputs"]["s2"], smpl["label"]
    """
    pack = pack_dir if isinstance(pack_dir, TrainingPack) else TrainingPack(pack_dir)
    yield from pack.iter_samples(split, shuffle=shuffle, rnd_seed=rnd_seed, apply_scale=apply_scale)


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


class _Issues:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, check: str, file: Optional[str], item: Any, message: str) -> None:
        self.rows.append({"level": PACK_CHECKS[check][0], "check": check, "file": file,
                          "item": None if item is None else str(item), "message": message})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["level", "check", "file", "item", "message"])


def _check_files(pack_dir: str, manifest: Mapping[str, Any], check_hashes: bool, issues: _Issues) -> None:
    listed = set()
    for entry in manifest.get("files", []):
        rel = entry.get("path")
        listed.add(rel)
        path = _rel_path(pack_dir, rel)
        if not os.path.isfile(path):
            issues.add("file_missing", rel, None, f"'{rel}' does not exist.")
            continue
        size = os.path.getsize(path)
        if size != entry.get("size"):
            issues.add("file_size", rel, None, f"'{rel}' has {size} bytes; the manifest says {entry.get('size')}.")
        elif check_hashes and file_sha256(path) != entry.get("sha256"):
            issues.add("file_hash", rel, None, f"The SHA-256 of '{rel}' differs from the manifest.")
    for root, _, fnames in os.walk(pack_dir):
        for fname in fnames:
            rel = os.path.relpath(os.path.join(root, fname), pack_dir).replace(os.sep, "/")
            if rel != _schema.PACK_MANIFEST_FILE and rel not in listed:
                issues.add("file_unlisted", rel, None, f"'{rel}' is not listed in the manifest.")


def _check_table(pack: TrainingPack, split: str, check_hashes: bool, issues: _Issues
                 ) -> Optional[List[Dict[str, Any]]]:
    info = pack.split_info(split)
    rel = info.get("sample_table", "")
    path = pack.path(rel)
    if not os.path.isfile(path):
        issues.add("sample_table", rel, split, f"The sample table of split '{split}' does not exist.")
        return None
    if check_hashes and file_sha256(path) != info.get("sample_table_sha256"):
        issues.add("sample_table", rel, split, f"The SHA-256 of the sample table of '{split}' differs from "
                   "the manifest.")
    try:
        records = pack.sample_records(split)
    except ValueError as exc:
        issues.add("sample_table", rel, split, f"The sample table of '{split}' is not valid JSON lines: {exc}")
        return None
    if len(records) != int(info.get("n_samples", -1)):
        issues.add("sample_table", rel, split, f"The sample table of '{split}' has {len(records)} samples; "
                   f"the manifest says {info.get('n_samples')}.")
    required = [f.name for f in _schema.PACK_SAMPLE_FIELDS if f.required]
    if pack.encoding == "webdataset":
        required += ["shard", "members"]
    seen = set()
    good = []
    for pos, rec in enumerate(records):
        missing = [k for k in required if k not in rec] if isinstance(rec, dict) else ["sample_key"]
        if missing:
            issues.add("sample_table", rel, pos, f"Line {pos + 1} of the '{split}' table has no '{missing[0]}'.")
            continue
        good.append(rec)
        if rec["index"] != pos:
            issues.add("sample_table", rel, rec["sample_key"],
                       f"Sample '{rec['sample_key']}' has index {rec['index']} on line {pos + 1}.")
        if rec["sample_key"] in seen:
            issues.add("sample_table", rel, rec["sample_key"], f"Sample key '{rec['sample_key']}' repeats.")
        seen.add(rec["sample_key"])
    return good


def _check_storage(pack: TrainingPack, split: str, records: List[Dict[str, Any]], issues: _Issues) -> None:
    info = pack.split_info(split)
    if pack.encoding == "webdataset":
        members: Dict[str, set] = {}
        for rel in info.get("shards", []):
            path = pack.path(rel)
            if not os.path.isfile(path):
                continue  # reported as file_missing
            try:
                with tarfile.open(path, mode="r:") as tar:
                    members[rel] = set(tar.getnames())
            except tarfile.TarError as exc:
                issues.add("storage", rel, None, f"'{rel}' is not a readable tar file: {exc}")
        for rec in records:
            shard = rec.get("shard")
            if shard not in info.get("shards", []):
                issues.add("storage", shard, rec.get("sample_key"),
                           f"Sample '{rec.get('sample_key')}' is in shard '{shard}', which is not one of the "
                           f"shards of '{split}'.")
            elif shard in members:
                lost = [m for m in rec.get("members", []) if m not in members[shard]]
                if lost:
                    issues.add("storage", shard, rec.get("sample_key"),
                               f"Shard '{shard}' has no member '{lost[0]}'.")
        return
    group = info.get("group", "")
    names = [f"inputs/{n}" for n in pack.inputs] + [f"valid/{n}" for n in pack.inputs] + ["label", "weight"]
    lib = _libs.library("zarr")
    for name in names:
        rel = f"{group}/{name}"
        try:
            n_rows = int(_zarr.open_array(pack.path(rel), lib).shape[0])
        except (rsgispy.RSGISPyException, OSError, ValueError, KeyError, TypeError) as exc:
            msg = exc.value if isinstance(exc, rsgispy.RSGISPyException) else str(exc)
            issues.add("storage", rel, None, f"Array '{rel}' cannot be read: {msg}")
            continue
        if n_rows != int(info.get("n_samples", -1)):
            issues.add("storage", rel, None, f"Array '{rel}' has {n_rows} rows; the split has "
                       f"{info.get('n_samples')} samples.")


def validate_training_pack(pack_dir: PathLike, *, check_hashes: bool = True) -> pd.DataFrame:
    """
    Check a training pack against its manifest (:doc:`/formats/training_pack`):
    every listed file exists with the listed size (and SHA-256, with
    ``check_hashes``), the sample tables agree with the manifest, and the
    stored samples agree with the sample tables. Each problem is one row; an
    empty table means the pack is valid. The checks are listed in
    :data:`PACK_CHECKS`.

    :param pack_dir: The pack folder.
    :param check_hashes: Also compare the SHA-256 of every file (reads the
                         whole pack) (Default = ``True``).
    :return: A DataFrame with the columns ``level`` (``error`` or
             ``warning``), ``check``, ``file``, ``item`` and ``message``.

    .. code:: python

        from rsgispy.ml.chips import validate_training_pack

        issues = validate_training_pack("my_chips/exports/mangrove_v1")
        assert issues.empty, issues
    """
    issues = _Issues()
    pack_dir = os.path.abspath(os.fspath(pack_dir))
    try:
        pack = TrainingPack(pack_dir)
    except (rsgispy.RSGISPyException, OSError, ValueError) as exc:
        msg = exc.value if isinstance(exc, rsgispy.RSGISPyException) else str(exc)
        issues.add("manifest", _schema.PACK_MANIFEST_FILE, None, msg)
        return issues.frame()
    _check_files(pack_dir, pack.manifest, check_hashes, issues)
    for split in pack.splits:
        records = _check_table(pack, split, check_hashes, issues)
        if records is not None:
            _check_storage(pack, split, records, issues)
    pack.close()
    return issues.frame()
