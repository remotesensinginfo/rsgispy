"""
A small writer and reader for the Zarr version 3 arrays of training packs
(:doc:`/formats/training_pack`).

Only what training packs use is supported:

* groups and arrays, described by their ``zarr.json``;
* a regular chunk grid with the default chunk key encoding (``c/0/0/…``);
* the ``bytes`` codec (little endian), optionally followed by ``gzip``;
* the ``sharding_indexed`` codec with one inner chunk per row along the
  first axis, and the shard index (``bytes``, optionally with ``crc32c``)
  at the end or the start of each shard.

The files follow the Zarr v3 specification, so zarr-python (version 3 or
later) and xarray read them. :class:`ArrayWriter` and :class:`ArrayReader`
need only the standard library and numpy.

When zarr-python is installed, training packs use it instead (see
:mod:`rsgispy.ml.chips._libs`): :class:`LibArrayWriter` and
:class:`LibArrayReader` do the same jobs with it, and write the same codecs,
chunks, fill values, attributes and dimension names. :func:`create_group`,
:func:`create_array` and :func:`open_array` choose between the two.
"""

import gzip
import importlib
import json
import math
import os
import posixpath
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import rsgispy

ZARR_JSON = "zarr.json"
"""The metadata file of a Zarr v3 group or array."""

GZIP_LEVEL = 5
"""gzip level of the chunks written."""

_EMPTY = 2 ** 64 - 1
"""Shard index value of a missing inner chunk (offset and size)."""

_CRC_BYTES = 4


def json_bytes(data: Any) -> bytes:
    """Metadata as written: indented JSON, UTF-8, no NaN."""
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def json_fill_value(value: Any, dtype: Any) -> Any:
    """A fill value as Zarr v3 metadata writes it (NaN and infinities as strings)."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return bool(value)
    if dtype.kind == "f":
        val = float(value)
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Infinity" if val > 0 else "-Infinity"
        return val
    return int(value)


def _parse_fill_value(value: Any, dtype: np.dtype) -> Any:
    if isinstance(value, str):
        named = {"NaN": np.nan, "Infinity": np.inf, "-Infinity": -np.inf}
        if value not in named:
            raise rsgispy.RSGISPyException(f"The Zarr fill value {value!r} is not supported.")
        return named[value]
    return np.asarray(value).astype(dtype).item()


def _inner_codecs(level: Optional[int]) -> List[Dict[str, Any]]:
    codecs: List[Dict[str, Any]] = [{"name": "bytes", "configuration": {"endian": "little"}}]
    if level:
        codecs.append({"name": "gzip", "configuration": {"level": int(level)}})
    return codecs


def array_metadata(
    shape: Sequence[int],
    dtype: Any,
    chunk_shape: Sequence[int],
    inner_chunk_shape: Optional[Sequence[int]],
    fill_value: Any,
    attributes: Mapping[str, Any],
    dimension_names: Sequence[str],
    level: Optional[int] = GZIP_LEVEL,
) -> Dict[str, Any]:
    """
    The ``zarr.json`` of an array. With ``inner_chunk_shape``, each chunk of
    ``chunk_shape`` is a shard of inner chunks (``sharding_indexed``).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if inner_chunk_shape is None:
        codecs = _inner_codecs(level)
    else:
        codecs = [{
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [int(v) for v in inner_chunk_shape],
                "codecs": _inner_codecs(level),
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "index_location": "end",
            },
        }]
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [int(v) for v in shape],
        "data_type": np.dtype(dtype).name,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [int(v) for v in chunk_shape]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": json_fill_value(fill_value, dtype),
        "codecs": codecs,
        "attributes": dict(attributes),
        "dimension_names": [str(v) for v in dimension_names],
    }


def write_group(files: Any, rel: str, attributes: Optional[Mapping[str, Any]] = None) -> None:
    """Write the ``zarr.json`` of a group at ``rel`` (``files`` logs the files written)."""
    meta = {"zarr_format": 3, "node_type": "group", "attributes": dict(attributes or {})}
    files.write_bytes(f"{rel}/{ZARR_JSON}", json_bytes(meta))


def _chunk_key(idx: Sequence[int], separator: str = "/") -> str:
    return separator.join(["c"] + [str(int(i)) for i in idx])


def _check_row(rel: str, item: Any, item_shape: Tuple[int, ...], dtype: np.dtype, n_done: int,
               n_rows: int) -> np.ndarray:
    """The next row of an array being written, checked against its shape, type and length."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    arr = np.asarray(item)
    if arr.shape != item_shape:
        raise rsgispy.RSGISPyException(
            f"Array '{rel}': a row has shape {arr.shape}, not {item_shape}."
        )
    if arr.dtype != dtype:
        raise rsgispy.RSGISPyException(
            f"Array '{rel}': a row has data type {arr.dtype}, not {dtype}."
        )
    if n_done >= n_rows:
        raise rsgispy.RSGISPyException(f"Array '{rel}' already has {n_rows} rows.")
    return arr


def _check_complete(rel: str, n_done: int, n_rows: int) -> None:
    if n_done != n_rows:
        raise rsgispy.RSGISPyException(f"Array '{rel}': {n_done} of {n_rows} rows were written.")


def _encode(arr: np.ndarray, level: Optional[int]) -> bytes:
    data = np.ascontiguousarray(arr)
    if data.dtype.byteorder == ">" or (data.dtype.byteorder == "=" and sys.byteorder == "big"):
        data = data.astype(data.dtype.newbyteorder("<"))
    raw = data.tobytes()
    return gzip.compress(raw, compresslevel=int(level), mtime=0) if level else raw


class ArrayWriter:
    """
    Write a Zarr v3 array of shape ``(n_rows, *item_shape)`` one row at a
    time, in order. With ``sharded``, each row is an inner chunk and each
    shard (file) holds ``rows_per_file`` rows; otherwise each chunk (file)
    holds ``rows_per_file`` rows. ``files`` opens and logs the files (see
    :mod:`rsgispy.ml.chips.packs`).
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(
        self,
        files: Any,
        rel: str,
        n_rows: int,
        item_shape: Sequence[int],
        dtype: Any,
        rows_per_file: int,
        *,
        sharded: bool,
        fill_value: Any,
        attributes: Mapping[str, Any],
        dimension_names: Sequence[str],
        level: Optional[int] = GZIP_LEVEL,
    ) -> None:
        # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self.files = files
        self.rel = rel
        self.n_rows = int(n_rows)
        self.item_shape = tuple(int(v) for v in item_shape)
        self.dtype = np.dtype(dtype)
        self.rows = int(rows_per_file)
        self.sharded = bool(sharded)
        self.level = level
        self.fill_value = _parse_fill_value(json_fill_value(fill_value, self.dtype), self.dtype)
        if len(dimension_names) != len(self.item_shape) + 1:
            raise rsgispy.RSGISPyException(f"Array '{rel}' needs {len(self.item_shape) + 1} dimension names.")
        meta = array_metadata((self.n_rows,) + self.item_shape, self.dtype, (self.rows,) + self.item_shape,
                              (1,) + self.item_shape if self.sharded else None, fill_value, attributes,
                              dimension_names, level)
        files.write_bytes(f"{rel}/{ZARR_JSON}", json_bytes(meta))
        self.n_done = 0
        self._out: Any = None
        self._index: List[Tuple[int, int]] = []
        self._buffer: List[np.ndarray] = []

    def _key(self, k: int) -> str:
        return f"{self.rel}/" + _chunk_key([k] + [0] * len(self.item_shape))

    def append(self, item: Any) -> None:
        """Write the next row."""
        arr = _check_row(self.rel, item, self.item_shape, self.dtype, self.n_done, self.n_rows)
        k, pos = divmod(self.n_done, self.rows)
        if self.sharded:
            if pos == 0:
                self._out = self.files.open(self._key(k))
                self._index = []
            data = _encode(arr, self.level)
            self._index.append((self._out.tell(), len(data)))
            self._out.write(data)
        else:
            self._buffer.append(arr)
        self.n_done += 1
        if pos == self.rows - 1 or self.n_done == self.n_rows:
            self._finish(k)

    def _finish(self, k: int) -> None:
        if self.sharded:
            index = np.full((self.rows, 2), _EMPTY, dtype="<u8")
            index[: len(self._index)] = np.asarray(self._index, dtype="<u8")
            self._out.write(index.tobytes())
            self._out.close()
            self._out = None
        else:
            block = np.full((self.rows,) + self.item_shape, self.fill_value, dtype=self.dtype)
            block[: len(self._buffer)] = np.stack(self._buffer)
            self.files.write_bytes(self._key(k), _encode(block, self.level))
            self._buffer = []

    def close(self) -> None:
        """Check that every row was written."""
        _check_complete(self.rel, self.n_done, self.n_rows)


def read_metadata(path: str) -> Dict[str, Any]:
    """Read the ``zarr.json`` of the group or array at ``path``."""
    meta_file = os.path.join(path, ZARR_JSON)
    if not os.path.isfile(meta_file):
        raise rsgispy.RSGISPyException(f"'{path}' is not a Zarr v3 group or array (no {ZARR_JSON}).")
    with open(meta_file, encoding="utf-8") as fp:
        meta = json.load(fp)
    if meta.get("zarr_format") != 3:
        raise rsgispy.RSGISPyException(f"'{path}' is not a Zarr version 3 node.")
    return meta


def _byte_codecs(codecs: Sequence[Mapping[str, Any]], where: str) -> Tuple[str, List[str]]:
    """The endianness of the ``bytes`` codec and the names of the codecs after it."""
    if not codecs or codecs[0].get("name") != "bytes":
        raise rsgispy.RSGISPyException(f"{where}: only the 'bytes' array codec is supported.")
    endian = (codecs[0].get("configuration") or {}).get("endian", "little")
    after = [str(c.get("name")) for c in codecs[1:]]
    bad = [name for name in after if name not in ("gzip", "crc32c")]
    if bad:
        raise rsgispy.RSGISPyException(
            f"{where}: the codec '{bad[0]}' is not supported by rsgispy's reader; read it with zarr-python."
        )
    return endian, after


def _decode(data: bytes, shape: Sequence[int], dtype: np.dtype, endian: str, after: Sequence[str]) -> np.ndarray:
    for name in reversed(after):
        if name == "gzip":
            data = gzip.decompress(data)
        else:  # crc32c: drop the checksum
            data = data[:-_CRC_BYTES]
    arr = np.frombuffer(data, dtype=dtype.newbyteorder("<" if endian == "little" else ">"))
    if arr.size != int(np.prod(shape)):
        raise rsgispy.RSGISPyException("A Zarr chunk has the wrong size (the file may be damaged).")
    return arr.reshape(tuple(shape)).astype(dtype, copy=False)


class ArrayReader:
    """
    Read rows of a Zarr v3 array written by :class:`ArrayWriter` (a regular
    grid with chunks that cover whole rows, plain or sharded).
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, path: str) -> None:
        self.path = path
        meta = read_metadata(path)
        if meta.get("node_type") != "array":
            raise rsgispy.RSGISPyException(f"'{path}' is not a Zarr array.")
        self.meta = meta
        self.shape = tuple(int(v) for v in meta["shape"])
        self.dtype = np.dtype(meta["data_type"])
        grid = meta.get("chunk_grid", {})
        if grid.get("name") != "regular":
            raise rsgispy.RSGISPyException(f"'{path}': only a regular chunk grid is supported.")
        self.chunk_shape = tuple(int(v) for v in grid["configuration"]["chunk_shape"])
        enc = meta.get("chunk_key_encoding", {"name": "default"})
        if enc.get("name") != "default":
            raise rsgispy.RSGISPyException(f"'{path}': only the default chunk key encoding is supported.")
        self.separator = (enc.get("configuration") or {}).get("separator", "/")
        if self.chunk_shape[1:] != self.shape[1:]:
            raise rsgispy.RSGISPyException(f"'{path}': chunks must cover whole rows.")
        self.fill_value = _parse_fill_value(meta.get("fill_value", 0), self.dtype)
        self.attrs: Dict[str, Any] = dict(meta.get("attributes") or {})
        self.dimension_names = list(meta.get("dimension_names") or [])
        codecs = list(meta.get("codecs") or [])
        self.inner_rows: Optional[int] = None
        if codecs and codecs[0].get("name") == "sharding_indexed":
            conf = codecs[0]["configuration"]
            inner = tuple(int(v) for v in conf["chunk_shape"])
            if inner[1:] != self.chunk_shape[1:] or self.chunk_shape[0] % inner[0]:
                raise rsgispy.RSGISPyException(f"'{path}': inner chunks must cover whole rows.")
            self.inner_rows = inner[0]
            self.endian, self.after = _byte_codecs(conf["codecs"], path)
            idx_codecs = conf.get("index_codecs") or [{"name": "bytes"}, {"name": "crc32c"}]
            _, idx_after = _byte_codecs(idx_codecs, path)
            if "gzip" in idx_after:
                raise rsgispy.RSGISPyException(f"'{path}': a compressed shard index is not supported.")
            self.n_inner = self.chunk_shape[0] // self.inner_rows
            self.index_bytes = self.n_inner * 16 + _CRC_BYTES * idx_after.count("crc32c")
            self.index_at_end = conf.get("index_location", "end") == "end"
        else:
            self.endian, self.after = _byte_codecs(codecs, path)
        self._indexes: Dict[int, Optional[np.ndarray]] = {}
        self._chunk: Tuple[Optional[int], Optional[np.ndarray]] = (None, None)

    def __len__(self) -> int:
        return self.shape[0]

    def _file(self, k: int) -> str:
        key = _chunk_key([k] + [0] * (len(self.shape) - 1), self.separator)
        return os.path.join(self.path, *key.split("/"))

    def _shard_index(self, k: int) -> Optional[np.ndarray]:
        if k not in self._indexes:
            path = self._file(k)
            if not os.path.isfile(path):
                index = None
            else:
                with open(path, "rb") as fp:
                    if self.index_at_end:
                        fp.seek(-self.index_bytes, os.SEEK_END)
                    raw = fp.read(self.index_bytes)
                index = np.frombuffer(raw[: self.n_inner * 16], dtype="<u8").reshape(self.n_inner, 2)
            if len(self._indexes) > 64:
                self._indexes.clear()
            self._indexes[k] = index
        return self._indexes[k]

    def _fill_rows(self, n_rows: int) -> np.ndarray:
        return np.full((n_rows,) + self.shape[1:], self.fill_value, dtype=self.dtype)

    def read_row(self, row: int) -> np.ndarray:
        """Read one row (an array of shape ``shape[1:]``)."""
        row = int(row)
        if not 0 <= row < self.shape[0]:
            raise IndexError(f"Row {row} is out of range ({self.shape[0]} rows).")
        k, pos = divmod(row, self.chunk_shape[0])
        if self.inner_rows is None:
            if self._chunk[0] != k:
                path = self._file(k)
                if os.path.isfile(path):
                    with open(path, "rb") as fp:
                        block = _decode(fp.read(), self.chunk_shape, self.dtype, self.endian, self.after)
                else:
                    block = self._fill_rows(self.chunk_shape[0])
                self._chunk = (k, block)
            return np.array(self._chunk[1][pos])
        j, sub = divmod(pos, self.inner_rows)
        index = self._shard_index(k)
        if index is None or (int(index[j, 0]) == _EMPTY and int(index[j, 1]) == _EMPTY):
            return self._fill_rows(1)[0]
        with open(self._file(k), "rb") as fp:
            fp.seek(int(index[j, 0]))
            data = fp.read(int(index[j, 1]))
        chunk = _decode(data, (self.inner_rows,) + self.shape[1:], self.dtype, self.endian, self.after)
        return np.array(chunk[sub])

    def read_all(self) -> np.ndarray:
        """Read every row (for small arrays)."""
        if self.shape[0] == 0:
            return self._fill_rows(0)
        return np.stack([self.read_row(i) for i in range(self.shape[0])])


# ---------------------------------------------------------------------------
# zarr-python, and choosing between it and the code above
# ---------------------------------------------------------------------------


class LibArrayWriter:
    """
    Write an array as :class:`ArrayWriter` does, with zarr-python (``lib``,
    its module). zarr-python writes a shard, or a chunk, in one piece, so the
    rows of each file are held in memory until the file is complete. The
    array's files are logged when it is closed.
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(
        self,
        lib: Any,
        files: Any,
        rel: str,
        n_rows: int,
        item_shape: Sequence[int],
        dtype: Any,
        rows_per_file: int,
        *,
        sharded: bool,
        fill_value: Any,
        attributes: Mapping[str, Any],
        dimension_names: Sequence[str],
        level: Optional[int] = GZIP_LEVEL,
    ) -> None:
        # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self.files = files
        self.rel = rel
        self.n_rows = int(n_rows)
        self.item_shape = tuple(int(v) for v in item_shape)
        self.dtype = np.dtype(dtype)
        self.rows = int(rows_per_file)
        if len(dimension_names) != len(self.item_shape) + 1:
            raise rsgispy.RSGISPyException(
                f"Array '{rel}' needs {len(self.item_shape) + 1} dimension names."
            )
        codecs = importlib.import_module(f"{lib.__name__}.codecs")
        inner = [codecs.BytesCodec(endian="little")]
        if level:
            inner.append(codecs.GzipCodec(level=int(level)))
        if sharded:
            serializer = codecs.ShardingCodec(
                chunk_shape=(1,) + self.item_shape, codecs=inner,
                index_codecs=[codecs.BytesCodec(endian="little")], index_location="end",
            )
            compressors = None
        else:
            serializer, compressors = inner[0], (inner[1:] or None)
        fill = _parse_fill_value(json_fill_value(fill_value, self.dtype), self.dtype)
        self._arr = lib.create_array(
            store=files.path(rel), shape=(self.n_rows,) + self.item_shape, dtype=self.dtype,
            chunks=(self.rows,) + self.item_shape, serializer=serializer, compressors=compressors,
            filters=None, fill_value=fill,
            attributes=dict(attributes), dimension_names=[str(v) for v in dimension_names],
            chunk_key_encoding={"name": "default", "separator": "/"}, zarr_format=3,
            # store every sample, as ArrayWriter does, even one that equals the fill value
            config={"write_empty_chunks": True},
        )
        self.n_done = 0
        self._buffer: List[np.ndarray] = []

    def append(self, item: Any) -> None:
        """Add the next row; a file is written when its rows are complete."""
        row = _check_row(self.rel, item, self.item_shape, self.dtype, self.n_done, self.n_rows)
        self._buffer.append(row)
        self.n_done += 1
        if len(self._buffer) == self.rows or self.n_done == self.n_rows:
            self._arr[self.n_done - len(self._buffer):self.n_done] = np.stack(self._buffer)
            self._buffer = []

    def close(self) -> None:
        """Check that every row was written, and log the array's files."""
        _check_complete(self.rel, self.n_done, self.n_rows)
        root = self.files.path(self.rel)
        for dirpath, _, fnames in os.walk(root):
            for fname in fnames:
                sub = os.path.relpath(os.path.join(dirpath, fname), root).replace(os.sep, "/")
                self.files.add_file(posixpath.join(self.rel, sub))


class LibArrayReader:
    """Read rows of an array as :class:`ArrayReader` does, with zarr-python (module ``lib``)."""

    def __init__(self, lib: Any, path: str) -> None:
        self.path = path
        self._arr = lib.open_array(path, mode="r")
        self.shape = tuple(int(v) for v in self._arr.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def read_row(self, row: int) -> np.ndarray:
        """Read one row (an array of shape ``shape[1:]``)."""
        row = int(row)
        if not 0 <= row < self.shape[0]:
            raise IndexError(f"Row {row} is out of range ({self.shape[0]} rows).")
        return np.asarray(self._arr[row])

    def read_all(self) -> np.ndarray:
        """Read every row (for small arrays)."""
        return np.asarray(self._arr[...])


def create_group(
    files: Any, rel: str, attributes: Optional[Mapping[str, Any]] = None, lib: Any = None
) -> None:
    """Write a group at ``rel``, with zarr-python if ``lib`` (its module) is given."""
    if lib is None:
        write_group(files, rel, attributes)
        return
    lib.create_group(store=files.path(rel), attributes=dict(attributes or {}), zarr_format=3)
    files.add_file(f"{rel}/{ZARR_JSON}")


def create_array(files: Any, rel: str, *args: Any, lib: Any = None, **kwargs: Any) -> Any:
    """
    A writer of an array (the arguments of :class:`ArrayWriter`): a
    :class:`LibArrayWriter` if ``lib`` (zarr-python's module) is given, else an
    :class:`ArrayWriter`.
    """
    if lib is None:
        return ArrayWriter(files, rel, *args, **kwargs)
    return LibArrayWriter(lib, files, rel, *args, **kwargs)


def open_array(path: str, lib: Any = None) -> Any:
    """
    A reader of the array at ``path``: a :class:`LibArrayReader` if ``lib``
    (zarr-python's module) is given, else an :class:`ArrayReader`.
    """
    return ArrayReader(path) if lib is None else LibArrayReader(lib, path)
