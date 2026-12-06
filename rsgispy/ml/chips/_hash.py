"""
The content hashes of the rsgispy formats (:doc:`/formats/index`): the array
hash, the value hash and the file hash. All are SHA-256, written as 64
lower-case hexadecimal characters.
"""

import hashlib
import math
from typing import Any, Sequence, Union

import numpy as np

import rsgispy

__all__ = ["array_sha256", "value_sha256", "file_sha256"]

_FILE_CHUNK = 1024 * 1024


def array_sha256(arr: Any) -> str:
    """
    The array hash: the SHA-256 of the ASCII header ``<dtype>;<shape>;``
    followed by the values in C (row-major) order, little-endian.

    :param arr: The array (anything :func:`numpy.asarray` accepts).
    :return: The hash, as 64 lower-case hexadecimal characters.

    .. code:: python

        import numpy as np
        from rsgispy.ml.chips import array_sha256

        print(array_sha256(np.zeros((256, 256), dtype="uint8")))
    """
    arr = np.asarray(arr)
    little = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
    shape = ",".join(str(int(dim)) for dim in arr.shape)
    hasher = hashlib.sha256(f"{arr.dtype.name};{shape};".encode("ascii"))
    hasher.update(little.tobytes(order="C"))
    return hasher.hexdigest()


def _json_number(val: Any, categorical: bool) -> str:
    if isinstance(val, (bool, np.bool_)):
        raise rsgispy.RSGISPyException(f"{val!r} is not a number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise rsgispy.RSGISPyException(f"{val!r} is not a finite number.")
    if categorical:
        if not fval.is_integer():
            raise rsgispy.RSGISPyException(f"Class value {val!r} is not an integer.")
        return str(int(fval))
    return repr(fval)


def value_sha256(
    value: Union[float, int, Sequence[Union[float, int]]],
    *,
    categorical: bool = False,
    sort: bool = False,
) -> str:
    """
    The value hash: the SHA-256 of the canonical JSON ``{"value":v}`` (one
    value) or ``{"values":[...]}`` (a list), with no spaces. Class values
    are written as JSON integers; other values in the shortest form that
    reads back to the same 64-bit float (Python's :func:`repr`).

    :param value: One value, or a list of values.
    :param categorical: Whether the values are class values (Default =
                        ``False``).
    :param sort: Sort a list first, as for a multi-label class list
                 (Default = ``False``).
    :return: The hash, as 64 lower-case hexadecimal characters.

    .. code:: python

        from rsgispy.ml.chips import value_sha256

        print(value_sha256(0.25))                                 # {"value":0.25}
        print(value_sha256([3, 1], categorical=True, sort=True))  # {"values":[1,3]}
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        vals = list(np.asarray(value).ravel().tolist()) if isinstance(value, np.ndarray) else list(value)
        if sort:
            vals = sorted(vals, key=float)
        text = '{"values":[' + ",".join(_json_number(v, categorical) for v in vals) + "]}"
    else:
        text = '{"value":' + _json_number(value, categorical) + "}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str) -> str:
    """
    The file hash: the SHA-256 of a file's bytes.

    :param path: The file.
    :return: The hash, as 64 lower-case hexadecimal characters.

    .. code:: python

        from rsgispy.ml.chips import file_sha256

        print(file_sha256("pack/manifest.json"))
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(_FILE_CHUNK), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class HashingWriter:
    """
    A binary file being written whose size and file hash are computed as it
    is written, so a large file need not be read again to hash it.

    .. code:: python

        from rsgispy.ml.chips._hash import HashingWriter

        out = HashingWriter("data.bin")
        out.write(b"abc")
        size, sha256 = out.close()
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._fp = open(path, "wb")  # pylint: disable=consider-using-with
        self._hasher = hashlib.sha256()
        self._size = 0

    def write(self, data: Union[bytes, bytearray, memoryview]) -> int:
        """Write bytes; returns the number written."""
        self._fp.write(data)
        self._hasher.update(data)
        self._size += len(data)
        return len(data)

    def tell(self) -> int:
        """Bytes written so far."""
        return self._size

    def flush(self) -> None:
        """Flush the file."""
        self._fp.flush()

    def close(self) -> "tuple[int, str]":
        """Close the file; returns ``(size, sha256)``."""
        if not self._fp.closed:
            self._fp.close()
        return self._size, self._hasher.hexdigest()
