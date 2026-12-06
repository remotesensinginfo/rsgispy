"""
The optional libraries that training packs use when they are installed
(``pip install rsgispy[chips]``): the ``webdataset`` library for WebDataset
packs and zarr-python for Zarr packs.

When a library is installed, :mod:`rsgispy.ml.chips.packs` writes and reads
its encoding with it; otherwise rsgispy's own implementation (the standard
library's :mod:`tarfile`, and :mod:`rsgispy.ml.chips._zarr`) does the same
job. The files follow the training pack specification
(:doc:`/formats/training_pack`) either way, so either implementation reads a
pack the other wrote.

A library is used if it imports, is at least the version in
:data:`LIBRARIES`, and has not been disabled: set ``RSGISPY_DISABLE_WEBDATASET``
or ``RSGISPY_DISABLE_ZARR`` to a true value (e.g. ``1``) to use rsgispy's own
implementation although the library is installed. The variables are read each
time a pack is written or opened, so they can be changed while Python runs.
"""

import importlib
import os
import re
import threading
from typing import Any, Dict, Tuple

LIBRARIES: Dict[str, Tuple[Tuple[int, ...], str]] = {
    "webdataset": ((1, 0, 2), "RSGISPY_DISABLE_WEBDATASET"),
    "zarr": ((3, 4), "RSGISPY_DISABLE_ZARR"),
}
"""
Each library (by its import name): its minimum version and the environment
variable that turns it off.
"""

_LOCK = threading.Lock()
_LOADED: Dict[str, Any] = {}


def env_disabled(var: str) -> bool:
    """``True`` if the environment variable ``var`` is set to a true value."""
    return os.environ.get(var, "").strip().lower() not in ("", "0", "false", "no", "off")


def version_tuple(version: Any) -> Tuple[int, ...]:
    """The leading numbers of a version (``"3.4.2rc1"`` gives ``(3, 4, 2)``)."""
    match = re.match(r"\d+(?:\.\d+)*", str(version).strip())
    return tuple(int(v) for v in match.group(0).split(".")) if match else (0,)


def usable(module: Any, minimum: Tuple[int, ...]) -> bool:
    """``True`` if a module's ``__version__`` is at least ``minimum``."""
    have, need = version_tuple(getattr(module, "__version__", "0")), tuple(int(v) for v in minimum)
    width = max(len(have), len(need))  # pad with zeros: "3.4" is 3.4.0
    return have + (0,) * (width - len(have)) >= need + (0,) * (width - len(need))


def _load(name: str) -> Any:
    with _LOCK:
        if name not in _LOADED:
            try:
                module = importlib.import_module(name)
            except Exception:  # pylint: disable=broad-exception-caught
                # ImportError when it is not installed; a broken install can raise
                # other errors, which must not stop rsgispy using its own code.
                module = None
            if module is not None and not usable(module, LIBRARIES[name][0]):
                module = None
            _LOADED[name] = module
        return _LOADED[name]


def library(name: str) -> Any:
    """
    The module of an optional pack library (``"webdataset"`` or ``"zarr"``)
    if rsgispy should use it, or ``None`` if rsgispy should use its own
    implementation.
    """
    if env_disabled(LIBRARIES[name][1]):
        return None
    return _load(name)
