"""
Dataclasses for ``dataset.json``, the description of an rsgispy chip dataset
(:doc:`/formats/chip_dataset`), with reading, writing and validation.

Every class is frozen and has ``from_dict`` and ``to_dict``. Unknown fields
are kept in ``extra`` and written back, so a dataset written by a newer minor
version of the format keeps its fields when an older rsgispy rewrites it.
"""

import dataclasses
import datetime
import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import rsgispy
from rsgispy.ml.chips import _schema

__all__ = [
    "GridSpec",
    "BandInfo",
    "InputSpec",
    "ClassDef",
    "AutoSource",
    "DerivedRule",
    "TargetSpec",
    "SplitSpec",
    "SamplingSpec",
    "DatasetSpec",
    "read_dataset_spec",
    "write_dataset_spec",
    "load_dataset_spec",
    "utc_now_iso",
    "parse_version",
]


def utc_now_iso() -> str:
    """The current time as an ISO 8601 UTC string, to the second."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse a ``MAJOR.MINOR.PATCH`` version string."""
    if not isinstance(version, str) or not _schema.SEMVER_RE.match(version):
        raise rsgispy.RSGISPyException(f"'{version}' is not a MAJOR.MINOR.PATCH version.")
    major, minor, patch = (int(v) for v in version.split("."))
    return major, minor, patch


def _err(where: str, msg: str) -> rsgispy.RSGISPyException:
    return rsgispy.RSGISPyException(f"{where}: {msg}")


def _check_number(val: Any, where: str, *, gt: Optional[float] = None,
                  ge: Optional[float] = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _err(where, f"must be a number (got {val!r}).")
    if gt is not None and not val > gt:
        raise _err(where, f"must be greater than {gt} (got {val!r}).")
    if ge is not None and not val >= ge:
        raise _err(where, f"must be at least {ge} (got {val!r}).")
    return float(val) if isinstance(val, float) else val


def _check_int(val: Any, where: str, *, ge: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        else:
            raise _err(where, f"must be an integer (got {val!r}).")
    if ge is not None and val < ge:
        raise _err(where, f"must be at least {ge} (got {val!r}).")
    return int(val)


def _check_str(val: Any, where: str) -> str:
    if not isinstance(val, str):
        raise _err(where, f"must be a string (got {val!r}).")
    return val


def _check_enum(val: Any, allowed: Sequence[str], where: str) -> str:
    if val not in allowed:
        raise _err(where, f"'{val}' is not one of {', '.join(allowed)}.")
    return val


def check_date(val: Any, where: str) -> str:
    """Check that a value is a valid ``YYYY-MM-DD`` date string and return it."""
    if isinstance(val, datetime.datetime):
        val = val.date()
    if isinstance(val, datetime.date):
        return val.isoformat()
    if not isinstance(val, str) or not _schema.DATE_RE.match(val):
        raise _err(where, f"must be a YYYY-MM-DD date (got {val!r}).")
    try:
        datetime.date.fromisoformat(val)
    except ValueError as exc:
        raise _err(where, f"'{val}' is not a valid date.") from exc
    return val


def _check_name(name: Any, where: str) -> str:
    if not isinstance(name, str) or not _schema.NAME_RE.match(name):
        raise _err(where, f"name {name!r} must match {_schema.NAME_PATTERN}.")
    return name


def _split_known(data: Mapping[str, Any], fields: Sequence[_schema.JsonField], where: str
                 ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not isinstance(data, Mapping):
        raise _err(where, f"must be an object (got {type(data).__name__}).")
    names = {fld.name for fld in fields}
    known = {k: v for k, v in data.items() if k in names and v is not None}
    extra = {k: v for k, v in data.items() if k not in names}
    for fld in fields:
        if fld.required and fld.name not in known:
            raise _err(where, f"the field '{fld.name}' is required.")
    return known, extra


def _emit(pairs: Sequence[Tuple[str, Any]], extra: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if val is None:
            continue
        out[key] = val
    for key, val in extra.items():
        if key not in out:
            out[key] = val
    return out


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """
    The pixel grid of a dataset: chip corners snap to it in each chip's
    native CRS.

    :param res: Pixel size in native CRS units (metres).
    :param chip_width: Default chip width in pixels.
    :param chip_height: Default chip height in pixels.
    :param origin: ``(x, y)`` grid origin (Default = ``(0, 0)``).
    :param snap: Chip corners are multiples of this distance from the origin;
                 a whole multiple of ``res`` (Default = ``res``). Use 60 to
                 align with the Sentinel-2 10, 20 and 60 m pixel grids.
    :param halo: Reserved: context pixels around inputs (Default = 0).
    :param extra: Unknown fields, kept when the file is rewritten.

    .. code:: python

        from rsgispy.ml.chips import GridSpec

        grid = GridSpec(res=10.0, chip_width=256, chip_height=256, snap=60.0)
    """

    res: float
    chip_width: int
    chip_height: int
    origin: Tuple[float, float] = (0.0, 0.0)
    snap: Optional[float] = None
    halo: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        where = "grid"
        object.__setattr__(self, "res", float(_check_number(self.res, f"{where}.res", gt=0)))
        object.__setattr__(self, "chip_width", _check_int(self.chip_width, f"{where}.chip_width", ge=1))
        object.__setattr__(self, "chip_height", _check_int(self.chip_height, f"{where}.chip_height", ge=1))
        if len(self.origin) != 2:
            raise _err(where, "origin must be [x, y].")
        object.__setattr__(
            self, "origin", tuple(float(_check_number(v, f"{where}.origin")) for v in self.origin)
        )
        if self.snap is not None:
            snap = float(_check_number(self.snap, f"{where}.snap", gt=0))
            ratio = snap / self.res
            if abs(ratio - round(ratio)) > 1e-9:
                raise _err(where, f"snap ({snap}) must be a whole multiple of res ({self.res}).")
            object.__setattr__(self, "snap", snap)
        object.__setattr__(self, "halo", _check_int(self.halo, f"{where}.halo", ge=0))

    @property
    def snap_dist(self) -> float:
        """The snapping distance (``snap``, or ``res`` when unset)."""
        return self.snap if self.snap is not None else self.res

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GridSpec":
        """Build from a ``dataset.json`` ``grid`` object."""
        known, extra = _split_known(data, _schema.GRID_FIELDS, "grid")
        return cls(
            res=known["res"],
            chip_width=known["chip_width"],
            chip_height=known["chip_height"],
            origin=tuple(known.get("origin", (0.0, 0.0))),
            snap=known.get("snap"),
            halo=known.get("halo", 0),
            extra=extra,
        )

    def to_dict(self) -> Dict[str, Any]:
        """The ``dataset.json`` ``grid`` object."""
        return _emit(
            [
                ("res", self.res),
                ("origin", list(self.origin)),
                ("snap", self.snap),
                ("chip_width", self.chip_width),
                ("chip_height", self.chip_height),
                ("halo", self.halo),
            ],
            self.extra,
        )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BandInfo:
    """
    A band of an input (STAC ``bands`` fields).

    :param name: Band name.
    :param common_name: STAC common name (e.g. ``red``).
    :param description: Description.
    :param center_wavelength: Centre wavelength (micrometres).
    :param full_width_half_max: Full width at half maximum (micrometres).
    :param unit: Unit of the scaled values.
    :param scale: Scale of stored values (``value * scale + offset``).
    :param offset: Offset applied after the scale.
    :param nodata: Band nodata value (overrides the input's).
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import BandInfo

        band = BandInfo("B04", common_name="red", scale=0.0001, offset=-0.1)
    """

    name: str
    common_name: Optional[str] = None
    description: Optional[str] = None
    center_wavelength: Optional[float] = None
    full_width_half_max: Optional[float] = None
    unit: Optional[str] = None
    scale: Optional[float] = None
    offset: Optional[float] = None
    nodata: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_str(self.name, "band.name")
        if not self.name:
            raise _err("band.name", "must not be empty.")
        for attr in ("center_wavelength", "full_width_half_max", "scale", "offset", "nodata"):
            val = getattr(self, attr)
            if val is not None:
                _check_number(val, f"band '{self.name}'.{attr}")

    @classmethod
    def from_dict(cls, data: Union[str, Mapping[str, Any]]) -> "BandInfo":
        """Build from a ``bands`` entry (a mapping, or just a name)."""
        if isinstance(data, str):
            return cls(name=data)
        known, extra = _split_known(data, _schema.BAND_FIELDS, "band")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``bands`` entry."""
        return _emit([(fld.name, getattr(self, fld.name)) for fld in _schema.BAND_FIELDS], self.extra)


def _check_mask(mask: Optional[Mapping[str, Any]], band_names: Sequence[str], where: str
                ) -> Optional[Dict[str, Any]]:
    if mask is None:
        return None
    known, extra = _split_known(mask, _schema.MASK_FIELDS, f"{where}.mask")
    band = _check_str(known["band"], f"{where}.mask.band")
    if band not in band_names:
        raise _err(f"{where}.mask.band", f"'{band}' is not one of the input's bands.")
    out: Dict[str, Any] = {"band": band}
    for key in ("invalid_values", "cloud_values"):
        if key in known:
            vals = known[key]
            if not isinstance(vals, (list, tuple)):
                raise _err(f"{where}.mask.{key}", "must be a list of numbers.")
            out[key] = [_check_number(v, f"{where}.mask.{key}") for v in vals]
    out.update(extra)
    return out


@dataclass(frozen=True)
class InputSpec:
    """
    A named imagery input of a dataset (e.g. ``s2``) with a fixed band list.

    :param bands: The bands, in the order of the source rasters (``BandInfo``
                  objects, dicts or band names).
    :param description: Description.
    :param collection: Source collection, e.g. a STAC collection id.
    :param license: SPDX licence id of the input data.
    :param res: Pixel size of this input (Default = the grid's ``res``).
    :param resampling: Resampling used when a source is warped onto the chip
                       grid (Default = ``"nearest"``).
    :param dtype: Stored data type.
    :param nodata: Stored nodata value.
    :param mask: Optional quality band: ``{"band": name, "invalid_values":
                 [...], "cloud_values": [...]}``. The band must be one of
                 ``bands``; it is used for the valid mask, ``valid_frac`` and
                 ``cloud_frac`` and is not part of the arrays readers return.
    :param steps: Number of time steps, or a list of step names (Default = 1).
    :param required: Whether a chip is invalid without this input
                     (Default = ``True``).
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import InputSpec

        s2 = InputSpec(bands=["B02", "B03", "B04", "B08"], res=10.0,
                       dtype="uint16", nodata=0)
    """

    bands: Tuple[BandInfo, ...]
    description: Optional[str] = None
    collection: Optional[str] = None
    license: Optional[str] = None
    res: Optional[float] = None
    resampling: str = "nearest"
    dtype: Optional[str] = None
    nodata: Optional[float] = None
    mask: Optional[Dict[str, Any]] = None
    steps: Union[int, Tuple[str, ...]] = 1
    required: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        where = "input"
        if isinstance(self.bands, (str, bytes)) or not self.bands:
            raise _err(f"{where}.bands", "at least one band is required.")
        bands = tuple(b if isinstance(b, BandInfo) else BandInfo.from_dict(b) for b in self.bands)
        names = [b.name for b in bands]
        if len(set(names)) != len(names):
            raise _err(f"{where}.bands", f"band names must be unique (got {names}).")
        object.__setattr__(self, "bands", bands)
        if self.res is not None:
            object.__setattr__(self, "res", float(_check_number(self.res, f"{where}.res", gt=0)))
        _check_enum(self.resampling, _schema.RESAMPLING_METHODS, f"{where}.resampling")
        if self.dtype is not None:
            _check_enum(self.dtype, _schema.DTYPES, f"{where}.dtype")
        if self.nodata is not None:
            _check_number(self.nodata, f"{where}.nodata")
        object.__setattr__(self, "mask", _check_mask(self.mask, names, where))
        if isinstance(self.steps, (list, tuple)):
            steps = tuple(_check_str(s, f"{where}.steps") for s in self.steps)
            if not steps or len(set(steps)) != len(steps):
                raise _err(f"{where}.steps", "step names must be unique and not empty.")
            object.__setattr__(self, "steps", steps)
        else:
            object.__setattr__(self, "steps", _check_int(self.steps, f"{where}.steps", ge=1))
        if not isinstance(self.required, bool):
            raise _err(f"{where}.required", "must be true or false.")

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return len(self.steps) if isinstance(self.steps, tuple) else int(self.steps)

    @property
    def step_names(self) -> List[str]:
        """Step names (``"0"``, ``"1"``, … when the steps are not named)."""
        if isinstance(self.steps, tuple):
            return list(self.steps)
        return [str(i) for i in range(int(self.steps))]

    @property
    def band_names(self) -> List[str]:
        """Names of all the bands, in the order of the source rasters."""
        return [b.name for b in self.bands]

    @property
    def mask_band(self) -> Optional[str]:
        """Name of the quality band, if any."""
        return None if self.mask is None else self.mask["band"]

    @property
    def data_band_idxs(self) -> List[int]:
        """0-based indexes of the bands returned by readers (all but the mask band)."""
        return [i for i, b in enumerate(self.bands) if b.name != self.mask_band]

    @property
    def data_band_names(self) -> List[str]:
        """Names of the bands returned by readers (all but the mask band)."""
        return [self.bands[i].name for i in self.data_band_idxs]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InputSpec":
        """Build from a ``dataset.json`` input object."""
        known, extra = _split_known(data, _schema.INPUT_FIELDS, "input")
        if isinstance(known.get("steps"), list):
            known["steps"] = tuple(known["steps"])
        known["bands"] = tuple(BandInfo.from_dict(b) for b in known["bands"])
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``dataset.json`` input object."""
        steps: Any = list(self.steps) if isinstance(self.steps, tuple) else self.steps
        return _emit(
            [
                ("description", self.description),
                ("collection", self.collection),
                ("license", self.license),
                ("res", self.res),
                ("resampling", self.resampling),
                ("dtype", self.dtype),
                ("nodata", self.nodata),
                ("steps", steps),
                ("required", self.required),
                ("bands", [b.to_dict() for b in self.bands]),
                ("mask", self.mask),
            ],
            self.extra,
        )


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassDef:
    """
    A class of a categorical target.

    :param value: Class value.
    :param name: Class name.
    :param colour: Colour, ``#rrggbb`` or ``#rrggbbaa``.
    :param description: Description.
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import ClassDef

        mangrove = ClassDef(1, "mangrove", colour="#1b7837")
    """

    value: int
    name: str
    colour: Optional[str] = None
    description: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _check_int(self.value, "class.value"))
        _check_str(self.name, "class.name")
        if self.colour is not None and not _schema.COLOUR_RE.match(str(self.colour)):
            raise _err(f"class '{self.name}'.colour", f"'{self.colour}' is not #rrggbb or #rrggbbaa.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ClassDef":
        """Build from a ``classes`` entry."""
        known, extra = _split_known(data, _schema.CLASS_FIELDS, "class")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``classes`` entry."""
        return _emit([(fld.name, getattr(self, fld.name)) for fld in _schema.CLASS_FIELDS], self.extra)


@dataclass(frozen=True)
class AutoSource:
    """
    An existing product that labels are extracted from automatically.

    :param uri: The source raster (path, URI or GDAL virtual file system path).
    :param title: Title.
    :param version: Product version.
    :param valid_start: Default validity period of labels from this source:
                        first date (``YYYY-MM-DD``).
    :param valid_end: Default validity period: last date.
    :param license: SPDX licence id of the source.
    :param band: Band of the source raster to read (Default = 1).
    :param class_map: Source value (as a string) to target value; ``"*"``
                      maps unlisted values (``None`` maps to nodata).
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import AutoSource

        gmw = AutoSource("/data/gmw/gmw_v4_2020.vrt", valid_start="2020-01-01",
                         valid_end="2020-12-31", class_map={"1": 1, "*": 0})
    """

    uri: str
    title: Optional[str] = None
    version: Optional[str] = None
    valid_start: Optional[str] = None
    valid_end: Optional[str] = None
    license: Optional[str] = None
    band: int = 1
    class_map: Optional[Dict[str, Optional[float]]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_str(self.uri, "auto_source.uri")
        if (self.valid_start is None) != (self.valid_end is None):
            raise _err("auto_source", "give both valid_start and valid_end, or neither.")
        if self.valid_start is not None:
            object.__setattr__(self, "valid_start", check_date(self.valid_start, "auto_source.valid_start"))
            object.__setattr__(self, "valid_end", check_date(self.valid_end, "auto_source.valid_end"))
            if self.valid_end < self.valid_start:
                raise _err("auto_source", "valid_end is before valid_start.")
        object.__setattr__(self, "band", _check_int(self.band, "auto_source.band", ge=1))
        if self.class_map is not None:
            cmap: Dict[str, Optional[float]] = {}
            for key, val in dict(self.class_map).items():
                skey = str(key)
                if skey != "*":
                    try:
                        float(skey)
                    except ValueError as exc:
                        raise _err("auto_source.class_map", f"key '{key}' is not a number or '*'.") from exc
                if val is not None:
                    _check_number(val, f"auto_source.class_map['{key}']")
                cmap[skey] = val
            object.__setattr__(self, "class_map", cmap)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AutoSource":
        """Build from an ``auto_sources`` entry."""
        known, extra = _split_known(data, _schema.AUTO_SOURCE_FIELDS, "auto_source")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``auto_sources`` entry."""
        return _emit(
            [(fld.name, getattr(self, fld.name)) for fld in _schema.AUTO_SOURCE_FIELDS], self.extra
        )


@dataclass(frozen=True)
class DerivedRule:
    """
    How a chip-level target is computed from a pixel target.

    :param target: The pixel target the label is computed from.
    :param method: ``majority``, ``presence``, ``class_fraction``,
                   ``class_fractions``, ``mean`` or ``median``.
    :param class_value: The class for ``class_fraction`` (JSON key ``class``).
    :param threshold: Minimum class fraction for ``presence`` (Default = any
                      pixel).
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import DerivedRule

        rule = DerivedRule("mangrove", "class_fraction", class_value=1)
    """

    target: str
    method: str
    class_value: Optional[int] = None
    threshold: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_name(self.target, "derived_from.target")
        _check_enum(self.method, _schema.DERIVED_METHODS, "derived_from.method")
        if self.class_value is not None:
            object.__setattr__(self, "class_value", _check_int(self.class_value, "derived_from.class"))
        if self.method == "class_fraction" and self.class_value is None:
            raise _err("derived_from", "method 'class_fraction' needs a 'class'.")
        if self.threshold is not None:
            _check_number(self.threshold, "derived_from.threshold", ge=0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DerivedRule":
        """Build from a ``derived_from`` object."""
        known, extra = _split_known(data, _schema.DERIVED_FIELDS, "derived_from")
        if "class" in known:
            known["class_value"] = known.pop("class")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``derived_from`` object."""
        return _emit(
            [
                ("target", self.target),
                ("method", self.method),
                ("class", self.class_value),
                ("threshold", self.threshold),
            ],
            self.extra,
        )


_DERIVED_TASKS = {
    "majority": ("segmentation", "chip_classification"),
    "presence": ("segmentation", "chip_multilabel"),
    "class_fraction": ("segmentation", "chip_regression"),
    "class_fractions": ("segmentation", "chip_regression"),
    "mean": ("pixel_regression", "chip_regression"),
    "median": ("pixel_regression", "chip_regression"),
}
"""Derived method to (parent task, child task)."""


@dataclass(frozen=True)
class TargetSpec:
    """
    A named thing to predict, with its task.

    :param task: ``segmentation``, ``pixel_regression``,
                 ``chip_classification``, ``chip_multilabel`` or
                 ``chip_regression``.
    :param classes: Classes of a categorical task (``ClassDef`` objects or
                    dicts).
    :param ignore_value: Label value meaning "not labelled, ignore in the
                         loss" (e.g. 255).
    :param dtype: Stored data type of label rasters (Default = ``uint8`` or
                  ``uint16`` for segmentation, ``float32`` for pixel
                  regression).
    :param nodata: Nodata value of label rasters.
    :param unit: Unit of regression values.
    :param valid_range: ``(min, max)`` of valid values.
    :param scale: Scale of stored values.
    :param offset: Offset of stored values.
    :param res: Label resolution (Default = the grid's ``res``).
    :param resampling: Resampling used when a source is warped
                       (Default = ``"nearest"``; use ``"average"`` to
                       aggregate a finer reference).
    :param n_outputs: Bands (pixel regression) or values (chip regression)
                      (Default = 1).
    :param max_time_gap: Days by which an acquisition may fall outside a
                         label's validity period and still be paired with it
                         (Default = 0).
    :param auto_sources: Name to :class:`AutoSource`.
    :param derived_from: :class:`DerivedRule` of a chip-level target computed
                         from a pixel target.
    :param agreement_tolerance: Continuous targets: the absolute difference
                                still counted as agreement.
    :param description: Description.
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import ClassDef, TargetSpec

        mangrove = TargetSpec(
            "segmentation",
            classes=[ClassDef(0, "other", "#cccccc"), ClassDef(1, "mangrove", "#1b7837")],
            ignore_value=255, nodata=255,
        )
    """

    task: str
    classes: Tuple[ClassDef, ...] = ()
    ignore_value: Optional[float] = None
    dtype: Optional[str] = None
    nodata: Optional[float] = None
    unit: Optional[str] = None
    valid_range: Optional[Tuple[float, float]] = None
    scale: Optional[float] = None
    offset: Optional[float] = None
    res: Optional[float] = None
    resampling: str = "nearest"
    n_outputs: int = 1
    max_time_gap: int = 0
    auto_sources: Dict[str, AutoSource] = field(default_factory=dict)
    derived_from: Optional[DerivedRule] = None
    agreement_tolerance: Optional[float] = None
    description: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:  # pylint: disable=too-many-branches
        where = "target"
        if self.task in _schema.RESERVED_TASKS:
            raise _err(f"{where}.task", f"'{self.task}' is reserved and not supported by format "
                       f"{_schema.SCHEMA_VERSION}.")
        _check_enum(self.task, _schema.TASKS, f"{where}.task")
        classes = tuple(c if isinstance(c, ClassDef) else ClassDef.from_dict(c) for c in self.classes)
        object.__setattr__(self, "classes", classes)
        if self.task in _schema.CATEGORICAL_TASKS and self.derived_from is None and not classes:
            raise _err(f"{where}.classes", f"a {self.task} target needs classes.")
        values = [c.value for c in classes]
        if len(set(values)) != len(values):
            raise _err(f"{where}.classes", f"class values must be unique (got {values}).")
        names = [c.name for c in classes]
        if len(set(names)) != len(names):
            raise _err(f"{where}.classes", f"class names must be unique (got {names}).")
        for attr in ("ignore_value", "nodata", "scale", "offset", "agreement_tolerance"):
            val = getattr(self, attr)
            if val is not None:
                _check_number(val, f"{where}.{attr}")
        if self.ignore_value is not None and self.ignore_value in values:
            raise _err(f"{where}.ignore_value", f"{self.ignore_value} is also a class value.")
        if self.dtype is not None:
            _check_enum(self.dtype, _schema.DTYPES, f"{where}.dtype")
        if self.valid_range is not None:
            if len(self.valid_range) != 2:
                raise _err(f"{where}.valid_range", "must be [min, max].")
            rng = tuple(float(_check_number(v, f"{where}.valid_range")) for v in self.valid_range)
            if rng[1] < rng[0]:
                raise _err(f"{where}.valid_range", "max is less than min.")
            object.__setattr__(self, "valid_range", rng)
        if self.res is not None:
            object.__setattr__(self, "res", float(_check_number(self.res, f"{where}.res", gt=0)))
        _check_enum(self.resampling, _schema.RESAMPLING_METHODS, f"{where}.resampling")
        object.__setattr__(self, "n_outputs", _check_int(self.n_outputs, f"{where}.n_outputs", ge=1))
        object.__setattr__(self, "max_time_gap", _check_int(self.max_time_gap, f"{where}.max_time_gap", ge=0))
        srcs: Dict[str, AutoSource] = {}
        for key, val in dict(self.auto_sources).items():
            _check_name(key, f"{where}.auto_sources")
            srcs[key] = val if isinstance(val, AutoSource) else AutoSource.from_dict(val)
        object.__setattr__(self, "auto_sources", srcs)
        if self.derived_from is not None:
            rule = self.derived_from
            if not isinstance(rule, DerivedRule):
                rule = DerivedRule.from_dict(rule)
                object.__setattr__(self, "derived_from", rule)
            child_task = _DERIVED_TASKS[rule.method][1]
            if self.task != child_task:
                raise _err(f"{where}.derived_from", f"method '{rule.method}' gives a {child_task} "
                           f"target, not {self.task}.")
            if self.task not in _schema.CHIP_TASKS:
                raise _err(f"{where}.derived_from", "only chip-level targets can be derived.")

    @property
    def is_pixel(self) -> bool:
        """Whether labels are rasters (segmentation, pixel regression)."""
        return self.task in _schema.PIXEL_TASKS

    @property
    def is_categorical(self) -> bool:
        """Whether labels are class values."""
        return self.task in _schema.CATEGORICAL_TASKS

    @property
    def class_values(self) -> List[int]:
        """Class values, in the order of ``classes``."""
        return [c.value for c in self.classes]

    @property
    def storage_dtype(self) -> str:
        """The data type of label rasters (``dtype`` or the task default)."""
        if self.dtype is not None:
            return self.dtype
        if self.task == "segmentation":
            vals = self.class_values + [
                v for v in (self.ignore_value, self.nodata) if v is not None
            ]
            return "uint8" if all(0 <= v <= 255 for v in vals) else "uint16"
        return "float32"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetSpec":
        """Build from a ``dataset.json`` target object."""
        known, extra = _split_known(data, _schema.TARGET_FIELDS, "target")
        if "classes" in known:
            known["classes"] = tuple(ClassDef.from_dict(c) for c in known["classes"])
        if "valid_range" in known:
            known["valid_range"] = tuple(known["valid_range"])
        if "auto_sources" in known:
            known["auto_sources"] = {
                k: AutoSource.from_dict(v) for k, v in dict(known["auto_sources"]).items()
            }
        if "derived_from" in known:
            known["derived_from"] = DerivedRule.from_dict(known["derived_from"])
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``dataset.json`` target object."""
        return _emit(
            [
                ("task", self.task),
                ("description", self.description),
                ("dtype", self.dtype),
                ("nodata", self.nodata),
                ("ignore_value", self.ignore_value),
                ("unit", self.unit),
                ("valid_range", None if self.valid_range is None else list(self.valid_range)),
                ("scale", self.scale),
                ("offset", self.offset),
                ("res", self.res),
                (
                    "resampling",
                    self.resampling if self.is_pixel or self.resampling != "nearest" else None,
                ),
                ("n_outputs", self.n_outputs if self.n_outputs != 1 else None),
                ("max_time_gap", self.max_time_gap),
                ("agreement_tolerance", self.agreement_tolerance),
                ("classes", [c.to_dict() for c in self.classes] or None),
                (
                    "auto_sources",
                    {k: v.to_dict() for k, v in self.auto_sources.items()} or None,
                ),
                ("derived_from", None if self.derived_from is None else self.derived_from.to_dict()),
            ],
            self.extra,
        )


# ---------------------------------------------------------------------------
# Split and sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitSpec:
    """
    How the splits were assigned (recorded by
    :func:`~rsgispy.ml.chips.assign_splits`).

    :param method: ``spatial_block``, ``random`` or ``manual``.
    :param block_size: Block size in metres in ``block_crs``.
    :param block_crs: CRS of the blocks (Default = ``EPSG:6933``, equal area).
    :param ratios: Split name to share of the groups.
    :param n_folds: Number of cross-validation folds.
    :param stratify_target: Target used to stratify the split.
    :param buffer: Distance (metres) within which chips are grouped.
    :param rnd_seed: Random seed.
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import SplitSpec

        split = SplitSpec("spatial_block", block_size=50000,
                          ratios={"train": 0.7, "validate": 0.15, "test": 0.15})
    """

    method: str
    block_size: Optional[float] = None
    block_crs: str = _schema.DEFAULT_BLOCK_CRS
    ratios: Optional[Dict[str, float]] = None
    n_folds: Optional[int] = None
    stratify_target: Optional[str] = None
    buffer: float = 0.0
    rnd_seed: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_enum(self.method, _schema.SPLIT_METHODS, "split.method")
        if self.block_size is not None:
            _check_number(self.block_size, "split.block_size", gt=0)
        if self.ratios is not None:
            for key, val in self.ratios.items():
                _check_enum(key, _schema.SPLITS, "split.ratios")
                _check_number(val, f"split.ratios.{key}", ge=0)
        if self.n_folds is not None:
            _check_int(self.n_folds, "split.n_folds", ge=2)
        _check_number(self.buffer, "split.buffer", ge=0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SplitSpec":
        """Build from the ``split`` object."""
        known, extra = _split_known(data, _schema.SPLIT_FIELDS, "split")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``split`` object."""
        return _emit([(fld.name, getattr(self, fld.name)) for fld in _schema.SPLIT_FIELDS], self.extra)


@dataclass(frozen=True)
class SamplingSpec:
    """
    The sampling design of the chips.

    :param design: ``systematic``, ``simple_random``, ``stratified_random``
                   or ``purposive``.
    :param strata_source: What the strata were taken from.
    :param description: Description.
    :param extra: Unknown fields.

    .. code:: python

        from rsgispy.ml.chips import SamplingSpec

        smpl = SamplingSpec("stratified_random", strata_source="GMW v4.0 2020")
    """

    design: str
    strata_source: Optional[str] = None
    description: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_enum(self.design, _schema.SAMPLING_DESIGNS, "sampling.design")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SamplingSpec":
        """Build from the ``sampling`` object."""
        known, extra = _split_known(data, _schema.SAMPLING_FIELDS, "sampling")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The ``sampling`` object."""
        return _emit(
            [(fld.name, getattr(self, fld.name)) for fld in _schema.SAMPLING_FIELDS], self.extra
        )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _wrap(where: str, func, *args):
    try:
        return func(*args)
    except rsgispy.RSGISPyException as exc:
        raise rsgispy.RSGISPyException(f"{where}: {exc}") from exc


@dataclass(frozen=True)
class DatasetSpec:  # pylint: disable=too-many-instance-attributes
    """
    The content of ``dataset.json``: everything that is the same for every
    chip of a dataset.

    :param id: Dataset id, matching ``[a-z0-9_-]+``.
    :param grid: The :class:`GridSpec`.
    :param inputs: Input name to :class:`InputSpec`.
    :param targets: Target name to :class:`TargetSpec`.
    :param version: Dataset version (semver; Default = ``"1.0.0"``).
    :param title: Title.
    :param description: Description.
    :param created: When the dataset was created (ISO 8601, UTC).
    :param updated: When ``dataset.json`` was last written.
    :param license: SPDX licence id.
    :param citation: How to cite the dataset.
    :param providers: Providers (STAC provider objects).
    :param keywords: Keywords.
    :param index: File name of the chip index (Default = ``chips.gpkg``).
    :param index_crs: CRS of the index geometries (Default = ``EPSG:4326``).
    :param split: :class:`SplitSpec`, if splits were assigned.
    :param sampling: :class:`SamplingSpec`, the sampling design.
    :param accepted_statuses: Statuses used for training by default
                              (Default = ``("confirmed", "corrected")``).
    :param stats: Name to path of a normalisation statistics file.
    :param history: Change log entries ``{version, date, notes}``.
    :param provenance: rsgispy version and creation parameters.
    :param user: Free-form user fields.
    :param schema_version: Format version (Default = the version this rsgispy
                           writes).
    :param extra: Unknown top-level fields.

    .. code:: python

        from rsgispy.ml.chips import DatasetSpec, GridSpec

        spec = DatasetSpec(id="my_chips", grid=GridSpec(10.0, 256, 256))
        spec_dict = spec.to_dict()
    """

    id: str
    grid: GridSpec
    inputs: Dict[str, InputSpec] = field(default_factory=dict)
    targets: Dict[str, TargetSpec] = field(default_factory=dict)
    version: str = "1.0.0"
    title: Optional[str] = None
    description: Optional[str] = None
    created: Optional[str] = None
    updated: Optional[str] = None
    license: Optional[str] = None
    citation: Any = None
    providers: Optional[List[Any]] = None
    keywords: Optional[List[str]] = None
    index: str = _schema.INDEX_FILE
    index_crs: str = _schema.DEFAULT_INDEX_CRS
    split: Optional[SplitSpec] = None
    sampling: Optional[SamplingSpec] = None
    accepted_statuses: Tuple[str, ...] = _schema.DEFAULT_ACCEPTED_STATUSES
    stats: Dict[str, str] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    user: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = _schema.SCHEMA_VERSION
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:  # pylint: disable=too-many-branches
        if not isinstance(self.id, str) or not _schema.DATASET_ID_RE.match(self.id):
            raise _err("dataset.json", f"id {self.id!r} must match {_schema.DATASET_ID_PATTERN}.")
        if isinstance(self.grid, Mapping):
            object.__setattr__(self, "grid", GridSpec.from_dict(self.grid))
        if not isinstance(self.grid, GridSpec):
            raise _err("dataset.json", "grid must be a GridSpec.")
        parse_version(self.version)
        parse_version(self.schema_version)
        inputs: Dict[str, InputSpec] = {}
        for name, inp in dict(self.inputs).items():
            _check_name(name, "inputs")
            inputs[name] = inp if isinstance(inp, InputSpec) else _wrap(
                f"inputs.{name}", InputSpec.from_dict, inp
            )
        object.__setattr__(self, "inputs", inputs)
        targets: Dict[str, TargetSpec] = {}
        for name, tgt in dict(self.targets).items():
            _check_name(name, "targets")
            targets[name] = tgt if isinstance(tgt, TargetSpec) else _wrap(
                f"targets.{name}", TargetSpec.from_dict, tgt
            )
        object.__setattr__(self, "targets", targets)
        if isinstance(self.split, Mapping):
            object.__setattr__(self, "split", _wrap("split", SplitSpec.from_dict, self.split))
        if isinstance(self.sampling, Mapping):
            object.__setattr__(self, "sampling", _wrap("sampling", SamplingSpec.from_dict, self.sampling))
        statuses = tuple(self.accepted_statuses)
        for status in statuses:
            _check_enum(status, _schema.STATUSES, "accepted_statuses")
        object.__setattr__(self, "accepted_statuses", statuses)
        _check_str(self.index, "index")
        _check_str(self.index_crs, "index_crs")
        self._check_cross_refs()

    def _check_cross_refs(self) -> None:
        for name, inp in self.inputs.items():
            self._check_res(f"inputs.{name}", inp.res)
        for name, tgt in self.targets.items():
            self._check_res(f"targets.{name}", tgt.res)
            rule = tgt.derived_from
            if rule is not None:
                parent = self.targets.get(rule.target)
                if parent is None:
                    raise _err(f"targets.{name}.derived_from", f"target '{rule.target}' does not exist.")
                parent_task = _DERIVED_TASKS[rule.method][0]
                if parent.task != parent_task:
                    raise _err(f"targets.{name}.derived_from", f"method '{rule.method}' needs a "
                               f"{parent_task} target, but '{rule.target}' is {parent.task}.")
                if rule.class_value is not None and rule.class_value not in parent.class_values:
                    raise _err(f"targets.{name}.derived_from", f"class {rule.class_value} is not a "
                               f"class of '{rule.target}'.")
        if self.split is not None and self.split.stratify_target is not None:
            if self.split.stratify_target not in self.targets:
                raise _err("split.stratify_target", f"target '{self.split.stratify_target}' does not exist.")

    def _check_res(self, where: str, res: Optional[float]) -> None:
        if res is None:
            return
        grid = self.grid
        for size in (grid.chip_width, grid.chip_height):
            n_pxl = size * grid.res / res
            if abs(n_pxl - round(n_pxl)) > 1e-6:
                raise _err(f"{where}.res", f"the default chip extent ({size * grid.res:g}) is not a "
                           f"whole number of {res:g} pixels.")

    @property
    def required_inputs(self) -> List[str]:
        """Names of the required inputs, in the order they were defined."""
        return [name for name, inp in self.inputs.items() if inp.required]

    def input_res(self, name: str) -> float:
        """Pixel size of an input (its ``res`` or the grid's)."""
        res = self.inputs[name].res
        return self.grid.res if res is None else res

    def target_res(self, name: str) -> float:
        """Pixel size of a target's labels (its ``res`` or the grid's)."""
        res = self.targets[name].res
        return self.grid.res if res is None else res

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, check_version: bool = True) -> "DatasetSpec":
        """
        Build from the content of ``dataset.json``.

        :param data: The parsed JSON.
        :param check_version: Whether to refuse a different major version of
                              the format and warn about a newer minor version
                              (Default = ``True``).
        """
        known, extra = _split_known(data, _schema.DATASET_FIELDS, "dataset.json")
        if known["type"] != _schema.DATASET_TYPE:
            raise _err("dataset.json", f"type must be '{_schema.DATASET_TYPE}' (got '{known['type']}').")
        if check_version:
            check_schema_version(known["schema_version"])
        known.pop("type")
        for key in ("grid",):
            known[key] = _wrap(key, GridSpec.from_dict, known[key])
        if "split" in known:
            known["split"] = _wrap("split", SplitSpec.from_dict, known["split"])
        if "sampling" in known:
            known["sampling"] = _wrap("sampling", SamplingSpec.from_dict, known["sampling"])
        if "accepted_statuses" in known:
            known["accepted_statuses"] = tuple(known["accepted_statuses"])
        for entry in known.get("history", []):
            if not isinstance(entry, Mapping) or "version" not in entry or "date" not in entry:
                raise _err("history", "each entry needs a version and a date.")
        if "provenance" in known and "rsgispy_version" not in known["provenance"]:
            raise _err("provenance", "the field 'rsgispy_version' is required.")
        return cls(extra=extra, **known)

    def to_dict(self) -> Dict[str, Any]:
        """The content of ``dataset.json``."""
        return _emit(
            [
                ("type", _schema.DATASET_TYPE),
                ("schema_version", self.schema_version),
                ("id", self.id),
                ("title", self.title),
                ("description", self.description),
                ("version", self.version),
                ("created", self.created),
                ("updated", self.updated),
                ("license", self.license),
                ("citation", self.citation),
                ("providers", self.providers),
                ("keywords", self.keywords),
                ("index", self.index),
                ("index_crs", self.index_crs),
                ("grid", self.grid.to_dict()),
                ("inputs", {k: v.to_dict() for k, v in self.inputs.items()}),
                ("targets", {k: v.to_dict() for k, v in self.targets.items()}),
                ("split", None if self.split is None else self.split.to_dict()),
                ("sampling", None if self.sampling is None else self.sampling.to_dict()),
                ("accepted_statuses", list(self.accepted_statuses)),
                ("stats", dict(self.stats) or None),
                ("history", list(self.history) or None),
                ("provenance", dict(self.provenance)),
                ("user", dict(self.user) or None),
            ],
            self.extra,
        )

    def replace(self, **changes: Any) -> "DatasetSpec":
        """Return a copy with some fields changed."""
        return dataclasses.replace(self, **changes)


def check_schema_version(version: str) -> None:
    """
    Check that rsgispy can read a dataset of a format version: the same major
    version is required, and a newer minor version gives a warning.
    """
    major, minor, _patch = parse_version(version)
    my_major, my_minor, _my_patch = parse_version(_schema.SCHEMA_VERSION)
    if major != my_major:
        raise rsgispy.RSGISPyException(
            f"The dataset uses chip dataset format {version}; this version of rsgispy "
            f"reads format {my_major}.x only."
        )
    if minor > my_minor:
        warnings.warn(
            f"The dataset uses chip dataset format {version}, newer than {_schema.SCHEMA_VERSION}: "
            "unknown fields are kept but ignored, and the dataset is opened read-only.",
            stacklevel=3,
        )


def is_writable_version(version: str) -> bool:
    """Whether rsgispy may write to a dataset of a format version."""
    return parse_version(version) <= parse_version(_schema.SCHEMA_VERSION)


def read_dataset_spec(spec_file: str, *, check_version: bool = True) -> DatasetSpec:
    """
    Read and validate a ``dataset.json`` file.

    :param spec_file: Path of the file.
    :param check_version: Whether to check the format version (Default = ``True``).
    :return: The :class:`DatasetSpec`.

    .. code:: python

        from rsgispy.ml.chips import read_dataset_spec

        spec = read_dataset_spec("my_chips/dataset.json")
    """
    with open(spec_file, "r", encoding="utf-8") as in_fp:
        data = json.load(in_fp)
    return DatasetSpec.from_dict(data, check_version=check_version)


def write_dataset_spec(spec: DatasetSpec, spec_file: str) -> None:
    """
    Write a ``dataset.json`` file atomically (to a temporary file that is then
    renamed).

    :param spec: The :class:`DatasetSpec`.
    :param spec_file: Path of the file.

    .. code:: python

        from rsgispy.ml.chips import DatasetSpec, GridSpec, write_dataset_spec

        write_dataset_spec(DatasetSpec(id="my_chips", grid=GridSpec(10.0, 256, 256)),
                           "dataset.json")
    """
    text = _schema.to_json_text(spec.to_dict())
    tmp_file = f"{spec_file}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as out_fp:
        out_fp.write(text)
    os.replace(tmp_file, spec_file)


def load_dataset_spec(spec: Union[DatasetSpec, Mapping[str, Any], str]) -> DatasetSpec:
    """Accept a :class:`DatasetSpec`, a dict (``dataset.json`` content) or a file path."""
    if isinstance(spec, DatasetSpec):
        return spec
    if isinstance(spec, Mapping):
        data = dict(spec)
        data.setdefault("type", _schema.DATASET_TYPE)
        data.setdefault("schema_version", _schema.SCHEMA_VERSION)
        data.setdefault("version", "1.0.0")
        data.setdefault("index", _schema.INDEX_FILE)
        data.setdefault("index_crs", _schema.DEFAULT_INDEX_CRS)
        data.setdefault("inputs", {})
        data.setdefault("targets", {})
        data.setdefault("accepted_statuses", list(_schema.DEFAULT_ACCEPTED_STATUSES))
        data.setdefault("created", utc_now_iso())
        data.setdefault("updated", data["created"])
        data.setdefault("provenance", {"rsgispy_version": getattr(rsgispy, "__version__", "unknown")})
        return DatasetSpec.from_dict(data)
    if isinstance(spec, (str, os.PathLike)):
        return read_dataset_spec(os.fspath(spec))
    raise rsgispy.RSGISPyException(f"Cannot build a DatasetSpec from {type(spec).__name__}.")
