"""
The :class:`ChipDataset` handle, creating and opening chip datasets, adding
inputs and targets, and writing the format files published in the
documentation.
"""

import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import geopandas as gpd
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.chips.spec import (
    ClassDef,
    DatasetSpec,
    InputSpec,
    TargetSpec,
    is_writable_version,
    load_dataset_spec,
    read_dataset_spec,
    utc_now_iso,
    write_dataset_spec,
)

__all__ = [
    "ChipDataset",
    "create_chip_dataset",
    "open_chip_dataset",
    "add_input",
    "add_target",
    "target_spec_from_class_img",
    "write_format_files",
    "as_dataset",
]

PathLike = Union[str, "os.PathLike[str]"]


def _is_uri(path: str) -> bool:
    return "://" in path or path.startswith("/vsi")


class ChipDataset:
    """
    A light handle on a chip dataset folder: its location, its
    :class:`~rsgispy.ml.chips.DatasetSpec` and its chip index. Every function
    of :mod:`rsgispy.ml.chips` accepts either a ``ChipDataset`` or the path of
    a dataset folder.

    :param dataset_dir: The dataset folder.
    :param spec: The dataset description.

    .. code:: python

        from rsgispy.ml.chips import open_chip_dataset

        ds = open_chip_dataset("my_chips")
        chips = ds.chips()
        print(len(chips), ds.spec.id)
    """

    def __init__(self, dataset_dir: PathLike, spec: DatasetSpec) -> None:
        self.dataset_dir = os.path.abspath(os.fspath(dataset_dir))
        self.spec = spec

    def __repr__(self) -> str:
        return f"ChipDataset('{self.dataset_dir}', id='{self.spec.id}', version='{self.spec.version}')"

    @property
    def spec_path(self) -> str:
        """Path of ``dataset.json``."""
        return os.path.join(self.dataset_dir, _schema.SPEC_FILE)

    @property
    def index_path(self) -> str:
        """Path of the chip index (``chips.gpkg``)."""
        return os.path.join(self.dataset_dir, self.spec.index)

    @property
    def writable(self) -> bool:
        """Whether this rsgispy may write to the dataset (its format is not newer)."""
        return is_writable_version(self.spec.schema_version)

    def require_writable(self) -> None:
        """Raise if this rsgispy may not write to the dataset."""
        if not self.writable:
            raise rsgispy.RSGISPyException(
                f"The dataset uses chip dataset format {self.spec.schema_version}, newer than "
                f"{_schema.SCHEMA_VERSION}: this version of rsgispy only reads it."
            )

    def connect(self, *, readonly: bool = False):
        """An SQLite connection to the chip index (see :mod:`rsgispy.ml.chips._gpkg`)."""
        return _gpkg.connect(self.index_path, readonly=readonly)

    def target_spec(self, name: str) -> TargetSpec:
        """The spec of a target (raises a clear error for an unknown name)."""
        if name not in self.spec.targets:
            raise rsgispy.RSGISPyException(
                f"Target '{name}' is not defined in the dataset (targets: "
                f"{', '.join(self.spec.targets) or 'none'})."
            )
        return self.spec.targets[name]

    def input_spec(self, name: str) -> InputSpec:
        """The spec of an input (raises a clear error for an unknown name)."""
        if name not in self.spec.inputs:
            raise rsgispy.RSGISPyException(
                f"Input '{name}' is not defined in the dataset (inputs: "
                f"{', '.join(self.spec.inputs) or 'none'})."
            )
        return self.spec.inputs[name]

    def chips(self, where: Optional[str] = None, params: Sequence[Any] = ()) -> gpd.GeoDataFrame:
        """
        The ``chips`` layer.

        :param where: Optional SQL ``WHERE`` clause.
        :param params: Parameters of the clause.
        """
        with _gpkg.open_index(self.index_path, readonly=True) as con:
            return _gpkg.read_table(con, _schema.CHIPS_LAYER, where=where, params=params)

    def inputs(self, input_name: Optional[str] = None,
               chip_ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """
        The ``chip_inputs`` table.

        :param input_name: Only this input.
        :param chip_ids: Only these chips.
        """
        clauses: List[str] = []
        params: List[Any] = []
        if input_name is not None:
            clauses.append("input = ?")
            params.append(input_name)
        with _gpkg.open_index(self.index_path, readonly=True) as con:
            out = _gpkg.read_table(
                con, _schema.CHIP_INPUTS_TABLE, where=" AND ".join(clauses) or None, params=params
            )
        if chip_ids is not None:
            out = out[out["chip_id"].isin(list(chip_ids))].reset_index(drop=True)
        return out

    def target(self, name: str, where: Optional[str] = None,
               params: Sequence[Any] = ()) -> gpd.GeoDataFrame:
        """
        The ``target_<name>`` layer.

        :param name: Target name.
        :param where: Optional SQL ``WHERE`` clause.
        :param params: Parameters of the clause.
        """
        self.target_spec(name)
        with _gpkg.open_index(self.index_path, readonly=True) as con:
            return _gpkg.read_table(con, _schema.target_layer(name), where=where, params=params)

    def review_log(self, target: Optional[str] = None) -> pd.DataFrame:
        """The ``review_log`` table (of one target, or all)."""
        with _gpkg.open_index(self.index_path, readonly=True) as con:
            return _gpkg.read_table(
                con,
                _schema.REVIEW_LOG_TABLE,
                where=None if target is None else "target = ?",
                params=() if target is None else (target,),
                keep_fid=True,
                columns=[_schema.REVIEW_LOG_FID] + [c.name for c in _schema.REVIEW_LOG_COLUMNS],
            )

    def label_edits(self, target: Optional[str] = None) -> gpd.GeoDataFrame:
        """The ``label_edits`` layer (of one target, or all)."""
        with _gpkg.open_index(self.index_path, readonly=True) as con:
            return _gpkg.read_table(
                con,
                _schema.LABEL_EDITS_LAYER,
                where=None if target is None else "target = ?",
                params=() if target is None else (target,),
                columns=[_schema.LABEL_EDITS_FID] + [c.name for c in _schema.LABEL_EDITS_COLUMNS],
            )

    def resolve(self, path: Optional[str]) -> Optional[str]:
        """
        Resolve a path from the index: relative paths are relative to the
        dataset folder (with ``/`` separators); URIs and absolute paths are
        returned unchanged.
        """
        if path is None or (isinstance(path, float) and pd.isna(path)):
            return None
        path = str(path)
        if _is_uri(path) or os.path.isabs(path):
            return path
        return os.path.join(self.dataset_dir, *path.split("/"))

    def relpath(self, path: str) -> str:
        """
        The form of a path stored in the index: relative (with ``/``) when it
        is inside the dataset folder, otherwise unchanged.
        """
        path = os.fspath(path)
        if _is_uri(path):
            return path
        abs_path = os.path.abspath(path)
        try:
            rel = os.path.relpath(abs_path, self.dataset_dir)
        except ValueError:
            return abs_path
        if rel.startswith(os.pardir):
            return abs_path
        return rel.replace(os.sep, "/")

    def save_spec(self) -> None:
        """Write ``dataset.json`` (atomically), updating ``updated``."""
        self.require_writable()
        self.spec = self.spec.replace(updated=utc_now_iso())
        write_dataset_spec(self.spec, self.spec_path)
        with _gpkg.open_index(self.index_path) as con, _gpkg.transaction(con):
            _gpkg.set_meta(con, {"dataset_version": self.spec.version})

    def reload(self) -> "ChipDataset":
        """Re-read ``dataset.json``."""
        self.spec = read_dataset_spec(self.spec_path)
        return self


def as_dataset(ds: Union[ChipDataset, PathLike]) -> ChipDataset:
    """Accept a :class:`ChipDataset` or the path of a dataset folder."""
    if isinstance(ds, ChipDataset):
        return ds
    return open_chip_dataset(ds)


def _index_files(index_path: str) -> List[str]:
    return [index_path] + [index_path + sfx for sfx in ("-wal", "-shm", "-journal")]


def create_chip_dataset(
    dataset_dir: PathLike,
    spec: Union[DatasetSpec, Mapping[str, Any], str],
    *,
    overwrite: bool = False,
) -> ChipDataset:
    """
    Create a chip dataset: the folder, ``dataset.json`` and an empty chip
    index (``chips.gpkg``) with its layers, indexes and triggers
    (:doc:`/formats/chip_dataset`).

    :param dataset_dir: The dataset folder (created if needed).
    :param spec: A :class:`~rsgispy.ml.chips.DatasetSpec`, a dict with the
                 content of ``dataset.json`` (missing housekeeping fields are
                 filled in) or the path of a ``dataset.json``.
    :param overwrite: Replace an existing ``dataset.json`` and chip index.
                      Other files in the folder are left in place
                      (Default = ``False``).
    :return: The :class:`ChipDataset`.

    .. code:: python

        from rsgispy.ml.chips import create_chip_dataset

        ds = create_chip_dataset(
            "my_chips",
            {
                "id": "my_chips",
                "grid": {"res": 10.0, "chip_width": 256, "chip_height": 256},
                "inputs": {"s2": {"bands": [{"name": "B04"}, {"name": "B08"}]}},
                "targets": {"water": {"task": "segmentation", "classes": [
                    {"value": 0, "name": "other"}, {"value": 1, "name": "water"}]}},
            },
        )
    """
    spec_obj = load_dataset_spec(spec)
    if not is_writable_version(spec_obj.schema_version):
        raise rsgispy.RSGISPyException(
            f"Cannot create a dataset of format {spec_obj.schema_version}: this rsgispy writes "
            f"format {_schema.SCHEMA_VERSION}."
        )
    dataset_dir = os.path.abspath(os.fspath(dataset_dir))
    spec_path = os.path.join(dataset_dir, _schema.SPEC_FILE)
    index_path = os.path.join(dataset_dir, spec_obj.index)
    existing = [p for p in [spec_path] + _index_files(index_path) if os.path.exists(p)]
    if existing and not overwrite:
        raise rsgispy.RSGISPyException(
            f"'{dataset_dir}' already holds a chip dataset; use overwrite=True to replace it."
        )
    os.makedirs(dataset_dir, exist_ok=True)
    for path in existing:
        os.remove(path)

    now = utc_now_iso()
    prov = {"rsgispy_version": getattr(rsgispy, "__version__", "unknown"),
            "created_by": "create_chip_dataset"}
    prov.update({k: v for k, v in spec_obj.provenance.items() if k != "rsgispy_version"})
    spec_obj = spec_obj.replace(
        schema_version=_schema.SCHEMA_VERSION,
        created=spec_obj.created or now,
        updated=now,
        provenance=prov,
    )

    for layer in _schema.core_layers():
        _gpkg.create_layer(index_path, layer, crs=spec_obj.index_crs if layer.geometry else None)
    for name, tgt in spec_obj.targets.items():
        _gpkg.create_layer(index_path, _schema.target_layer_def(name, tgt.task), crs=spec_obj.index_crs)
    with _gpkg.open_index(index_path) as con, _gpkg.transaction(con):
        _gpkg.create_core_objects(con)
        for name in spec_obj.targets:
            _gpkg.create_target_objects(con, name)
        _gpkg.set_meta(
            con,
            {
                "schema_version": spec_obj.schema_version,
                "dataset_id": spec_obj.id,
                "dataset_version": spec_obj.version,
            },
        )
    write_dataset_spec(spec_obj, spec_path)
    return ChipDataset(dataset_dir, spec_obj)


def open_chip_dataset(dataset_dir: PathLike) -> ChipDataset:
    """
    Open an existing chip dataset. A dataset of a newer minor version of the
    format is opened read-only, with a warning; a different major version is
    refused.

    :param dataset_dir: The dataset folder (or its ``dataset.json``).
    :return: The :class:`ChipDataset`.

    .. code:: python

        from rsgispy.ml.chips import open_chip_dataset

        ds = open_chip_dataset("my_chips")
    """
    dataset_dir = os.path.abspath(os.fspath(dataset_dir))
    if os.path.isfile(dataset_dir) and os.path.basename(dataset_dir) == _schema.SPEC_FILE:
        dataset_dir = os.path.dirname(dataset_dir)
    spec_path = os.path.join(dataset_dir, _schema.SPEC_FILE)
    if not os.path.isfile(spec_path):
        raise rsgispy.RSGISPyException(f"'{dataset_dir}' is not a chip dataset (no {_schema.SPEC_FILE}).")
    spec = read_dataset_spec(spec_path)
    ds = ChipDataset(dataset_dir, spec)
    if not os.path.isfile(ds.index_path):
        raise rsgispy.RSGISPyException(f"The chip index '{ds.index_path}' does not exist.")
    return ds


def add_input(ds: Union[ChipDataset, PathLike], name: str,
              input_spec: Union[InputSpec, Mapping[str, Any]]) -> None:
    """
    Add an input to a dataset (``dataset.json``).

    :param ds: The dataset (or its folder).
    :param name: Input name, matching ``[a-z][a-z0-9_]{0,30}``.
    :param input_spec: An :class:`~rsgispy.ml.chips.InputSpec` or a dict.

    .. code:: python

        from rsgispy.ml.chips import add_input

        add_input("my_chips", "palsar", {"bands": [{"name": "HH"}, {"name": "HV"}],
                                         "required": False})
    """
    ds = as_dataset(ds)
    ds.require_writable()
    if name in ds.spec.inputs:
        raise rsgispy.RSGISPyException(f"Input '{name}' already exists.")
    inp = input_spec if isinstance(input_spec, InputSpec) else InputSpec.from_dict(input_spec)
    ds.spec = ds.spec.replace(inputs={**ds.spec.inputs, name: inp})
    ds.save_spec()


def add_target(ds: Union[ChipDataset, PathLike], name: str,
               target_spec: Union[TargetSpec, Mapping[str, Any]]) -> None:
    """
    Add a target to a dataset: adds it to ``dataset.json`` and creates its
    ``target_<name>`` layer with the indexes and triggers. The other layers
    are not changed.

    :param ds: The dataset (or its folder).
    :param name: Target name, matching ``[a-z][a-z0-9_]{0,30}``.
    :param target_spec: A :class:`~rsgispy.ml.chips.TargetSpec` or a dict.

    .. code:: python

        from rsgispy.ml.chips import add_target

        add_target("my_chips", "water_fraction", {
            "task": "chip_regression",
            "derived_from": {"target": "water", "method": "class_fraction", "class": 1}})
    """
    ds = as_dataset(ds)
    ds.require_writable()
    if name in ds.spec.targets:
        raise rsgispy.RSGISPyException(f"Target '{name}' already exists.")
    tgt = target_spec if isinstance(target_spec, TargetSpec) else TargetSpec.from_dict(target_spec)
    new_spec = ds.spec.replace(targets={**ds.spec.targets, name: tgt})
    with _gpkg.open_index(ds.index_path) as con:
        exists = _gpkg.table_exists(con, _schema.target_layer(name))
    if exists:
        raise rsgispy.RSGISPyException(
            f"The chip index already has a layer '{_schema.target_layer(name)}'."
        )
    _gpkg.create_layer(ds.index_path, _schema.target_layer_def(name, tgt.task), crs=new_spec.index_crs)
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.create_target_objects(con, name)
    ds.spec = new_spec
    ds.save_spec()


def target_spec_from_class_img(
    input_img: str,
    *,
    task: str = "segmentation",
    img_band: int = 1,
    ignore_value: Optional[float] = None,
) -> TargetSpec:
    """
    Build a categorical target spec from a classification image: the classes
    and colours come from the names stored with
    :func:`rsgispy.imageutils.colourtable.set_thematic_classes` and the
    band's colour table; the data type and nodata from the band.

    :param input_img: The classification image.
    :param task: ``segmentation``, ``chip_classification`` or
                 ``chip_multilabel`` (Default = ``"segmentation"``).
    :param img_band: 1-based band (Default = 1).
    :param ignore_value: Optional ignore value.
    :return: The :class:`~rsgispy.ml.chips.TargetSpec`.

    .. code:: python

        from rsgispy.ml.chips import target_spec_from_class_img

        tgt = target_spec_from_class_img("gmw_classes.tif", ignore_value=255)
    """
    import rasterio  # pylint: disable=import-outside-toplevel

    from rsgispy.imageutils.colourtable import get_thematic_classes  # pylint: disable=import-outside-toplevel

    if task not in _schema.CATEGORICAL_TASKS:
        raise rsgispy.RSGISPyException(f"task must be one of {', '.join(_schema.CATEGORICAL_TASKS)}.")
    classes_info = get_thematic_classes(input_img, img_band=img_band)
    if not classes_info:
        raise rsgispy.RSGISPyException(
            f"'{input_img}' has no class names; set them with "
            "rsgispy.imageutils.colourtable.set_thematic_classes."
        )
    with rasterio.open(input_img) as src:
        dtype = src.dtypes[img_band - 1]
        nodata = src.nodatavals[img_band - 1]
    classes = []
    for val, (name, colour) in classes_info.items():
        if nodata is not None and val == nodata:
            continue
        classes.append(ClassDef(int(val), str(name), colour=colour))
    kwargs: Dict[str, Any] = {}
    if task == "segmentation":
        kwargs["dtype"] = dtype if dtype in _schema.DTYPES else None
        if nodata is not None:
            kwargs["nodata"] = float(nodata)
    return TargetSpec(task, classes=tuple(classes), ignore_value=ignore_value, **kwargs)


def write_format_files(out_dir: PathLike) -> List[str]:
    """
    Write the files of the format specifications that are generated from the
    code: the JSON Schemas of ``dataset.json`` and of the normalisation
    statistics files, the SQL of ``chips.gpkg``, and the JSON Schemas of a
    training pack's ``manifest.json`` and sample records.
    The copies in ``docs/formats/`` are checked against these by the tests.

    :param out_dir: Output folder (the sub-folders ``chip_dataset/`` and
                    ``training_pack/`` are created).
    :return: The paths written.

    .. code:: python

        from rsgispy.ml.chips import write_format_files

        paths = write_format_files("docs/formats")
    """
    out_dir = os.fspath(out_dir)
    files: Dict[str, str] = {
        os.path.join("chip_dataset", "dataset.schema.json"): _schema.to_json_text(
            _schema.dataset_json_schema()
        ),
        os.path.join("chip_dataset", "chips_gpkg.sql"): _schema.chips_gpkg_sql(),
        os.path.join("chip_dataset", "norm_stats.schema.json"): _schema.to_json_text(
            _schema.norm_stats_json_schema()
        ),
        os.path.join("training_pack", "manifest.schema.json"): _schema.to_json_text(
            _schema.manifest_json_schema()
        ),
        os.path.join("training_pack", "sample.schema.json"): _schema.to_json_text(
            _schema.sample_json_schema()
        ),
    }
    paths = []
    for rel, text in files.items():
        path = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as out_fp:
            out_fp.write(text)
        paths.append(path)
    return paths

