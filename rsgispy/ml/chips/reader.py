"""
Selecting chips, labels and samples, and reading them.

Selection works in three layers:

1. :func:`select_chips` selects places;
2. :func:`select_labels` selects the labels of one target, with their
   validity periods;
3. :func:`select_samples` pairs those labels with matching acquisitions of
   the inputs (:mod:`rsgispy.ml.chips.pairing`).

Statistics, readers and exports all use these functions, so a given selection
always means the same set of samples.
"""

from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _raster, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.extract import chip_box, read_input_box, select_chip_frame
from rsgispy.ml.chips.labels import parse_values
from rsgispy.ml.chips.pairing import pair_labels, variant_ranges
from rsgispy.ml.chips.spec import TargetSpec, check_date

__all__ = [
    "select_chips",
    "select_labels",
    "select_samples",
    "read_chip",
    "read_sample",
    "iter_samples",
]

CHIP_JOIN_COLUMNS = [
    "proj_code", "proj_xmin", "proj_ymin", "proj_xmax", "proj_ymax", "width", "height",
    "split", "fold", "group_id", "stratum", "incl_prob", "region",
]
"""Columns of ``chips`` that :func:`select_labels` adds to each label."""

_CHIP_FILTERS = {"active_only", "min_valid_frac", "exclude_qa_flags"}


def _as_list(val: Union[str, Sequence[str]]) -> List[str]:
    return [val] if isinstance(val, str) else list(val)


def _flags(val: Any) -> set:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    return {f.strip() for f in str(val).split(",") if f.strip()}


def select_chips(
    ds: Union[ChipDataset, PathLike],
    *,
    splits: Optional[Union[str, Sequence[str]]] = None,
    active_only: bool = True,
    min_valid_frac: Optional[float] = None,
    exclude_qa_flags: Optional[Union[str, Sequence[str]]] = None,
) -> gpd.GeoDataFrame:
    """
    Select chips.

    :param ds: The dataset (or its folder).
    :param splits: Only chips in these splits (Default = any split, or none).
    :param active_only: Only active chips (Default = ``True``).
    :param min_valid_frac: Only chips whose ``valid_frac`` is at least this
                           (chips with no ``valid_frac`` are left out).
    :param exclude_qa_flags: Leave out chips with any of these QA flags.
    :return: The selected rows of the ``chips`` layer.

    .. code:: python

        from rsgispy.ml.chips import select_chips

        train = select_chips("my_chips", splits="train", min_valid_frac=0.9)
    """
    ds = as_dataset(ds)
    gdf = ds.chips()
    keep = np.ones(len(gdf), dtype=bool)
    if active_only:
        keep &= (gdf["active"] == 1).to_numpy()
    if splits is not None:
        wanted = _as_list(splits)
        bad = [s for s in wanted if s not in _schema.SPLITS]
        if bad:
            raise rsgispy.RSGISPyException(
                f"Unknown split '{bad[0]}' (splits: {', '.join(_schema.SPLITS)})."
            )
        keep &= gdf["split"].isin(wanted).to_numpy()
    if min_valid_frac is not None:
        fracs = pd.to_numeric(gdf["valid_frac"], errors="coerce")
        keep &= (fracs.notna() & (fracs >= float(min_valid_frac))).to_numpy()
    if exclude_qa_flags:
        bad_flags = set(_as_list(exclude_qa_flags))
        keep &= ~gdf["qa_flags"].map(lambda v: bool(_flags(v) & bad_flags)).to_numpy(dtype=bool)
    return gdf[keep].reset_index(drop=True)


def resolve_statuses(ds: ChipDataset, statuses: Optional[Union[str, Sequence[str]]]
                     ) -> Optional[List[str]]:
    """``None`` → the dataset's ``accepted_statuses``; ``"all"`` → no filter."""
    if statuses is None:
        return list(ds.spec.accepted_statuses)
    if isinstance(statuses, str) and statuses == "all":
        return None
    out = _as_list(statuses)
    bad = [s for s in out if s not in _schema.STATUSES]
    if bad:
        raise rsgispy.RSGISPyException(
            f"Unknown status '{bad[0]}' (statuses: {', '.join(_schema.STATUSES)})."
        )
    return out


def select_labels(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    statuses: Optional[Union[str, Sequence[str]]] = None,
    splits: Optional[Union[str, Sequence[str]]] = None,
    valid_on: Optional[str] = None,
    valid_between: Optional[Tuple[str, str]] = None,
    **chip_filters: Any,
) -> gpd.GeoDataFrame:
    """
    Select the labels of a target, on the chips selected by
    :func:`select_chips`.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param statuses: Statuses to keep (Default = the dataset's
                     ``accepted_statuses``, normally ``confirmed`` and
                     ``corrected``; ``"all"`` keeps every status).
    :param splits: Only labels of chips in these splits.
    :param valid_on: Only labels valid on this date (``YYYY-MM-DD``).
    :param valid_between: ``(start, end)``: only labels valid at some time
                          in this range (their period overlaps it).
    :param chip_filters: ``active_only``, ``min_valid_frac`` and
                         ``exclude_qa_flags`` of :func:`select_chips`.
    :return: The labels, with the chip columns ``proj_code``, the box,
             ``width``, ``height``, ``split``, ``fold``, ``group_id``,
             ``stratum``, ``incl_prob`` and ``region``.

    .. code:: python

        from rsgispy.ml.chips import select_labels

        labels = select_labels("my_chips", "mangrove", valid_on="2009-07-01")
    """
    # pylint: disable=too-many-arguments
    ds = as_dataset(ds)
    ds.target_spec(target)
    unknown = set(chip_filters) - _CHIP_FILTERS
    if unknown:
        raise rsgispy.RSGISPyException(f"Unknown selection option(s): {', '.join(sorted(unknown))}.")
    chips = select_chips(ds, splits=splits, **chip_filters)
    labels = ds.target(target)
    keep = np.ones(len(labels), dtype=bool)
    wanted = resolve_statuses(ds, statuses)
    if wanted is not None:
        keep &= labels["status"].isin(wanted).to_numpy()
    if valid_on is not None:
        day = check_date(str(valid_on)[:10], "valid_on")
        keep &= ((labels["valid_start"] <= day) & (labels["valid_end"] >= day)).to_numpy()
    if valid_between is not None:
        start = check_date(str(valid_between[0])[:10], "valid_between")
        end = check_date(str(valid_between[1])[:10], "valid_between")
        keep &= ((labels["valid_start"] <= end) & (labels["valid_end"] >= start)).to_numpy()
    labels = labels[keep]
    merged = labels.merge(pd.DataFrame(chips[["chip_id"] + CHIP_JOIN_COLUMNS]), on="chip_id",
                          how="inner")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=labels.crs).reset_index(drop=True)


def input_names(ds: ChipDataset, inputs: Optional[Union[str, Sequence[str]]]) -> List[str]:
    """The inputs used: ``inputs``, or the required inputs (or all, if none is required)."""
    if inputs is None:
        names = ds.spec.required_inputs or list(ds.spec.inputs)
    else:
        names = _as_list(inputs)
    for name in names:
        ds.input_spec(name)
    if not names:
        raise rsgispy.RSGISPyException("The dataset has no inputs.")
    return names


def _ranges(ds: ChipDataset, rows: pd.DataFrame, names: Sequence[str]) -> Dict[str, pd.DataFrame]:
    return {name: variant_ranges(rows[rows["input"] == name], ds.spec.inputs[name].n_steps)
            for name in names}


def select_samples(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    inputs: Optional[Union[str, Sequence[str]]] = None,
    variants: str = "all",
    statuses: Optional[Union[str, Sequence[str]]] = None,
    splits: Optional[Union[str, Sequence[str]]] = None,
    rnd_seed: Optional[int] = None,
    **label_filters: Any,
) -> pd.DataFrame:
    """
    Select training samples: the labels of :func:`select_labels`, each paired
    with matching acquisitions of the inputs
    (:mod:`rsgispy.ml.chips.pairing`). A label without a matching
    acquisition of an input used gives no sample.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param inputs: Inputs used; the first chooses the variants (Default =
                   the required inputs).
    :param variants: ``"all"`` (one sample per matching variant of the first
                     input), ``"random"`` (one per label, drawn with
                     ``rnd_seed``) or ``"nearest"`` (the variant closest to
                     the middle of the label's period) (Default = ``"all"``).
    :param statuses: See :func:`select_labels`.
    :param splits: See :func:`select_labels`.
    :param rnd_seed: Seed for ``variants="random"``.
    :param label_filters: Other options of :func:`select_labels`.
    :return: One row per sample: ``sample_key`` (``<label_id>_v<variant>``),
             ``label_id``, ``chip_id``, ``split``, ``fold``,
             ``valid_start``, ``valid_end``, ``status``, ``weight`` and, for
             each input, ``<input>_variant``, ``<input>_acq_start`` and
             ``<input>_acq_end``.

    .. code:: python

        from rsgispy.ml.chips import select_samples

        samples = select_samples("my_chips", "mangrove", inputs=["palsar"], splits="train")
    """
    # pylint: disable=too-many-arguments
    ds = as_dataset(ds)
    tspec = ds.target_spec(target)
    labels = select_labels(ds, target, statuses=statuses, splits=splits, **label_filters)
    names = input_names(ds, inputs)
    rows = ds.inputs(chip_ids=list(labels["chip_id"].unique()))
    samples = pair_labels(labels[["label_id", "chip_id", "valid_start", "valid_end"]],
                          _ranges(ds, rows, names), names, variants=variants,
                          max_time_gap=tspec.max_time_gap, rnd_seed=rnd_seed)
    info = pd.DataFrame(labels[["label_id", "split", "fold", "valid_start", "valid_end", "status",
                                "weight"]])
    out = samples.merge(info, on="label_id", how="left")
    lead = ["sample_key", "label_id", "chip_id", "split", "fold", "valid_start", "valid_end",
            "status", "weight"]
    return out[lead + [c for c in out.columns if c not in lead]]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _scale_input(data: np.ndarray, ispec: Any, valid: np.ndarray) -> np.ndarray:
    bands = [ispec.bands[i] for i in ispec.data_band_idxs]
    if all(b.scale is None and b.offset is None for b in bands):
        return data
    out = data.astype("float64")
    for idx, band in enumerate(bands):
        scale = 1.0 if band.scale is None else float(band.scale)
        offset = 0.0 if band.offset is None else float(band.offset)
        out[idx] = out[idx] * scale + offset
    out[:, ~valid] = np.nan
    return out.astype("float32")


def read_input_variant(ds: ChipDataset, name: str, chip: Any, rows: pd.DataFrame, variant: int,
                       apply_scale: bool, cache: _raster.RasterCache
                       ) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    """
    Read one variant of an input for a chip: ``(array, valid mask, acq)``.
    The array is ``(bands, h, w)`` (``(steps, bands, h, w)`` for several
    steps) and the mask ``(h, w)`` (``(steps, h, w)``).
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ispec = ds.spec.inputs[name]
    vrows = rows[(rows["input"] == name) & (rows["variant"] == int(variant))].sort_values("step")
    if sorted(int(s) for s in vrows["step"]) != list(range(ispec.n_steps)):
        raise rsgispy.RSGISPyException(
            f"Chip '{chip.chip_id}' has no complete variant {variant} of input '{name}'."
        )
    box = chip_box(chip)
    arrs, valids = [], []
    for row in vrows.itertuples(index=False):
        arr, _, nodata = read_input_box(ds, name, row.path, chip.proj_code, box, cache)
        valid, _ = _raster.input_valid_mask(arr, ispec, nodata)
        data = arr[ispec.data_band_idxs]
        if apply_scale:
            data = _scale_input(data, ispec, valid)
        arrs.append(data)
        valids.append(valid)
    acq = {"acq_start": str(vrows["acq_start"].min()), "acq_end": str(vrows["acq_end"].max())}
    if ispec.n_steps == 1:
        return arrs[0], valids[0], acq
    return np.stack(arrs), np.stack(valids), acq


def _chip_meta(ds: ChipDataset, chip: Any, names: Sequence[str]) -> Dict[str, Any]:
    box = chip_box(chip)
    split = chip.split if isinstance(chip.split, str) else None
    return {
        "proj_code": chip.proj_code,
        "bbox": [box[0], box[1], box[2], box[3]],
        "split": split,
        "transforms": {n: tuple(_raster.box_transform(box, ds.spec.input_res(n)))[:6] for n in names},
        "acq": {},
    }


def read_chip(
    ds: Union[ChipDataset, PathLike],
    chip_id: str,
    *,
    inputs: Optional[Union[str, Sequence[str]]] = None,
    variants: Optional[Union[int, Mapping[str, int]]] = None,
    apply_scale: bool = True,
) -> Dict[str, Any]:
    """
    Read the input imagery of a chip (no labels).

    :param ds: The dataset (or its folder).
    :param chip_id: The chip.
    :param inputs: Inputs to read (Default = every input the chip has).
    :param variants: Variant to read: one number for every input, or a dict
                     from input to variant (Default = each input's first
                     complete variant).
    :param apply_scale: Apply the bands' ``scale`` and ``offset`` (to
                        ``float32``, with invalid pixels as NaN) (Default =
                        ``True``).
    :return: ``{"chip_id", "inputs": {input: array}, "valid": {input:
             mask}, "variants": {input: variant}, "meta": {...}}``. Arrays
             are ``(bands, height, width)``, or ``(steps, bands, height,
             width)`` for inputs with several steps; masks drop the band axis.

    .. code:: python

        from rsgispy.ml.chips import read_chip

        chip = read_chip("my_chips", "32750_40256_901248", inputs="s2")
        rgb = chip["inputs"]["s2"][[2, 1, 0]]
    """
    ds = as_dataset(ds)
    chip = select_chip_frame(ds, [chip_id]).iloc[0]
    rows = ds.inputs(chip_ids=[chip_id])
    if inputs is None:
        names = [n for n in ds.spec.inputs if (rows["input"] == n).any()]
    else:
        names = _as_list(inputs)
        for name in names:
            ds.input_spec(name)
    out: Dict[str, Any] = {"chip_id": chip_id, "inputs": {}, "valid": {}, "variants": {},
                           "meta": _chip_meta(ds, chip, names)}
    ranges = _ranges(ds, rows, names)
    with _raster.RasterCache() as cache:
        for name in names:
            if isinstance(variants, Mapping):
                variant = int(variants[name])
            elif variants is not None:
                variant = int(variants)
            else:
                done = ranges[name][ranges[name]["complete"]]
                if done.empty:
                    raise rsgispy.RSGISPyException(
                        f"Chip '{chip_id}' has no complete variant of input '{name}'."
                    )
                variant = int(done["variant"].min())
            arr, valid, acq = read_input_variant(ds, name, chip, rows, variant, apply_scale, cache)
            out["inputs"][name] = arr
            out["valid"][name] = valid
            out["variants"][name] = variant
            out["meta"]["acq"][name] = acq
    return out


def _scaled_value(val: float, tspec: TargetSpec, apply_scale: bool) -> float:
    if apply_scale and (tspec.scale is not None or tspec.offset is not None):
        return float(val) * (1.0 if tspec.scale is None else tspec.scale) + (
            0.0 if tspec.offset is None else tspec.offset)
    return float(val)


def read_label(ds: ChipDataset, target: str, label: Any, chip: Any, apply_scale: bool,
               cache: _raster.RasterCache) -> Any:
    """
    The label of a sample: a ``(h, w)`` or ``(n_outputs, h, w)`` array for
    pixel targets, a class (``int``) or value (``float``), or a list.
    """
    # pylint: disable=too-many-arguments
    tspec = ds.spec.targets[target]
    if tspec.is_pixel:
        if label.label_path is None or (isinstance(label.label_path, float) and np.isnan(label.label_path)):
            raise rsgispy.RSGISPyException(f"Label '{label.label_id}' has no label_path.")
        full = ds.resolve(label.label_path)
        src = cache.get(full)
        n_bands = tspec.n_outputs if tspec.task == "pixel_regression" else 1
        arr, _, _ = _raster.read_box(src, chip.proj_code, chip_box(chip), ds.spec.target_res(target),
                                     bands=list(range(1, n_bands + 1)), resampling=tspec.resampling,
                                     dst_nodata=tspec.nodata, dtype=tspec.storage_dtype,
                                     src_epsg=cache.epsg(full, src))
        if (apply_scale and tspec.task == "pixel_regression"
                and (tspec.scale is not None or tspec.offset is not None)):
            from rsgispy.ml.chips.labels import label_valid_mask  # pylint: disable=import-outside-toplevel

            valid = label_valid_mask(arr, tspec.nodata, tspec.ignore_value)
            arr = arr.astype("float32") * (1.0 if tspec.scale is None else tspec.scale) + (
                0.0 if tspec.offset is None else tspec.offset)
            arr[:, ~valid] = np.nan
        return arr[0] if n_bands == 1 else arr
    values = parse_values(getattr(label, "values", None))
    if tspec.task == "chip_classification":
        return int(label.value)
    if tspec.task == "chip_multilabel":
        return sorted(int(v) for v in (values or []))
    if values is not None:
        return [_scaled_value(v, tspec, apply_scale) for v in values]
    return _scaled_value(label.value, tspec, apply_scale)


def read_sample(
    ds: Union[ChipDataset, PathLike],
    target: str,
    label_id: str,
    *,
    inputs: Optional[Union[str, Sequence[str]]] = None,
    variants: Union[str, int, Mapping[str, int]] = "nearest",
    apply_scale: bool = True,
    rnd_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Read one sample: a label and matching acquisitions of the inputs.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param label_id: The label.
    :param inputs: Inputs used; the first chooses the variant (Default = the
                   required inputs).
    :param variants: ``"nearest"`` (Default) or ``"random"`` (see
                     :func:`select_samples`), the variant of the first input
                     (it must match the label; the other inputs follow), or
                     a dict from input to variant (read as given, without
                     matching).
    :param apply_scale: Apply ``scale`` and ``offset`` of the input bands and
                        of regression targets (Default = ``True``).
    :param rnd_seed: Seed for ``variants="random"``.
    :return: ``{"chip_id", "label_id", "valid_start", "valid_end",
             "inputs", "variants", "valid", "label", "meta"}`` (see
             :doc:`/formats/chip_dataset`).

    .. code:: python

        from rsgispy.ml.chips import read_sample

        smpl = read_sample("my_chips", "mangrove", "32750_40256_901248_1", inputs=["palsar"])
        x, y = smpl["inputs"]["palsar"], smpl["label"]
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ds = as_dataset(ds)
    tspec = ds.target_spec(target)
    found = ds.target(target, where="label_id = ?", params=[label_id])
    if found.empty:
        raise rsgispy.RSGISPyException(f"Label '{label_id}' is not in target '{target}'.")
    lab = next(found.itertuples(index=False))
    chip = select_chip_frame(ds, [lab.chip_id]).iloc[0]
    names = input_names(ds, inputs)
    rows = ds.inputs(chip_ids=[lab.chip_id])
    if isinstance(variants, Mapping):
        chosen = {name: int(variants[name]) for name in names}
    else:
        policy = variants if isinstance(variants, str) else "all"
        if policy == "all" and isinstance(variants, str):
            raise rsgispy.RSGISPyException(
                "read_sample reads one sample: use variants='nearest', 'random', a variant "
                "number or a dict."
            )
        pairs = pair_labels(pd.DataFrame(found[["label_id", "chip_id", "valid_start", "valid_end"]]),
                            _ranges(ds, rows, names), names, variants=policy,
                            max_time_gap=tspec.max_time_gap, rnd_seed=rnd_seed)
        if not isinstance(variants, str):
            pairs = pairs[pairs[f"{names[0]}_variant"] == int(variants)]
        if pairs.empty:
            raise rsgispy.RSGISPyException(
                f"Label '{label_id}' has no matching acquisition of the inputs "
                f"{', '.join(names)}" + ("" if isinstance(variants, str) else f" (variant {variants})")
                + "."
            )
        pick = pairs.iloc[0]
        chosen = {name: int(pick[f"{name}_variant"]) for name in names}
    with _raster.RasterCache() as cache:
        return read_sample_rows(ds, target, names, lab, chip, rows, chosen, apply_scale, cache)


def read_sample_rows(ds: ChipDataset, target: str, names: Sequence[str], lab: Any, chip: Any,
                     rows: pd.DataFrame, chosen: Mapping[str, int], apply_scale: bool,
                     cache: _raster.RasterCache) -> Dict[str, Any]:
    """
    Read one sample from its rows: the label row ``lab`` (attributes as in
    ``target_<name>``), the chip row ``chip``, the chip's ``chip_inputs``
    rows and the variant of each input in ``chosen``. The result is as
    :func:`read_sample` returns.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    meta = _chip_meta(ds, chip, names)
    meta.update(status=lab.status, weight=lab.weight,
                transform=tuple(_raster.box_transform(chip_box(chip), ds.spec.target_res(target)))[:6])
    out: Dict[str, Any] = {
        "chip_id": lab.chip_id, "label_id": lab.label_id, "valid_start": lab.valid_start,
        "valid_end": lab.valid_end, "inputs": {}, "variants": dict(chosen), "valid": {}, "label": None,
        "meta": meta,
    }
    for name in names:
        arr, valid, acq = read_input_variant(ds, name, chip, rows, chosen[name], apply_scale, cache)
        out["inputs"][name] = arr
        out["valid"][name] = valid
        meta["acq"][name] = acq
    out["label"] = read_label(ds, target, lab, chip, apply_scale, cache)
    return out


def sample_tables(ds: ChipDataset, target: str, samples: pd.DataFrame
                  ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, pd.DataFrame]]:
    """
    The rows needed to read ``samples`` (from :func:`select_samples`):
    label rows by ``label_id``, chip rows by ``chip_id`` and ``chip_inputs``
    rows by ``chip_id``. Rows are plain, picklable objects with attribute
    access.
    """
    label_ids = list(dict.fromkeys(samples["label_id"]))
    chip_ids = list(dict.fromkeys(samples["chip_id"]))
    labels = ds.target(target)
    labels = pd.DataFrame(labels[labels["label_id"].isin(label_ids)].drop(columns="geometry"))
    lab_rows = {rec["label_id"]: SimpleNamespace(**rec) for rec in labels.to_dict("records")}
    chips = select_chip_frame(ds, chip_ids) if chip_ids else pd.DataFrame(columns=["chip_id"])
    chip_rows = {rec["chip_id"]: SimpleNamespace(**rec) for rec in chips.to_dict("records")}
    rows = ds.inputs(chip_ids=chip_ids)
    in_rows = {str(cid): grp.reset_index(drop=True) for cid, grp in rows.groupby("chip_id")}
    return lab_rows, chip_rows, in_rows


def iter_samples(
    ds: Union[ChipDataset, PathLike],
    target: str,
    *,
    inputs: Optional[Union[str, Sequence[str]]] = None,
    variants: str = "all",
    splits: Optional[Union[str, Sequence[str]]] = None,
    statuses: Optional[Union[str, Sequence[str]]] = None,
    shuffle: bool = False,
    rnd_seed: Optional[int] = None,
    apply_scale: bool = True,
    **label_filters: Any,
) -> Iterator[Dict[str, Any]]:
    """
    Read the samples of :func:`select_samples` one at a time, keeping the
    source rasters open between samples.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param inputs: Inputs used; the first chooses the variants (Default =
                   the required inputs).
    :param variants: ``"all"`` (Default), ``"random"`` or ``"nearest"``
                     (see :func:`select_samples`).
    :param splits: Only samples of chips in these splits.
    :param statuses: See :func:`select_labels`.
    :param shuffle: Read the samples in a random order (Default = ``False``:
                    the order of :func:`select_samples`).
    :param rnd_seed: Seed for ``variants="random"`` and ``shuffle``.
    :param apply_scale: See :func:`read_sample` (Default = ``True``).
    :param label_filters: Other options of :func:`select_labels`
                          (``valid_on``, ``valid_between``, ``active_only``,
                          ``min_valid_frac``, ``exclude_qa_flags``).
    :return: An iterator of samples, each as :func:`read_sample` returns
             with the ``sample_key`` added.

    .. code:: python

        from rsgispy.ml.chips import iter_samples

        for smpl in iter_samples("my_chips", "mangrove", splits="validate"):
            x, y = smpl["inputs"]["s2"], smpl["label"]
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ds = as_dataset(ds)
    ds.target_spec(target)
    names = input_names(ds, inputs)
    samples = select_samples(ds, target, inputs=names, variants=variants, statuses=statuses,
                             splits=splits, rnd_seed=rnd_seed, **label_filters)
    if shuffle and len(samples) > 1:
        order = np.random.default_rng(rnd_seed).permutation(len(samples))
        samples = samples.iloc[order].reset_index(drop=True)
    lab_rows, chip_rows, in_rows = sample_tables(ds, target, samples)
    with _raster.RasterCache() as cache:
        for srow in samples.to_dict("records"):
            chosen = {name: int(srow[f"{name}_variant"]) for name in names}
            smpl = read_sample_rows(ds, target, names, lab_rows[srow["label_id"]],
                                    chip_rows[srow["chip_id"]], in_rows[srow["chip_id"]], chosen,
                                    apply_scale, cache)
            smpl["sample_key"] = srow["sample_key"]
            yield smpl
