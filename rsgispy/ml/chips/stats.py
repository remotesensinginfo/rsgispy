"""
Normalisation statistics of an input over a selection of chip images
(:func:`calc_norm_stats`), read back with :func:`read_norm_stats` and turned
into a :class:`~rsgispy.ml.scaling.FeatureScaler` with
:func:`norm_stats_to_scaler`, so that inference uses the same normalisation
as training.

A statistics file (``stats/<name>.json``) records the dataset version, the
selection (target, splits, statuses and variants) and a hash of the chip
images it was computed from; its format is specified in
:doc:`/formats/chip_dataset`.
"""

import hashlib
import os
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.imagecalc._norm_helpers import (
    DEFAULT_TRIM_METHODS,
    SUMMARY_NORM_METHODS,
    SUMMARY_SKLEARN_METHODS,
    _extract_user_bounds,
    resolve_norm_method,
    resolve_out_bounds,
    summary_band_params,
    summary_sklearn_band_params,
)
from rsgispy.ml.chips import _raster, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.extract import select_chip_frame
from rsgispy.ml.chips.pairing import variant_ranges
from rsgispy.ml.chips.reader import read_input_variant, resolve_statuses, select_chips, select_samples
from rsgispy.ml.chips.spec import utc_now_iso
from rsgispy.ml.scaling import FeatureScaler
from rsgispy.tools.jsonio import read_json_to_dict, write_dict_to_json

__all__ = ["calc_norm_stats", "read_norm_stats", "norm_stats_to_scaler"]

STATS_DIR = "stats"
"""Folder of the statistics files in a dataset."""

SCALER_METHODS = tuple(SUMMARY_NORM_METHODS) + tuple(SUMMARY_SKLEARN_METHODS)
"""The :class:`~rsgispy.ml.scaling.FeatureScaler` methods a statistics file can build."""


def _as_tuple(val: Optional[Union[str, Sequence[str]]]) -> Optional[List[str]]:
    if val is None:
        return None
    return [val] if isinstance(val, str) else list(val)


def _select_images(ds: ChipDataset, input_name: str, target: Optional[str],
                   splits: Optional[List[str]], statuses: Any, variants: str,
                   rnd_seed: Optional[int]) -> pd.DataFrame:
    """The ``(chip_id, variant)`` pairs of the input to read, sorted."""
    if variants not in _schema.VARIANT_POLICIES:
        raise rsgispy.RSGISPyException(
            f"variants must be one of {', '.join(_schema.VARIANT_POLICIES)} (got {variants!r})."
        )
    if target is not None:
        smpl = select_samples(ds, target, inputs=[input_name], variants=variants, statuses=statuses,
                              splits=splits, rnd_seed=rnd_seed)
        imgs = pd.DataFrame({"chip_id": smpl["chip_id"], "variant": smpl[f"{input_name}_variant"]})
    else:
        if statuses is not None:
            raise rsgispy.RSGISPyException("statuses select labels: give a target as well.")
        if variants == "nearest":
            raise rsgispy.RSGISPyException(
                "variants='nearest' needs a target (the variant nearest the middle of each label's "
                "period); use 'all' or 'random'."
            )
        sel = select_chips(ds, splits=splits)
        rows = ds.inputs(input_name, chip_ids=list(sel["chip_id"]))
        ranges = variant_ranges(rows, ds.spec.inputs[input_name].n_steps)
        done = ranges[ranges["complete"].to_numpy(dtype=bool)].sort_values(["chip_id", "variant"])
        if variants == "random":
            rng = np.random.default_rng(rnd_seed)
            picks = [grp.iloc[int(rng.integers(len(grp)))] for _, grp in done.groupby("chip_id", sort=True)]
            done = pd.DataFrame(picks, columns=done.columns)
        imgs = pd.DataFrame({"chip_id": done["chip_id"], "variant": done["variant"]})
    imgs["variant"] = imgs["variant"].astype(int)
    return imgs.drop_duplicates().sort_values(["chip_id", "variant"]).reset_index(drop=True)


class _BandStats:
    """Streaming per-band moments, range and a uniform sample of the pixels."""

    def __init__(self, n_bands: int, max_pxls: Optional[int], rng: np.random.Generator) -> None:
        self.n = 0
        self.mean = np.zeros(n_bands)
        self.m2 = np.zeros(n_bands)
        self.vmin = np.full(n_bands, np.inf)
        self.vmax = np.full(n_bands, -np.inf)
        self.max_pxls = max_pxls
        self.rng = rng
        self.chunks: List[np.ndarray] = []
        self.keys = np.empty(0)
        self.sample = np.empty((n_bands, 0))

    def add(self, vals: np.ndarray) -> None:
        """Add ``(bands, n)`` valid pixel values."""
        n_new = vals.shape[1]
        if n_new == 0:
            return
        mean_new = vals.mean(axis=1)
        m2_new = ((vals - mean_new[:, None]) ** 2).sum(axis=1)
        total = self.n + n_new
        delta = mean_new - self.mean
        self.mean = self.mean + delta * (n_new / total)
        self.m2 = self.m2 + m2_new + delta ** 2 * (self.n * n_new / total)
        self.n = total
        self.vmin = np.minimum(self.vmin, vals.min(axis=1))
        self.vmax = np.maximum(self.vmax, vals.max(axis=1))
        if self.max_pxls is None:
            self.chunks.append(vals)
            return
        self.keys = np.concatenate([self.keys, self.rng.random(n_new)])
        self.sample = np.concatenate([self.sample, vals], axis=1)
        if self.keys.size > self.max_pxls:
            keep = np.sort(np.argpartition(self.keys, self.max_pxls - 1)[: self.max_pxls])
            self.keys = self.keys[keep]
            self.sample = self.sample[:, keep]

    def values(self) -> np.ndarray:
        """The pixels kept for the order statistics, ``(bands, n)``."""
        if self.max_pxls is None:
            return np.concatenate(self.chunks, axis=1)
        return self.sample


def _image_vals(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``(bands, n)`` valid, finite values of a ``(bands, h, w)`` or ``(steps, bands, h, w)`` array."""
    vals = arr.transpose(1, 0, 2, 3)[:, valid] if arr.ndim == 4 else arr[:, valid]
    vals = vals.astype(np.float64)
    return vals[:, np.isfinite(vals).all(axis=0)]


def calc_norm_stats(
    ds: Union[ChipDataset, PathLike],
    input_name: str,
    *,
    target: Optional[str] = None,
    splits: Optional[Union[str, Sequence[str]]] = ("train",),
    statuses: Optional[Union[str, Sequence[str]]] = None,
    variants: str = "all",
    max_chips: Optional[int] = None,
    max_pxls: Optional[int] = None,
    percentiles: Sequence[float] = (2, 98),
    apply_scale: bool = True,
    rnd_seed: Optional[int] = None,
    out_file: Optional[PathLike] = None,
    use_pbar: bool = True,
) -> Dict[str, Any]:
    """
    Compute per-band normalisation statistics of an input over the valid
    pixels of a selection of chip images.

    With a ``target``, the images are those of the samples of
    :func:`~rsgispy.ml.chips.select_samples` (its labels' statuses, splits
    and ``variants``), so the statistics describe exactly what a model is
    trained on. Without a target, they are the complete variants of the
    input on the chips of :func:`~rsgispy.ml.chips.select_chips`. Each image
    (chip and variant) is read once.

    The count, minimum, maximum, mean and standard deviation use every valid
    pixel. The percentiles, median and median absolute deviation (MAD) use
    up to ``max_pxls`` pixels drawn uniformly at random (every pixel by
    default, which keeps them all in memory: 8 bytes per pixel and band).
    Time steps are pooled. The statistics are tied to the dataset version
    and the selection, which are recorded in the result with a hash of the
    images used.

    :param ds: The dataset (or its folder).
    :param input_name: The input.
    :param target: Target whose samples choose the images.
    :param splits: Splits of the chips (Default = ``("train",)``; ``None``
                   for every chip).
    :param statuses: Statuses of the labels, with a target (Default = the
                     dataset's ``accepted_statuses``; ``"all"`` for every
                     status).
    :param variants: ``"all"`` (Default), ``"random"`` or ``"nearest"``
                     (target only); see :func:`~rsgispy.ml.chips.select_samples`.
    :param max_chips: Read at most this many chips, drawn at random.
    :param max_pxls: Keep at most this many pixels for the percentiles,
                     median and MAD.
    :param percentiles: Percentiles to compute (Default = ``(2, 98)``).
    :param apply_scale: Apply the bands' ``scale`` and ``offset`` first
                        (Default = ``True``, as
                        :func:`~rsgispy.ml.chips.read_sample` does).
    :param rnd_seed: Seed of the random draws.
    :param out_file: Optional JSON file to write. A file inside the dataset
                     folder (normally ``stats/<name>.json``) is also recorded
                     in ``dataset.json`` (``stats``) under its file name
                     without ``.json``.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The statistics (see :doc:`/formats/chip_dataset`).

    .. code:: python

        from rsgispy.ml.chips import calc_norm_stats

        stats = calc_norm_stats("my_chips", "s2", target="mangrove", max_pxls=2_000_000,
                                rnd_seed=42, out_file="my_chips/stats/s2_train.json")
        print([(b["name"], b["mean"], b["std"]) for b in stats["bands"]])
    """
    # pylint: disable=too-many-arguments,too-many-locals
    ds = as_dataset(ds)
    ispec = ds.input_spec(input_name)
    if target is not None:
        ds.target_spec(target)
    pcts = [float(p) for p in percentiles]
    if any(not 0.0 <= p <= 100.0 for p in pcts):
        raise rsgispy.RSGISPyException("percentiles must be between 0 and 100.")
    for name, val in (("max_chips", max_chips), ("max_pxls", max_pxls)):
        if val is not None and int(val) < 1:
            raise rsgispy.RSGISPyException(f"{name} must be at least 1.")
    split_list = _as_tuple(splits)
    status_list = resolve_statuses(ds, statuses) if target is not None else None
    register = None
    if out_file is not None:
        out_path = os.path.abspath(os.fspath(out_file))
        rel = ds.relpath(out_path)
        if not os.path.isabs(rel):
            ds.require_writable()
            register = (os.path.splitext(os.path.basename(out_path))[0], rel)

    imgs = _select_images(ds, input_name, target, split_list, statuses, variants, rnd_seed)
    rng = np.random.default_rng(rnd_seed)
    chip_list = sorted(imgs["chip_id"].unique())
    if max_chips is not None and len(chip_list) > int(max_chips):
        keep = sorted(rng.choice(len(chip_list), size=int(max_chips), replace=False))
        chip_list = [chip_list[k] for k in keep]
        imgs = imgs[imgs["chip_id"].isin(chip_list)].reset_index(drop=True)
    if imgs.empty:
        raise rsgispy.RSGISPyException(
            f"No chip images of input '{input_name}' were selected (check the splits, statuses "
            "and target)."
        )
    chip_rows = select_chip_frame(ds, chip_list).set_index("chip_id", drop=False)
    in_rows = ds.inputs(input_name, chip_ids=chip_list)
    by_chip = dict(tuple(in_rows.groupby("chip_id")))
    names = [ispec.bands[i].name for i in ispec.data_band_idxs]
    acc = _BandStats(len(names), None if max_pxls is None else int(max_pxls), rng)
    with _raster.RasterCache() as cache:
        for img in rsgispy.get_tqdm()(imgs.itertuples(index=False), total=len(imgs), disable=not use_pbar):
            arr, valid, _ = read_input_variant(ds, input_name, chip_rows.loc[img.chip_id],
                                               by_chip[img.chip_id], int(img.variant), apply_scale, cache)
            acc.add(_image_vals(arr, valid))
    if acc.n == 0:
        raise rsgispy.RSGISPyException(f"The selected images of input '{input_name}' have no valid pixels.")
    sample = acc.values()
    pct_vals = np.percentile(sample, pcts, axis=1) if pcts else np.empty((0, len(names)))
    median = np.median(sample, axis=1)
    mad = np.median(np.abs(sample - median[:, None]), axis=1)
    std = np.sqrt(np.maximum(acc.m2 / acc.n, 0.0))
    keys = "\n".join(f"{row.chip_id}_v{int(row.variant)}" for row in imgs.itertuples(index=False))
    stats: Dict[str, Any] = {
        "type": _schema.NORM_STATS_TYPE,
        "schema_version": _schema.SCHEMA_VERSION,
        "dataset_id": ds.spec.id,
        "dataset_version": ds.spec.version,
        "created": utc_now_iso(),
        "input": input_name,
        "apply_scale": bool(apply_scale),
        "selection": {
            "target": target,
            "splits": split_list,
            "statuses": status_list,
            "variants": variants,
            "max_chips": None if max_chips is None else int(max_chips),
            "max_pxls": None if max_pxls is None else int(max_pxls),
            "rnd_seed": None if rnd_seed is None else int(rnd_seed),
        },
        "n_chips": len(chip_list),
        "n_images": len(imgs),
        "images_sha256": hashlib.sha256(keys.encode("utf-8")).hexdigest(),
        "percentiles": pcts,
        "bands": [
            {
                "name": name,
                "count": int(acc.n),
                "min": float(acc.vmin[k]),
                "max": float(acc.vmax[k]),
                "mean": float(acc.mean[k]),
                "std": float(std[k]),
                "n_sampled": int(sample.shape[1]),
                "percentile_values": [float(v) for v in pct_vals[:, k]],
                "median": float(median[k]),
                "mad": float(mad[k]),
            }
            for k, name in enumerate(names)
        ],
        "provenance": {"rsgispy_version": rsgispy.__version__, "created_by": "calc_norm_stats"},
    }
    if out_file is not None:
        os.makedirs(os.path.dirname(os.path.abspath(os.fspath(out_file))), exist_ok=True)
        write_dict_to_json(stats, os.fspath(out_file))
        if register is not None:
            ds.spec = ds.spec.replace(stats={**ds.spec.stats, register[0]: register[1]})
            ds.save_spec()
    return stats


def read_norm_stats(stats: Union[Mapping[str, Any], PathLike],
                    ds: Optional[Union[ChipDataset, PathLike]] = None) -> Dict[str, Any]:
    """
    Read normalisation statistics written by :func:`calc_norm_stats`.

    :param stats: The statistics (a dict), a statistics file, or, with
                  ``ds``, the name of a file recorded in ``dataset.json``
                  (``stats``).
    :param ds: The dataset, to look up names (and to check the statistics
               are from it).
    :return: The statistics.

    .. code:: python

        from rsgispy.ml.chips import read_norm_stats

        stats = read_norm_stats("s2_train", ds="my_chips")
    """
    dset = None if ds is None else as_dataset(ds)
    if isinstance(stats, Mapping):
        data = dict(stats)
    else:
        path = os.fspath(stats)
        if dset is not None and path in dset.spec.stats:
            path = dset.resolve(dset.spec.stats[path])
        if not os.path.isfile(path):
            known = "" if dset is None else f" (names in dataset.json: {', '.join(dset.spec.stats) or 'none'})"
            raise rsgispy.RSGISPyException(f"Normalisation statistics '{stats}' were not found{known}.")
        data = read_json_to_dict(path)
    if not isinstance(data, Mapping) or data.get("type") != _schema.NORM_STATS_TYPE or "bands" not in data:
        raise rsgispy.RSGISPyException(
            f"'{stats}' is not a normalisation statistics file (type '{_schema.NORM_STATS_TYPE}')."
        )
    if dset is not None and data.get("dataset_id") != dset.spec.id:
        warnings.warn(f"The statistics are from dataset '{data.get('dataset_id')}', not "
                      f"'{dset.spec.id}'.", stacklevel=2)
    return dict(data)


def norm_stats_to_scaler(
    stats: Union[Mapping[str, Any], PathLike],
    *,
    method: str = "zscore",
    out_min: Optional[float] = None,
    out_max: Optional[float] = None,
    n_stdevs: float = 2.0,
    lower_pct: Optional[float] = None,
    upper_pct: Optional[float] = None,
    in_min_max: Optional[Any] = None,
    method_kwargs: Optional[Mapping[str, Any]] = None,
) -> FeatureScaler:
    """
    Build a fitted :class:`~rsgispy.ml.scaling.FeatureScaler` from
    normalisation statistics, so that inference (e.g. with
    :mod:`rsgispy.ml.predict`) normalises the bands as training did. The
    scaler's features are the input's data bands, in order, and it expects
    values as the statistics saw them (scaled when ``apply_scale`` was set).

    The methods that follow from the statistics are ``zscore``, ``linear``,
    ``stdev``, ``cumulative`` (its percentiles must be among the computed
    ones), ``robust_zscore`` (median and MAD), ``decimal_scaling``,
    ``user``, ``none``, ``standard_scaler``, ``minmax_scaler``,
    ``maxabs_scaler`` and ``robust_scaler`` (its quartiles must have been
    computed). The parameters are those
    :meth:`~rsgispy.ml.scaling.FeatureScaler.fit` gives on the same pixels.

    :param stats: The statistics, or a statistics file.
    :param method: Normalisation method (Default = ``"zscore"``).
    :param out_min: Output minimum of range-mapped methods.
    :param out_max: Output maximum of range-mapped methods.
    :param n_stdevs: Standard deviations for ``stdev`` (Default = 2).
    :param lower_pct: Lower percentile for ``cumulative`` (Default = the
                      lowest computed).
    :param upper_pct: Upper percentile for ``cumulative`` (Default = the
                      highest computed).
    :param in_min_max: Bounds for ``user``.
    :param method_kwargs: Options of the scikit-learn style scalers.
    :return: The fitted scaler.

    .. code:: python

        from rsgispy.ml.chips import norm_stats_to_scaler

        scaler = norm_stats_to_scaler("my_chips/stats/s2_train.json", method="zscore")
        scaler.save("s2_scaler.json")
    """
    # pylint: disable=too-many-arguments,too-many-locals
    data = read_norm_stats(stats)
    canonical = resolve_norm_method(method)
    if canonical not in SCALER_METHODS:
        raise rsgispy.RSGISPyException(
            f"A FeatureScaler with method {canonical!r} cannot be built from statistics (methods: "
            f"{', '.join(SCALER_METHODS)})."
        )
    eff_min, eff_max = resolve_out_bounds(canonical, out_min, out_max)
    pcts = [float(p) for p in data.get("percentiles", [])]
    lower = float(lower_pct) if lower_pct is not None else (pcts[0] if pcts else 2.0)
    upper = float(upper_pct) if upper_pct is not None else (pcts[-1] if pcts else 98.0)
    bands = list(data["bands"])
    records = []
    for idx, band in enumerate(bands):
        lookup = dict(zip(pcts, band.get("percentile_values", []), strict=False))

        def pct_fn(wanted: Sequence[float], lookup: Mapping[float, float] = lookup,
                   band: Mapping[str, Any] = band) -> np.ndarray:
            out = []
            for pct in (float(p) for p in wanted):
                found = [val for key, val in lookup.items() if abs(key - pct) < 1e-9]
                if found:
                    out.append(float(found[0]))
                elif abs(pct - 50.0) < 1e-9:
                    out.append(float(band["median"]))
                else:
                    raise rsgispy.RSGISPyException(
                        f"The statistics have no {pct:g}th percentile (computed: "
                        f"{', '.join(f'{p:g}' for p in pcts) or 'none'}); compute it with "
                        "calc_norm_stats(..., percentiles=...)."
                    )
            return np.array(out, dtype=np.float64)

        b_min, b_max = float(band["min"]), float(band["max"])
        b_mean, b_std = float(band["mean"]), float(band["std"])
        if canonical in SUMMARY_NORM_METHODS:
            bounds = _extract_user_bounds(in_min_max, idx, len(bands)) if canonical == "user" else None
            extra, transform = summary_band_params(
                canonical, b_min, b_max, b_mean, b_std, eff_min, eff_max, lower, upper, n_stdevs,
                bounds, percentile_fn=pct_fn, median_fn=lambda band=band: float(band["median"]),
                mad_fn=lambda _med, band=band: float(band["mad"]),
            )
        else:
            extra, transform = summary_sklearn_band_params(
                canonical, b_min, b_max, b_mean, b_std, eff_min, eff_max, dict(method_kwargs or {}),
                percentile_fn=pct_fn,
            )
        trans = transform(np.array([b_min, b_max], dtype=np.float64))
        rec: Dict[str, Any] = {
            "band": idx + 1, "no_data_val": None, "in_min": b_min, "in_max": b_max, "mean": b_mean,
            "std": b_std, "trans_min": float(np.min(trans)), "trans_max": float(np.max(trans)),
            "out_min": eff_min, "out_max": eff_max,
        }
        rec.update(extra)
        records.append(rec)
    config = FeatureScaler(method=canonical, out_min=out_min, out_max=out_max, n_stdevs=n_stdevs,
                           lower_pct=lower, upper_pct=upper, in_min_max=in_min_max,
                           method_kwargs=method_kwargs).to_dict()
    config.update(fitted=True, canonical_method=canonical, eff_out_min=eff_min, eff_out_max=eff_max,
                  eff_trim=canonical in DEFAULT_TRIM_METHODS, n_features_in=len(bands),
                  feature_names_in=[str(b["name"]) for b in bands], band_params=records,
                  vec_min=None, vec_max=None, norm_type="l2")
    return FeatureScaler.from_dict(config)
