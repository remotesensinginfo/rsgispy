"""
PyTorch datasets of training chips (optional dependency: ``torch``).

:class:`TorchChipDataset` reads samples straight from a chip dataset, so it
needs the source imagery or the extracted chips. It is imported only when
first used, so ``import rsgispy.ml.chips`` does not import ``torch``.
"""

import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

import rsgispy
from rsgispy.ml.chips import _raster
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.labels import label_valid_mask
from rsgispy.ml.chips.reader import input_names, read_sample_rows, sample_tables, select_samples
from rsgispy.ml.chips.stats import read_norm_stats

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset

    HAVE_TORCH = True
    _TORCH_ERROR: Optional[str] = None
except ImportError as _exc:  # pragma: no cover - depends on the environment
    torch = None
    _TorchDataset = object  # type: ignore[assignment,misc]
    HAVE_TORCH = False
    _TORCH_ERROR = str(_exc)

__all__ = ["TorchChipDataset"]

StatsLike = Union[Mapping[str, Any], PathLike]


def require_torch(feature: str) -> None:
    """Raise a clear error if ``torch`` is not installed."""
    rsgispy.check_optional_dep(HAVE_TORCH, feature, "torch", "torch", error_detail=_TORCH_ERROR)


def _norm_arrays(ds: ChipDataset, stats: Optional[Union[StatsLike, Sequence[StatsLike]]],
                 names: Sequence[str], apply_scale: bool) -> Dict[str, Any]:
    """Input name to ``(mean, std)`` arrays (float32, one value per data band)."""
    if stats is None:
        return {}
    items = list(stats) if isinstance(stats, (list, tuple)) else [stats]
    out: Dict[str, Any] = {}
    for item in items:
        data = read_norm_stats(item, ds)
        name = data["input"]
        if name not in names:
            raise rsgispy.RSGISPyException(
                f"The statistics are of input '{name}', which is not read (inputs: {', '.join(names)})."
            )
        ispec = ds.spec.inputs[name]
        if len(data["bands"]) != len(ispec.data_band_idxs):
            raise rsgispy.RSGISPyException(
                f"The statistics of input '{name}' have {len(data['bands'])} band(s); the input has "
                f"{len(ispec.data_band_idxs)}."
            )
        if bool(data.get("apply_scale", True)) != bool(apply_scale):
            raise rsgispy.RSGISPyException(
                f"The statistics of input '{name}' were computed with apply_scale="
                f"{bool(data.get('apply_scale', True))}; read with the same setting."
            )
        mean = np.array([b["mean"] for b in data["bands"]], dtype=np.float32)
        std = np.array([b["std"] for b in data["bands"]], dtype=np.float32)
        out[name] = (mean, np.where(std > 0, std, 1.0).astype(np.float32))
    return out


class TorchChipDataset(_TorchDataset):
    """
    A map-style PyTorch dataset of the samples of a target, read from a chip
    dataset (see :func:`~rsgispy.ml.chips.select_samples`).

    Each item is a dict:

    * ``"inputs"``: input name to a ``float32`` tensor ``(bands, h, w)``
      (``(steps, bands, h, w)`` for several time steps), normalised with
      ``stats`` when given (``(x - mean) / std`` per band);
    * ``"valid"``: input name to a ``bool`` tensor ``(h, w)`` (``(steps, h,
      w)``); invalid pixels are set to ``fill_value`` in ``"inputs"``;
    * ``"label"``: segmentation: ``int64`` ``(h, w)``, with nodata pixels set
      to the target's ``ignore_value`` (when it has one) so a loss with
      ``ignore_index=ignore_value`` skips them; pixel regression: ``float32``
      ``(h, w)`` or ``(n_outputs, h, w)``, 0 where not valid; chip
      classification: an ``int64`` scalar; chip multi-label: a ``float32``
      multi-hot vector over the target's classes, in their order; chip
      regression: ``float32`` ``(n_outputs,)``;
    * ``"label_valid"`` (pixel tasks): ``bool`` ``(h, w)``, pixels that are
      neither nodata nor ``ignore_value``;
    * ``"weight"`` (``float32`` scalar), ``"sample_key"``, ``"label_id"``
      and ``"chip_id"``.

    ``transform``, if given, is applied to the dict last.

    With ``variants="random"`` there is one item per label, and each read
    draws one of the label's matching variants: temporal augmentation. The
    draws follow ``rnd_seed`` in the main process; in ``DataLoader`` workers
    they also follow each worker's seed (which ``torch.manual_seed`` makes
    reproducible). With ``"all"`` there is one item per sample and with
    ``"nearest"`` one per label.

    :param ds: The dataset (or its folder).
    :param target: The target.
    :param inputs: Inputs used; the first chooses the variants (Default = the
                   required inputs).
    :param variants: ``"random"`` (Default), ``"all"`` or ``"nearest"``.
    :param splits: Splits of the chips (Default = ``("train",)``).
    :param statuses: Statuses of the labels (Default = the dataset's
                     ``accepted_statuses``; ``"all"`` for every status).
    :param transform: Callable applied to each item.
    :param stats: Normalisation statistics (from
                  :func:`~rsgispy.ml.chips.calc_norm_stats`): a dict, a file,
                  a name in ``dataset.json``, or a list of these (one per
                  input).
    :param rnd_seed: Seed of the variant draws.
    :param apply_scale: Apply the bands' ``scale`` and ``offset`` (and those
                        of regression targets) (Default = ``True``).
    :param fill_value: Value of invalid input pixels, after normalisation
                       (Default = 0; ``None`` keeps them, as NaN when scaled).
    :param label_filters: Other options of
                          :func:`~rsgispy.ml.chips.select_labels`.

    .. code:: python

        from torch.utils.data import DataLoader
        from rsgispy.ml.chips import TorchChipDataset

        train = TorchChipDataset("my_chips", "mangrove", inputs=["s2"], stats="s2_train",
                                 rnd_seed=42)
        loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=4)
        for batch in loader:
            x, y = batch["inputs"]["s2"], batch["label"]
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(
        self,
        ds: Union[ChipDataset, PathLike],
        target: str,
        *,
        inputs: Optional[Union[str, Sequence[str]]] = None,
        variants: str = "random",
        splits: Optional[Union[str, Sequence[str]]] = ("train",),
        statuses: Optional[Union[str, Sequence[str]]] = None,
        transform: Optional[Callable[[Dict[str, Any]], Any]] = None,
        stats: Optional[Union[StatsLike, Sequence[StatsLike]]] = None,
        rnd_seed: Optional[int] = None,
        apply_scale: bool = True,
        fill_value: Optional[float] = 0.0,
        **label_filters: Any,
    ) -> None:
        # pylint: disable=too-many-arguments,too-many-locals
        require_torch("TorchChipDataset")
        super().__init__()
        self.ds = as_dataset(ds)
        self.target = target
        self.tspec = self.ds.target_spec(target)
        self.names = input_names(self.ds, inputs)
        if variants not in ("random", "all", "nearest"):
            raise rsgispy.RSGISPyException(
                f"variants must be 'random', 'all' or 'nearest' (got {variants!r})."
            )
        self.variants = variants
        self.transform = transform
        self.rnd_seed = rnd_seed
        self.apply_scale = bool(apply_scale)
        self.fill_value = fill_value
        self.samples = select_samples(self.ds, target, inputs=self.names,
                                      variants="nearest" if variants == "nearest" else "all",
                                      statuses=statuses, splits=splits, **label_filters)
        if variants == "random":
            groups = self.samples.groupby("label_id", sort=False).indices
            self._cands: List[np.ndarray] = [np.asarray(v) for v in groups.values()]
        else:
            self._cands = [np.array([k]) for k in range(len(self.samples))]
        self._labels, self._chips, self._rows = sample_tables(self.ds, target, self.samples)
        self._norm = _norm_arrays(self.ds, stats, self.names, self.apply_scale)
        self._class_pos = {c.value: k for k, c in enumerate(self.tspec.classes or [])}
        self._cache: Optional[_raster.RasterCache] = None
        self._rng: Optional[np.random.Generator] = None
        self._pid: Optional[int] = None

    def __len__(self) -> int:
        return len(self._cands)

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state.update(_cache=None, _rng=None, _pid=None)
        return state

    def _process_state(self) -> None:
        """Open the raster cache and the random generator once per process."""
        pid = os.getpid()
        if self._pid == pid:
            return
        self._cache = _raster.RasterCache()
        info = torch.utils.data.get_worker_info()
        if info is None:
            self._rng = np.random.default_rng(self.rnd_seed)
        else:
            base = 0 if self.rnd_seed is None else int(self.rnd_seed)
            self._rng = np.random.default_rng([base, int(info.seed) % (2 ** 63)])
        self._pid = pid

    def _pick(self, idx: int) -> int:
        cands = self._cands[idx]
        if len(cands) == 1:
            return int(cands[0])
        return int(cands[int(self._rng.integers(len(cands)))])

    def _inputs(self, smpl: Dict[str, Any]) -> Dict[str, Any]:
        out_x, out_v = {}, {}
        for name in self.names:
            arr = np.asarray(smpl["inputs"][name], dtype=np.float32)
            valid = np.asarray(smpl["valid"][name], dtype=bool)
            if name in self._norm:
                mean, std = self._norm[name]
                shape = (-1, 1, 1)
                arr = (arr - mean.reshape(shape)) / std.reshape(shape)
            if self.fill_value is not None:
                good = np.expand_dims(valid, axis=-3) & np.isfinite(arr)
                arr = np.where(good, arr, np.float32(self.fill_value)).astype(np.float32)
            out_x[name] = torch.from_numpy(np.ascontiguousarray(arr))
            out_v[name] = torch.from_numpy(np.ascontiguousarray(valid))
        return {"inputs": out_x, "valid": out_v}

    def _label(self, label: Any) -> Dict[str, Any]:
        tspec = self.tspec
        task = tspec.task
        if task == "segmentation":
            arr = np.asarray(label)
            valid = label_valid_mask(arr[None], tspec.nodata, tspec.ignore_value)
            if tspec.ignore_value is not None:
                arr = np.where(valid, arr, tspec.ignore_value)
            return {"label": torch.from_numpy(np.ascontiguousarray(arr.astype(np.int64))),
                    "label_valid": torch.from_numpy(valid)}
        if task == "pixel_regression":
            arr = np.asarray(label)
            arr3 = arr if arr.ndim == 3 else arr[None]
            scaled = self.apply_scale and (tspec.scale is not None or tspec.offset is not None)
            if scaled:
                valid = np.isfinite(arr3).all(axis=0)
            else:
                valid = label_valid_mask(arr3, tspec.nodata, tspec.ignore_value)
            vals = np.where(valid, arr.astype(np.float32), np.float32(0.0)).astype(np.float32)
            return {"label": torch.from_numpy(np.ascontiguousarray(vals)),
                    "label_valid": torch.from_numpy(valid)}
        if task == "chip_classification":
            return {"label": torch.tensor(int(label), dtype=torch.int64)}
        if task == "chip_multilabel":
            hot = np.zeros(len(self._class_pos), dtype=np.float32)
            for val in label:
                if int(val) in self._class_pos:
                    hot[self._class_pos[int(val)]] = 1.0
            return {"label": torch.from_numpy(hot)}
        vals = np.atleast_1d(np.asarray(label, dtype=np.float32))
        return {"label": torch.from_numpy(vals)}

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} is out of range ({len(self)} items).")
        self._process_state()
        srow = self.samples.iloc[self._pick(idx)]
        chosen = {name: int(srow[f"{name}_variant"]) for name in self.names}
        smpl = read_sample_rows(self.ds, self.target, self.names, self._labels[srow["label_id"]],
                                self._chips[srow["chip_id"]], self._rows[srow["chip_id"]], chosen,
                                self.apply_scale, self._cache)
        item: Dict[str, Any] = self._inputs(smpl)
        item.update(self._label(smpl["label"]))
        weight = smpl["meta"].get("weight")
        weight = 1.0 if weight is None or not np.isfinite(float(weight)) else float(weight)
        item["weight"] = torch.tensor(weight, dtype=torch.float32)
        item["sample_key"] = str(srow["sample_key"])
        item["label_id"] = str(srow["label_id"])
        item["chip_id"] = str(srow["chip_id"])
        if self.transform is not None:
            return self.transform(item)
        return item
