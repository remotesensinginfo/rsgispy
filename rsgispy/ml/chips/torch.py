"""
PyTorch datasets of training chips (optional dependency: ``torch``).

:class:`TorchChipDataset` reads samples straight from a chip dataset, so it
needs the source imagery or the extracted chips. :class:`TorchPackDataset`
reads a training pack (:func:`~rsgispy.ml.chips.export_training_pack`), which
needs nothing else. Both are imported only when first used, so
``import rsgispy.ml.chips`` does not import ``torch``.
"""

import os
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np

import rsgispy
from rsgispy.ml.chips import _raster
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.labels import label_valid_mask
from rsgispy.ml.chips.packs import TrainingPack
from rsgispy.ml.chips.reader import input_names, read_sample_rows, sample_tables, select_samples
from rsgispy.ml.chips.spec import TargetSpec
from rsgispy.ml.chips.stats import read_norm_stats

try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
    from torch.utils.data import IterableDataset as _TorchIterableDataset

    HAVE_TORCH = True
    _TORCH_ERROR: Optional[str] = None
except ImportError as _exc:  # pragma: no cover - depends on the environment
    torch = None
    _TorchDataset = object  # type: ignore[assignment,misc]
    _TorchIterableDataset = object  # type: ignore[assignment,misc]
    HAVE_TORCH = False
    _TORCH_ERROR = str(_exc)

__all__ = ["TorchChipDataset", "TorchPackDataset"]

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
    n_bands = {name: len(ds.spec.inputs[name].data_band_idxs) for name in names}
    return _norm_from_stats([read_norm_stats(item, ds) for item in items], names, n_bands, apply_scale)


def _norm_from_stats(items: Sequence[Mapping[str, Any]], names: Sequence[str], n_bands: Mapping[str, int],
                     apply_scale: bool) -> Dict[str, Any]:
    """Input name to ``(mean, std)`` arrays, from statistics already read."""
    out: Dict[str, Any] = {}
    for data in items:
        name = data["input"]
        if name not in names:
            raise rsgispy.RSGISPyException(
                f"The statistics are of input '{name}', which is not read (inputs: {', '.join(names)})."
            )
        if len(data["bands"]) != n_bands[name]:
            raise rsgispy.RSGISPyException(
                f"The statistics of input '{name}' have {len(data['bands'])} band(s); the input has "
                f"{n_bands[name]}."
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


def _item_inputs(smpl: Mapping[str, Any], names: Sequence[str], norm: Mapping[str, Any],
                 fill_value: Optional[float]) -> Dict[str, Any]:
    """The ``inputs`` and ``valid`` tensors of an item."""
    out_x, out_v = {}, {}
    for name in names:
        arr = np.asarray(smpl["inputs"][name], dtype=np.float32)
        valid = np.asarray(smpl["valid"][name], dtype=bool)
        if name in norm:
            mean, std = norm[name]
            shape = (-1, 1, 1)
            arr = (arr - mean.reshape(shape)) / std.reshape(shape)
        if fill_value is not None:
            good = np.expand_dims(valid, axis=-3) & np.isfinite(arr)
            arr = np.where(good, arr, np.float32(fill_value)).astype(np.float32)
        out_x[name] = torch.from_numpy(np.ascontiguousarray(arr))
        out_v[name] = torch.from_numpy(np.ascontiguousarray(valid))
    return {"inputs": out_x, "valid": out_v}


def _item_label(tspec: TargetSpec, label: Any, scaled: bool, class_pos: Mapping[int, int]) -> Dict[str, Any]:
    """The ``label`` (and ``label_valid``) tensors of an item."""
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
        hot = np.zeros(len(class_pos), dtype=np.float32)
        for val in label:
            if int(val) in class_pos:
                hot[class_pos[int(val)]] = 1.0
        return {"label": torch.from_numpy(hot)}
    vals = np.atleast_1d(np.asarray(label, dtype=np.float32))
    return {"label": torch.from_numpy(vals)}


def _item(smpl: Mapping[str, Any], names: Sequence[str], norm: Mapping[str, Any], fill_value: Optional[float],
          tspec: TargetSpec, label_scaled: bool, class_pos: Mapping[int, int], sample_key: str) -> Dict[str, Any]:
    """A training item (see :class:`TorchChipDataset`) from a sample dict."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    item: Dict[str, Any] = _item_inputs(smpl, names, norm, fill_value)
    item.update(_item_label(tspec, smpl["label"], label_scaled, class_pos))
    weight = smpl["meta"].get("weight")
    weight = 1.0 if weight is None or not np.isfinite(float(weight)) else float(weight)
    item["weight"] = torch.tensor(weight, dtype=torch.float32)
    item["sample_key"] = str(sample_key)
    item["label_id"] = str(smpl["label_id"])
    item["chip_id"] = str(smpl["chip_id"])
    return item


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
        scaled = self.apply_scale and (self.tspec.scale is not None or self.tspec.offset is not None)
        item = _item(smpl, self.names, self._norm, self.fill_value, self.tspec, scaled, self._class_pos,
                     srow["sample_key"])
        if self.transform is not None:
            return self.transform(item)
        return item


def _dist_rank_world() -> "tuple[int, int]":
    """``(rank, world size)`` of ``torch.distributed`` (``(0, 1)`` when it is not running)."""
    dist = getattr(torch, "distributed", None)
    if dist is not None and dist.is_available() and dist.is_initialized():
        return int(dist.get_rank()), int(dist.get_world_size())
    return 0, 1


class TorchPackDataset(_TorchDataset):
    """
    A PyTorch dataset of one split of a training pack
    (:func:`~rsgispy.ml.chips.export_training_pack`). It needs only the pack.
    Items are as those of :class:`TorchChipDataset`.

    * Over a **Zarr** pack it is map-style (random access): use a
      ``DataLoader`` with ``shuffle=True``.
    * Over a **WebDataset** pack it is a
      :class:`torch.utils.data.IterableDataset` that streams the tar shards.
      Each epoch it shuffles the order of the shards (with ``rnd_seed`` and
      the epoch set by :meth:`set_epoch`) and mixes the samples in a buffer
      of ``shuffle_buffer`` samples. The shards are split between
      ``DataLoader`` workers, and between processes when
      ``torch.distributed`` is running, so each sample is read exactly once
      per epoch. (With fewer shards than readers, every reader reads every
      shard and keeps its share of the samples.) Do not pass
      ``shuffle=True`` to the ``DataLoader``.

    :param pack_dir: The pack folder.
    :param split: The split (e.g. ``"train"``).
    :param transform: Callable applied to each item.
    :param stats: Normalisation statistics: ``"pack"`` for those recorded in
                  the pack, or a dict or file from
                  :func:`~rsgispy.ml.chips.calc_norm_stats`, or a list of
                  these (one per input) (Default = no normalisation).
    :param shuffle_buffer: WebDataset: samples in the shuffle buffer; 0 reads
                           in stored order (Default = 1000).
    :param rnd_seed: WebDataset: seed of the shard order and of the buffer.
    :param apply_scale: Apply the bands' ``scale`` and ``offset`` (and a
                        regression target's) if the pack was written without
                        them (Default = ``True``).
    :param fill_value: Value of invalid input pixels, after normalisation
                       (Default = 0; ``None`` keeps them).

    .. code:: python

        from torch.utils.data import DataLoader
        from rsgispy.ml.chips import TorchPackDataset

        train = TorchPackDataset("my_chips/exports/mangrove_v1", "train", stats="pack", rnd_seed=42)
        loader = DataLoader(train, batch_size=16, num_workers=4)
        for epoch in range(10):
            train.set_epoch(epoch)
            for batch in loader:
                x, y = batch["inputs"]["s2"], batch["label"]
    """

    # pylint: disable=too-many-instance-attributes

    def __new__(cls, *args: Any, **kwargs: Any) -> "TorchPackDataset":
        if cls is TorchPackDataset:
            require_torch("TorchPackDataset")
            pack_dir = args[0] if args else kwargs.get("pack_dir")
            encoding = TrainingPack(pack_dir).encoding
            cls = _TorchShardPackDataset if encoding == "webdataset" else _TorchZarrPackDataset
        return super(TorchPackDataset, cls).__new__(cls)

    def __init__(
        self,
        pack_dir: PathLike,
        split: str,
        *,
        transform: Optional[Callable[[Dict[str, Any]], Any]] = None,
        stats: Optional[Union[str, StatsLike, Sequence[StatsLike]]] = None,
        shuffle_buffer: int = 1000,
        rnd_seed: Optional[int] = None,
        apply_scale: bool = True,
        fill_value: Optional[float] = 0.0,
    ) -> None:
        # pylint: disable=too-many-arguments
        require_torch("TorchPackDataset")
        super().__init__()
        self.pack = TrainingPack(pack_dir)
        self.split = split
        self.n_samples = self.pack.n_samples(split)
        self.names = list(self.pack.inputs)
        self.tspec = self.pack.target_spec
        self.transform = transform
        self.apply_scale = bool(apply_scale)
        self.fill_value = fill_value
        if int(shuffle_buffer) < 0:
            raise rsgispy.RSGISPyException("shuffle_buffer must be 0 or more.")
        self.shuffle_buffer = int(shuffle_buffer)
        self.rnd_seed = rnd_seed
        self.epoch = 0
        self.pack._check_apply_scale(  # pylint: disable=protected-access
            None if self.apply_scale else False)
        manifest = self.pack.manifest
        if isinstance(stats, str) and stats == "pack":
            items = list(manifest["stats"].values())
            if not items:
                raise rsgispy.RSGISPyException("The pack has no normalisation statistics (stats='pack').")
        elif stats is None:
            items = []
        else:
            items = [read_norm_stats(i) for i in (list(stats) if isinstance(stats, (list, tuple)) else [stats])]
        n_bands = {n: len(manifest["inputs"][n]["bands"]) for n in self.names}
        self._norm = _norm_from_stats(items, self.names, n_bands, self._effective_scale())
        self._class_pos = {c.value: k for k, c in enumerate(self.tspec.classes or [])}
        self._label_scaled = (self.tspec.task in ("pixel_regression", "chip_regression")
                              and (manifest["target"]["scaled"]
                                   or (self.apply_scale and (self.tspec.scale is not None
                                                             or self.tspec.offset is not None))))

    def _effective_scale(self) -> bool:
        """Whether the inputs are read scaled (as statistics must have been computed)."""
        return self.apply_scale or bool(self.pack.manifest["apply_scale"])

    def __len__(self) -> int:
        return self.n_samples

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch, which changes the shuffle of a WebDataset pack."""
        self.epoch = int(epoch)

    def _to_item(self, smpl: Dict[str, Any]) -> Any:
        item = _item(smpl, self.names, self._norm, self.fill_value, self.tspec, self._label_scaled,
                     self._class_pos, smpl["sample_key"])
        if self.transform is not None:
            return self.transform(item)
        return item

    def _read_scale(self) -> Optional[bool]:
        return True if self.apply_scale else None


class _TorchZarrPackDataset(TorchPackDataset):
    """:class:`TorchPackDataset` over a Zarr pack: map-style."""

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} is out of range ({len(self)} items).")
        return self._to_item(self.pack.read_sample(self.split, int(idx), apply_scale=self._read_scale()))


class _TorchShardPackDataset(TorchPackDataset, _TorchIterableDataset):
    """:class:`TorchPackDataset` over a WebDataset pack: an iterable dataset."""

    def __getitem__(self, idx: int) -> Any:
        raise TypeError("A TorchPackDataset over a WebDataset pack is iterable; it has no random access.")

    def __iter__(self) -> Iterator[Any]:
        info = torch.utils.data.get_worker_info()
        n_workers, worker = (1, 0) if info is None else (int(info.num_workers), int(info.id))
        rank, world = _dist_rank_world()
        n_readers, reader = world * n_workers, rank * n_workers + worker
        n_shards = len(self.pack.split_info(self.split)["shards"])
        base = 0 if self.rnd_seed is None else int(self.rnd_seed)
        shuffle = self.shuffle_buffer > 0
        shards = list(range(n_shards))
        if shuffle:
            shards = [int(k) for k in np.random.default_rng([base, self.epoch]).permutation(n_shards)]
        if n_shards >= n_readers:
            mine, keep = shards[reader::n_readers], None
        else:
            mine, keep = shards, (reader, n_readers)
        if self.rnd_seed is None and info is not None:
            rng = np.random.default_rng([int(info.seed) % (2 ** 63), self.epoch, rank])
        else:
            rng = np.random.default_rng([base, self.epoch, reader])
        stream = self.pack.iter_shards(self.split, mine, apply_scale=self._read_scale())
        buffer: List[Dict[str, Any]] = []
        for smpl in stream:
            if keep is not None and self._index(smpl) % keep[1] != keep[0]:
                continue
            if not shuffle:
                yield self._to_item(smpl)
                continue
            if len(buffer) < self.shuffle_buffer:
                buffer.append(smpl)
                continue
            pos = int(rng.integers(len(buffer)))
            out, buffer[pos] = buffer[pos], smpl
            yield self._to_item(out)
        for pos in rng.permutation(len(buffer)):
            yield self._to_item(buffer[int(pos)])

    def _index(self, smpl: Mapping[str, Any]) -> int:
        """Position of a sample in the split (from its key)."""
        if not hasattr(self, "_positions"):
            recs = self.pack.sample_records(self.split)
            self._positions = {r["sample_key"]: int(r["index"]) for r in recs}  # pylint: disable=W0201
        return self._positions[smpl["sample_key"]]
