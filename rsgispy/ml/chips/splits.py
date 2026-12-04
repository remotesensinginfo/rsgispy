"""
Assigning chips to the training, validation and test splits without spatial
leakage (:func:`assign_splits`), and checking an assignment
(:func:`check_split_leakage`).

Chips are assigned in groups, and every chip of a group gets the same split:

* with ``method="spatial_block"``, the chips whose centres fall in the same
  equal-area block (``block_size`` metres in ``block_crs``, EPSG:6933 by
  default) form a group;
* chips that overlap, touch or lie within ``buffer`` metres of each other are
  always merged into one group, so the same place never appears in two
  splits.

The split is stored on the ``chips`` layer, so all the labels and samples of a
chip share its split.
"""

import json
import warnings
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import rsgispy
from rsgispy._unionfind import uf_min_root_kernel
from rsgispy.ml.chips import _gpkg, _schema
from rsgispy.ml.chips.dataset import ChipDataset, PathLike, as_dataset
from rsgispy.ml.chips.grid import _transformer, check_native_crs
from rsgispy.ml.chips.labels import parse_values
from rsgispy.ml.chips.spec import SplitSpec

__all__ = ["assign_splits", "check_split_leakage"]

DEFAULT_RATIOS: Dict[str, float] = {"train": 0.7, "validate": 0.15, "test": 0.15}
"""Split ratios used when none are given."""

DEFAULT_BLOCK_CHIPS = 10
"""The default ``block_size`` is this many times the median chip size."""

TOUCH_TOL = 0.001
"""Chips closer than this (metres) touch."""

_BOX_COLS = ["proj_xmin", "proj_ymin", "proj_xmax", "proj_ymax"]


# ---------------------------------------------------------------------------
# Neighbouring chips
# ---------------------------------------------------------------------------


def _active_chips(ds: ChipDataset) -> gpd.GeoDataFrame:
    gdf = ds.chips(where="active = 1")
    return gdf.sort_values("chip_id").reset_index(drop=True)


def _lonlat_geoms(chips: gpd.GeoDataFrame) -> np.ndarray:
    geoms = chips.geometry
    if chips.crs is not None and chips.crs.to_epsg() != 4326:
        geoms = geoms.to_crs("EPSG:4326")
    return np.asarray(geoms.values, dtype=object)


def _cross_crs(box: np.ndarray, code: str, geom_ll: Any) -> Tuple[float, bool]:
    """Distance (metres) and overlap of a native box and a lon/lat footprint."""
    trans = _transformer("EPSG:4326", code)
    other = shapely.transform(geom_ll, lambda xy: np.column_stack(trans.transform(xy[:, 0], xy[:, 1])))
    mine = shapely.box(*box)
    dist = float(shapely.distance(mine, other))
    if not np.isfinite(dist):
        return np.inf, False
    overlap = dist == 0.0 and float(shapely.area(shapely.intersection(mine, other))) > 1e-6
    return dist, overlap


def neighbour_pairs(chips: gpd.GeoDataFrame, buffer: float = 0.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    The pairs of chips whose native boxes lie within ``buffer`` metres of
    each other. Chips that overlap or touch have a distance of 0.

    The footprints (in lon/lat, split at the antimeridian) give the
    candidates; the distance is then measured between the native boxes (in
    the first chip's native CRS when the two chips' CRSs differ).

    :param chips: Rows of the ``chips`` layer (with their footprints).
    :param buffer: Distance in metres (Default = 0: overlapping or touching).
    :return: ``(i, j, distance, overlap)``: row positions (``i < j``), the
             distance in metres and whether the boxes overlap (share an
             area, not just an edge).
    """
    # pylint: disable=too-many-locals
    empty = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0, bool))
    if len(chips) < 2:
        return empty
    geoms = _lonlat_geoms(chips)
    parts, owner = shapely.get_parts(geoms, return_index=True)
    bnds = shapely.bounds(parts)
    pad = (float(buffer) + TOUCH_TOL) * 1.01
    lat = np.clip(np.maximum(np.abs(bnds[:, 1]), np.abs(bnds[:, 3])), 0.0, 89.0)
    dlat = pad / 110_574.0
    dlon = pad / (111_320.0 * np.cos(np.radians(lat)))
    x0, y0, x1, y1 = bnds[:, 0] - dlon, bnds[:, 1] - dlat, bnds[:, 2] + dlon, bnds[:, 3] + dlat
    queries = [shapely.box(x0, y0, x1, y1)]
    q_owner = [owner]
    for over, shift in ((x1 > 180.0, -360.0), (x0 < -180.0, 360.0)):
        if over.any():
            queries.append(shapely.box(x0[over] + shift, y0[over], x1[over] + shift, y1[over]))
            q_owner.append(owner[over])
    tree = shapely.STRtree(parts)
    q_idx, t_idx = tree.query(np.concatenate(queries), predicate="intersects")
    a_idx = np.concatenate(q_owner)[q_idx]
    b_idx = owner[t_idx]
    keep = a_idx < b_idx
    if not keep.any():
        return empty
    pairs = np.unique(np.column_stack([a_idx[keep], b_idx[keep]]), axis=0)
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    boxes = chips[_BOX_COLS].to_numpy(dtype=float)
    codes = chips["proj_code"].astype(str).to_numpy()
    ovx = np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0])
    ovy = np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1])
    dist = np.hypot(np.maximum(0.0, -ovx), np.maximum(0.0, -ovy))
    overlap = (ovx > 0.0) & (ovy > 0.0)
    for k in np.flatnonzero(codes[i] != codes[j]):
        dist[k], overlap[k] = _cross_crs(boxes[i[k]], codes[i[k]], geoms[j[k]])
    near = dist <= float(buffer) + TOUCH_TOL
    dist = np.where(dist <= TOUCH_TOL, 0.0, dist)
    return i[near], j[near], dist[near], overlap[near]


def _components(n_chips: int, u_idx: np.ndarray, v_idx: np.ndarray) -> np.ndarray:
    """The root (lowest row position) of each chip's connected group."""
    if n_chips == 0:
        return np.empty(0, np.int64)
    return np.asarray(uf_min_root_kernel(np.asarray(u_idx, np.int64), np.asarray(v_idx, np.int64),
                                         int(n_chips), 0), dtype=np.int64)


def _block_keys(chips: pd.DataFrame, block_crs: str, block_size: float) -> np.ndarray:
    """``(n, 2)`` block indices of the chip centres in ``block_crs``."""
    boxes = chips[_BOX_COLS].to_numpy(dtype=float)
    c_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    c_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    codes = chips["proj_code"].astype(str).to_numpy()
    keys = np.empty((len(chips), 2), dtype=np.int64)
    for code in np.unique(codes):
        sel = codes == code
        t_x, t_y = _transformer(code, block_crs).transform(c_x[sel], c_y[sel])
        t_x, t_y = np.asarray(t_x, dtype=float), np.asarray(t_y, dtype=float)
        if not (np.isfinite(t_x).all() and np.isfinite(t_y).all()):
            raise rsgispy.RSGISPyException(
                f"Chips in {code} could not be transformed to the block CRS {block_crs}."
            )
        keys[sel, 0] = np.floor(t_x / block_size).astype(np.int64)
        keys[sel, 1] = np.floor(t_y / block_size).astype(np.int64)
    return keys


def _groups(chips: gpd.GeoDataFrame, method: str, buffer: float, block_crs: str,
            block_size: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
    """``(roots, group_ids)`` of the chips (row positions and their group ids)."""
    i, j, _, _ = neighbour_pairs(chips, buffer)
    u_parts, v_parts = [i], [j]
    keys = None
    if method == "spatial_block":
        keys = _block_keys(chips, block_crs, float(block_size))
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        same = np.all(keys[order][1:] == keys[order][:-1], axis=1)
        u_parts.append(order[:-1][same])
        v_parts.append(order[1:][same])
    roots = _components(len(chips), np.concatenate(u_parts), np.concatenate(v_parts))
    chip_ids = chips["chip_id"].astype(str).to_numpy()
    names: Dict[int, Any] = {}
    for pos, root in enumerate(roots):
        cand = tuple(keys[pos]) if keys is not None else chip_ids[pos]
        if root not in names or cand < names[root]:
            names[root] = cand
    group_ids = np.array(
        [f"{names[r][0]}_{names[r][1]}" if keys is not None else names[r] for r in roots], dtype=object
    )
    return roots, group_ids


# ---------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------


def _label_classes(tspec: Any, row: Any) -> List[int]:
    if tspec.task == "segmentation":
        counts = getattr(row, "class_counts", None)
        if not isinstance(counts, str) or not counts:
            return []
        return [int(k) for k, v in json.loads(counts).items() if int(v) > 0]
    if tspec.task == "chip_multilabel":
        return [int(v) for v in (parse_values(getattr(row, "values", None)) or [])]
    val = getattr(row, "value", None)
    return [] if val is None or pd.isna(val) else [int(val)]


def _label_number(tspec: Any, row: Any) -> float:
    if tspec.task == "pixel_regression":
        stats = getattr(row, "value_stats", None)
        if not isinstance(stats, str) or not stats:
            return np.nan
        bands = json.loads(stats)
        mean = bands[0].get("mean") if bands else None
        return np.nan if mean is None else float(mean)
    vals = parse_values(getattr(row, "values", None))
    if vals:
        return float(vals[0])
    val = getattr(row, "value", None)
    return np.nan if val is None or pd.isna(val) else float(val)


def _group_strata(ds: ChipDataset, target: str, chip_ids: np.ndarray, roots: np.ndarray
                  ) -> Dict[int, str]:
    """
    The stratum of each group: for categorical targets the group's rarest
    class (the class present in the fewest groups); for continuous targets
    the quartile of the group's mean value; ``"none"`` without labels.
    """
    # pylint: disable=too-many-locals
    tspec = ds.target_spec(target)
    with _gpkg.open_index(ds.index_path, readonly=True) as con:
        labels = _gpkg.read_table(con, _schema.target_layer(target), where="status <> 'rejected'",
                                  geometry=False)
    pos = {cid: k for k, cid in enumerate(chip_ids)}
    labels = labels[labels["chip_id"].isin(list(pos))]
    strata: Dict[int, str] = {int(r): "none" for r in np.unique(roots)}
    if tspec.is_categorical:
        allowed = {c.value for c in tspec.classes} if tspec.classes else None
        present: Dict[int, set] = defaultdict(set)
        for row in labels.itertuples(index=False):
            root = int(roots[pos[row.chip_id]])
            for cls in _label_classes(tspec, row):
                if (allowed is None or cls in allowed) and cls != tspec.ignore_value:
                    present[root].add(cls)
        freq = Counter(cls for found in present.values() for cls in found)
        for root, found in present.items():
            if found:
                strata[root] = str(min(found, key=lambda c: (freq[c], c)))
        return strata
    sums: Dict[int, List[float]] = defaultdict(list)
    for row in labels.itertuples(index=False):
        val = _label_number(tspec, row)
        if np.isfinite(val):
            sums[int(roots[pos[row.chip_id]])].append(val)
    means = {root: float(np.mean(vals)) for root, vals in sums.items()}
    if means:
        edges = np.quantile(np.array(list(means.values())), [0.25, 0.5, 0.75])
        for root, mean in means.items():
            strata[root] = f"q{int(np.searchsorted(edges, mean, side='right')) + 1}"
    return strata


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def _check_ratios(ratios: Optional[Mapping[str, float]]) -> Dict[str, float]:
    ratios = dict(DEFAULT_RATIOS if ratios is None else ratios)
    for key, val in ratios.items():
        if key not in _schema.SPLITS:
            raise rsgispy.RSGISPyException(
                f"Unknown split '{key}' in ratios (splits: {', '.join(_schema.SPLITS)})."
            )
        if not np.isfinite(float(val)) or float(val) < 0:
            raise rsgispy.RSGISPyException(f"The ratio of '{key}' must be zero or more.")
    if sum(float(v) for v in ratios.values()) <= 0:
        raise rsgispy.RSGISPyException("The split ratios must not all be zero.")
    return {key: float(ratios[key]) for key in _schema.SPLITS if key in ratios}


def _majority(values: Sequence[Any], order: Sequence[Any]) -> Any:
    counts = Counter(values)
    best = max(counts.values())
    return min((v for v, c in counts.items() if c == best), key=list(order).index)


def _greedy(groups: Sequence[int], sizes: Mapping[int, int], strata: Mapping[int, str],
            fixed: Mapping[int, Any], shares: Mapping[Any, float], rng: np.random.Generator
            ) -> Dict[int, Any]:
    """
    Assign the groups to the bins of ``shares`` (split names or folds),
    stratum by stratum: the groups go in a random order, each to the bin
    furthest below its share of the stratum's chips. Groups in ``fixed``
    keep their bin and count towards it.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    bins = [b for b, s in shares.items() if s > 0]
    total_share = sum(shares[b] for b in bins)
    out: Dict[int, Any] = {}
    by_stratum: Dict[str, List[int]] = defaultdict(list)
    for grp in groups:
        by_stratum[strata.get(grp, "none")].append(grp)
    for stratum in sorted(by_stratum):
        members = by_stratum[stratum]
        n_total = sum(sizes[g] for g in members)
        current = {b: 0.0 for b in bins}
        for grp in members:
            if grp in fixed:
                out[grp] = fixed[grp]
                if fixed[grp] in current:
                    current[fixed[grp]] += sizes[grp]
        free = [g for g in members if g not in fixed]
        for idx in rng.permutation(len(free)):
            grp = free[int(idx)]
            pick = max(bins, key=lambda b: (shares[b] / total_share * n_total - current[b],
                                            -bins.index(b)))
            out[grp] = pick
            current[pick] += sizes[grp]
    return out


def _fixed_bins(values: pd.Series, roots: np.ndarray, groups: Sequence[int], order: Sequence[Any]
                ) -> Tuple[Dict[int, Any], int]:
    """The bin (split or fold) of each group with already assigned chips, and the number of mixed groups."""
    found: Dict[int, List[Any]] = defaultdict(list)
    for pos, val in enumerate(values):
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            found[int(roots[pos])].append(val)
    fixed = {g: _majority(found[g], order) for g in groups if found.get(g)}
    n_mixed = sum(1 for g in groups if len(set(found.get(g, []))) > 1)
    return fixed, n_mixed


def _write_assignment(ds: ChipDataset, chip_ids: np.ndarray, splits: Sequence[Any],
                      folds: Sequence[Any], group_ids: Sequence[Any]) -> None:
    records = [
        {"chip_id": cid, "split": split, "fold": None if fold is None else int(fold), "group_id": grp}
        for cid, split, fold, grp in zip(chip_ids, splits, folds, group_ids, strict=True)
    ]
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.update_rows(con, _schema.CHIPS_LAYER, "chip_id", records)


def _summary(splits: Sequence[Any], roots: np.ndarray, ratios: Optional[Mapping[str, float]]
             ) -> pd.DataFrame:
    frame = pd.DataFrame({"split": list(splits), "root": roots})
    total = sum(float(v) for v in ratios.values()) if ratios else 0.0
    rows = []
    for split in _schema.SPLITS:
        sel = frame[frame["split"] == split]
        target = float(ratios.get(split, 0.0)) / total if ratios else np.nan
        if sel.empty and not (ratios and target > 0):
            continue
        rows.append({"split": split, "n_chips": len(sel), "n_groups": sel["root"].nunique(),
                     "share": len(sel) / len(frame) if len(frame) else 0.0, "target_share": target})
    return pd.DataFrame(rows, columns=["split", "n_chips", "n_groups", "share", "target_share"])


def _is_set(val: Any) -> bool:
    return val is not None and not (isinstance(val, float) and np.isnan(val))


def assign_splits(
    ds: Union[ChipDataset, PathLike],
    *,
    method: str = "spatial_block",
    block_size: Optional[float] = None,
    block_crs: Optional[str] = None,
    ratios: Optional[Mapping[str, float]] = None,
    n_folds: Optional[int] = None,
    stratify_target: Optional[str] = None,
    buffer: float = 0.0,
    rnd_seed: Optional[int] = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Assign the active chips to the ``train``, ``validate`` and ``test``
    splits, in groups that share a split, and record how in ``dataset.json``
    (``split``). The ``split``, ``fold`` and ``group_id`` columns of
    ``chips`` are written.

    Chips that overlap, touch or lie within ``buffer`` metres of each other
    are always in the same group. With ``method="spatial_block"``, so are the
    chips whose centres fall in the same block of ``block_size`` metres in
    ``block_crs`` (an equal-area CRS, so blocks have the same area
    everywhere). The groups go to the splits in a random order, each to the
    split furthest below its share of the chips, so the shares come close
    to ``ratios`` (within about the size of a group).

    With ``stratify_target``, this is done separately for each stratum of
    groups, so that every split gets a similar mix: for a categorical target
    a group's stratum is its rarest class (the class present in the fewest
    groups), and for a continuous target the quartile of its mean value.

    :param ds: The dataset (or its folder).
    :param method: ``"spatial_block"`` (Default), ``"random"`` (groups of
                   neighbouring chips only) or ``"manual"`` (keep the splits
                   already in the index, e.g. set in QGIS, and only record
                   the groups and the method).
    :param block_size: Block size in metres (Default = ten times the median
                       chip size).
    :param block_crs: CRS of the blocks, projected and in metres (Default =
                      ``EPSG:6933``, equal area).
    :param ratios: Split name to share of the chips (Default =
                   ``{"train": 0.7, "validate": 0.15, "test": 0.15}``); the
                   shares are normalised to sum to 1.
    :param n_folds: Also assign the groups not in ``test`` to this many
                    cross-validation folds (``fold`` 0 to ``n_folds - 1``).
    :param stratify_target: Target whose labels stratify the assignment.
    :param buffer: Distance in metres within which chips are grouped
                   (Default = 0: overlapping or touching chips).
    :param rnd_seed: Seed of the random order.
    :param overwrite: Re-assign chips that already have a split (Default =
                      ``False``: they keep their split and fold, and new
                      chips that join their group get the same).
    :return: One row per split: ``split``, ``n_chips``, ``n_groups``,
             ``share`` and ``target_share``.

    .. code:: python

        from rsgispy.ml.chips import assign_splits

        summary = assign_splits("my_chips", block_size=50000, stratify_target="mangrove",
                                rnd_seed=42)
        print(summary)
    """
    # pylint: disable=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
    ds = as_dataset(ds)
    ds.require_writable()
    if method not in _schema.SPLIT_METHODS:
        raise rsgispy.RSGISPyException(
            f"Unknown split method '{method}' (methods: {', '.join(_schema.SPLIT_METHODS)})."
        )
    if not np.isfinite(float(buffer)) or float(buffer) < 0:
        raise rsgispy.RSGISPyException("buffer must be zero or more.")
    block_crs = check_native_crs(block_crs or _schema.DEFAULT_BLOCK_CRS)
    if method == "manual" and (ratios is not None or n_folds is not None or stratify_target is not None):
        raise rsgispy.RSGISPyException(
            "method='manual' keeps the splits in the index: ratios, n_folds and stratify_target "
            "are not used."
        )
    if n_folds is not None and int(n_folds) < 2:
        raise rsgispy.RSGISPyException("n_folds must be at least 2.")
    if stratify_target is not None:
        ds.target_spec(stratify_target)
    chips = _active_chips(ds)
    if chips.empty:
        raise rsgispy.RSGISPyException("The dataset has no active chips.")
    if method == "spatial_block":
        if block_size is None:
            boxes = chips[_BOX_COLS].to_numpy(dtype=float)
            sizes = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            block_size = float(DEFAULT_BLOCK_CHIPS * np.median(sizes))
        if not np.isfinite(float(block_size)) or float(block_size) <= 0:
            raise rsgispy.RSGISPyException("block_size must be greater than zero.")
        block_size = float(block_size)
    else:
        block_size = None
    roots, group_ids = _groups(chips, method, float(buffer), block_crs, block_size)
    chip_ids = chips["chip_id"].astype(str).to_numpy()
    groups = sorted(int(r) for r in np.unique(roots))
    sizes = Counter(int(r) for r in roots)
    old_split = [s if _is_set(s) and s in _schema.SPLITS else None for s in chips["split"]]
    old_fold = [int(f) if _is_set(f) else None for f in chips["fold"]]

    if method == "manual":
        _, n_mixed = _fixed_bins(pd.Series(old_split, dtype=object), roots, groups, _schema.SPLITS)
        if n_mixed:
            warnings.warn(f"{n_mixed} group(s) of neighbouring chips have chips in different splits: "
                          "see check_split_leakage.", stacklevel=2)
        _write_assignment(ds, chip_ids, old_split, old_fold, group_ids)
        spec = SplitSpec("manual", block_crs=block_crs, buffer=float(buffer))
        ds.spec = ds.spec.replace(split=spec)
        ds.save_spec()
        return _summary(old_split, roots, None)

    ratios = _check_ratios(ratios)
    strata = (_group_strata(ds, stratify_target, chip_ids, roots) if stratify_target
              else {g: "all" for g in groups})
    rng = np.random.default_rng(rnd_seed)
    fixed: Dict[int, Any] = {}
    if not overwrite:
        fixed, n_mixed = _fixed_bins(pd.Series(old_split, dtype=object), roots, groups, _schema.SPLITS)
        if n_mixed:
            warnings.warn(f"{n_mixed} group(s) have chips already in different splits; they keep them "
                          "(see check_split_leakage, or use overwrite=True).", stacklevel=2)
    group_split = _greedy(groups, sizes, strata, fixed, ratios, rng)
    new_split = [
        old_split[pos] if (not overwrite and old_split[pos] is not None) else group_split[int(root)]
        for pos, root in enumerate(roots)
    ]
    new_fold: List[Optional[int]] = [None if overwrite else f for f in old_fold]
    if n_folds is not None:
        fold_groups = [g for g in groups if group_split[g] != "test"]
        fold_fixed: Dict[int, Any] = {}
        if not overwrite:
            fold_fixed, _ = _fixed_bins(pd.Series(old_fold, dtype=object), roots, fold_groups,
                                        list(range(int(n_folds))))
            fold_fixed = {g: f for g, f in fold_fixed.items() if 0 <= int(f) < int(n_folds)}
        group_fold = _greedy(fold_groups, sizes, strata, fold_fixed,
                             {k: 1.0 for k in range(int(n_folds))}, rng)
        for pos, root in enumerate(roots):
            if new_split[pos] != "test" and new_fold[pos] is None and int(root) in group_fold:
                new_fold[pos] = int(group_fold[int(root)])
    _write_assignment(ds, chip_ids, new_split, new_fold, group_ids)
    spec = SplitSpec(method, block_size=block_size, block_crs=block_crs, ratios=ratios,
                     n_folds=None if n_folds is None else int(n_folds),
                     stratify_target=stratify_target, buffer=float(buffer), rnd_seed=rnd_seed)
    ds.spec = ds.spec.replace(split=spec)
    ds.save_spec()
    return _summary(new_split, roots, ratios)


def split_leakage(ds: ChipDataset, buffer: float = 0.0) -> pd.DataFrame:
    """The rows of :func:`check_split_leakage` (for a dataset handle)."""
    # pylint: disable=too-many-locals
    cols = ["chip_id_a", "chip_id_b", "split_a", "split_b", "reason", "distance", "group_id"]
    chips = _active_chips(ds)
    chips = chips[chips["split"].isin(list(_schema.SPLITS))].reset_index(drop=True)
    rows: List[Dict[str, Any]] = []
    i, j, dist, overlap = neighbour_pairs(chips, buffer)
    ids = chips["chip_id"].astype(str).to_numpy()
    splits = chips["split"].to_numpy()
    for a_pos, b_pos, d_val, ovl in zip(i, j, dist, overlap, strict=True):
        if splits[a_pos] == splits[b_pos]:
            continue
        reason = "overlap" if ovl else ("touch" if d_val == 0.0 else "near")
        rows.append({"chip_id_a": ids[a_pos], "chip_id_b": ids[b_pos], "split_a": splits[a_pos],
                     "split_b": splits[b_pos], "reason": reason, "distance": float(d_val),
                     "group_id": None})
    grouped = chips[chips["group_id"].map(_is_set).to_numpy(dtype=bool)]
    for grp, members in grouped.groupby("group_id", sort=True):
        found = [s for s in _schema.SPLITS if (members["split"] == s).any()]
        if len(found) < 2:
            continue
        first = members.sort_values("chip_id").drop_duplicates("split").set_index("split")["chip_id"]
        main = found[0]
        for other in found[1:]:
            rows.append({"chip_id_a": first[main], "chip_id_b": first[other], "split_a": main,
                         "split_b": other, "reason": "group", "distance": np.nan,
                         "group_id": str(grp)})
    return pd.DataFrame(rows, columns=cols)


def check_split_leakage(ds: Union[ChipDataset, PathLike], *, buffer: float = 0.0) -> pd.DataFrame:
    """
    Find active chips in different splits that overlap, touch, lie within
    ``buffer`` metres of each other or share a ``group_id``. An empty table
    means the splits do not leak.

    :param ds: The dataset (or its folder).
    :param buffer: Distance in metres (Default = 0: overlapping or touching
                   chips only).
    :return: One row per problem: ``chip_id_a``, ``chip_id_b``, ``split_a``,
             ``split_b``, ``reason`` (``overlap``, ``touch``, ``near`` or
             ``group``), ``distance`` (metres; empty for ``group``) and
             ``group_id`` (for ``group``: one row per group and pair of
             splits, naming the first chip of each).

    .. code:: python

        from rsgispy.ml.chips import check_split_leakage

        leaks = check_split_leakage("my_chips", buffer=500)
        print(leaks)
    """
    ds = as_dataset(ds)
    if not np.isfinite(float(buffer)) or float(buffer) < 0:
        raise rsgispy.RSGISPyException("buffer must be zero or more.")
    return split_leakage(ds, float(buffer))
