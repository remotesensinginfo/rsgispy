"""
Internal helpers for external-DataFrame feature-space KNN region filling
(:func:`~rsgispy.imagecalc.fill.calc_fill_regions_external_knn`) and paired
pixel sampling (:func:`~rsgispy.imagecalc.fill.sample_knn_external_pixels`).
"""

from contextlib import ExitStack
import math
import os
import secrets
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
import warnings

import numpy as np
import pandas as pd
from rasterio.windows import Window

import rsgispy
from rsgispy._tilegraph._sample import pixel_keys
from rsgispy.imagecalc.stats import (
    _build_histogram_edges,
    _validate_histogram_options,
)
from rsgispy.imageprocess import (
    NodeMeta,
    OnlineStatsAccumulator,
    TileContext,
    TileNode,
    TileTensor,
    build_valid_cube_mask,
    build_valid_mask,
    cast_result_block,
    compute_spatial_intersection,
    ensure_file_exists,
    iter_dataset_windows,
    normalise_creation_options,
    open_multi_image_datasets,
    open_output_dataset,
    pop_stats_on_close,
    resolve_out_dtype,
    resolve_out_nodata,
    round_clamp_to_dtype,
    validate_band_index,
    validate_crs_and_res,
)
from rsgispy.imageutils.checks import do_gdal_layers_have_same_proj
from rsgispy.imageutils.metadata import get_band_names
from rsgispy.tools.files import ensure_parent_dir
from rsgispy.tools.tables import read_dataframe_table, write_dataframe_table

_VALID_SUMMARY_TYPES = (
    rsgispy.SUMTYPE_MODE,
    rsgispy.SUMTYPE_MEDIAN,
    rsgispy.SUMTYPE_MAX,
    rsgispy.SUMTYPE_MIN,
    rsgispy.SUMTYPE_MEAN,
    rsgispy.SUMTYPE_SUM,
    rsgispy.SUMTYPE_RANGE,
)

_VALID_SAMPLE_METHODS = ("histogram", "random", "systematic", "grid", "all")
_VALID_HIST_WEIGHTINGS = ("equal", "proportional")


def _normalise_col_names(
    cols: Union[str, Sequence[str]],
    label: str,
) -> List[str]:
    """Validate and normalise a column name or sequence of unique names."""
    if isinstance(cols, bytes):
        raise rsgispy.RSGISPyException(f"{label} must be strings, not bytes.")
    if isinstance(cols, str):
        raw_cols: List[Any] = [cols]
    elif isinstance(cols, Sequence):
        raw_cols = list(cols)
    else:
        raise rsgispy.RSGISPyException(
            f"{label} must be a non-empty sequence of column names."
        )

    if not raw_cols:
        raise rsgispy.RSGISPyException(
            f"{label} must specify at least one column name."
        )

    out_cols: List[str] = []
    seen: set = set()
    for col in raw_cols:
        if not isinstance(col, str) or not col.strip():
            raise rsgispy.RSGISPyException(
                f"All entries in {label} must be non-empty strings."
            )
        if col in seen:
            raise rsgispy.RSGISPyException(
                f"Duplicate column name '{col}' in {label}."
            )
        seen.add(col)
        out_cols.append(col)
    return out_cols


def _resolve_band_list(
    bands: Optional[Sequence[int]],
    n_img_bands: int,
    img_path: str,
    label: str,
) -> List[int]:
    """Resolve optional 1-based band indices and validate uniqueness and bounds."""
    if bands is None:
        return list(range(1, n_img_bands + 1))
    if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
        raise rsgispy.RSGISPyException(
            f"{label} must be a sequence of 1-based integer band indices."
        )
    band_list = [int(b) for b in bands]
    if not band_list:
        raise rsgispy.RSGISPyException(
            f"{label} must contain at least one 1-based band index."
        )
    if len(set(band_list)) != len(band_list):
        raise rsgispy.RSGISPyException(
            f"{label} contains duplicate band indices: {band_list}."
        )
    for b_idx in band_list:
        validate_band_index(b_idx, n_img_bands, img_path)
    return band_list


def _load_ref_dataframe(
    ref_df: Union[pd.DataFrame, str, os.PathLike],
    fill_cols: Sequence[str],
    dist_cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load, validate, and extract finite ``(ref_dist, ref_fill)`` arrays."""
    if isinstance(ref_df, pd.DataFrame):
        df = ref_df
    elif isinstance(ref_df, (str, os.PathLike)):
        df = read_dataframe_table(ref_df)
    else:
        raise rsgispy.RSGISPyException(
            "ref_df must be a pandas.DataFrame or path to a supported table file."
        )

    needed = list(dict.fromkeys([*fill_cols, *dist_cols]))
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise rsgispy.RSGISPyException(
            f"Reference DataFrame is missing required column(s): {missing}."
        )

    try:
        ref_dist = df[list(dist_cols)].to_numpy(dtype=np.float64)
        ref_fill = df[list(fill_cols)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise rsgispy.RSGISPyException(
            f"Reference DataFrame columns must be numeric: {err}"
        ) from err

    if ref_dist.shape[0] == 0:
        raise rsgispy.RSGISPyException("Reference DataFrame contains no rows.")

    valid_rows = np.all(np.isfinite(ref_dist), axis=1) & np.all(
        np.isfinite(ref_fill), axis=1
    )
    n_dropped = int(ref_dist.shape[0] - np.count_nonzero(valid_rows))
    if n_dropped > 0:
        warnings.warn(
            f"Dropped {n_dropped} reference row(s) containing non-finite values.",
            UserWarning,
            stacklevel=3,
        )
        ref_dist = ref_dist[valid_rows]
        ref_fill = ref_fill[valid_rows]

    if ref_dist.shape[0] == 0:
        raise rsgispy.RSGISPyException(
            "No valid reference rows remain in ref_df after removing non-finite values."
        )
    return ref_dist, ref_fill


def _compute_distance_weights(dists: np.ndarray) -> np.ndarray:
    """Compute normalised inverse-distance weights ``(N, K)`` handling zeros safely."""
    weights = np.empty_like(dists, dtype=np.float64)
    zero_mask = dists <= 1e-12
    has_zero = np.any(zero_mask, axis=1)
    if np.any(has_zero):
        z_rows = zero_mask[has_zero].astype(np.float64)
        weights[has_zero] = z_rows / np.sum(z_rows, axis=1, keepdims=True)
    no_zero = ~has_zero
    if np.any(no_zero):
        inv = 1.0 / dists[no_zero]
        weights[no_zero] = inv / np.sum(inv, axis=1, keepdims=True)
    return weights


def _summarise_neighbours_multiband(
    nbr_vals: np.ndarray,
    summary: int,
    dists: Optional[np.ndarray],
    scipy_stats_mod: Any,
) -> np.ndarray:
    """
    Summarise a 3D neighbour array ``(N, K, F)`` across axis 1 into ``(N, F)``.
    """
    n_q, k_eff, n_f = nbr_vals.shape
    if k_eff == 1:
        return nbr_vals[:, 0, :].copy()

    if dists is not None:
        weights = _compute_distance_weights(dists)
        if summary == rsgispy.SUMTYPE_MEAN:
            return np.sum(nbr_vals * weights[:, :, None], axis=1)
        if summary == rsgispy.SUMTYPE_MODE:
            out = np.empty((n_q, n_f), dtype=np.float64)
            row_idx = np.arange(n_q)
            for f_idx in range(n_f):
                vals_f = nbr_vals[:, :, f_idx]
                eq = vals_f[:, :, None] == vals_f[:, None, :]
                score = np.sum(eq * weights[:, None, :], axis=2)
                best_k = np.argmax(score, axis=1)
                out[:, f_idx] = vals_f[row_idx, best_k]
            return out
        raise rsgispy.RSGISPyException(
            "distance_weighted=True is only supported with SUMTYPE_MEAN or SUMTYPE_MODE."
        )

    if summary == rsgispy.SUMTYPE_MEAN:
        return np.mean(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_MEDIAN:
        return np.median(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_MIN:
        return np.min(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_MAX:
        return np.max(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_SUM:
        return np.sum(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_RANGE:
        return np.max(nbr_vals, axis=1) - np.min(nbr_vals, axis=1)
    if summary == rsgispy.SUMTYPE_MODE:
        mode_res = scipy_stats_mod.mode(nbr_vals, axis=1, keepdims=True).mode
        return np.asarray(mode_res, dtype=np.float64)[:, 0, :]
    raise rsgispy.RSGISPyException("Summary method not recognised/available.")


def _resolve_output_band_descriptions(
    in_ds: Any,
    fill_bands: Sequence[int],
    fill_cols: Sequence[str],
) -> List[str]:
    """Preserve input band names and assign ``fill_cols`` where missing."""
    existing = [
        desc.strip() if desc is not None else "" for desc in in_ds.descriptions
    ]
    out_descs = list(existing)
    for b_idx, col_name in zip(fill_bands, fill_cols, strict=True):
        if not out_descs[b_idx - 1]:
            out_descs[b_idx - 1] = col_name
    return out_descs


def _resolve_per_band_nodata(
    ds: Any,
    bands: Sequence[int],
    explicit_nodata: Optional[float],
) -> List[Optional[float]]:
    """Return per-band nodata list for selected 1-based bands."""
    if explicit_nodata is not None:
        return [float(explicit_nodata)] * len(bands)
    nds: List[Optional[float]] = []
    for b_idx in bands:
        nd = ds.nodatavals[b_idx - 1]
        nds.append(float(nd) if nd is not None else None)
    return nds


def _prepare_external_knn_model(
    ref_df: Union[pd.DataFrame, str, os.PathLike],
    fill_cols: Sequence[str],
    dist_cols: Sequence[str],
    k: int,
    summary: int,
    distance_weighted: bool,
    normalise_dist: bool,
    scipy_mod: Any,
) -> Tuple[Any, np.ndarray, int, Optional[np.ndarray], Optional[np.ndarray], List[str], List[str]]:
    """Validate KNN options, load reference DataFrame, and build KD-tree state."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if int(k) < 1:
        raise rsgispy.RSGISPyException("k must be >= 1.")
    if summary not in _VALID_SUMMARY_TYPES:
        raise rsgispy.RSGISPyException("Summary method not recognised/available.")
    if distance_weighted and summary not in (
        rsgispy.SUMTYPE_MEAN,
        rsgispy.SUMTYPE_MODE,
    ):
        raise rsgispy.RSGISPyException(
            "distance_weighted=True is only supported with SUMTYPE_MEAN or SUMTYPE_MODE."
        )

    fill_col_list = _normalise_col_names(fill_cols, "fill_cols")
    dist_col_list = _normalise_col_names(dist_cols, "dist_cols")

    ref_dist, ref_fill = _load_ref_dataframe(ref_df, fill_col_list, dist_col_list)
    k_eff = min(int(k), int(ref_dist.shape[0]))
    if int(k) > int(ref_dist.shape[0]):
        warnings.warn(
            f"Requested k={k} exceeds valid reference sample count "
            f"({ref_dist.shape[0]}); using k={k_eff}.",
            UserWarning,
            stacklevel=4,
        )

    feat_mean: Optional[np.ndarray] = None
    feat_std: Optional[np.ndarray] = None
    if normalise_dist:
        feat_mean = np.mean(ref_dist, axis=0)
        raw_std = np.std(ref_dist, axis=0)
        feat_std = np.where(raw_std > 0.0, raw_std, 1.0)
        ref_dist_tree = (ref_dist - feat_mean) / feat_std
    else:
        ref_dist_tree = ref_dist

    kd_tree = scipy_mod.spatial.cKDTree(ref_dist_tree)
    return (
        kd_tree,
        ref_fill,
        k_eff,
        feat_mean,
        feat_std,
        fill_col_list,
        dist_col_list,
    )


def _fill_external_knn_block(
    in_raw: np.ndarray,
    val_block: Optional[np.ndarray],
    reg_arr: Optional[np.ndarray],
    *,
    fill_band_list: Sequence[int],
    dist_band_list: Optional[Sequence[int]],
    kd_tree: Any,
    ref_fill: np.ndarray,
    k_eff: int,
    feat_mean: Optional[np.ndarray],
    feat_std: Optional[np.ndarray],
    summary: int,
    distance_weighted: bool,
    scipy_stats_mod: Any,
    fill_mask_fn: Any,
    fill_region_val: Union[int, float],
    eff_in_nds: Sequence[Optional[float]],
    eff_val_nds: Sequence[Optional[float]],
    out_np_dtype: np.dtype,
    eff_out_nd: Optional[Union[int, float]],
) -> np.ndarray:
    """Fill target pixels for one 3D raster block ``(C_in, H, W)``."""
    # pylint: disable=too-many-arguments,too-many-locals
    n_bands, win_h, win_w = int(in_raw.shape[0]), int(in_raw.shape[1]), int(in_raw.shape[2])

    if reg_arr is not None:
        target_mask = fill_mask_fn(reg_arr, fill_region_val)
    else:
        target_sub = in_raw[[b - 1 for b in fill_band_list]].astype(
            np.float64, copy=False
        )
        target_mask = ~build_valid_cube_mask(
            target_sub, no_data_val=eff_in_nds, axis=0
        )

    pred_vals: Optional[np.ndarray] = None
    query_mask: Optional[np.ndarray] = None
    missing_feat_mask: Optional[np.ndarray] = None

    if np.any(target_mask):
        if val_block is None:
            raise rsgispy.RSGISPyException("Predictor block must not be None.")
        if dist_band_list is not None:
            feat_cube = val_block[[b - 1 for b in dist_band_list]].astype(
                np.float64, copy=False
            )
        else:
            feat_cube = val_block.astype(np.float64, copy=False)

        val_valid = build_valid_cube_mask(
            feat_cube, no_data_val=eff_val_nds, axis=0
        )
        query_mask = target_mask & val_valid
        missing_feat_mask = target_mask & (~val_valid)

        if np.any(query_mask):
            query_feats = feat_cube[:, query_mask].T
            if feat_mean is not None and feat_std is not None:
                query_feats = (query_feats - feat_mean) / feat_std
            dists, idxs = kd_tree.query(query_feats, k=k_eff)
            if k_eff == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            nbr_vals = ref_fill[idxs]
            pred_vals = _summarise_neighbours_multiband(
                nbr_vals=nbr_vals,
                summary=summary,
                dists=dists if distance_weighted else None,
                scipy_stats_mod=scipy_stats_mod,
            )

    fill_band_to_col = {b_idx: pos for pos, b_idx in enumerate(fill_band_list)}
    nd_arg = float(eff_out_nd) if eff_out_nd is not None else None
    missing_fill_val: Union[int, float]
    if eff_out_nd is not None:
        missing_fill_val = eff_out_nd
    elif np.issubdtype(out_np_dtype, np.floating):
        missing_fill_val = float("nan")
    else:
        missing_fill_val = 0

    out_cube = np.empty((n_bands, win_h, win_w), dtype=out_np_dtype)
    for b_idx in range(1, n_bands + 1):
        raw_band = in_raw[b_idx - 1]
        if raw_band.dtype == out_np_dtype:
            out_band = raw_band.copy()
        else:
            out_band = cast_result_block(
                raw_band,
                win_h,
                win_w,
                out_np_dtype,
                nodata=nd_arg,
            )

        col_pos = fill_band_to_col.get(b_idx)
        if col_pos is not None:
            if (
                query_mask is not None
                and pred_vals is not None
                and np.any(query_mask)
            ):
                out_band[query_mask] = round_clamp_to_dtype(
                    pred_vals[:, col_pos],
                    out_np_dtype,
                    nodata=nd_arg,
                )
            if missing_feat_mask is not None and np.any(missing_feat_mask):
                out_band[missing_feat_mask] = missing_fill_val

        out_cube[b_idx - 1] = out_band

    return out_cube


def _run_calc_fill_regions_external_knn(
    input_img: Union[str, os.PathLike],
    in_values_img: Union[str, os.PathLike],
    output_img: Union[str, os.PathLike],
    ref_df: Union[pd.DataFrame, str, os.PathLike],
    fill_cols: Sequence[str],
    dist_cols: Sequence[str],
    in_fill_regions_img: Optional[Union[str, os.PathLike]],
    fill_region_val: Union[int, float],
    fill_bands: Optional[Sequence[int]],
    dist_bands: Optional[Sequence[int]],
    k: int,
    summary: int,
    distance_weighted: bool,
    normalise_dist: bool,
    in_no_data: Optional[float],
    values_no_data: Optional[float],
    gdalformat: str,
    datatype: Optional[int],
    no_data_val: Optional[float],
    calc_stats: bool,
    use_pbar: bool,
    creation_opts: Optional[Mapping[str, Any]],
    scipy_mod: Any,
    fill_mask_fn: Any,
) -> None:
    """Implementation of :func:`~rsgispy.imagecalc.fill.calc_fill_regions_external_knn`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    (
        kd_tree,
        ref_fill,
        k_eff,
        feat_mean,
        feat_std,
        fill_col_list,
        dist_col_list,
    ) = _prepare_external_knn_model(
        ref_df=ref_df,
        fill_cols=fill_cols,
        dist_cols=dist_cols,
        k=k,
        summary=summary,
        distance_weighted=distance_weighted,
        normalise_dist=normalise_dist,
        scipy_mod=scipy_mod,
    )

    in_path = os.fspath(input_img)
    val_path = os.fspath(in_values_img)
    out_path = os.fspath(output_img)
    reg_path = (
        os.fspath(in_fill_regions_img) if in_fill_regions_img is not None else None
    )

    ensure_file_exists(in_path, label="Input image")
    ensure_file_exists(val_path, label="Values image")
    if reg_path is not None:
        ensure_file_exists(reg_path, label="Fill regions image")

    if not do_gdal_layers_have_same_proj(in_path, val_path):
        raise rsgispy.RSGISPyException(
            "The input image and values image do not have the same projection."
        )
    if reg_path is not None and not do_gdal_layers_have_same_proj(in_path, reg_path):
        raise rsgispy.RSGISPyException(
            "The input image and fill regions image do not have the same projection."
        )

    norm_opts = normalise_creation_options(creation_opts)

    open_paths = [in_path, val_path]
    if reg_path is not None and reg_path not in open_paths:
        open_paths.append(reg_path)

    with ExitStack() as stack:
        datasets, _ = open_multi_image_datasets(stack, open_paths)
        in_ds = datasets[in_path]
        val_ds = datasets[val_path]
        reg_ds = datasets[reg_path] if reg_path is not None else None

        validate_crs_and_res(datasets, first_ds=in_ds)
        grid = compute_spatial_intersection(datasets)

        fill_band_list = _resolve_band_list(
            fill_bands, in_ds.count, in_path, "fill_bands"
        )
        dist_band_list = _resolve_band_list(
            dist_bands, val_ds.count, val_path, "dist_bands"
        )

        if len(fill_band_list) != len(fill_col_list):
            raise rsgispy.RSGISPyException(
                f"Number of fill_cols ({len(fill_col_list)}) must match "
                f"number of target fill bands ({len(fill_band_list)})."
            )
        if len(dist_band_list) != len(dist_col_list):
            raise rsgispy.RSGISPyException(
                f"Number of dist_cols ({len(dist_col_list)}) must match "
                f"number of predictor dist bands ({len(dist_band_list)})."
            )

        eff_in_nds = _resolve_per_band_nodata(in_ds, fill_band_list, in_no_data)
        eff_val_nds = _resolve_per_band_nodata(val_ds, dist_band_list, values_no_data)

        if reg_ds is None and all(nd is None for nd in eff_in_nds):
            in_ref_dtype = np.dtype(in_ds.dtypes[fill_band_list[0] - 1])
            if not np.issubdtype(in_ref_dtype, np.floating):
                raise rsgispy.RSGISPyException(
                    "in_no_data (or input_img nodata metadata) is required when "
                    "in_fill_regions_img is None for integer inputs."
                )

        _, out_rio_dtype, out_np_dtype = resolve_out_dtype(
            datatype, ref_np_dtype=in_ds.dtypes[0]
        )
        fallback_nd = eff_in_nds[0]
        resolved_nd = resolve_out_nodata(
            out_np_dtype,
            out_no_data_val=no_data_val,
            fallback_nodata=fallback_nd,
            allow_round_int=True,
            allow_nonfinite_float=True,
        )
        eff_out_nd: Union[int, float] = 0 if resolved_nd is None else resolved_nd
        if np.issubdtype(out_np_dtype, np.integer) and not math.isnan(
            float(eff_out_nd)
        ):
            eff_out_nd = int(eff_out_nd)

        out_descs = _resolve_output_band_descriptions(
            in_ds, fill_band_list, fill_col_list
        )
        dst = open_output_dataset(
            stack=stack,
            output_img=out_path,
            gdalformat=gdalformat,
            out_rio_dtype=out_rio_dtype,
            grid=grid,
            count=in_ds.count,
            creation_opts=norm_opts,
        )
        dst.nodata = eff_out_nd
        for b_idx, desc in enumerate(out_descs, start=1):
            if desc:
                dst.set_band_description(b_idx, desc)

        pop_stats_on_close(
            dst,
            calc_stats,
            no_data_val=float(eff_out_nd),
            use_pbar=use_pbar,
        )

        in_off_c, in_off_r = grid.offsets[in_path]
        val_off_c, val_off_r = grid.offsets[val_path]
        reg_off_c, reg_off_r = grid.offsets[reg_path] if reg_path is not None else (0, 0)
        all_in_bands = list(range(1, in_ds.count + 1))

        for out_win in iter_dataset_windows(
            grid.height, grid.width, use_pbar=use_pbar
        ):
            win_c = int(out_win.col_off)
            win_r = int(out_win.row_off)
            win_w = int(out_win.width)
            win_h = int(out_win.height)

            in_win = Window(in_off_c + win_c, in_off_r + win_r, win_w, win_h)
            in_raw = in_ds.read(all_in_bands, window=in_win)

            reg_arr: Optional[np.ndarray] = None
            if reg_ds is not None:
                reg_win = Window(
                    reg_off_c + win_c, reg_off_r + win_r, win_w, win_h
                )
                reg_arr = reg_ds.read(1, window=reg_win)
                target_check = fill_mask_fn(reg_arr, fill_region_val)
            else:
                target_sub = in_raw[[b - 1 for b in fill_band_list]].astype(
                    np.float64, copy=False
                )
                target_check = ~build_valid_cube_mask(
                    target_sub, no_data_val=eff_in_nds, axis=0
                )

            val_block: Optional[np.ndarray] = None
            if np.any(target_check):
                val_win = Window(
                    val_off_c + win_c, val_off_r + win_r, win_w, win_h
                )
                val_block = val_ds.read(
                    dist_band_list, window=val_win, out_dtype=np.float64
                )

            out_cube = _fill_external_knn_block(
                in_raw=in_raw,
                val_block=val_block,
                reg_arr=reg_arr,
                fill_band_list=fill_band_list,
                dist_band_list=None,
                kd_tree=kd_tree,
                ref_fill=ref_fill,
                k_eff=k_eff,
                feat_mean=feat_mean,
                feat_std=feat_std,
                summary=summary,
                distance_weighted=distance_weighted,
                scipy_stats_mod=scipy_mod.stats,
                fill_mask_fn=fill_mask_fn,
                fill_region_val=fill_region_val,
                eff_in_nds=eff_in_nds,
                eff_val_nds=eff_val_nds,
                out_np_dtype=out_np_dtype,
                eff_out_nd=eff_out_nd,
            )
            dst.write(out_cube, all_in_bands, window=out_win)


def _normalise_node_bands_arg(
    bands: Optional[Sequence[int]],
    cols: Sequence[str],
    label: str,
) -> Optional[List[int]]:
    """Pre-validate optional 1-based band indices passed to the node builder."""
    if bands is None:
        return None
    if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
        raise rsgispy.RSGISPyException(
            f"{label} must be a sequence of 1-based integer band indices."
        )
    band_list = [int(b) for b in bands]
    if not band_list:
        raise rsgispy.RSGISPyException(
            f"{label} must contain at least one 1-based band index."
        )
    if len(set(band_list)) != len(band_list):
        raise rsgispy.RSGISPyException(
            f"{label} contains duplicate band indices: {band_list}."
        )
    if any(b < 1 for b in band_list):
        raise rsgispy.RSGISPyException(
            f"All entries in {label} must be >= 1 (1-based band indices)."
        )
    if len(band_list) != len(cols):
        col_lbl = "fill_cols" if label == "fill_bands" else "dist_cols"
        raise rsgispy.RSGISPyException(
            f"Number of {col_lbl} ({len(cols)}) must match "
            f"number of {label} ({len(band_list)})."
        )
    return band_list


def _resolve_node_out_dtype(out_dtype: Any) -> Optional[np.dtype]:
    """Resolve an optional NumPy dtype, dtype string, or ``rsgispy.TYPE_*``."""
    if out_dtype is None:
        return None
    if isinstance(out_dtype, int) and not isinstance(out_dtype, bool):
        return np.dtype(rsgispy.get_numpy_datatype(out_dtype))
    return np.dtype(out_dtype)


class _ExternalKnnFillNode(TileNode):
    """Tile-graph node backing :func:`~rsgispy.imagecalc.fill.calc_fill_regions_external_knn_node`."""

    # pylint: disable=too-many-instance-attributes

    def __init__(
        self,
        source: TileNode,
        values_source: TileNode,
        fill_regions_source: Optional[TileNode],
        *,
        kd_tree: Any,
        ref_fill: np.ndarray,
        k_eff: int,
        feat_mean: Optional[np.ndarray],
        feat_std: Optional[np.ndarray],
        fill_cols: List[str],
        dist_cols: List[str],
        fill_bands: Optional[List[int]],
        dist_bands: Optional[List[int]],
        fill_region_val: Union[int, float],
        summary: int,
        distance_weighted: bool,
        in_no_data: Optional[float],
        values_no_data: Optional[float],
        out_dtype: Optional[np.dtype],
        no_data_val: Optional[float],
        scipy_stats_mod: Any,
        fill_mask_fn: Any,
        name: Optional[str] = None,
    ) -> None:
        inputs: List[TileNode] = [source, values_source]
        if fill_regions_source is not None:
            inputs.append(fill_regions_source)
        super().__init__(
            inputs=inputs,
            name=name or "calc_fill_regions_external_knn",
        )
        self.has_regions = fill_regions_source is not None
        self.kd_tree = kd_tree
        self.ref_fill = ref_fill
        self.k_eff = k_eff
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.fill_cols = fill_cols
        self.dist_cols = dist_cols
        self.fill_bands = fill_bands
        self.dist_bands = dist_bands
        self.fill_region_val = fill_region_val
        self.summary = summary
        self.distance_weighted = bool(distance_weighted)
        self.in_no_data = in_no_data
        self.values_no_data = values_no_data
        self.explicit_out_dtype = out_dtype
        self.explicit_no_data_val = no_data_val
        self.scipy_stats_mod = scipy_stats_mod
        self.fill_mask_fn = fill_mask_fn

        self._resolved_in_nd: Optional[float] = in_no_data
        self._resolved_val_nd: Optional[float] = values_no_data
        self._resolved_out_dtype: np.dtype = (
            out_dtype if out_dtype is not None else np.dtype(np.float64)
        )
        self._resolved_out_nd: Optional[Union[int, float]] = no_data_val

    def infer_meta(self, inputs: Sequence[NodeMeta]) -> NodeMeta:
        in_meta = inputs[0]
        val_meta = inputs[1]
        reg_meta = inputs[2] if self.has_regions else None

        if reg_meta is not None and reg_meta.n_bands is not None and reg_meta.n_bands < 1:
            raise rsgispy.RSGISPyException(
                "fill_regions_source must have at least 1 band."
            )

        if in_meta.n_bands is not None:
            if self.fill_bands is not None:
                for b_idx in self.fill_bands:
                    validate_band_index(b_idx, in_meta.n_bands, "source")
                fill_band_list = self.fill_bands
            else:
                fill_band_list = list(range(1, in_meta.n_bands + 1))
                if len(fill_band_list) != len(self.fill_cols):
                    raise rsgispy.RSGISPyException(
                        f"Number of fill_cols ({len(self.fill_cols)}) must match "
                        f"number of target fill bands ({len(fill_band_list)})."
                    )
        else:
            fill_band_list = self.fill_bands or list(range(1, len(self.fill_cols) + 1))

        if val_meta.n_bands is not None:
            if self.dist_bands is not None:
                for b_idx in self.dist_bands:
                    validate_band_index(b_idx, val_meta.n_bands, "values_source")
            elif val_meta.n_bands != len(self.dist_cols):
                raise rsgispy.RSGISPyException(
                    f"Number of dist_cols ({len(self.dist_cols)}) must match "
                    f"number of predictor dist bands ({val_meta.n_bands})."
                )

        eff_in_nd = (
            float(self.in_no_data)
            if self.in_no_data is not None
            else in_meta.nodata
        )
        eff_val_nd = (
            float(self.values_no_data)
            if self.values_no_data is not None
            else val_meta.nodata
        )

        if (
            not self.has_regions
            and eff_in_nd is None
            and in_meta.dtype is not None
            and not np.issubdtype(in_meta.dtype, np.floating)
        ):
            raise rsgispy.RSGISPyException(
                "in_no_data (or source nodata metadata) is required when "
                "fill_regions_source is None for integer inputs."
            )

        eff_out_dtype = (
            self.explicit_out_dtype
            if self.explicit_out_dtype is not None
            else (in_meta.dtype if in_meta.dtype is not None else np.dtype(np.float64))
        )
        eff_out_nd = resolve_out_nodata(
            eff_out_dtype,
            out_no_data_val=self.explicit_no_data_val,
            fallback_nodata=eff_in_nd,
            allow_round_int=True,
            allow_nonfinite_float=True,
        )
        if (
            eff_out_nd is not None
            and np.issubdtype(eff_out_dtype, np.integer)
            and not math.isnan(float(eff_out_nd))
        ):
            eff_out_nd = int(eff_out_nd)

        self._resolved_in_nd = eff_in_nd
        self._resolved_val_nd = eff_val_nd
        self._resolved_out_dtype = eff_out_dtype
        self._resolved_out_nd = eff_out_nd

        out_names: Optional[Tuple[str, ...]] = None
        if in_meta.band_names is not None:
            names_list = list(in_meta.band_names)
            for b_idx, col_name in zip(fill_band_list, self.fill_cols, strict=True):
                existing = (
                    names_list[b_idx - 1].strip() if names_list[b_idx - 1] else ""
                )
                if not existing or existing == f"Band {b_idx}":
                    names_list[b_idx - 1] = col_name
            out_names = tuple(names_list)
        elif in_meta.n_bands is not None and len(fill_band_list) == in_meta.n_bands:
            col_by_band = dict(zip(fill_band_list, self.fill_cols, strict=True))
            out_names = tuple(col_by_band[b] for b in range(1, in_meta.n_bands + 1))

        return NodeMeta(
            n_bands=in_meta.n_bands,
            band_names=out_names,
            dtype=eff_out_dtype,
            nodata=float(eff_out_nd) if eff_out_nd is not None else None,
        )

    def evaluate(
        self,
        inputs: Sequence[TileTensor],
        halo_y: int,
        halo_x: int,
        ctx: TileContext,
        state: Any = None,
    ) -> TileTensor:
        del ctx, state
        aligned_in = inputs[0].crop(halo_y, halo_x)
        aligned_val = inputs[1].crop(halo_y, halo_x)
        reg_arr: Optional[np.ndarray] = None
        if self.has_regions:
            reg_arr = inputs[2].crop(halo_y, halo_x).data[0]

        in_raw = aligned_in.data
        val_raw = aligned_val.data
        n_in_bands = int(in_raw.shape[0])
        n_val_bands = int(val_raw.shape[0])

        if self.fill_bands is not None:
            for b_idx in self.fill_bands:
                validate_band_index(b_idx, n_in_bands, "source")
            fill_band_list = self.fill_bands
        else:
            fill_band_list = list(range(1, n_in_bands + 1))
            if len(fill_band_list) != len(self.fill_cols):
                raise rsgispy.RSGISPyException(
                    f"Number of fill_cols ({len(self.fill_cols)}) must match "
                    f"number of target fill bands ({len(fill_band_list)})."
                )

        if self.dist_bands is not None:
            for b_idx in self.dist_bands:
                validate_band_index(b_idx, n_val_bands, "values_source")
            dist_band_list = self.dist_bands
        else:
            dist_band_list = list(range(1, n_val_bands + 1))
            if len(dist_band_list) != len(self.dist_cols):
                raise rsgispy.RSGISPyException(
                    f"Number of dist_cols ({len(self.dist_cols)}) must match "
                    f"number of predictor dist bands ({len(dist_band_list)})."
                )

        eff_in_nds = [self._resolved_in_nd] * len(fill_band_list)
        eff_val_nds = [self._resolved_val_nd] * len(dist_band_list)

        out_cube = _fill_external_knn_block(
            in_raw=in_raw,
            val_block=val_raw,
            reg_arr=reg_arr,
            fill_band_list=fill_band_list,
            dist_band_list=dist_band_list,
            kd_tree=self.kd_tree,
            ref_fill=self.ref_fill,
            k_eff=self.k_eff,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            summary=self.summary,
            distance_weighted=self.distance_weighted,
            scipy_stats_mod=self.scipy_stats_mod,
            fill_mask_fn=self.fill_mask_fn,
            fill_region_val=self.fill_region_val,
            eff_in_nds=eff_in_nds,
            eff_val_nds=eff_val_nds,
            out_np_dtype=self._resolved_out_dtype,
            eff_out_nd=self._resolved_out_nd,
        )
        return aligned_in.with_data(out_cube)

    def describe_params(self) -> str:
        return (
            f"fill_cols={self.fill_cols} dist_cols={self.dist_cols} "
            f"k={self.k_eff}"
        )


def _build_calc_fill_regions_external_knn_node(
    source: TileNode,
    values_source: TileNode,
    ref_df: Union[pd.DataFrame, str, os.PathLike],
    fill_cols: Sequence[str],
    dist_cols: Sequence[str],
    fill_regions_source: Optional[TileNode],
    fill_region_val: Union[int, float],
    fill_bands: Optional[Sequence[int]],
    dist_bands: Optional[Sequence[int]],
    k: int,
    summary: int,
    distance_weighted: bool,
    normalise_dist: bool,
    in_no_data: Optional[float],
    values_no_data: Optional[float],
    out_dtype: Optional[Any],
    no_data_val: Optional[float],
    name: Optional[str],
    scipy_mod: Any,
    fill_mask_fn: Any,
) -> TileNode:
    """Validate inputs and construct :class:`_ExternalKnnFillNode`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    if not isinstance(source, TileNode):
        raise rsgispy.RSGISPyException(
            "source must be a TileNode instance."
        )
    if not isinstance(values_source, TileNode):
        raise rsgispy.RSGISPyException(
            "values_source must be a TileNode instance."
        )
    if fill_regions_source is not None and not isinstance(
        fill_regions_source, TileNode
    ):
        raise rsgispy.RSGISPyException(
            "fill_regions_source must be a TileNode instance or None."
        )

    (
        kd_tree,
        ref_fill,
        k_eff,
        feat_mean,
        feat_std,
        fill_col_list,
        dist_col_list,
    ) = _prepare_external_knn_model(
        ref_df=ref_df,
        fill_cols=fill_cols,
        dist_cols=dist_cols,
        k=k,
        summary=summary,
        distance_weighted=distance_weighted,
        normalise_dist=normalise_dist,
        scipy_mod=scipy_mod,
    )
    fill_band_list = _normalise_node_bands_arg(
        fill_bands, fill_col_list, "fill_bands"
    )
    dist_band_list = _normalise_node_bands_arg(
        dist_bands, dist_col_list, "dist_bands"
    )
    resolved_dtype = _resolve_node_out_dtype(out_dtype)

    return _ExternalKnnFillNode(
        source=source,
        values_source=values_source,
        fill_regions_source=fill_regions_source,
        kd_tree=kd_tree,
        ref_fill=ref_fill,
        k_eff=k_eff,
        feat_mean=feat_mean,
        feat_std=feat_std,
        fill_cols=fill_col_list,
        dist_cols=dist_col_list,
        fill_bands=fill_band_list,
        dist_bands=dist_band_list,
        fill_region_val=fill_region_val,
        summary=summary,
        distance_weighted=distance_weighted,
        in_no_data=in_no_data,
        values_no_data=values_no_data,
        out_dtype=resolved_dtype,
        no_data_val=no_data_val,
        scipy_stats_mod=scipy_mod.stats,
        fill_mask_fn=fill_mask_fn,
        name=name,
    )


def _resolve_auto_col_names(
    img_path: str,
    bands: Sequence[int],
    explicit_cols: Optional[Sequence[str]],
    prefix: str,
    label: str,
) -> Tuple[List[str], bool]:
    """Return validated column names and whether they were auto-generated."""
    if explicit_cols is not None:
        names = _normalise_col_names(explicit_cols, label)
        if len(names) != len(bands):
            raise rsgispy.RSGISPyException(
                f"Number of {label} ({len(names)}) must match number of "
                f"selected bands ({len(bands)})."
            )
        return names, False

    raw_names = get_band_names(img_path)
    out_names: List[str] = []
    used: set = set()
    for b_idx in bands:
        raw = raw_names[b_idx - 1].strip() if b_idx - 1 < len(raw_names) else ""
        cand = raw if raw else f"{prefix}_b{b_idx}"
        if cand in used:
            cand = f"{prefix}_b{b_idx}_{cand}"
        used.add(cand)
        out_names.append(cand)
    return out_names, True


def _reconcile_column_names(
    fill_cols: List[str],
    fill_auto: bool,
    dist_cols: List[str],
    dist_auto: bool,
    include_xy: bool,
) -> Tuple[List[str], List[str]]:
    """Ensure ``fill_cols``, ``dist_cols``, and optional ``('x', 'y')`` are disjoint."""
    reserved = {"x", "y"} if include_xy else set()

    if any(c in reserved for c in fill_cols):
        if fill_auto:
            fill_cols = [
                f"fill_{c}" if c in reserved else c for c in fill_cols
            ]
        else:
            raise rsgispy.RSGISPyException(
                "fill_cols cannot contain 'x' or 'y' when include_xy=True."
            )

    if any(c in reserved for c in dist_cols):
        if dist_auto:
            dist_cols = [
                f"dist_{c}" if c in reserved else c for c in dist_cols
            ]
        else:
            raise rsgispy.RSGISPyException(
                "dist_cols cannot contain 'x' or 'y' when include_xy=True."
            )

    overlap = set(fill_cols) & set(dist_cols)
    if overlap:
        if dist_auto:
            taken = set(fill_cols) | reserved
            resolved_dist: List[str] = []
            for idx, col in enumerate(dist_cols, start=1):
                cand = f"dist_{col}" if col in taken else col
                while cand in taken:
                    cand = f"dist_{idx}_{col}"
                taken.add(cand)
                resolved_dist.append(cand)
            dist_cols = resolved_dist
        elif fill_auto:
            taken = set(dist_cols) | reserved
            resolved_fill: List[str] = []
            for idx, col in enumerate(fill_cols, start=1):
                cand = f"fill_{col}" if col in taken else col
                while cand in taken:
                    cand = f"fill_{idx}_{col}"
                taken.add(cand)
                resolved_fill.append(cand)
            fill_cols = resolved_fill
        else:
            raise rsgispy.RSGISPyException(
                f"fill_cols and dist_cols share overlapping column name(s): "
                f"{sorted(overlap)}."
            )
    return fill_cols, dist_cols


def _resolve_hist_band_idx(
    hist_band: Optional[Union[int, str]],
    fill_bands: Sequence[int],
    fill_cols: Sequence[str],
    fill_ds_count: int,
    fill_path: str,
) -> int:
    """Resolve the 1-based band index of ``in_fill_img`` used for histogram binning."""
    if hist_band is None:
        return int(fill_bands[0])
    if isinstance(hist_band, str):
        if hist_band not in fill_cols:
            raise rsgispy.RSGISPyException(
                f"hist_band '{hist_band}' not found in fill_cols {list(fill_cols)}."
            )
        return int(fill_bands[list(fill_cols).index(hist_band)])
    if isinstance(hist_band, (int, np.integer)) and not isinstance(hist_band, bool):
        b_idx = int(hist_band)
        validate_band_index(b_idx, fill_ds_count, fill_path)
        return b_idx
    raise rsgispy.RSGISPyException(
        "hist_band must be a 1-based band index or column name from fill_cols."
    )


def _compute_bin_quotas(
    counts: np.ndarray,
    n_samples: int,
    samples_per_bin: Optional[int],
    hist_weighting: str,
) -> np.ndarray:
    """Compute per-bin sample quotas from empirical bin counts."""
    n_bins = int(counts.size)
    quotas = np.zeros(n_bins, dtype=np.int64)
    nonempty = np.flatnonzero(counts > 0)
    if nonempty.size == 0:
        return quotas

    if samples_per_bin is not None:
        spb = int(samples_per_bin)
        quotas[nonempty] = np.minimum(counts[nonempty], spb)
        return quotas

    target_total = min(int(n_samples), int(np.sum(counts)))
    if target_total <= 0:
        return quotas

    if hist_weighting == "equal":
        remaining = target_total
        while remaining > 0:
            active = np.flatnonzero(quotas < counts)
            if active.size == 0:
                break
            if remaining >= active.size:
                step = remaining // int(active.size)
                add = np.minimum(step, counts[active] - quotas[active])
                quotas[active] += add
                remaining -= int(np.sum(add))
            else:
                pick_pos = np.linspace(
                    0, active.size - 1, num=remaining, dtype=np.intp
                )
                # np.linspace endpoints could duplicate only if remaining > active.size
                quotas[active[pick_pos]] += 1
                remaining = 0
        return quotas

    # proportional
    total_valid = int(np.sum(counts))
    raw = counts.astype(np.float64) * (float(target_total) / float(total_valid))
    if target_total >= nonempty.size:
        quotas[nonempty] = 1
        rem_budget = target_total - int(nonempty.size)
        if rem_budget > 0:
            avail = counts - quotas
            extra_raw = np.maximum(0.0, raw - quotas)
            sum_extra = float(np.sum(extra_raw))
            if sum_extra > 0.0:
                scaled = extra_raw * (float(rem_budget) / sum_extra)
                add = np.minimum(np.floor(scaled).astype(np.int64), avail)
                quotas += add
                leftover = rem_budget - int(np.sum(add))
                if leftover > 0:
                    order = np.argsort(-(scaled - add), kind="stable")
                    for idx in order:
                        if leftover <= 0:
                            break
                        if quotas[idx] < counts[idx]:
                            quotas[idx] += 1
                            leftover -= 1
    else:
        add = np.minimum(np.floor(raw).astype(np.int64), counts)
        quotas = add
        leftover = target_total - int(np.sum(quotas))
        if leftover > 0:
            order = np.argsort(-(raw - quotas), kind="stable")
            for idx in order:
                if leftover <= 0:
                    break
                if quotas[idx] < counts[idx]:
                    quotas[idx] += 1
                    leftover -= 1
    return quotas


class _ReservoirBucket:
    """Bounded-capacity deterministic key reservoir for streaming selection."""

    def __init__(self, limit: Optional[int], n_cols: int) -> None:
        self.limit = limit
        self.n_cols = n_cols
        self._parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def add(self, keys: np.ndarray, gidx: np.ndarray, rows: np.ndarray) -> None:
        """Append candidate rows and trim to ``limit`` smallest keys."""
        if keys.size == 0:
            return
        self._parts.append((keys, gidx, rows))
        if self.limit is not None:
            k_all, g_all, r_all = self.merged()
            if k_all.size > self.limit:
                keep = np.argpartition(k_all, self.limit - 1)[: self.limit]
                self._parts = [(k_all[keep], g_all[keep], r_all[keep])]
            else:
                self._parts = [(k_all, g_all, r_all)]

    def merged(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return concatenated ``(keys, global_pixel_indices, rows_matrix)``."""
        if not self._parts:
            return (
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.int64),
                np.empty((0, self.n_cols), dtype=np.float64),
            )
        if len(self._parts) == 1:
            return self._parts[0]
        return (
            np.concatenate([p[0] for p in self._parts]),
            np.concatenate([p[1] for p in self._parts]),
            np.concatenate([p[2] for p in self._parts], axis=0),
        )


def _read_valid_block_rows(
    *,
    fill_ds: Any,
    val_ds: Any,
    msk_ds: Optional[Any],
    fill_bands: Sequence[int],
    dist_bands: Sequence[int],
    eff_fill_nds: Sequence[Optional[float]],
    eff_val_nds: Sequence[Optional[float]],
    img_msk_val: int,
    base_cf: int,
    base_rf: int,
    base_cv: int,
    base_rv: int,
    base_cm: int,
    base_rm: int,
    out_win: Window,
    extra_hist_band: Optional[int],
    extra_hist_nd: Optional[float],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    """
    Read a window over the spatial intersection and return mutually valid
    row masks, flattened fill/dist matrices, coordinates, and optional extra
    histogram band values.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    wc = int(out_win.col_off)
    wr = int(out_win.row_off)
    ww = int(out_win.width)
    wh = int(out_win.height)

    fill_win = Window(base_cf + wc, base_rf + wr, ww, wh)
    val_win = Window(base_cv + wc, base_rv + wr, ww, wh)

    fill_cube = fill_ds.read(fill_bands, window=fill_win, out_dtype=np.float64)
    val_cube = val_ds.read(dist_bands, window=val_win, out_dtype=np.float64)

    msk_arr: Optional[np.ndarray] = None
    if msk_ds is not None:
        msk_win = Window(base_cm + wc, base_rm + wr, ww, wh)
        msk_arr = msk_ds.read(1, window=msk_win)

    valid = build_valid_cube_mask(
        fill_cube,
        no_data_val=eff_fill_nds,
        msk_arr=msk_arr,
        valid_msk_val=img_msk_val if msk_arr is not None else None,
        axis=0,
    ) & build_valid_cube_mask(val_cube, no_data_val=eff_val_nds, axis=0)

    extra_arr: Optional[np.ndarray] = None
    if extra_hist_band is not None:
        extra_arr = fill_ds.read(
            extra_hist_band, window=fill_win, out_dtype=np.float64
        )
        valid &= build_valid_mask(extra_arr, no_data_val=extra_hist_nd)

    loc_r, loc_c = np.nonzero(valid)
    abs_r = loc_r.astype(np.int64) + wr
    abs_c = loc_c.astype(np.int64) + wc
    if loc_r.size == 0:
        empty_m = np.empty(
            (0, len(fill_bands) + len(dist_bands)), dtype=np.float64
        )
        empty_h = (
            np.empty(0, dtype=np.float64) if extra_arr is not None else None
        )
        return empty_m, abs_r, abs_c, empty_h, fill_cube, val_cube

    mat = np.concatenate(
        [fill_cube[:, loc_r, loc_c].T, val_cube[:, loc_r, loc_c].T],
        axis=1,
    )
    extra_vals = extra_arr[loc_r, loc_c] if extra_arr is not None else None
    return mat, abs_r, abs_c, extra_vals, fill_cube, val_cube


def _run_sample_knn_external_pixels(
    in_fill_img: Union[str, os.PathLike],
    in_values_img: Union[str, os.PathLike],
    fill_bands: Optional[Sequence[int]],
    dist_bands: Optional[Sequence[int]],
    fill_cols: Optional[Sequence[str]],
    dist_cols: Optional[Sequence[str]],
    sample_method: str,
    n_samples: int,
    samples_per_bin: Optional[int],
    pxl_n_sample: int,
    grid_step: Optional[Union[int, Tuple[int, int]]],
    hist_band: Optional[Union[int, str]],
    hist_weighting: str,
    n_bins: Optional[int],
    bin_size: Optional[float],
    integer_bins: bool,
    val_range: Optional[Tuple[float, float]],
    in_msk_img: Optional[Union[str, os.PathLike]],
    img_msk_val: int,
    fill_no_data: Optional[float],
    values_no_data: Optional[float],
    include_xy: bool,
    rnd_seed: Optional[int],
    out_file: Optional[Union[str, os.PathLike]],
    out_format: Optional[str],
    use_pbar: bool,
) -> pd.DataFrame:
    """Implementation of :func:`~rsgispy.imagecalc.fill.sample_knn_external_pixels`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    method = str(sample_method).strip().lower()
    if method not in _VALID_SAMPLE_METHODS:
        raise rsgispy.RSGISPyException(
            f"Unsupported sample_method '{sample_method}'. "
            f"Expected one of {_VALID_SAMPLE_METHODS}."
        )
    weighting = str(hist_weighting).strip().lower()
    if weighting not in _VALID_HIST_WEIGHTINGS:
        raise rsgispy.RSGISPyException(
            f"Unsupported hist_weighting '{hist_weighting}'. "
            f"Expected one of {_VALID_HIST_WEIGHTINGS}."
        )

    if method in ("random", "histogram") and samples_per_bin is None:
        if int(n_samples) < 1:
            raise rsgispy.RSGISPyException("n_samples must be >= 1.")
    if samples_per_bin is not None and int(samples_per_bin) < 1:
        raise rsgispy.RSGISPyException("samples_per_bin must be >= 1.")
    if method == "systematic" and int(pxl_n_sample) < 1:
        raise rsgispy.RSGISPyException("pxl_n_sample must be >= 1.")

    norm_range = _validate_histogram_options(
        n_bins=n_bins,
        bin_size=bin_size,
        integer_bins=integer_bins,
        val_range=val_range,
    )

    fill_path = os.fspath(in_fill_img)
    val_path = os.fspath(in_values_img)
    msk_path = os.fspath(in_msk_img) if in_msk_img is not None else None

    ensure_file_exists(fill_path, label="Fill target image")
    ensure_file_exists(val_path, label="Values predictor image")
    if msk_path is not None:
        ensure_file_exists(msk_path, label="Mask image")

    if not do_gdal_layers_have_same_proj(fill_path, val_path):
        raise rsgispy.RSGISPyException(
            "in_fill_img and in_values_img do not have the same projection."
        )
    if msk_path is not None and not do_gdal_layers_have_same_proj(
        fill_path, msk_path
    ):
        raise rsgispy.RSGISPyException(
            "in_fill_img and in_msk_img do not have the same projection."
        )

    open_paths = [fill_path, val_path]
    if msk_path is not None and msk_path not in open_paths:
        open_paths.append(msk_path)

    eff_seed = (
        secrets.randbits(64) if rnd_seed is None else int(rnd_seed)
    )

    with ExitStack() as stack:
        datasets, _ = open_multi_image_datasets(stack, open_paths)
        fill_ds = datasets[fill_path]
        val_ds = datasets[val_path]
        msk_ds = datasets[msk_path] if msk_path is not None else None

        validate_crs_and_res(datasets, first_ds=fill_ds)
        grid = compute_spatial_intersection(datasets)

        fill_band_list = _resolve_band_list(
            fill_bands, fill_ds.count, fill_path, "fill_bands"
        )
        dist_band_list = _resolve_band_list(
            dist_bands, val_ds.count, val_path, "dist_bands"
        )

        f_cols, f_auto = _resolve_auto_col_names(
            fill_path, fill_band_list, fill_cols, "fill", "fill_cols"
        )
        d_cols, d_auto = _resolve_auto_col_names(
            val_path, dist_band_list, dist_cols, "dist", "dist_cols"
        )
        f_cols, d_cols = _reconcile_column_names(
            f_cols, f_auto, d_cols, d_auto, include_xy
        )

        eff_fill_nds = _resolve_per_band_nodata(
            fill_ds, fill_band_list, fill_no_data
        )
        eff_val_nds = _resolve_per_band_nodata(
            val_ds, dist_band_list, values_no_data
        )

        base_cf, base_rf = grid.offsets[fill_path]
        base_cv, base_rv = grid.offsets[val_path]
        base_cm, base_rm = (
            grid.offsets[msk_path] if msk_path is not None else (0, 0)
        )

        n_fill = len(fill_band_list)
        n_dist = len(dist_band_list)
        n_feat_cols = n_fill + n_dist
        n_data_cols = n_feat_cols + (2 if include_xy else 0)
        col_names = [*f_cols, *d_cols, *(["x", "y"] if include_xy else [])]
        transform = grid.transform
        grid_w = int(grid.width)

        def _append_xy(mat: np.ndarray, abs_r: np.ndarray, abs_c: np.ndarray) -> np.ndarray:
            if not include_xy:
                return mat
            cf = abs_c.astype(np.float64) + 0.5
            rf = abs_r.astype(np.float64) + 0.5
            xs = transform.c + cf * transform.a + rf * transform.b
            ys = transform.f + cf * transform.d + rf * transform.e
            return np.column_stack((mat, xs, ys))

        if method == "histogram":
            h_band = _resolve_hist_band_idx(
                hist_band, fill_band_list, f_cols, fill_ds.count, fill_path
            )
            in_fill_pos = (
                fill_band_list.index(h_band) if h_band in fill_band_list else None
            )
            extra_band = h_band if in_fill_pos is None else None
            extra_nd = (
                float(fill_no_data)
                if fill_no_data is not None
                else (
                    float(fill_ds.nodatavals[h_band - 1])
                    if fill_ds.nodatavals[h_band - 1] is not None
                    else None
                )
            )

            need_scan = (norm_range is None) or (
                n_bins is None and bin_size is None and not integer_bins
            )
            accum = OnlineStatsAccumulator(1)
            v_min = math.inf
            v_max = -math.inf

            if need_scan:
                for out_win in iter_dataset_windows(
                    grid.height, grid.width, use_pbar=use_pbar
                ):
                    mat, _, _, extra_vals, _, _ = _read_valid_block_rows(
                        fill_ds=fill_ds,
                        val_ds=val_ds,
                        msk_ds=msk_ds,
                        fill_bands=fill_band_list,
                        dist_bands=dist_band_list,
                        eff_fill_nds=eff_fill_nds,
                        eff_val_nds=eff_val_nds,
                        img_msk_val=img_msk_val,
                        base_cf=base_cf,
                        base_rf=base_rf,
                        base_cv=base_cv,
                        base_rv=base_rv,
                        base_cm=base_cm,
                        base_rm=base_rm,
                        out_win=out_win,
                        extra_hist_band=extra_band,
                        extra_hist_nd=extra_nd,
                    )
                    if mat.shape[0] == 0:
                        continue
                    h_vals = (
                        mat[:, in_fill_pos]
                        if in_fill_pos is not None
                        else extra_vals
                    )
                    assert h_vals is not None
                    if norm_range is not None:
                        h_vals = h_vals[
                            (h_vals >= norm_range[0]) & (h_vals <= norm_range[1])
                        ]
                    if h_vals.size == 0:
                        continue
                    if integer_bins and not np.all(h_vals == np.floor(h_vals)):
                        raise rsgispy.RSGISPyException(
                            "Target histogram band contains non-integer values; "
                            "integer_bins=True requires integer values."
                        )
                    accum.update_band(0, h_vals)

                if int(accum.counts[0]) == 0:
                    raise rsgispy.RSGISPyException(
                        "No mutually valid pixels found matching histogram criteria."
                    )

            n_valid = int(accum.counts[0])
            if n_valid > 0:
                v_min = float(accum.mins[0])
                v_max = float(accum.maxs[0])
            if norm_range is not None:
                v_min, v_max = norm_range
            std_val = float(accum.stds()[0]) if n_valid > 0 else 0.0

            bin_edges, int_vals = _build_histogram_edges(
                v_min=v_min,
                v_max=v_max,
                n_valid=n_valid,
                std_val=std_val,
                n_bins=n_bins,
                bin_size=bin_size,
                integer_bins=integer_bins,
            )
            out_n_bins = int(bin_edges.size - 1)
            counts = np.zeros(out_n_bins, dtype=np.int64)

            # Pass 1b: count bin populations with exact edge assignment
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, _, _, extra_vals, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=extra_band,
                    extra_hist_nd=extra_nd,
                )
                if mat.shape[0] == 0:
                    continue
                h_vals = (
                    mat[:, in_fill_pos] if in_fill_pos is not None else extra_vals
                )
                assert h_vals is not None
                if int_vals is not None and not np.all(
                    h_vals == np.floor(h_vals)
                ):
                    raise rsgispy.RSGISPyException(
                        "Target histogram band contains non-integer values; "
                        "integer_bins=True requires integer values."
                    )
                in_rng = (h_vals >= bin_edges[0]) & (h_vals <= bin_edges[-1])
                if not np.any(in_rng):
                    continue
                b_idx = (
                    np.searchsorted(bin_edges, h_vals[in_rng], side="right") - 1
                )
                b_idx = np.clip(b_idx, 0, out_n_bins - 1)
                counts += np.bincount(
                    b_idx.astype(np.intp, copy=False), minlength=out_n_bins
                )

            if int(np.sum(counts)) == 0:
                raise rsgispy.RSGISPyException(
                    "No mutually valid pixels found within histogram range."
                )

            quotas = _compute_bin_quotas(
                counts=counts,
                n_samples=n_samples,
                samples_per_bin=samples_per_bin,
                hist_weighting=weighting,
            )
            buckets: Dict[int, _ReservoirBucket] = {
                b_id: _ReservoirBucket(int(quotas[b_id]), n_data_cols)
                for b_id in np.flatnonzero(quotas > 0).tolist()
            }

            # Pass 2: deterministic streaming per-bin reservoir selection
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, abs_r, abs_c, extra_vals, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=extra_band,
                    extra_hist_nd=extra_nd,
                )
                if mat.shape[0] == 0:
                    continue
                h_vals = (
                    mat[:, in_fill_pos] if in_fill_pos is not None else extra_vals
                )
                assert h_vals is not None
                in_rng = (h_vals >= bin_edges[0]) & (h_vals <= bin_edges[-1])
                if not np.any(in_rng):
                    continue
                mat = _append_xy(mat[in_rng], abs_r[in_rng], abs_c[in_rng])
                gidx = abs_r[in_rng] * grid_w + abs_c[in_rng]
                keys = pixel_keys(gidx, eff_seed)
                b_idx = (
                    np.searchsorted(bin_edges, h_vals[in_rng], side="right") - 1
                )
                b_idx = np.clip(b_idx, 0, out_n_bins - 1)
                for b_id, bucket in buckets.items():
                    hit = b_idx == b_id
                    if np.any(hit):
                        bucket.add(keys[hit], gidx[hit], mat[hit])

            all_gidx: List[np.ndarray] = []
            all_rows: List[np.ndarray] = []
            for bucket in buckets.values():
                _, g_b, r_b = bucket.merged()
                if g_b.size > 0:
                    all_gidx.append(g_b)
                    all_rows.append(r_b)
            if not all_rows:
                raise rsgispy.RSGISPyException("No pixels sampled from image.")
            gidx_cat = np.concatenate(all_gidx)
            rows_cat = np.concatenate(all_rows, axis=0)
            order = np.argsort(gidx_cat, kind="stable")
            out_mat = rows_cat[order]

        elif method == "random":
            reservoir = _ReservoirBucket(int(n_samples), n_data_cols)
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, abs_r, abs_c, _, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=None,
                    extra_hist_nd=None,
                )
                if mat.shape[0] == 0:
                    continue
                mat = _append_xy(mat, abs_r, abs_c)
                gidx = abs_r * grid_w + abs_c
                keys = pixel_keys(gidx, eff_seed)
                reservoir.add(keys, gidx, mat)

            _, gidx_cat, rows_cat = reservoir.merged()
            if rows_cat.shape[0] == 0:
                raise rsgispy.RSGISPyException(
                    "No mutually valid pixels found for random sampling."
                )
            order = np.argsort(gidx_cat, kind="stable")
            out_mat = rows_cat[order]

        elif method == "systematic":
            stride = int(pxl_n_sample)
            offset = 0
            chunks: List[np.ndarray] = []
            g_chunks: List[np.ndarray] = []
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, abs_r, abs_c, _, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=None,
                    extra_hist_nd=None,
                )
                n_v = mat.shape[0]
                if n_v == 0:
                    continue
                start_idx = (-offset) % stride
                if start_idx < n_v:
                    sel_mat = _append_xy(
                        mat[start_idx::stride],
                        abs_r[start_idx::stride],
                        abs_c[start_idx::stride],
                    )
                    chunks.append(sel_mat)
                    g_chunks.append(
                        abs_r[start_idx::stride] * grid_w
                        + abs_c[start_idx::stride]
                    )
                offset = (offset + n_v) % stride
            if not chunks:
                raise rsgispy.RSGISPyException(
                    "No mutually valid pixels found for systematic sampling."
                )
            gidx_cat = np.concatenate(g_chunks)
            rows_cat = np.concatenate(chunks, axis=0)
            out_mat = rows_cat[np.argsort(gidx_cat, kind="stable")]

        elif method == "grid":
            if grid_step is None:
                auto_step = max(
                    1,
                    int(
                        math.floor(
                            math.sqrt(
                                float(grid.height * grid.width)
                                / float(max(1, int(n_samples)))
                            )
                        )
                    ),
                )
                step_x, step_y = auto_step, auto_step
            elif isinstance(grid_step, (int, np.integer)) and not isinstance(
                grid_step, bool
            ):
                step_x = step_y = int(grid_step)
            elif (
                isinstance(grid_step, Sequence)
                and not isinstance(grid_step, (str, bytes))
                and len(grid_step) == 2
            ):
                step_x, step_y = int(grid_step[0]), int(grid_step[1])
            else:
                raise rsgispy.RSGISPyException(
                    "grid_step must be an integer >= 1 or a (step_x, step_y) tuple."
                )
            if step_x < 1 or step_y < 1:
                raise rsgispy.RSGISPyException("grid_step values must be >= 1.")

            chunks = []
            g_chunks = []
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, abs_r, abs_c, _, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=None,
                    extra_hist_nd=None,
                )
                if mat.shape[0] == 0:
                    continue
                on_grid = ((abs_r % step_y) == 0) & ((abs_c % step_x) == 0)
                if np.any(on_grid):
                    chunks.append(
                        _append_xy(mat[on_grid], abs_r[on_grid], abs_c[on_grid])
                    )
                    g_chunks.append(abs_r[on_grid] * grid_w + abs_c[on_grid])
            if not chunks:
                raise rsgispy.RSGISPyException(
                    "No mutually valid pixels found on sampling grid."
                )
            gidx_cat = np.concatenate(g_chunks)
            rows_cat = np.concatenate(chunks, axis=0)
            out_mat = rows_cat[np.argsort(gidx_cat, kind="stable")]

        else:  # "all"
            chunks = []
            g_chunks = []
            for out_win in iter_dataset_windows(
                grid.height, grid.width, use_pbar=use_pbar
            ):
                mat, abs_r, abs_c, _, _, _ = _read_valid_block_rows(
                    fill_ds=fill_ds,
                    val_ds=val_ds,
                    msk_ds=msk_ds,
                    fill_bands=fill_band_list,
                    dist_bands=dist_band_list,
                    eff_fill_nds=eff_fill_nds,
                    eff_val_nds=eff_val_nds,
                    img_msk_val=img_msk_val,
                    base_cf=base_cf,
                    base_rf=base_rf,
                    base_cv=base_cv,
                    base_rv=base_rv,
                    base_cm=base_cm,
                    base_rm=base_rm,
                    out_win=out_win,
                    extra_hist_band=None,
                    extra_hist_nd=None,
                )
                if mat.shape[0] == 0:
                    continue
                chunks.append(_append_xy(mat, abs_r, abs_c))
                g_chunks.append(abs_r * grid_w + abs_c)
            if not chunks:
                raise rsgispy.RSGISPyException(
                    "No mutually valid pixels found to sample."
                )
            gidx_cat = np.concatenate(g_chunks)
            rows_cat = np.concatenate(chunks, axis=0)
            out_mat = rows_cat[np.argsort(gidx_cat, kind="stable")]

    df = pd.DataFrame(out_mat, columns=col_names)
    if out_file is not None:
        out_str = os.fspath(out_file)
        ensure_parent_dir(out_str)
        write_dataframe_table(df, out_str, out_format=out_format)
    return df
