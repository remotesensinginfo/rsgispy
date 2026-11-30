"""
Shared internal plotting, response-curve, SHAP explanation, BorutaShap, and
SALib Sobol sensitivity helpers reused across :mod:`rsgispy.classification`,
:mod:`rsgispy.regression`, and :mod:`rsgispy.modelling`.
"""

import ast
import inspect
import math
import os
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import rsgispy
from rsgispy.tools._sklearn import (
    check_sklearn_available,
    clone_sklearn_estimator,
    sklearn,
)
from rsgispy.tools.files import ensure_parent_dir
from rsgispy.tools.plotting import (
    CATEGORICAL_COLOURS,
    DIVERGING_CMAP,
    OKABE_ITO_COLOURS,
    PLOT_DPI,
    get_fig_ax,
    plot_feature_importance_bars,
    rsgispy_plot_style,
    save_plot,
    use_plot_style,
)

try:
    import scipy.stats  # pylint: disable=import-error

    HAVE_SCIPY = True
except ImportError:
    scipy = None  # type: ignore[assignment]  # pylint: disable=invalid-name
    HAVE_SCIPY = False

try:
    import shap  # pylint: disable=import-error

    HAVE_SHAP = True
except ImportError:
    shap = None  # type: ignore[assignment]
    HAVE_SHAP = False

try:
    import SALib.analyze.sobol  # pylint: disable=import-error
    import SALib.sample.sobol  # pylint: disable=import-error

    HAVE_SALIB = True
except ImportError:
    SALib = None  # type: ignore[assignment]  # pylint: disable=invalid-name
    HAVE_SALIB = False

__all__ = [
    "HAVE_SALIB",
    "HAVE_SCIPY",
    "HAVE_SHAP",
    "extract_native_feature_importances",
    "finalise_plot",
    "plot_class_feature_distributions",
    "plot_correlation_heatmap",
    "plot_feature_importance_bars",
    "plot_jackknife_bars",
    "run_boruta_shap_selection",
    "run_salib_sobol_sensitivity",
    "run_shap_explainer",
    "run_variable_response_curves",
]


def _new_third_party_fig() -> Any:
    """
    Create a new, current figure for a third-party plotting function (SHAP)
    that draws on ``plt.gcf()``. Without it the plot draws on whichever
    figure is open, such as one an rsgispy plot function returned, and SHAP's
    own ``tight_layout`` call fails on a constrained-layout figure with a
    colour bar. The figure has no layout engine, as SHAP expects.
    """
    with plt.rc_context({"figure.constrained_layout.use": False}):
        return plt.figure()


def finalise_plot(
    fig: Any,
    out_file: Optional[Union[str, os.PathLike]] = None,
    dpi: int = PLOT_DPI,
) -> None:
    """
    Save ``fig`` to ``out_file`` (when given) and close it. Used for figures
    a function creates and does not return (e.g. the plots of a compute
    function, or one plot per feature), so they do not stay in memory when
    iterating over many models or covariates.
    """
    try:
        if out_file is not None:
            save_plot(fig, out_file, out_dpi=dpi)
    finally:
        plt.close(fig)


@use_plot_style
def _plot_class_feature_distribution(
    data_df: pd.DataFrame,
    col_name: str,
    cls_col: str,
    box_plots: bool = False,
    ax: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Draw a violin or box plot of ``col_name`` grouped by ``cls_col``."""
    fig, ax = get_fig_ax(ax, figsize=(6, 4))
    groups = sorted(data_df[cls_col].dropna().unique().tolist(), key=str)
    series_list = [
        data_df.loc[data_df[cls_col] == g, col_name].dropna().to_numpy(dtype=float)
        for g in groups
    ]
    # Plot only the classes with values (violinplot fails on an empty group).
    keep = [i for i, vals in enumerate(series_list) if vals.size > 0]
    groups = [groups[i] for i in keep]
    series_list = [series_list[i] for i in keep]
    positions = list(range(1, len(groups) + 1))
    colours = [matplotlib.colormaps["tab10"](i % 10) for i in range(len(groups))]
    if series_list:
        if box_plots:
            bplot = ax.boxplot(
                series_list,
                positions=positions,
                patch_artist=True,
                medianprops={"color": "black"},
            )
            for patch, colour in zip(bplot["boxes"], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.8)
        else:
            vplot = ax.violinplot(
                series_list, positions=positions, showextrema=False
            )
            for body, colour in zip(vplot["bodies"], colours):
                body.set_facecolor(colour)
                body.set_edgecolor("black")
                body.set_alpha(0.8)
            # Inner box: interquartile range and median, as in seaborn.
            q1, med, q3 = zip(
                *(np.percentile(vals, [25, 50, 75]) for vals in series_list)
            )
            ax.vlines(positions, q1, q3, color="black", linewidth=4)
            ax.scatter(positions, med, color="white", s=12, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlabel(cls_col)
    ax.set_ylabel(col_name)
    return fig, ax


def plot_class_feature_distributions(
    data_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cls_col: str,
    out_dir: Union[str, os.PathLike] = "boxplots",
    box_plots: bool = False,
    use_pbar: bool = True,
) -> List[str]:
    """
    Create distribution comparison plots (violin or box plots) grouped by
    ``cls_col`` for every column in ``feature_cols``, writing one file per
    feature (``<feature>_comp_plot.png``) to ``out_dir`` and closing each
    figure. Returns the list of files written.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    out_dir_str = os.fspath(out_dir)
    os.makedirs(out_dir_str, exist_ok=True)
    out_files: List[str] = []
    pbar = rsgispy.get_tqdm()
    for col_name in pbar(list(feature_cols), disable=not use_pbar):
        out_path = os.path.join(out_dir_str, f"{col_name}_comp_plot.png")
        fig, _ = _plot_class_feature_distribution(
            data_df, col_name, cls_col, box_plots=box_plots
        )
        finalise_plot(fig, out_file=out_path)
        out_files.append(out_path)
    return out_files


@use_plot_style
def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    var_names: Optional[Sequence[str]] = None,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    ax: Optional[Any] = None,
    out_plot_file: Optional[Union[str, os.PathLike]] = None,
    out_dpi: int = PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot a lower-triangular correlation heatmap of ``corr_df``.

    :return: Tuple ``(fig, ax)``.
    """
    # pylint: disable=too-many-arguments
    names = list(var_names) if var_names is not None else [str(c) for c in corr_df.columns]
    n_vars = len(names)
    if figsize is None:
        side = min(14.0, max(4.0, 0.5 * n_vars + 2.0))
        figsize = (side + 1.0, side)
    # The lower triangle without the diagonal: rows 2..n against columns 1..n-1.
    corr_vals = np.asarray(corr_df, dtype=float)
    if n_vars > 1:
        corr_vals = corr_vals[1:, :-1]
        row_names, col_names = names[1:], names[:-1]
    else:
        row_names, col_names = names, names
    masked_vals = np.ma.array(corr_vals, mask=np.triu(np.ones_like(corr_vals, dtype=bool), k=1))
    fig, ax = get_fig_ax(ax, figsize=figsize)
    im = ax.imshow(masked_vals, cmap=DIVERGING_CMAP, vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Correlation")
    if n_vars <= 15:
        for r_i in range(masked_vals.shape[0]):
            for c_i in range(r_i + 1):
                val = corr_vals[r_i, c_i]
                ax.text(
                    c_i, r_i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(val) > 0.6 else "#262626",
                )
    ax.set_xticks(range(len(col_names)))
    ax.set_xticklabels(col_names, rotation=45, ha="right")
    ax.set_yticks(range(len(row_names)))
    ax.set_yticklabels(row_names)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if out_plot_file is not None:
        save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax


@use_plot_style
def plot_jackknife_bars(
    var_names: Sequence[str],
    leave_vals: Sequence[float],
    only_vals: Sequence[float],
    all_val: float,
    title: str,
    xlabel: str,
    *,
    ax: Optional[Any] = None,
    out_plot_file: Optional[Union[str, os.PathLike]] = None,
    out_dpi: int = PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot a horizontal jackknife comparison bar chart showing leave-one-out,
    single-variable-only, and all-variable baseline performance.

    :return: Tuple ``(fig, ax)``.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    n_vars = len(var_names)
    var_idx = np.arange(n_vars, dtype=float)
    plt_height = max(3.0, (0.55 * n_vars) + 1.8)
    all_var_names = list(var_names) + ["All"]

    fig, ax = get_fig_ax(ax, figsize=(8, plt_height))
    bar_h = 0.4
    ax.barh(var_idx + bar_h / 2, leave_vals, height=bar_h,
            color=CATEGORICAL_COLOURS[0], label="Without variable")
    ax.barh(var_idx - bar_h / 2, only_vals, height=bar_h,
            color=CATEGORICAL_COLOURS[3], label="Only variable")
    ax.barh([n_vars], [all_val], height=2 * bar_h,
            color=CATEGORICAL_COLOURS[1], label="All variables")
    ax.set_yticks(list(var_idx) + [n_vars], labels=all_var_names)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.72 / plt_height),
        ncol=3,
        frameon=False,
    )
    if out_plot_file is not None:
        save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax


def extract_native_feature_importances(
    fitted_est: Any,
    n_features: int,
) -> Optional[np.ndarray]:
    """
    Extract 1D feature importances from ``feature_importances_`` or ``coef_``,
    unwrapping ``best_estimator_``, ``Pipeline``, ``TransformedTargetRegressor``,
    and averaging across ``MultiOutputRegressor`` sub-estimators when present.
    """
    target_est = getattr(fitted_est, "best_estimator_", fitted_est)
    while True:
        if (
            hasattr(target_est, "steps")
            and isinstance(target_est.steps, (list, tuple))
            and target_est.steps
        ):
            target_est = target_est.steps[-1][1]
        elif hasattr(target_est, "regressor_"):
            target_est = target_est.regressor_
        else:
            break

    if hasattr(target_est, "feature_importances_"):
        imp = np.asarray(target_est.feature_importances_, dtype=np.float64).ravel()
        if imp.size == n_features:
            return imp
    if hasattr(target_est, "coef_"):
        coef = np.asarray(target_est.coef_, dtype=np.float64)
        if coef.ndim == 1 and coef.size == n_features:
            return np.abs(coef)
        if coef.ndim == 2 and coef.shape[1] == n_features:
            return np.mean(np.abs(coef), axis=0)
    if hasattr(target_est, "estimators_") and isinstance(
        target_est.estimators_, (list, tuple)
    ):
        sub_imps = [
            extract_native_feature_importances(sub_est, n_features)
            for sub_est in target_est.estimators_
        ]
        valid = [arr for arr in sub_imps if arr is not None]
        if valid:
            return np.mean(np.vstack(valid), axis=0)
    return None


def _compute_shap_mean_abs_df(
    raw_shap: Any,
    feature_names: Sequence[str],
    class_labels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Summarise mean absolute SHAP contributions per feature (and target/class)."""
    vals = np.asarray(getattr(raw_shap, "values", raw_shap), dtype=float)
    feat_list = list(feature_names)
    if vals.ndim == 2:
        mean_abs = np.mean(np.abs(vals), axis=0)
        out_df = pd.DataFrame(
            {"feature": feat_list, "mean_abs_shap": mean_abs}
        )
    elif vals.ndim == 3:
        mean_per_out = np.mean(np.abs(vals), axis=0)  # (n_features, n_outputs)
        n_outputs = mean_per_out.shape[1]
        if class_labels is not None and len(class_labels) == n_outputs:
            out_cols = [f"mean_abs_shap_{lbl}" for lbl in class_labels]
        else:
            out_cols = [f"mean_abs_shap_cls_{i}" for i in range(n_outputs)]
        data: Dict[str, Any] = {
            "feature": feat_list,
            "mean_abs_shap": np.mean(mean_per_out, axis=1),
        }
        for c_idx, col_name in enumerate(out_cols):
            data[col_name] = mean_per_out[:, c_idx]
        out_df = pd.DataFrame(data)
    else:
        raise rsgispy.RSGISPyException(
            f"Unexpected SHAP values shape {vals.shape}."
        )
    out_df = out_df.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    return out_df


def _subsample_shap_df(
    train_x: pd.DataFrame,
    subsample_n_smpls: Optional[int],
    rnd_seed: Optional[int],
) -> pd.DataFrame:
    """Subsample ``train_x`` for SHAP evaluation when ``subsample_n_smpls`` is set."""
    if subsample_n_smpls is not None and subsample_n_smpls > 10:
        sample_k = min(int(subsample_n_smpls), len(train_x))
        if rnd_seed is not None:
            return shap.sample(train_x, sample_k, random_state=int(rnd_seed))
        return shap.sample(train_x, sample_k)
    return train_x


_XGB_SHAP_PATCH_LOCK = threading.Lock()


def _is_xgb_model(est_obj: Any) -> bool:
    """Return True if ``est_obj`` is an XGBoost estimator or Booster."""
    return hasattr(est_obj, "get_booster") or type(est_obj).__name__ == "Booster"


def _parse_xgb_base_offset(raw_base_score: str, name_obj: str) -> Any:
    """
    Parse an XGBoost ``base_score`` JSON/UBJSON string (e.g. ``'[4.9E-1]'`` or
    a per-class vector) and apply the link transform expected by ``shap``.
    """
    parsed = ast.literal_eval(raw_base_score)
    if isinstance(parsed, (list, tuple, np.ndarray)):
        arr = np.asarray(parsed, dtype=float)
        base_score: Any = float(arr[0]) if arr.size == 1 else arr
    else:
        base_score = float(parsed)

    if name_obj in ("binary:logistic", "reg:logistic"):
        prob = np.asarray(base_score, dtype=float)
        offset = np.log(prob / (1.0 - prob))
        return float(offset) if offset.ndim == 0 else offset
    if name_obj in (
        "reg:gamma",
        "reg:tweedie",
        "count:poisson",
        "survival:cox",
        "survival:aft",
    ):
        offset = np.log(np.asarray(base_score, dtype=float))
        return float(offset) if offset.ndim == 0 else offset
    return base_score


def _create_tree_explainer(est_obj: Any, feature_names: Sequence[str]) -> Any:
    """
    Construct ``shap.TreeExplainer``, working around an incompatibility between
    ``shap < 0.50`` (the latest release on Python 3.10) and ``xgboost >= 3.1``
    where ``learner_model_param['base_score']`` is serialised as a bracketed
    string such as ``'[4.9E-1]'`` or ``'[0.1,0.2,-0.3]'`` and older ``shap``
    calls ``float(base_score)``.
    """
    var_list = list(feature_names)
    try:
        return shap.TreeExplainer(est_obj, feature_names=var_list)
    except ValueError as exc:
        if "could not convert string to float" not in str(exc) or not _is_xgb_model(
            est_obj
        ):
            raise

    import shap.explainers._tree as shap_tree  # pylint: disable=import-error,import-outside-toplevel

    orig_decode = getattr(shap_tree, "decode_ubjson_buffer", None)
    if orig_decode is None:
        raise ValueError(
            "Unable to parse XGBoost base_score in this version of shap."
        )

    captured: Dict[str, Any] = {}

    def _patched_decode(fd: Any) -> Any:
        jmodel = orig_decode(fd)
        try:
            learner = jmodel["learner"]
            lmp = learner["learner_model_param"]
            raw_bs = lmp.get("base_score")
            if isinstance(raw_bs, str) and raw_bs.lstrip().startswith("["):
                captured["raw_base_score"] = raw_bs
                captured["name_obj"] = learner.get("objective", {}).get("name", "")
                lmp["base_score"] = "0.5"
        except (KeyError, TypeError, AttributeError):
            pass
        return jmodel

    with _XGB_SHAP_PATCH_LOCK:
        shap_tree.decode_ubjson_buffer = _patched_decode
        try:
            explainer = shap.TreeExplainer(est_obj, feature_names=var_list)
        finally:
            shap_tree.decode_ubjson_buffer = orig_decode

    if "raw_base_score" in captured:
        true_offset = _parse_xgb_base_offset(
            captured["raw_base_score"], captured["name_obj"]
        )
        old_offset = np.asarray(
            explainer.model.base_offset, dtype=explainer.model.internal_dtype
        ).copy()
        new_offset = np.broadcast_to(
            np.asarray(true_offset, dtype=explainer.model.internal_dtype),
            old_offset.shape,
        ).copy()
        explainer.model.base_offset = new_offset
        if explainer.expected_value is not None:
            exp_val = (
                np.asarray(explainer.expected_value, dtype=float)
                - old_offset
                + new_offset
            )
            if exp_val.ndim == 0 or (exp_val.ndim == 1 and exp_val.size == 1):
                explainer.expected_value = float(np.ravel(exp_val)[0])
            else:
                explainer.expected_value = exp_val
    return explainer


class _MultiOutputTreeShapWrapper:
    """Explain each sub-estimator of MultiOutputRegressor using TreeExplainer."""

    def __init__(
        self,
        estimators: Sequence[Any],
        feature_names: Sequence[str],
    ) -> None:
        self._explainers = [
            _create_tree_explainer(sub_est, feature_names)
            for sub_est in estimators
        ]

    def __call__(self, eval_x: pd.DataFrame) -> Any:
        exps = [exp(eval_x) for exp in self._explainers]
        vals = np.stack([np.asarray(e.values, dtype=float) for e in exps], axis=2)
        base_vals = np.column_stack(
            [np.asarray(e.base_values, dtype=float).ravel() for e in exps]
        )
        return shap.Explanation(
            values=vals,
            base_values=base_vals,
            data=eval_x.to_numpy() if isinstance(eval_x, pd.DataFrame) else eval_x,
            feature_names=list(eval_x.columns)
            if isinstance(eval_x, pd.DataFrame)
            else None,
        )


def _is_tree_like_estimator(est_obj: Any) -> bool:
    """Return True if estimator or sub-estimators resemble tree models."""
    if (
        hasattr(est_obj, "estimators_")
        or hasattr(est_obj, "tree_")
        or hasattr(est_obj, "get_booster")
        or hasattr(est_obj, "booster_")
    ):
        return True
    return False


_LINEAR_PERTURBATIONS = ("interventional", "correlation_dependent")


def _check_linear_perturbation(linear_perturbation: str) -> None:
    """Raise if ``linear_perturbation`` is not a supported option."""
    if linear_perturbation not in _LINEAR_PERTURBATIONS:
        raise rsgispy.RSGISPyException(
            f"linear_perturbation must be one of {_LINEAR_PERTURBATIONS}, "
            f"got {linear_perturbation!r}."
        )


def _make_linear_explainer(
    est_obj: Any, eval_x: pd.DataFrame, linear_perturbation: str
) -> Any:
    """
    Create a ``shap.LinearExplainer`` with the masker matching
    ``linear_perturbation``: ``'interventional'`` uses
    ``shap.maskers.Independent`` (each variable's SHAP value is
    ``coef * (x - mean(x))``, so a variable with a zero coefficient gets zero
    SHAP values); ``'correlation_dependent'`` uses ``shap.maskers.Impute``,
    which shares effects between correlated variables.
    """
    _check_linear_perturbation(linear_perturbation)
    if linear_perturbation == "correlation_dependent":
        masker = shap.maskers.Impute(eval_x)
    else:
        masker = shap.maskers.Independent(eval_x, max_samples=len(eval_x))
    return shap.LinearExplainer(est_obj, masker)


def _is_linear_in_inputs(est_obj: Any, eval_x: Any, task: str) -> bool:
    """
    Return ``True`` if ``est_obj`` has a ``coef_`` with one coefficient per
    input variable and its margin (``decision_function`` for classifiers,
    ``predict`` for regressors) equals ``X @ coef_.T + intercept_`` on
    ``eval_x``. Models whose coefficients apply to derived features
    (e.g. ``MaxentClassifier``) return ``False``.
    """
    if not hasattr(est_obj, "coef_"):
        return False
    try:
        x_arr = np.asarray(eval_x, dtype=np.float64)
        coef = np.atleast_2d(np.asarray(est_obj.coef_, dtype=np.float64))
        if x_arr.ndim != 2 or coef.shape[-1] != x_arr.shape[1]:
            return False
        intercept = np.asarray(
            getattr(est_obj, "intercept_", 0.0), dtype=np.float64
        )
        lin_out = x_arr[: min(50, len(x_arr))] @ coef.T + intercept
        x_chk = eval_x[: min(50, len(x_arr))]
        if task == "regression" or not hasattr(est_obj, "decision_function"):
            mdl_out = np.asarray(est_obj.predict(x_chk), dtype=np.float64)
        else:
            mdl_out = np.asarray(
                est_obj.decision_function(x_chk), dtype=np.float64
            )
        lin_out = np.squeeze(lin_out)
        mdl_out = np.squeeze(mdl_out)
        if lin_out.shape != mdl_out.shape:
            return False
        return bool(np.allclose(lin_out, mdl_out, rtol=1e-6, atol=1e-8))
    except (TypeError, ValueError, AttributeError, IndexError):
        return False


def _build_shap_explainer(
    est_cls_obj: Any,
    eval_x: pd.DataFrame,
    feature_names: Sequence[str],
    use_tree_explainer: Optional[bool] = None,
    use_linear_explainer: bool = False,
    task: str = "classification",
    *,
    linear_perturbation: str = "interventional",
) -> Any:
    """
    Create a SHAP explainer (Tree, Linear, Kernel, or auto-detected).

    With ``use_tree_explainer=None`` a ``shap.LinearExplainer`` is only used
    when the estimator's output is linear in the input variables (checked
    numerically by :func:`_is_linear_in_inputs`); estimators whose ``coef_``
    applies to derived features (e.g. ``MaxentClassifier``) fall back to the
    model-agnostic ``shap.KernelExplainer``.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    _check_linear_perturbation(linear_perturbation)
    if use_tree_explainer is True and use_linear_explainer:
        raise rsgispy.RSGISPyException(
            "You can only use one explainer: use_tree_explainer and "
            "use_linear_explainer cannot both be True."
        )

    var_list = list(feature_names)
    is_multi_out_wrap = (
        type(est_cls_obj).__name__
        in ("MultiOutputRegressor", "MultiOutputClassifier")
        and hasattr(est_cls_obj, "estimators_")
    )

    if use_tree_explainer is True:
        if is_multi_out_wrap:
            return _MultiOutputTreeShapWrapper(est_cls_obj.estimators_, var_list)
        return _create_tree_explainer(est_cls_obj, var_list)
    if use_linear_explainer:
        return _make_linear_explainer(est_cls_obj, eval_x, linear_perturbation)
    if use_tree_explainer is None:
        shap_fallback_errs = (
            TypeError,
            ValueError,
            AttributeError,
            KeyError,
            NotImplementedError,
            RuntimeError,
        )
        if is_multi_out_wrap and est_cls_obj.estimators_ and _is_tree_like_estimator(
            est_cls_obj.estimators_[0]
        ):
            try:
                return _MultiOutputTreeShapWrapper(
                    est_cls_obj.estimators_, var_list
                )
            except shap_fallback_errs:
                pass
        if _is_tree_like_estimator(est_cls_obj):
            try:
                return _create_tree_explainer(est_cls_obj, var_list)
            except shap_fallback_errs:
                pass
        if _is_linear_in_inputs(est_cls_obj, eval_x, task):
            try:
                return _make_linear_explainer(
                    est_cls_obj, eval_x, linear_perturbation
                )
            except shap_fallback_errs:
                pass
    pred_callable = (
        est_cls_obj.predict if task == "regression" else est_cls_obj.predict_proba
    )
    return shap.KernelExplainer(pred_callable, eval_x)


def _select_output_col(preds: Any, out_idx: int) -> np.ndarray:
    """Return output column ``out_idx`` of a 2D prediction (1D unchanged)."""
    arr = np.asarray(preds, dtype=float)
    if arr.ndim == 2:
        return arr[:, out_idx] if arr.shape[1] > 1 else arr[:, 0]
    return arr.ravel()


def _dependence_model_fn_candidates(
    est_cls_obj: Any, task: str, out_idx: int
) -> List[Tuple[str, Callable[[Any], np.ndarray]]]:
    """
    Candidate model output functions for a SHAP partial dependence plot, on the
    scales a SHAP explainer can explain: the prediction (regression), or the
    class probability, raw margin or log-odds (classification).
    """
    if task == "regression":
        return [("prediction", lambda x: _select_output_col(est_cls_obj.predict(x), out_idx))]

    def _proba(x: Any) -> np.ndarray:
        return _select_output_col(est_cls_obj.predict_proba(x), out_idx)

    cands: List[Tuple[str, Callable[[Any], np.ndarray]]] = [("probability", _proba)]
    est_name = type(est_cls_obj).__name__
    if hasattr(est_cls_obj, "get_booster"):  # XGBoost
        cands.append((
            "margin",
            lambda x: _select_output_col(est_cls_obj.predict(x, output_margin=True), out_idx),
        ))
    elif est_name.startswith("LGBM"):  # LightGBM
        cands.append((
            "margin",
            lambda x: _select_output_col(est_cls_obj.predict(x, raw_score=True), out_idx),
        ))
    elif est_name.startswith("CatBoost"):  # CatBoost
        cands.append((
            "margin",
            lambda x: _select_output_col(
                est_cls_obj.predict(x, prediction_type="RawFormulaVal"), out_idx
            ),
        ))
    if hasattr(est_cls_obj, "decision_function"):
        cands.append((
            "decision_function",
            lambda x: _select_output_col(est_cls_obj.decision_function(x), out_idx),
        ))

    def _log_odds(x: Any) -> np.ndarray:
        prob = np.clip(_proba(x), 1e-12, 1.0 - 1e-12)
        return np.log(prob / (1.0 - prob))

    cands.append(("log-odds", _log_odds))
    return cands


def _resolve_dependence_model_fn(
    est_cls_obj: Any,
    eval_x: pd.DataFrame,
    shap_expl: Any,
    task: str,
    out_idx: int,
    n_check: int = 50,
) -> Tuple[Callable[[Any], np.ndarray], bool]:
    """
    Choose the model output function for ``shap.partial_dependence_plot`` so
    the partial dependence curve is on the same scale as the SHAP values drawn
    over it.

    SHAP values explain the model output on the explainer's own scale (e.g.
    ``shap.TreeExplainer`` explains the raw log-odds margin of a gradient
    boosted classifier but the probability of a random forest). The scale is
    found from SHAP's additivity property: ``base_value + sum(SHAP values)``
    equals the explained output for each sample. Each candidate output
    (:func:`_dependence_model_fn_candidates`) is checked on the first
    ``n_check`` samples and the first which matches is returned with ``True``.
    When none matches, the probability (classification) or prediction
    (regression) is returned with ``False``, and the caller must not draw the
    SHAP values over the curve.
    """
    cands = _dependence_model_fn_candidates(est_cls_obj, task, out_idx)
    try:
        vals = np.asarray(shap_expl.values, dtype=float)
        base = np.asarray(shap_expl.base_values, dtype=float)
        n_rows = min(n_check, vals.shape[0])
        explained = vals[:n_rows].sum(axis=1) + np.broadcast_to(
            base.reshape(-1) if base.ndim else base, (vals.shape[0],)
        )[:n_rows]
    except (AttributeError, TypeError, ValueError):
        return cands[0][1], False

    check_x = eval_x.iloc[:n_rows]
    for _, cand_fn in cands:
        try:
            cand_out = np.asarray(cand_fn(check_x), dtype=float).ravel()
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            continue
        if cand_out.shape == explained.shape and np.allclose(
            cand_out, explained, rtol=1e-3, atol=1e-3
        ):
            return cand_fn, True

    warnings.warn(
        "The SHAP values are not on the scale of any model output checked "
        "(prediction, probability, margin or log-odds), so the SHAP partial "
        "dependence plots are drawn without the SHAP values.",
        stacklevel=3,
    )
    return cands[0][1], False


def run_shap_explainer(
    est_cls_obj: Any,
    train_x: pd.DataFrame,
    analysis_vars: Sequence[str],
    feature_name: str,
    extra: str,
    shap_summary_plot: Optional[Union[str, os.PathLike]] = None,
    shap_heatmap_plot: Optional[Union[str, os.PathLike]] = None,
    shap_scatter_plots_dir: Optional[Union[str, os.PathLike]] = None,
    shap_depend_plots_dir: Optional[Union[str, os.PathLike]] = None,
    subsample_n_smpls: Optional[int] = None,
    use_tree_explainer: Optional[bool] = None,
    use_linear_explainer: bool = False,
    target_class_idx: Optional[int] = -1,
    class_labels: Optional[Sequence[str]] = None,
    rnd_seed: Optional[int] = None,
    task: str = "classification",
    *,
    linear_perturbation: str = "interventional",
) -> pd.DataFrame:
    """
    Compute SHAP feature explanations for a fitted ``scikit-learn`` classifier
    or regressor and generate summary, heatmap, scatter, and partial dependence
    plots. ``linear_perturbation`` (``'interventional'`` or
    ``'correlation_dependent'``) sets how ``shap.LinearExplainer`` treats
    correlated variables (see :func:`_make_linear_explainer`).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches
    rsgispy.check_optional_dep(HAVE_SHAP, feature_name, "shap", extra)
    if use_tree_explainer and use_linear_explainer:
        raise rsgispy.RSGISPyException(
            "You can only use one explainer: use_tree_explainer and "
            "use_linear_explainer cannot both be True."
        )

    if rsgispy.is_notebook():
        shap.initjs()

    var_list = list(analysis_vars)
    train_x_smpl = _subsample_shap_df(train_x, subsample_n_smpls, rnd_seed)
    explainer = _build_shap_explainer(
        est_cls_obj=est_cls_obj,
        eval_x=train_x_smpl,
        feature_names=var_list,
        use_tree_explainer=use_tree_explainer,
        use_linear_explainer=use_linear_explainer,
        task=task,
        linear_perturbation=linear_perturbation,
    )

    raw_shap_values = explainer(train_x_smpl)
    summary_df = _compute_shap_mean_abs_df(
        raw_shap_values, var_list, class_labels=class_labels
    )

    raw_vals = getattr(raw_shap_values, "values", None)
    shap_vals_arr: Optional[np.ndarray] = (
        np.asarray(raw_vals, dtype=float) if raw_vals is not None else None
    )
    if shap_vals_arr is not None and shap_vals_arr.ndim == 3:
        eff_idx = -1 if target_class_idx is None else int(target_class_idx)
        shap_2d: Any = raw_shap_values[:, :, eff_idx]
    else:
        shap_2d = raw_shap_values

    if shap_summary_plot is not None:
        _new_third_party_fig()
        if (
            shap_vals_arr is not None
            and shap_vals_arr.ndim == 3
            and target_class_idx is None
        ):
            summary_target: Any = [
                shap_vals_arr[:, :, i] for i in range(shap_vals_arr.shape[2])
            ]
            shap.summary_plot(
                summary_target,
                train_x_smpl,
                class_names=list(class_labels) if class_labels is not None else None,
                show=False,
            )
        else:
            shap.summary_plot(shap_2d, train_x_smpl, show=False)
        finalise_plot(plt.gcf(), out_file=shap_summary_plot)

    if shap_heatmap_plot is not None:
        _new_third_party_fig()
        shap.plots.heatmap(shap_2d, show=False)
        finalise_plot(plt.gcf(), out_file=shap_heatmap_plot)

    if shap_scatter_plots_dir is not None:
        scatter_dir = os.fspath(shap_scatter_plots_dir)
        os.makedirs(scatter_dir, exist_ok=True)
        for name in var_list:
            out_plot_file = os.path.join(scatter_dir, f"shap_scatter_{name}.png")
            shap.plots.scatter(shap_2d[:, name], show=False)
            finalise_plot(plt.gcf(), out_file=out_plot_file)

    if shap_depend_plots_dir is not None:
        depend_dir = os.fspath(shap_depend_plots_dir)
        os.makedirs(depend_dir, exist_ok=True)
        sample_ind = min(100, max(0, len(train_x_smpl) - 1))
        if shap_vals_arr is not None and shap_vals_arr.ndim == 3:
            eff_idx = -1 if target_class_idx is None else int(target_class_idx)
            out_idx = eff_idx if eff_idx >= 0 else shap_vals_arr.shape[2] + eff_idx
        else:
            # One set of SHAP values: a regression or the positive class of a
            # binary classifier (the last output column).
            out_idx = -1
        model_fn, shap_on_scale = _resolve_dependence_model_fn(
            est_cls_obj, train_x_smpl, shap_2d, task, out_idx
        )
        # The SHAP values are only drawn when they are on the same scale as
        # the partial dependence curve (see _resolve_dependence_model_fn).
        overlay_vals = shap_2d[sample_ind:sample_ind + 1, :] if shap_on_scale else None

        for name in var_list:
            out_plot_file = os.path.join(depend_dir, f"shap_depends_{name}.png")
            pdp_res = shap.partial_dependence_plot(
                name,
                model_fn,
                train_x_smpl,
                model_expected_value=True,
                feature_expected_value=True,
                show=False,
                ice=False,
                shap_values=overlay_vals,
            )
            if isinstance(pdp_res, tuple):
                fig = pdp_res[0]
            elif pdp_res is not None:
                fig = pdp_res
            else:
                fig = plt.gcf()
            finalise_plot(fig, out_file=out_plot_file)

    return summary_df


def run_salib_sobol_sensitivity(
    train_df: pd.DataFrame,
    analysis_vars: Sequence[str],
    predict_1d_fn: Callable[[pd.DataFrame], np.ndarray],
    feature_name: str,
    extra: str,
    n_samples: int = 10000,
    sobol_plot_file: Optional[Union[str, os.PathLike]] = None,
    sobol_overall_file: Optional[Union[str, os.PathLike]] = None,
    sobol_first_file: Optional[Union[str, os.PathLike]] = None,
    sobol_second_file: Optional[Union[str, os.PathLike]] = None,
    rnd_seed: Optional[int] = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute SALib Sobol global sensitivity analysis over ``analysis_vars`` using
    ``predict_1d_fn`` and save optional CSV tables and plots. ``rnd_seed``
    seeds the scrambled Sobol sample and the bootstrap confidence intervals
    (``None`` for a different sample on each run).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals
    rsgispy.check_optional_dep(HAVE_SALIB, feature_name, "SALib", extra)
    var_list = list(analysis_vars)
    var_bounds: List[List[float]] = []
    for var in var_list:
        min_val = float(train_df[var].min())
        max_val = float(train_df[var].max())
        if max_val <= min_val:
            max_val = min_val + 1e-6
        var_bounds.append([min_val, max_val])
        print(f"{var} Range:\t({min_val} - {max_val})")

    problem = {
        "num_vars": len(var_list),
        "names": var_list,
        "bounds": var_bounds,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        param_values = SALib.sample.sobol.sample(
            problem, N=int(n_samples), seed=rnd_seed
        )
    param_df = pd.DataFrame(data=param_values, columns=var_list)

    pred_y = np.asarray(predict_1d_fn(param_df), dtype=np.float64).ravel()
    si = SALib.analyze.sobol.analyze(
        problem, pred_y, calc_second_order=True, print_to_console=False,
        seed=rnd_seed,
    )
    total_si, first_si, second_si = si.to_df()

    total_si.index.name = "variable"
    first_si.index.name = "variable"
    second_si.index = pd.MultiIndex.from_tuples(
        [tuple(pair) for pair in second_si.index],
        names=["variable_1", "variable_2"],
    )
    if sobol_overall_file is not None:
        total_si.to_csv(ensure_parent_dir(sobol_overall_file), index=True)
    if sobol_first_file is not None:
        first_si.to_csv(ensure_parent_dir(sobol_first_file), index=True)
    if sobol_second_file is not None:
        second_si.to_csv(ensure_parent_dir(sobol_second_file), index=True)

    if sobol_plot_file is not None:
        plt_width = ((len(var_list) * 0.4) * 3) + 2
        si.plot()
        fig = plt.gcf()
        fig.set_size_inches(plt_width, 10)
        fig.tight_layout()
        finalise_plot(fig, out_file=sobol_plot_file)

    return total_si, first_si, second_si


def _binom_pvalue(hits: int, n_trials: int, alternative: str) -> float:
    """Compute exact two-category binomial test p-value against ``p = 0.5``."""
    if hasattr(scipy.stats, "binomtest"):
        return float(
            scipy.stats.binomtest(
                hits, n_trials, p=0.5, alternative=alternative
            ).pvalue
        )
    binom_test_fn = getattr(scipy.stats, "binom_test")  # pragma: no cover
    return float(
        binom_test_fn(  # pragma: no cover
            hits, n_trials, p=0.5, alternative=alternative
        )
    )


def _shap_col_importances(
    raw_shap: Any,
    target_class_idx: Optional[int],
) -> np.ndarray:
    """Reduce SHAP values to 1D mean absolute importance per column."""
    vals = np.asarray(getattr(raw_shap, "values", raw_shap), dtype=float)
    if vals.ndim == 2:
        return np.mean(np.abs(vals), axis=0)
    if vals.ndim == 3:
        if target_class_idx is not None:
            return np.mean(np.abs(vals[:, :, target_class_idx]), axis=0)
        return np.mean(np.abs(vals), axis=(0, 2))
    raise rsgispy.RSGISPyException(
        f"Unexpected SHAP values shape {vals.shape} during BorutaShap selection."
    )


@use_plot_style
def _plot_boruta_shap_boxplots(
    history: Mapping[str, Sequence[float]],
    status: Mapping[str, str],
    shadow_max_hist: Sequence[float],
    shadow_mean_hist: Sequence[float],
    ax: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """
    Plot BorutaShap importance distributions colour-coded by decision.

    :return: Tuple ``(fig, ax)``.
    """
    entries: List[Tuple[str, List[float], str]] = []
    for col, vals in history.items():
        if vals:
            entries.append((col, list(vals), status[col]))
    entries.sort(key=lambda item: float(np.median(item[1])))

    if shadow_mean_hist:
        entries.append(("ShadowMean", list(shadow_mean_hist), "ShadowMean"))
    if shadow_max_hist:
        entries.append(("ShadowMax", list(shadow_max_hist), "ShadowMax"))

    colour_map = {
        "Confirmed": OKABE_ITO_COLOURS["bluish_green"],
        "Tentative": OKABE_ITO_COLOURS["orange"],
        "Rejected": OKABE_ITO_COLOURS["vermillion"],
        "ShadowMean": "#bdbdbd",
        "ShadowMax": "#737373",
    }

    fig_height = max(3.5, 0.45 * len(entries) + 1.5)
    fig, ax = get_fig_ax(ax, figsize=(9, fig_height))
    bp_params = inspect.signature(ax.boxplot).parameters
    bp_kwargs: Dict[str, Any] = {"patch_artist": True}
    if "orientation" in bp_params:
        bp_kwargs["orientation"] = "horizontal"
    else:
        bp_kwargs["vert"] = False
    if "tick_labels" in bp_params:
        bp_kwargs["tick_labels"] = [item[0] for item in entries]
    else:
        bp_kwargs["labels"] = [item[0] for item in entries]

    bp = ax.boxplot([item[1] for item in entries], **bp_kwargs)
    for patch, (_, _, dec) in zip(bp["boxes"], entries):
        patch.set_facecolor(colour_map.get(dec, "#90A4AE"))
        patch.set_alpha(0.85)
    for median in bp["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.4)

    from matplotlib.patches import Patch  # pylint: disable=import-outside-toplevel

    present = []
    for _, _, dec in entries:
        if dec not in present:
            present.append(dec)
    ax.legend(
        handles=[Patch(facecolor=colour_map.get(dec, "#90A4AE"), label=dec) for dec in present],
        loc="lower right",
        title="Decision",
    )
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP| importance")
    ax.set_title("BorutaShap feature importance")
    return fig, ax


def run_boruta_shap_selection(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    feature_names: Sequence[str],
    feature_name: str,
    extra: str,
    sk_classifier: Optional[Any] = None,
    n_trials: int = 50,
    pvalue: float = 0.05,
    percentile: float = 100.0,
    bonferroni: bool = True,
    include_tentative: bool = False,
    tentative_rough_fix: bool = False,
    target_class_idx: Optional[int] = None,
    subsample_n_smpls: Optional[int] = None,
    use_tree_explainer: Optional[bool] = None,
    use_linear_explainer: bool = False,
    rnd_seed: Optional[int] = None,
    out_plot_file: Optional[Union[str, os.PathLike]] = None,
    use_pbar: bool = True,
    task: str = "classification",
    *,
    linear_perturbation: str = "interventional",
) -> Tuple[List[str], pd.DataFrame]:
    """
    Execute the Boruta-SHAP all-relevant feature selection algorithm.

    In each trial, randomised shadow copies of all non-rejected predictors are
    appended, a clean clone of ``sk_classifier`` is trained on the combined
    table, and mean absolute SHAP attributions are compared against the
    specified percentile of shadow attributions via exact binomial testing
    (``scipy.stats.binomtest``).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    check_sklearn_available(feature_name, extra=extra)
    rsgispy.check_optional_dep(HAVE_SHAP, feature_name, "shap", extra)
    rsgispy.check_optional_dep(HAVE_SCIPY, feature_name, "scipy", extra)

    feat_list = list(feature_names)
    if len(feat_list) < 2:
        raise rsgispy.RSGISPyException(
            f"{feature_name} requires at least 2 features."
        )
    if n_trials < 1:
        raise rsgispy.RSGISPyException("n_trials must be at least 1.")
    if pvalue <= 0.0 or pvalue >= 1.0:
        raise rsgispy.RSGISPyException("pvalue must be in the open interval (0, 1).")
    if percentile <= 0.0 or percentile > 100.0:
        raise rsgispy.RSGISPyException(
            "percentile must be in the range (0, 100]."
        )
    if use_tree_explainer is True and use_linear_explainer:
        raise rsgispy.RSGISPyException(
            "You can only use one explainer: use_tree_explainer and "
            "use_linear_explainer cannot both be True."
        )

    if sk_classifier is not None:
        base_clf = sk_classifier
    elif task == "regression":
        base_clf = sklearn.ensemble.RandomForestRegressor(n_estimators=100)
    else:
        base_clf = sklearn.ensemble.RandomForestClassifier(n_estimators=100)
    rng = (
        np.random.default_rng(abs(int(rnd_seed)))
        if rnd_seed is not None
        else np.random.default_rng()
    )
    eff_alpha = float(pvalue) / float(len(feat_list)) if bonferroni else float(pvalue)

    status: Dict[str, str] = {col: "Tentative" for col in feat_list}
    hits: Dict[str, int] = {col: 0 for col in feat_list}
    n_eval: Dict[str, int] = {col: 0 for col in feat_list}
    history: Dict[str, List[float]] = {col: [] for col in feat_list}
    shadow_max_hist: List[float] = []
    shadow_mean_hist: List[float] = []

    pbar = rsgispy.get_tqdm()
    for trial_idx in pbar(range(1, int(n_trials) + 1), disable=not use_pbar):
        tentative_cols = [col for col in feat_list if status[col] == "Tentative"]
        if not tentative_cols:
            break
        active_cols = [col for col in feat_list if status[col] != "Rejected"]
        if not active_cols:
            break

        trial_seed = int(rng.integers(0, 2**31 - 1))
        n_shadows = max(5, len(active_cols))
        shadow_data: Dict[str, np.ndarray] = {}
        for s_idx in range(n_shadows):
            src_col = active_cols[s_idx % len(active_cols)]
            vals = train_x[src_col].to_numpy(copy=True)
            rng.shuffle(vals)
            shadow_data[f"__shadow_{s_idx}_{src_col}__"] = vals
        shadow_df = pd.DataFrame(shadow_data, index=train_x.index)
        comb_x = pd.concat([train_x[active_cols], shadow_df], axis=1)

        trial_est = clone_sklearn_estimator(
            base_clf, rnd_seed=trial_seed, extra=extra
        )
        trial_est.fit(comb_x, train_y)

        eval_x = _subsample_shap_df(comb_x, subsample_n_smpls, trial_seed)
        explainer = _build_shap_explainer(
            est_cls_obj=trial_est,
            eval_x=eval_x,
            feature_names=list(comb_x.columns),
            use_tree_explainer=use_tree_explainer,
            use_linear_explainer=use_linear_explainer,
            task=task,
            linear_perturbation=linear_perturbation,
        )
        raw_shap = explainer(eval_x)
        col_imps = _shap_col_importances(raw_shap, target_class_idx)

        n_act = len(active_cols)
        feat_imps = col_imps[:n_act]
        shadow_imps = col_imps[n_act:]
        shadow_thresh = float(np.percentile(shadow_imps, float(percentile)))
        shadow_max_hist.append(shadow_thresh)
        shadow_mean_hist.append(float(np.mean(shadow_imps)))

        for col_idx, col_name in enumerate(active_cols):
            imp_val = float(feat_imps[col_idx])
            history[col_name].append(imp_val)
            n_eval[col_name] = trial_idx
            if imp_val > shadow_thresh:
                hits[col_name] += 1

            if status[col_name] == "Tentative":
                p_acc = _binom_pvalue(hits[col_name], trial_idx, "greater")
                p_rej = _binom_pvalue(hits[col_name], trial_idx, "less")
                if p_acc <= eff_alpha:
                    status[col_name] = "Confirmed"
                elif p_rej <= eff_alpha:
                    status[col_name] = "Rejected"

    if tentative_rough_fix and shadow_max_hist:
        med_shadow = float(np.median(shadow_max_hist))
        for col_name in feat_list:
            if status[col_name] == "Tentative" and history[col_name]:
                if float(np.median(history[col_name])) > med_shadow:
                    status[col_name] = "Confirmed"
                else:
                    status[col_name] = "Rejected"

    keep_decisions = (
        {"Confirmed", "Tentative"} if include_tentative else {"Confirmed"}
    )
    selected = [col for col in feat_list if status[col] in keep_decisions]

    decision_order = {"Confirmed": 0, "Tentative": 1, "Rejected": 2}
    rows: List[Dict[str, Any]] = []
    for col_name in feat_list:
        vals = history[col_name]
        trials_ran = max(1, n_eval[col_name])
        p_val_acc = (
            _binom_pvalue(hits[col_name], trials_ran, "greater")
            if n_eval[col_name] > 0
            else 1.0
        )
        rows.append(
            {
                "feature": col_name,
                "decision": status[col_name],
                "selected": col_name in selected,
                "hits": int(hits[col_name]),
                "n_trials_evaluated": int(n_eval[col_name]),
                "mean_importance": float(np.mean(vals)) if vals else 0.0,
                "median_importance": float(np.median(vals)) if vals else 0.0,
                "p_value_accept": float(p_val_acc),
                "_dec_rank": decision_order[status[col_name]],
            }
        )

    scores_df = pd.DataFrame(rows)
    scores_df = (
        scores_df.sort_values(
            ["_dec_rank", "median_importance", "feature"],
            ascending=[True, False, True],
        )
        .drop(columns=["_dec_rank"])
        .reset_index(drop=True)
    )
    scores_df["rank"] = np.arange(1, len(scores_df) + 1, dtype=int)

    if out_plot_file is not None:
        fig, _ = _plot_boruta_shap_boxplots(
            history=history,
            status=status,
            shadow_max_hist=shadow_max_hist,
            shadow_mean_hist=shadow_mean_hist,
        )
        finalise_plot(fig, out_file=out_plot_file)

    return selected, scores_df


def _eval_feature_response(
    feat: str,
    grid_vals: np.ndarray,
    feat_cols: Sequence[str],
    feat_base: Mapping[str, float],
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    method: str,
    bg_df: Optional[pd.DataFrame],
) -> np.ndarray:
    """Evaluate marginal or partial dependence response across ``grid_vals``."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    n_steps = len(grid_vals)
    if method == "marginal" or bg_df is None or len(bg_df) == 0:
        grid_data = {
            tmp: (
                grid_vals
                if tmp == feat
                else np.full(n_steps, feat_base[tmp], dtype=float)
            )
            for tmp in feat_cols
        }
        preds = np.asarray(predict_fn(pd.DataFrame(grid_data)), dtype=np.float64)
        return preds[:, None] if preds.ndim == 1 else preds

    n_bg = len(bg_df)
    rep_df = bg_df.loc[np.repeat(bg_df.index.to_numpy(), n_steps)].copy()
    rep_df[feat] = np.tile(grid_vals, n_bg)
    preds = np.asarray(predict_fn(rep_df), dtype=np.float64)
    if preds.ndim == 1:
        preds = preds[:, None]
    reshaped = preds.reshape(n_bg, n_steps, preds.shape[1])
    return np.mean(reshaped, axis=0)


@use_plot_style
def _plot_single_feature_response(
    feat: str,
    x_plot_vals: np.ndarray,
    preds_2d: np.ndarray,
    out_indices: Sequence[int],
    output_labels: Sequence[str],
    out_plot_path: str,
    ylabel: str,
    ylim: Optional[Tuple[float, float]],
    multi_panel: bool,
    x_df: pd.DataFrame,
    observed_y_df: Optional[pd.DataFrame],
    plot_samples: bool,
) -> None:
    """Save per-feature response curve PNG (overlayed or stacked subplots)."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals
    n_panels = len(out_indices)
    if multi_panel and n_panels > 1:
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=(8, max(3.5, 3.0 * n_panels)),
            sharex=True,
            squeeze=False,
        )
        axes_list = [axes[i, 0] for i in range(n_panels)]
    else:
        fig, ax_single = plt.subplots(figsize=(8, 5))
        axes_list = [ax_single]

    try:
        if multi_panel and n_panels > 1:
            for p_i, out_idx in enumerate(out_indices):
                ax = axes_list[p_i]
                lbl = (
                    str(output_labels[out_idx])
                    if out_idx < len(output_labels)
                    else f"target_{out_idx}"
                )
                if (
                    plot_samples
                    and observed_y_df is not None
                    and lbl in observed_y_df.columns
                ):
                    ax.scatter(
                        x_df[feat].to_numpy(),
                        observed_y_df[lbl].to_numpy(),
                        color=OKABE_ITO_COLOURS["sky_blue"],
                        alpha=0.35,
                        s=14,
                        edgecolors="none",
                        label="Observed",
                    )
                ax.plot(
                    x_plot_vals,
                    preds_2d[:, out_idx],
                    color=CATEGORICAL_COLOURS[0],
                    linewidth=2.0,
                    label="Predicted Response",
                )
                ax.set_ylabel(lbl)
                if p_i == 0:
                    ax.set_title(f"{feat} Response Functions")
                if plot_samples:
                    ax.legend(loc="best", fontsize=8)
            axes_list[-1].set_xlabel(feat)
        else:
            ax = axes_list[0]
            single_lbl = (
                str(output_labels[out_indices[0]])
                if out_indices and out_indices[0] < len(output_labels)
                else ylabel
            )
            if (
                plot_samples
                and observed_y_df is not None
                and len(out_indices) == 1
                and single_lbl in observed_y_df.columns
            ):
                ax.scatter(
                    x_df[feat].to_numpy(),
                    observed_y_df[single_lbl].to_numpy(),
                    color=OKABE_ITO_COLOURS["sky_blue"],
                    alpha=0.35,
                    s=14,
                    edgecolors="none",
                    label="Observed",
                )
            for out_idx in out_indices:
                lbl = (
                    str(output_labels[out_idx])
                    if out_idx < len(output_labels)
                    else f"out_{out_idx}"
                )
                ax.plot(
                    x_plot_vals,
                    preds_2d[:, out_idx],
                    linewidth=2.0,
                    label=lbl,
                )
            if ylim is not None:
                ax.set_ylim(list(ylim))
            ax.set_title(f"{feat} Response Curve")
            ax.set_xlabel(feat)
            ax.set_ylabel(
                single_lbl
                if (multi_panel and len(out_indices) == 1)
                else ylabel
            )
            if len(out_indices) > 1 or (output_labels and plot_samples) or (
                not multi_panel and output_labels
            ):
                ax.legend(loc="best")
    finally:
        finalise_plot(fig, out_file=out_plot_path)


def run_variable_response_curves(
    x_df: pd.DataFrame,
    feature_cols: Sequence[str],
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    output_labels: Sequence[str],
    out_indices: Optional[Sequence[int]] = None,
    col_name_fn: Optional[Callable[[str, str, int], str]] = None,
    n_samples: int = 100,
    summary_stat: str = "mean",
    baseline_df: Optional[pd.DataFrame] = None,
    method: str = "marginal",
    pdp_background_samples: int = 200,
    rnd_seed: Optional[int] = None,
    x_transform_map: Optional[Mapping[str, Callable[[np.ndarray], np.ndarray]]] = None,
    out_file: Optional[Union[str, os.PathLike]] = None,
    response_plots_dir: Optional[Union[str, os.PathLike]] = None,
    out_grid_plot: Optional[Union[str, os.PathLike]] = None,
    ylabel: str = "Predicted Value",
    ylim: Optional[Tuple[float, float]] = None,
    multi_panel: bool = False,
    observed_y_df: Optional[pd.DataFrame] = None,
    plot_samples: bool = False,
    use_pbar: bool = True,
) -> pd.DataFrame:
    """
    Evaluate and plot response function curves relating model predictions (one
    or multiple targets / class probabilities) to each input feature.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches
    if n_samples < 2:
        raise rsgispy.RSGISPyException("n_samples must be at least 2.")

    stat_key = summary_stat.strip().lower()
    if stat_key not in {"mean", "median"}:
        raise rsgispy.RSGISPyException(
            f"Unsupported summary_stat '{summary_stat}'. Expected 'mean' or 'median'."
        )
    method_key = method.strip().lower()
    if method_key not in {"marginal", "pdp", "partial_dependence"}:
        raise rsgispy.RSGISPyException(
            f"Unsupported method '{method}'. Expected 'marginal' or 'pdp'."
        )
    eff_method = "marginal" if method_key == "marginal" else "pdp"

    feat_list = list(feature_cols)
    ref_df = baseline_df if baseline_df is not None and len(baseline_df) > 0 else x_df
    feat_bounds = {
        col: (float(x_df[col].min()), float(x_df[col].max()))
        for col in feat_list
    }
    feat_base = {
        col: float(ref_df[col].mean() if stat_key == "mean" else ref_df[col].median())
        for col in feat_list
    }

    bg_df: Optional[pd.DataFrame] = None
    if eff_method == "pdp":
        if len(ref_df) > int(pdp_background_samples):
            bg_df = ref_df[feat_list].sample(
                n=int(pdp_background_samples), random_state=rnd_seed
            )
        else:
            bg_df = ref_df[feat_list]

    plots_dir_str: Optional[str] = None
    if response_plots_dir is not None:
        plots_dir_str = os.fspath(response_plots_dir)
        os.makedirs(plots_dir_str, exist_ok=True)

    eff_indices = (
        list(out_indices)
        if out_indices is not None
        else list(range(max(1, len(output_labels))))
    )

    response_vals: Dict[str, np.ndarray] = {}
    cached_curves: List[Tuple[str, np.ndarray, np.ndarray]] = []
    pbar = rsgispy.get_tqdm()
    for feat in pbar(feat_list, disable=not use_pbar):
        grid_vals = np.linspace(
            feat_bounds[feat][0],
            feat_bounds[feat][1],
            num=int(n_samples),
            dtype=float,
        )
        preds_2d = _eval_feature_response(
            feat=feat,
            grid_vals=grid_vals,
            feat_cols=feat_list,
            feat_base=feat_base,
            predict_fn=predict_fn,
            method=eff_method,
            bg_df=bg_df,
        )
        x_plot_vals = (
            x_transform_map[feat](grid_vals)
            if (x_transform_map is not None and feat in x_transform_map)
            else grid_vals
        )

        response_vals[f"{feat}_vals"] = x_plot_vals
        for out_idx in eff_indices:
            lbl = (
                str(output_labels[out_idx])
                if out_idx < len(output_labels)
                else f"out_{out_idx}"
            )
            col_key = (
                col_name_fn(feat, lbl, out_idx)
                if col_name_fn is not None
                else f"{feat}_{lbl}_resp"
            )
            response_vals[col_key] = preds_2d[:, out_idx]

        cached_curves.append((feat, x_plot_vals, preds_2d))

        if plots_dir_str is not None:
            out_plot = os.path.join(plots_dir_str, f"{feat}_response_curve.png")
            _plot_single_feature_response(
                feat=feat,
                x_plot_vals=x_plot_vals,
                preds_2d=preds_2d,
                out_indices=eff_indices,
                output_labels=output_labels,
                out_plot_path=out_plot,
                ylabel=ylabel,
                ylim=ylim,
                multi_panel=multi_panel,
                x_df=x_df,
                observed_y_df=observed_y_df,
                plot_samples=plot_samples,
            )

    with rsgispy_plot_style():
        if out_grid_plot is not None and cached_curves:
            n_feats = len(cached_curves)
            if multi_panel and len(eff_indices) > 1:
                n_rows = len(eff_indices)
                n_cols = n_feats
                fig, axes = plt.subplots(
                    n_rows,
                    n_cols,
                    figsize=(max(4.0, 3.6 * n_cols), max(3.2, 2.8 * n_rows)),
                    squeeze=False,
                )
                try:
                    for c_i, (feat, x_plot_vals, preds_2d) in enumerate(cached_curves):
                        for r_i, out_idx in enumerate(eff_indices):
                            ax = axes[r_i, c_i]
                            lbl = (
                                str(output_labels[out_idx])
                                if out_idx < len(output_labels)
                                else f"target_{out_idx}"
                            )
                            if (
                                plot_samples
                                and observed_y_df is not None
                                and lbl in observed_y_df.columns
                            ):
                                ax.scatter(
                                    x_df[feat].to_numpy(),
                                    observed_y_df[lbl].to_numpy(),
                                    color=OKABE_ITO_COLOURS["sky_blue"],
                                    alpha=0.3,
                                    s=10,
                                    edgecolors="none",
                                )
                            ax.plot(x_plot_vals, preds_2d[:, out_idx], color=CATEGORICAL_COLOURS[0])
                            if r_i == n_rows - 1:
                                ax.set_xlabel(feat)
                            if c_i == 0:
                                ax.set_ylabel(lbl)
                    fig.suptitle("Response function matrix")
                finally:
                    finalise_plot(fig, out_file=out_grid_plot)
            else:
                n_cols = min(3, n_feats)
                n_rows = int(math.ceil(n_feats / float(n_cols)))
                fig, axes = plt.subplots(
                    n_rows,
                    n_cols,
                    figsize=(4.2 * n_cols, 3.4 * n_rows),
                    squeeze=False,
                )
                try:
                    for idx, (feat, x_plot_vals, preds_2d) in enumerate(cached_curves):
                        r_i, c_i = divmod(idx, n_cols)
                        ax = axes[r_i, c_i]
                        single_lbl = (
                            str(output_labels[eff_indices[0]])
                            if eff_indices and eff_indices[0] < len(output_labels)
                            else ylabel
                        )
                        if (
                            plot_samples
                            and observed_y_df is not None
                            and len(eff_indices) == 1
                            and single_lbl in observed_y_df.columns
                        ):
                            ax.scatter(
                                x_df[feat].to_numpy(),
                                observed_y_df[single_lbl].to_numpy(),
                                color=OKABE_ITO_COLOURS["sky_blue"],
                                alpha=0.3,
                                s=10,
                                edgecolors="none",
                            )
                        for out_idx in eff_indices:
                            lbl = (
                                str(output_labels[out_idx])
                                if out_idx < len(output_labels)
                                else f"out_{out_idx}"
                            )
                            ax.plot(x_plot_vals, preds_2d[:, out_idx], label=lbl)
                        ax.set_xlabel(feat)
                        ax.set_ylabel(
                            single_lbl
                            if (multi_panel and len(eff_indices) == 1)
                            else ylabel
                        )
                        ax.set_title(feat)
                        if ylim is not None:
                            ax.set_ylim(list(ylim))
                        if len(eff_indices) > 1:
                            ax.legend(fontsize=8)
                    for idx in range(n_feats, n_rows * n_cols):
                        r_i, c_i = divmod(idx, n_cols)
                        axes[r_i, c_i].set_visible(False)
                finally:
                    finalise_plot(fig, out_file=out_grid_plot)

    resp_df = pd.DataFrame(data=response_vals)
    if out_file is not None:
        resp_df.to_csv(ensure_parent_dir(out_file), index=False)
    return resp_df
