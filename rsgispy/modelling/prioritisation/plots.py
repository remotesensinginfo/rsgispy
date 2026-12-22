"""
Plots of prioritisation calibrations.
"""

import os
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
import rsgispy.tools.plotting as rplot

OutFile = Optional[Union[str, os.PathLike]]

_LABELS = {
    "blm": "Boundary length modifier",
    "n_iters": "Iterations",
    "n_runs": "Number of runs",
    "compat": "Zone compatibility",
    "mean_change": "Mean change in frequency",
    "max_change": "Largest change in frequency",
}


def _label(col: str) -> str:
    """Axis label of a table column."""
    return _LABELS.get(col, col.replace("_", " ").capitalize())


def _check_columns(df: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise rsgispy.RSGISPyException(f"The table has no columns {missing}.")


@rplot.use_plot_style
def plot_trade_off(
    df: pd.DataFrame,
    x_col: str = "boundary",
    y_col: str = "cost",
    *,
    label_col: Optional[str] = "blm",
    mark_col: Optional[str] = "knee",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    ax: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot a trade-off curve from a calibration table, such as cost against
    boundary length.

    :param df: Table from e.g. :func:`calibrate_blm`.
    :param x_col: Column of the x axis (Default = ``'boundary'``).
    :param y_col: Column of the y axis (Default = ``'cost'``).
    :param label_col: Optional column written beside each point.
    :param mark_col: Optional true/false column of points to highlight; it is
                     ignored if the table does not have it.
    :param x_label: Optional label of the x axis.
    :param y_label: Optional label of the y axis.
    :param ax: Optional existing Matplotlib axis to draw on.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_blm(prob)
        fig, ax = prioritisation.plot_trade_off(df, out_plot_file="blm.png")
    """
    _check_columns(df, [x_col, y_col] + ([label_col] if label_col else []))
    fig, ax = rplot.get_fig_ax(ax, figsize=(6.0, 4.5))
    data = df[np.isfinite(df[x_col]) & np.isfinite(df[y_col])]
    line = data.sort_values(x_col, kind="stable")
    ax.plot(line[x_col], line[y_col], "o-", color=rplot.CATEGORICAL_COLOURS[0])
    if mark_col is not None and mark_col in data.columns and data[mark_col].any():
        marked = data[data[mark_col].astype(bool)]
        ax.plot(
            marked[x_col],
            marked[y_col],
            "o",
            markersize=11,
            markerfacecolor="none",
            markeredgewidth=2,
            color=rplot.CATEGORICAL_COLOURS[1],
            label=_label(mark_col),
        )
        ax.legend()
    if label_col:
        last = None
        for x_val, y_val, text in zip(data[x_col], data[y_col], data[label_col]):
            # Equal solutions would write their labels over each other.
            if last is not None and np.allclose(last, (x_val, y_val)):
                continue
            last = (x_val, y_val)
            ax.annotate(
                f"{text:.3g}" if np.isfinite(text) else "no cost",
                (x_val, y_val),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize="small",
            )
    ax.set_xlabel(x_label or _label(x_col))
    ax.set_ylabel(y_label or _label(y_col))
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax


@rplot.use_plot_style
def plot_calibration(
    df: pd.DataFrame,
    x_col: str,
    y_cols: Sequence[str],
    *,
    axs: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot columns of a calibration table against the parameter, one panel per
    column. A ``recommended`` row is marked with a dashed line.

    :param df: Table from a calibration function.
    :param x_col: Column of the parameter.
    :param y_cols: Columns to plot.
    :param axs: Optional existing Matplotlib axes, one per column.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, axs)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_targets(prob)
        fig, axs = prioritisation.plot_calibration(df, "target", ["cost", "area"])
    """
    _check_columns(df, [x_col, *y_cols])
    n_cols = len(y_cols)
    fig, axs = rplot.get_fig_axs(axs, 1, n_cols, figsize=(4.5 * n_cols, 3.8))
    for i, (col, ax) in enumerate(zip(y_cols, np.ravel(axs))):
        colour = rplot.CATEGORICAL_COLOURS[i % len(rplot.CATEGORICAL_COLOURS)]
        ax.plot(df[x_col], df[col], "o-", color=colour)
        if "recommended" in df.columns and df["recommended"].any():
            best = df.loc[df["recommended"], x_col].iloc[0]
            ax.axvline(best, color=rplot.REF_LINE_COLOUR, linestyle="--")
        ax.set_xlabel(_label(x_col))
        ax.set_ylabel(_label(col))
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, axs


@rplot.use_plot_style
def plot_score_distribution(
    scores: Mapping[str, Any],
    *,
    ax: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot the cumulative distribution of the scores of sets of annealing runs.
    A steep line far to the left is best; lines that lie together show that
    more iterations no longer help.

    :param scores: Scores of the runs of each set, by name.
    :param ax: Optional existing Matplotlib axis to draw on.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        fig, ax = prioritisation.plot_score_distribution(
            {"10,000": sol1.run_table["score"], "100,000": sol2.run_table["score"]}
        )
    """
    fig, ax = rplot.get_fig_ax(ax, figsize=(6.0, 4.5))
    for name, vals in scores.items():
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        ax.step(arr, np.arange(1, len(arr) + 1) / len(arr), where="post", label=name)
    ax.set_xlabel("Score")
    ax.set_ylabel("Proportion of runs")
    ax.set_ylim(0, 1.02)
    if scores:
        ax.legend()
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax
