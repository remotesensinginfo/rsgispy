"""
Maps of solutions and plots of calibrations.
"""

import os
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.modelling.prioritisation.evaluate import Selection, calc_target_coverage
from rsgispy.modelling.prioritisation.problem import PrioritisationProblem, as_state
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


def _map_extent(prob: PrioritisationProblem) -> Tuple[float, float, float, float]:
    """Extent of the planning units, with a margin."""
    if prob.gdf.geometry.isna().all():
        raise rsgispy.RSGISPyException("The planning units have no geometry to map.")
    x_min, y_min, x_max, y_max = prob.gdf.total_bounds
    pad = 0.03 * max(x_max - x_min, y_max - y_min)
    return x_min - pad, x_max + pad, y_min - pad, y_max + pad


@rplot.use_plot_style(plot_type="map")
def plot_solution(
    prob: PrioritisationProblem,
    selection: Selection,
    *,
    title: Optional[str] = None,
    show_locks: bool = True,
    legend_loc: str = "lower right",
    ax: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Map a selection of planning units, with one colour per management zone.

    :param prob: The problem.
    :param selection: A solution, a column name or an array of zone numbers.
    :param title: Optional title.
    :param show_locks: Without zones, show the locked-in and locked-out units
                       in their own colours (Default = ``True``).
    :param legend_loc: Position of the legend (Default = ``'lower right'``).
    :param ax: Optional existing Matplotlib axis to draw on.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        fig, ax = prioritisation.plot_solution(prob, sol, out_plot_file="sol.png")
    """
    # pylint: disable-next=import-outside-toplevel
    from rsgispy.mapping.legend import add_categorical_legend
    from rsgispy.mapping.vector import (  # pylint: disable=import-outside-toplevel
        create_vec_lyr_map,
    )

    state = as_state(prob, selection)
    palette = rplot.CATEGORICAL_COLOURS
    classes = [("Not selected", "#E6E6E6", state == 0)]
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            label = name.replace("_", " ").capitalize()
            classes.append((label, palette[i % len(palette)], state == i + 1))
    else:
        locked = (prob.lock_zone > 0) & (state > 0) & show_locks
        barred = prob.lock_out[:, 0] & (state == 0) & show_locks
        classes[0] = (*classes[0][:2], (state == 0) & ~barred)
        classes += [
            ("Locked out", "#8C8C8C", barred),
            ("Locked in", palette[5], locked),
            ("Selected", palette[0], (state > 0) & ~locked),
        ]
    classes = [item for item in classes if np.any(item[2])]
    fig, ax = rplot.get_fig_ax(ax, figsize=(7.0, 6.0))
    create_vec_lyr_map(
        ax,
        [prob.gdf[mask] for _, _, mask in classes],
        _map_extent(prob),
        title_str=title,
        vec_fill_clrs=[colour for _, colour, _ in classes],
        vec_line_clrs="white",
        vec_line_widths=0.1,
    )
    add_categorical_legend(
        ax,
        {i + 1: (name, colour) for i, (name, colour, _) in enumerate(classes)},
        loc=legend_loc,
        ncols=1,
    )
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax


@rplot.use_plot_style(plot_type="map")
def plot_unit_values(
    prob: PrioritisationProblem,
    values: Union[pd.DataFrame, np.ndarray, str],
    col: str = "sel_freq",
    *,
    label: Optional[str] = None,
    title: Optional[str] = None,
    limits: Optional[Tuple[float, float]] = None,
    cmap: str = rplot.SEQUENTIAL_CMAP,
    ax: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Map a value of each planning unit, such as a selection frequency, a
    replacement cost or the amount of a feature. Units without a finite value
    are grey.

    :param prob: The problem.
    :param values: Table from an importance function, an array with one value
                   per unit, or the name of a column of the planning units.
    :param col: Column of the table to map (Default = ``'sel_freq'``).
    :param label: Optional label of the colour bar.
    :param title: Optional title.
    :param limits: Optional lowest and highest value of the colours. By default
                   0 to 1 for frequencies and otherwise the range of values.
    :param cmap: Colour map (Default = ``'viridis'``, which stays readable in
                 greyscale and for colour-blind readers).
    :param ax: Optional existing Matplotlib axis to draw on.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        freq = prioritisation.calc_selection_frequency(prob, sol)
        fig, ax = prioritisation.plot_unit_values(prob, freq)
    """
    from matplotlib.colors import Normalize  # pylint: disable=import-outside-toplevel

    from rsgispy.mapping.vector import (  # pylint: disable=import-outside-toplevel
        create_choropleth_vec_lyr_map,
        create_vec_lyr_map,
    )

    name = col
    if isinstance(values, pd.DataFrame):
        _check_columns(values, [col])
        vals = values[col].to_numpy(dtype=np.float64)
    elif isinstance(values, str):
        _check_columns(prob.gdf, [values])
        name, vals = values, prob.gdf[values].to_numpy(dtype=np.float64)
    else:
        name, vals = "Value", np.asarray(values, dtype=np.float64)
    if vals.shape != (prob.n_units,):
        raise rsgispy.RSGISPyException(
            f"One value is needed for each of the {prob.n_units} planning units."
        )
    good = np.isfinite(vals)
    if not np.any(good):
        raise rsgispy.RSGISPyException("There are no finite values to map.")
    if limits is None:
        limits = (float(vals[good].min()), float(vals[good].max()))
        if "freq" in name:
            limits = (0.0, 1.0)
    fig, ax = rplot.get_fig_ax(ax, figsize=(7.5, 6.0))
    bbox = _map_extent(prob)
    if not np.all(good):
        create_vec_lyr_map(
            ax,
            prob.gdf[~good],
            bbox,
            vec_fill_clrs="#D9D9D9",
            vec_line_clrs="white",
            vec_line_widths=0.1,
            show_scale_bar=False,
        )
    lyr = prob.gdf[["geometry"]] if "geometry" in prob.gdf else prob.gdf.geometry
    lyr = lyr[good].copy()
    lyr = lyr if hasattr(lyr, "columns") else lyr.to_frame("geometry")
    lyr["_value"] = vals[good]
    create_choropleth_vec_lyr_map(
        ax,
        lyr,
        "_value",
        bbox,
        title_str=title,
        vec_fill_cmap=cmap,
        vec_var_norm=Normalize(*limits),
        vec_line_clr="white",
        vec_line_width=0.1,
        show_colour_bar=True,
        cbar_label=label or {"sel_freq": "Selection frequency"}.get(name, _label(name)),
    )
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax


@rplot.use_plot_style
def plot_target_coverage(
    prob: PrioritisationProblem,
    selection: Selection,
    *,
    ax: Optional[Any] = None,
    out_plot_file: OutFile = None,
    out_dpi: int = rplot.PLOT_DPI,
) -> Tuple[Any, Any]:
    """
    Plot the percentage of each feature that a selection holds as bars, with a
    line at its target. Bars of missed targets have a second colour.

    :param prob: The problem.
    :param selection: A solution, a column name or an array of zone numbers.
    :param ax: Optional existing Matplotlib axis to draw on.
    :param out_plot_file: Optional output image file.
    :param out_dpi: Resolution of the output file (Default = 300).
    :return: Tuple ``(fig, ax)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        fig, ax = prioritisation.plot_target_coverage(prob, "protected")
    """
    from matplotlib.lines import Line2D  # pylint: disable=import-outside-toplevel
    from matplotlib.patches import Patch  # pylint: disable=import-outside-toplevel

    df = calc_target_coverage(prob, selection)
    df = df[df["total"] > 0].iloc[::-1]
    pos = np.arange(len(df))
    fig, ax = rplot.get_fig_ax(ax, figsize=(6.5, 1.5 + 0.35 * len(df)))
    colours = np.where(
        df["met"], rplot.CATEGORICAL_COLOURS[0], rplot.CATEGORICAL_COLOURS[1]
    )
    ax.barh(pos, df["held_percent"], color=colours, height=0.65)
    goal = 100.0 * df["target"] / df["total"]
    ax.vlines(goal, pos - 0.42, pos + 0.42, color="black", linewidth=1.8)
    ax.set_yticks(pos, [str(name).replace("_", " ") for name in df["target_label"]])
    ax.set_xlabel("Held (% of the total)")
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(color=rplot.CATEGORICAL_COLOURS[0], label="Target met"),
        Patch(color=rplot.CATEGORICAL_COLOURS[1], label="Target missed"),
        Line2D([], [], color="black", linewidth=1.8, label="Target"),
    ]
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3,
        frameon=False,
    )
    if out_plot_file is not None:
        rplot.save_plot(fig, out_plot_file, out_dpi=out_dpi)
    return fig, ax
