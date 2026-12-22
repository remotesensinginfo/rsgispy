"""
Evaluating selections of planning units: solutions, existing protected areas or
proposals.
"""

import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import shapely

import rsgispy
import rsgispy.tools.tables
from rsgispy.modelling.prioritisation._calc import (
    calc_amounts_held,
    calc_boundary_length,
    calc_n_patches,
    calc_shortfalls,
    calc_targets_met,
    can_calc_boundary,
)
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
    as_state,
)

#: What the evaluation functions accept: a solution, a column name or zones.
Selection = Union[PrioritisationSolution, str, np.ndarray]


def _write_table(df: pd.DataFrame, out_file: Optional[Any]) -> pd.DataFrame:
    if out_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_file)
    return df


def calc_target_coverage(
    prob: PrioritisationProblem,
    selection: Selection,
    *,
    target_tolerance: float = 1.0,
    out_table_file: Optional[Union[str, os.PathLike]] = None,
) -> pd.DataFrame:
    """
    Calculate how much of each target a selection holds. The selection can be
    a solution or a column of the layer, so a gap analysis of the existing
    protected areas needs only their column name.

    :param prob: The problem.
    :param selection: A :class:`PrioritisationSolution`, the name of a column
                      (binary or, with zones, zone names) or an array of zone
                      numbers (0 = not selected).
    :param target_tolerance: Proportion of a target at which it is reported as
                             met (Default = 1.0).
    :param out_table_file: Optional output table file (e.g. CSV).
    :return: DataFrame with one row per target: ``target_label``,
             ``feature``, ``kind``, ``total``, ``target`` (amount), ``held``,
             ``held_percent`` (of the total), ``shortfall`` (amount),
             ``shortfall_prop`` and ``met``, and with zones the amount from
             each zone (``held_<zone>``).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        gaps = prioritisation.calc_target_coverage(prob, "protected")
        coverage = prioritisation.calc_target_coverage(prob, sol)
    """
    state = as_state(prob, selection)
    held = calc_amounts_held(prob, state)
    amount = prob.target_amounts
    total = np.asarray([row.total for row in prob.targets])
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = np.where(total > 0, 100.0 * held / total, np.nan)
    data: Dict[str, Any] = {
        "target_label": [row.label for row in prob.targets],
        "feature": [row.feature for row in prob.targets],
        "kind": [row.kind for row in prob.targets],
        "total": total,
        "target": amount,
        "held": held,
        "held_percent": percent,
        "shortfall": np.where(
            calc_targets_met(prob, held), 0.0, np.maximum(amount - held, 0.0)
        ),
        "shortfall_prop": calc_shortfalls(prob, held),
        "met": calc_targets_met(prob, held, target_tolerance),
    }
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            data[f"held_{name}"] = calc_amounts_held(
                prob, np.where(state == i + 1, state, 0)
            )
    return _write_table(pd.DataFrame(data), out_table_file)


def _summarise_units(
    prob: PrioritisationProblem, state: np.ndarray, area: np.ndarray, label: str
) -> Dict[str, Any]:
    """Summary of one selection."""
    sel = np.nonzero(state)[0]
    out: Dict[str, Any] = {
        "zone": label,
        "n_units": len(sel),
        "units_percent": 100.0 * len(sel) / prob.n_units,
        "cost": float(prob.cost[sel, state[sel] - 1].sum()),
        "area": float(area[sel].sum()),
    }
    nan = float("nan")
    out.update(
        boundary=nan,
        perimeter_area_ratio=nan,
        n_patches=nan,
        mean_patch_area=nan,
        median_patch_area=nan,
    )
    if can_calc_boundary(prob):
        out["boundary"] = calc_boundary_length(prob, state)
        bnd = prob.boundary
        both = (state[bnd.id1] > 0) & (state[bnd.id2] > 0)
        outline = bnd.perimeter[sel].sum() - 2.0 * bnd.length[both].sum()
        if out["area"] > 0:
            out["perimeter_area_ratio"] = float(outline / out["area"])
        patch = calc_n_patches(prob, state)
        out["n_patches"] = int(patch.max(initial=0))
        if len(sel):
            sizes = np.bincount(patch[sel], weights=area[sel])[1:]
            out["mean_patch_area"] = float(sizes.mean())
            out["median_patch_area"] = float(np.median(sizes))
    if prob.connectivity is not None:
        link = prob.connectivity
        one, two = state[link.id1] > 0, state[link.id2] > 0
        out["connectivity_held"] = float(link.value[one & two].sum())
        split = one != two if link.symmetric else one & ~two
        out["connectivity_split"] = float(link.value[split].sum())
    return out


def calc_solution_summary(
    prob: PrioritisationProblem,
    selection: Selection,
    *,
    out_table_file: Optional[Union[str, os.PathLike]] = None,
) -> pd.DataFrame:
    """
    Summarise a selection: number of units, cost, area, boundary, patches and
    targets, and with management zones the same for each zone.

    ``boundary`` is the length the solver uses, with the edge factor and zone
    compatibility; ``perimeter_area_ratio`` uses the true outline. Patches are
    groups of selected units that share an edge. ``mean_over_target`` is the
    mean proportion by which the targets that are met are exceeded.

    :param prob: The problem.
    :param selection: As in :func:`calc_target_coverage`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :return: DataFrame with one row for the whole selection (``zone`` =
             ``'all'``) and one for each zone. The target columns are only
             filled in for the whole selection.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        summary = prioritisation.calc_solution_summary(prob, sol)
    """
    state = as_state(prob, selection)
    area = shapely.area(np.asarray(prob.gdf.geometry.array))
    area = np.nan_to_num(area)
    rows: List[Dict[str, Any]] = [_summarise_units(prob, state, area, "all")]
    held = calc_amounts_held(prob, state)
    amount = prob.target_amounts
    active = amount > 0
    met = calc_targets_met(prob, held)
    rows[0]["targets_met"] = int(np.sum(met & active))
    rows[0]["n_targets"] = int(np.sum(active))
    over = met & active
    rows[0]["mean_over_target"] = (
        float(np.mean(np.maximum(held[over] / amount[over] - 1.0, 0.0)))
        if np.any(over)
        else float("nan")
    )
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            part = np.where(state == i + 1, state, 0)
            rows.append(_summarise_units(prob, part, area, name))
    return _write_table(pd.DataFrame(rows), out_table_file)


def calc_zone_adjacency(
    prob: PrioritisationProblem,
    selection: Selection,
    *,
    out_table_file: Optional[Union[str, os.PathLike]] = None,
) -> pd.DataFrame:
    """
    Calculate the length of edge between each pair of zones, and between each
    zone and the units that are not selected.

    :param prob: A problem with management zones.
    :param selection: As in :func:`calc_target_coverage`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :return: DataFrame with the columns ``zone1``, ``zone2`` and ``length``.
             Unselected units are named ``'unselected'``, and the edge of the
             study area ``'exposed'``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        adjacency = prioritisation.calc_zone_adjacency(prob, sol)
    """
    state = as_state(prob, selection)
    bnd = prob.boundary
    names = ("unselected",) + tuple(prob.zone_names)
    low = np.minimum(state[bnd.id1], state[bnd.id2])
    high = np.maximum(state[bnd.id1], state[bnd.id2])
    rows = []
    for one in range(len(names)):
        for two in range(max(one, 1), len(names)):
            length = float(bnd.length[(low == one) & (high == two)].sum())
            rows.append({"zone1": names[one], "zone2": names[two], "length": length})
    for one in range(1, len(names)):
        length = float(bnd.exposed[state == one].sum())
        rows.append({"zone1": names[one], "zone2": "exposed", "length": length})
    return _write_table(pd.DataFrame(rows), out_table_file)
