"""
Measures of how important each planning unit is.
"""

import dataclasses
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd

import rsgispy
import rsgispy.tools.tables
from rsgispy.modelling.prioritisation._calc import (
    calc_amounts_held,
    calc_shortfalls,
    calc_targets_met,
)
from rsgispy.modelling.prioritisation.exact import (
    InfeasibleError,
    NoSolutionError,
    solve_exact,
)
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
    as_state,
    write_unit_columns,
)

#: Direction of each objective: 1 when lower values are better.
_SIGN = {"max_features": -1.0, "max_utility": -1.0}


def _unit_frame(
    prob: PrioritisationProblem,
    columns: Dict[str, Any],
    out_vec_file: Optional[Union[str, os.PathLike]],
    out_vec_lyr: Optional[str],
    out_format: Optional[str],
    out_compress: Optional[Union[str, bool]],
) -> pd.DataFrame:
    """Return a table by unit, also writing it with the planning units."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if out_vec_file is not None:
        write_unit_columns(
            prob, columns, out_vec_file, out_vec_lyr, out_format, out_compress
        )
    df = pd.DataFrame(columns)
    df.insert(0, "pu_id", prob.pu_ids)
    return df


def get_runs(
    sol: PrioritisationSolution,
    feasible_only: bool = True,
    top_prop: Optional[float] = None,
) -> np.ndarray:
    """Positions of the runs to count in a selection frequency."""
    if sol.run_zones is None or sol.run_table is None:
        raise rsgispy.RSGISPyException(
            "A selection frequency needs a solution with several runs, from "
            "solve_problem_annealing or gen_solution_portfolio."
        )
    use = np.ones(len(sol.run_table), dtype=bool)
    if feasible_only:
        use = sol.run_table["all_targets_met"].to_numpy(dtype=bool)
        if not np.any(use):
            raise rsgispy.RSGISPyException(
                "No run meets every target, so there is no selection frequency. "
                "Raise the spf of the missed targets, or use feasible_only=False."
            )
    pos = np.nonzero(use)[0]
    if top_prop is not None:
        if not 0 < top_prop <= 1:
            raise rsgispy.RSGISPyException("top_prop must be above 0, up to 1.")
        score = sol.run_table["score"].to_numpy()[pos]
        number = max(int(np.ceil(top_prop * len(pos))), 1)
        pos = np.sort(pos[np.argsort(score, kind="stable")[:number]])
    return pos


def calc_selection_frequency(
    prob: PrioritisationProblem,
    sol: PrioritisationSolution,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    feasible_only: bool = True,
    top_prop: Optional[float] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> pd.DataFrame:
    """
    Calculate the share of runs that select each planning unit, and with
    management zones that put it in each zone.

    The result shows how useful a unit is for efficient solutions of this
    problem. It is not a reserve network, and a high value does not prove
    that a unit is irreplaceable: its features may also occur elsewhere.

    :param prob: The problem.
    :param sol: A solution with several runs.
    :param out_vec_file: Optional output vector file: the planning units with
                         the extra columns.
    :param out_vec_lyr: Output layer name.
    :param feasible_only: Count only the runs that meet every target
                          (Default = ``True``). ``False`` gives the summed
                          solution as Marxan calculates it.
    :param top_prop: Optional share (0-1) of those runs to count, taking the
                     lowest scores.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: DataFrame with one row per unit: ``pu_id``, ``sel_freq`` (0-1)
             and with zones ``freq_<zone>``. Its ``attrs`` hold ``n_runs``
             (the number counted) and ``prop_high`` (the share of units
             selected in over 80 % of them; a high share means there are few
             alternatives).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        freq = prioritisation.calc_selection_frequency(
            prob, sol, "freq.gpkg", "freq", top_prop=0.5
        )
        print(freq.attrs["n_runs"])
    """
    pos = get_runs(sol, feasible_only, top_prop)
    if len(pos) < min(10, len(sol.run_table)):
        warnings.warn(
            f"The selection frequency is from only {len(pos)} of "
            f"{len(sol.run_table)} runs.",
            UserWarning,
            stacklevel=2,
        )
    runs = sol.run_zones[pos]
    columns: Dict[str, Any] = {"sel_freq": np.mean(runs > 0, axis=0)}
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            columns[f"freq_{name}"] = np.mean(runs == i + 1, axis=0)
    df = _unit_frame(
        prob, columns, out_vec_file, out_vec_lyr, out_format, out_compress
    )
    df.attrs["n_runs"] = int(len(pos))
    df.attrs["prop_high"] = float(np.mean(df["sel_freq"] > 0.8))
    return df


def calc_replacement_cost(
    prob: PrioritisationProblem,
    sol: PrioritisationSolution,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    pu_ids: Optional[Sequence[Any]] = None,
    any_zone: bool = False,
    gap: float = 0.01,
    time_limit: Optional[float] = None,
    use_pbar: bool = True,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> pd.DataFrame:
    """
    Calculate how much worse the solution becomes if each of its units is not
    available (Cabeza and Moilanen, 2006). Each unit takes one exact solve, so
    use ``pu_ids`` for large problems.

    Values are only reliable to about ``gap`` times the objective. Values
    below 0 show that the solution itself was not the best one, so solve the
    problem with a small ``gap`` first.

    :param prob: The problem.
    :param sol: The solution; its boundary length modifier is used.
    :param out_vec_file: Optional output vector file.
    :param out_vec_lyr: Output layer name.
    :param pu_ids: Optional identifiers of the units to test (Default = every
                   selected unit).
    :param any_zone: With management zones, exclude the unit from every zone
                     (``True``) or only from its zone in the solution
                     (Default = ``False``).
    :param gap: Relative gap of each solve (Default = 0.01).
    :param time_limit: Time limit of each solve in seconds.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: DataFrame with one row per unit: ``pu_id``, ``selected`` and
             ``replace_cost``, in units of the objective. It is infinite if
             the problem has no solution without the unit, and missing for
             units that were not tested. The lock of a locked-in unit is
             lifted for its own test.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        sol = prioritisation.solve_problem(prob, gap=0.001)
        df = prioritisation.calc_replacement_cost(prob, sol, gap=0.001)
    """
    state = as_state(prob, sol)
    units = np.nonzero(state)[0]
    if pu_ids is not None:
        wanted = pd.Index(prob.pu_ids).get_indexer(list(pu_ids))
        if np.any(wanted < 0):
            raise rsgispy.RSGISPyException("Some of pu_ids are not planning units.")
        if np.any(state[wanted] == 0):
            raise rsgispy.RSGISPyException("Some of pu_ids are not in the solution.")
        units = np.unique(wanted)
    elif len(units) > 200:
        warnings.warn(
            f"Calculating replacement costs needs {len(units)} solves; use pu_ids to "
            "test fewer units.",
            UserWarning,
            stacklevel=2,
        )
    sign = _SIGN.get(prob.objective, 1.0)
    values = np.full(prob.n_units, np.nan)
    tqdm = rsgispy.get_tqdm()
    for unit in tqdm(units, disable=not use_pbar):
        lock_zone, lock_out = prob.lock_zone.copy(), prob.lock_out.copy()
        lock_zone[unit] = 0
        if any_zone:
            lock_out[unit] = True
        else:
            lock_out[unit, state[unit] - 1] = True
        item = dataclasses.replace(prob, lock_zone=lock_zone, lock_out=lock_out)
        try:
            new = solve_exact(item, sol.blm, gap=gap, time_limit=time_limit)
            values[unit] = sign * (new.objective_value - sol.objective_value)
        except InfeasibleError:
            values[unit] = np.inf
        except NoSolutionError:
            warnings.warn(
                f"No solution was found without unit {prob.pu_ids[unit]} in the time "
                "limit, so its replacement cost is missing.",
                RuntimeWarning,
                stacklevel=2,
            )
    return _unit_frame(
        prob,
        {"selected": (state > 0).astype(np.int32), "replace_cost": values},
        out_vec_file,
        out_vec_lyr,
        out_format,
        out_compress,
    )


def read_feature_values(prob: PrioritisationProblem) -> pd.DataFrame:
    """Amount of each feature in each unit, with missing values as 0."""
    return pd.DataFrame(
        {
            ft: pd.to_numeric(prob.gdf[ft]).to_numpy(dtype=np.float64, na_value=0.0)
            for ft in prob.feature_totals
        }
    )


def calc_rarity_richness(
    prob: PrioritisationProblem,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    presence: bool = False,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> pd.DataFrame:
    """
    Calculate the rarity-weighted richness of each planning unit: the sum over
    the features of the share of the feature's total that the unit holds
    (Williams et al., 1996). It is quick, needs no solve and takes no account
    of targets, costs, zones or which units complement each other.

    :param prob: The problem.
    :param out_vec_file: Optional output vector file.
    :param out_vec_lyr: Output layer name.
    :param presence: Use only whether the feature is present: each feature
                     then adds 1 / the number of units that hold it
                     (Default = ``False``).
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: DataFrame with one row per unit: ``pu_id``, ``richness`` (number
             of features present) and ``rarity_richness``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calc_rarity_richness(prob)
    """
    vals = read_feature_values(prob).to_numpy()
    present = vals > 0
    if presence:
        vals = present.astype(np.float64)
    total = vals.sum(axis=0)
    share = np.divide(vals, total, out=np.zeros_like(vals), where=total > 0)
    return _unit_frame(
        prob,
        {"richness": present.sum(axis=1), "rarity_richness": share.sum(axis=1)},
        out_vec_file,
        out_vec_lyr,
        out_format,
        out_compress,
    )


def calc_priority_rank(
    prob: PrioritisationProblem,
    selection: Union[PrioritisationSolution, str, np.ndarray],
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    n_steps: int = 10,
    gap: float = 0.01,
    time_limit: Optional[float] = None,
    out_table_file: Optional[Union[str, os.PathLike]] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rank the units of a solution by the order in which to acquire them as the
    budget grows in equal steps to the solution's cost. Each step adds the
    units that lower the target shortfalls (weighted by the targets'
    ``weight``) most, keeping those of the steps before. Boundary length and
    other limits are not used.

    :param prob: The problem.
    :param selection: A solution, a column name or an array of zone numbers.
    :param out_vec_file: Optional output vector file.
    :param out_vec_lyr: Output layer name.
    :param n_steps: Number of budget steps (Default = 10).
    :param gap: Relative gap of each solve (Default = 0.01).
    :param time_limit: Time limit of each solve in seconds.
    :param out_table_file: Optional output table file of the steps.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: Tuple of two DataFrames: the units (``pu_id``, ``priority``: the
             step in which the unit is added, 1 = first, 0 = not in the
             solution) and the steps (``step``, ``budget``, ``cost``,
             ``n_units``, ``targets_met``, ``mean_shortfall``).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        units, steps = prioritisation.calc_priority_rank(prob, sol, n_steps=5)
    """
    if n_steps < 1:
        raise rsgispy.RSGISPyException("n_steps must be at least 1.")
    state = as_state(prob, selection)
    units = np.nonzero(state)[0]
    if len(units) == 0:
        raise rsgispy.RSGISPyException("The selection is empty.")
    lock_out = np.ones_like(prob.lock_out)
    lock_out[units, state[units] - 1] = False
    total = float(prob.cost[units, state[units] - 1].sum())
    active = prob.target_amounts > 0
    current = np.where(prob.lock_zone == state, state, 0)
    rank = np.zeros(prob.n_units, dtype=np.int64)
    rank[current > 0] = 1
    rows = []
    for step in range(1, n_steps + 1):
        budget = total * step / n_steps
        if step == n_steps:
            new = state
        else:
            held_cost = float(
                prob.cost[current > 0, current[current > 0] - 1].sum()
            )
            item = dataclasses.replace(
                prob,
                objective="min_shortfall",
                budget=max(budget, held_cost) * (1.0 + 1e-9),
                lock_zone=current.copy(),
                lock_out=lock_out.copy(),
                allocate_all=False,
                max_cost=None,
                penalties={},
                constraints=(),
                constraint_vals=(),
                min_neighbours=None,
                connectivity=None,
            )
            new = solve_exact(item, 0.0, gap=gap, time_limit=time_limit).zone
        rank[(new > 0) & (rank == 0)] = step
        current = np.asarray(new, dtype=np.int64)
        held = calc_amounts_held(prob, current)
        sel = np.nonzero(current)[0]
        rows.append(
            {
                "step": step,
                "budget": budget,
                "cost": float(prob.cost[sel, current[sel] - 1].sum()),
                "n_units": len(sel),
                "targets_met": int(np.sum(calc_targets_met(prob, held) & active)),
                "mean_shortfall": (
                    float(calc_shortfalls(prob, held)[active].mean())
                    if np.any(active)
                    else 0.0
                ),
            }
        )
    steps = pd.DataFrame(rows)
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(steps, out_table_file)
    df = _unit_frame(
        prob, {"priority": rank}, out_vec_file, out_vec_lyr, out_format, out_compress
    )
    return df, steps


def _prob_enough(need: np.ndarray, others: np.ndarray, n_draw: int) -> np.ndarray:
    """
    Probability, for each unit, that ``n_draw`` units drawn at random from all
    the others hold at least ``need``. Uses a normal distribution with the
    mean and variance of a sample without replacement.
    """
    from scipy.special import ndtr  # pylint: disable=import-outside-toplevel

    n_others = len(others) - 1
    if n_draw <= 0 or n_draw > n_others:
        return (need <= 0).astype(np.float64)
    mean = (others.sum() - others) / n_others
    var = (np.sum(others**2) - others**2) / n_others - mean**2
    var = np.maximum(var, 0.0) * n_draw
    var *= (n_others - n_draw) / max(n_others - 1, 1)
    # Largest and smallest amount any such draw can hold: 0 and 1 are exact.
    order = np.sort(others)
    top, low = order[-n_draw:].sum(), order[:n_draw].sum()
    most = np.where(others >= order[-n_draw], top - others + order[-n_draw - 1], top)
    least = np.where(others <= order[n_draw - 1], low - others + order[n_draw], low)
    tol = 1e-9 * np.maximum(np.abs(need), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = ndtr((n_draw * mean - need) / np.sqrt(var))
    prob = np.where(var > 0, prob, n_draw * mean >= need - tol)
    prob = np.where(most < need - tol, 0.0, prob)
    return np.where(least >= need - tol, 1.0, prob)


def calc_ferrier_importance(
    prob: PrioritisationProblem,
    sol: Optional[PrioritisationSolution] = None,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    n_select: Optional[int] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> pd.DataFrame:
    """
    Estimate the irreplaceability of each planning unit (Ferrier et al.,
    2000): of all the combinations of ``n_select`` units that meet a target,
    the share that would miss it without this unit. 1 means the target cannot
    be met without it. The combinations are not enumerated: the amount they
    hold is taken to be normally distributed, which is poor for features found
    in very few units or combinations of very few units.

    Costs, boundaries and locked-in units are not used. Units that are locked
    out take no part and have the value 0.

    :param prob: A problem without management zones.
    :param sol: Solution whose number of units is used for ``n_select``.
    :param out_vec_file: Optional output vector file.
    :param out_vec_lyr: Output layer name.
    :param n_select: Number of units in a combination, if ``sol`` is not
                     given.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: DataFrame with one row per unit: ``pu_id``, ``irr_<target>`` for
             each target (missing if no combination of that size meets it),
             ``irr_max`` and ``irr_sum`` over the targets.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calc_ferrier_importance(prob, sol)
    """
    if prob.has_zones:
        raise rsgispy.RSGISPyException(
            "calc_ferrier_importance does not support management zones."
        )
    if (sol is None) == (n_select is None):
        raise rsgispy.RSGISPyException("Give either sol or n_select.")
    number = sol.n_selected if sol is not None else int(n_select)
    use = np.nonzero(prob.allowed[:, 0])[0]
    n_units = len(use)
    if not 1 <= number <= n_units:
        raise rsgispy.RSGISPyException(
            f"The number of units in a combination must be 1 to {n_units}."
        )
    columns: Dict[str, Any] = {}
    share = number / n_units
    for i, row in enumerate(prob.targets):
        if row.amount <= 0:
            continue
        amount = prob.amounts.getrow(i).toarray().ravel()[use]
        need = np.full(n_units, row.amount)
        # Combinations with the unit, the same ones without it, and those that
        # never held it, each as a share of all combinations.
        with_unit = share * _prob_enough(need - amount, amount, number - 1)
        removed = share * _prob_enough(need, amount, number - 1)
        without = (
            (1.0 - share) * _prob_enough(need, amount, number)
            if number < n_units
            else np.zeros(n_units)
        )
        total = with_unit + without
        irr = np.full(n_units, np.nan)
        good = total > 1e-300
        irr[good] = np.maximum(with_unit - removed, 0.0)[good] / total[good]
        irr[good & (amount <= 0)] = 0.0
        out = np.zeros(prob.n_units)
        out[use] = irr
        columns[f"irr_{row.label}"] = out
    if not columns:
        raise rsgispy.RSGISPyException("No target is above 0.")
    values = np.nan_to_num(np.column_stack(list(columns.values())))
    columns["irr_max"] = values.max(axis=1)
    columns["irr_sum"] = values.sum(axis=1)
    return _unit_frame(
        prob, columns, out_vec_file, out_vec_lyr, out_format, out_compress
    )


__all__ = [
    "calc_ferrier_importance",
    "calc_priority_rank",
    "calc_rarity_richness",
    "calc_replacement_cost",
    "calc_selection_frequency",
]
