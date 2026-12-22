"""
Comparing solutions and testing how much they depend on the data and settings.
"""

import dataclasses
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd

import rsgispy
import rsgispy.tools.tables
from rsgispy.modelling.prioritisation._calc import calc_amounts_held, calc_targets_met
from rsgispy.modelling.prioritisation.calibrate import describe_solution, try_solve
from rsgispy.modelling.prioritisation.evaluate import Selection
from rsgispy.modelling.prioritisation.importance import read_feature_values
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
    as_state,
    write_unit_columns,
)

OutFile = Optional[Union[str, os.PathLike]]


def _stack_states(
    prob: PrioritisationProblem,
    selections: Union[PrioritisationSolution, Mapping[str, Selection]],
) -> Tuple[List[str], np.ndarray]:
    """Names and zones of the selections to compare."""
    if isinstance(selections, PrioritisationSolution):
        if selections.run_zones is None:
            raise rsgispy.RSGISPyException(
                "Give a dictionary of selections, or a solution with several runs."
            )
        names = [str(i + 1) for i in range(len(selections.run_zones))]
        states = selections.run_zones.astype(np.int64)
    else:
        names = [str(name) for name in selections]
        states = np.asarray([as_state(prob, sel) for sel in selections.values()])
    if len(names) < 2:
        raise rsgispy.RSGISPyException("At least two selections are needed.")
    return names, states


def _jaccard(states: np.ndarray, n_zones: int) -> np.ndarray:
    """Jaccard similarity of each pair; units must be in the same zone."""
    both = np.zeros((len(states), len(states)))
    for zone in range(1, n_zones + 1):
        part = (states == zone).astype(np.float64)
        both += part @ part.T
    sel = (states > 0).astype(np.float64)
    either = sel.sum(axis=1)[:, None] + sel.sum(axis=1)[None, :] - sel @ sel.T
    return np.divide(both, either, out=np.ones_like(both), where=either > 0)


def _kappa(states: np.ndarray, n_zones: int) -> np.ndarray:
    """Cohen's kappa of each pair, with 'not selected' as a class."""
    n_units = states.shape[1]
    seen, chance = 0.0, 0.0
    for zone in range(n_zones + 1):
        part = (states == zone).astype(np.float64)
        share = part.mean(axis=1)
        seen = seen + part @ part.T / n_units
        chance = chance + np.outer(share, share)
    one = np.isclose(chance, 1.0)
    out = np.divide(seen - chance, 1.0 - chance, out=np.zeros_like(seen), where=~one)
    # Both select nothing, or everything: full agreement.
    return np.where(one, 1.0, out)


def compare_solutions(
    prob: PrioritisationProblem,
    selections: Union[PrioritisationSolution, Mapping[str, Selection]],
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
    *,
    n_groups: Optional[int] = None,
    max_distance: float = 0.5,
    out_table_file: OutFile = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare selections in pairs and put similar ones into groups.

    With management zones, units agree only if they are in the same zone.
    Cohen's kappa is unreliable for selections of very different size; a
    warning is given if one has over twice as many units as another.

    :param prob: The problem.
    :param selections: Dictionary of selections by name (each a solution, a
                       column name or an array of zone numbers), or a solution
                       with several runs, which are compared with each other.
    :param out_vec_file: Optional output vector file: the planning units with
                         ``n_selected`` (number of the selections with the
                         unit) and ``differs`` (1 where they do not all agree).
    :param out_vec_lyr: Output layer name.
    :param n_groups: Number of groups to make. By default groups are formed so
                     that their mean distance is below ``max_distance``.
    :param max_distance: Largest mean Jaccard distance (1 - similarity)
                         between groups that are joined (Default = 0.5).
    :param out_table_file: Optional output table file of the pairs.
    :return: Tuple of two DataFrames: the pairs (``name1``, ``name2``,
             ``n_both``, ``n_only1``, ``n_only2``, ``jaccard``, ``kappa``) and
             the selections (``name``, ``n_units``, ``group``,
             ``mean_jaccard`` with the others).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        pairs, groups = prioritisation.compare_solutions(
            prob, {"cheap": sol1, "compact": sol2, "existing": "protected"}
        )
    """
    from scipy.cluster import hierarchy  # pylint: disable=import-outside-toplevel

    names, states = _stack_states(prob, selections)
    sel = states > 0
    number = sel.sum(axis=1)
    if number.max() > 2 * max(number.min(), 1):
        warnings.warn(
            "The selections differ over twofold in their number of units, so kappa "
            "is unreliable; use the Jaccard similarity.",
            UserWarning,
            stacklevel=2,
        )
    jaccard = _jaccard(states, prob.n_zones)
    kappa = _kappa(states, prob.n_zones)
    one, two = np.triu_indices(len(names), 1)
    both = sel.astype(np.float64) @ sel.T.astype(np.float64)
    pairs = pd.DataFrame(
        {
            "name1": np.asarray(names, dtype=object)[one],
            "name2": np.asarray(names, dtype=object)[two],
            "n_both": both[one, two].astype(np.int64),
            "n_only1": (number[one] - both[one, two]).astype(np.int64),
            "n_only2": (number[two] - both[one, two]).astype(np.int64),
            "jaccard": jaccard[one, two],
            "kappa": kappa[one, two],
        }
    )
    tree = hierarchy.linkage(np.clip(1.0 - jaccard[one, two], 0, None), "average")
    if n_groups is not None:
        group = hierarchy.fcluster(tree, n_groups, "maxclust")
    else:
        group = hierarchy.fcluster(tree, max_distance, "distance")
    groups = pd.DataFrame(
        {
            "name": names,
            "n_units": number,
            "group": group.astype(np.int64),
            "mean_jaccard": (jaccard.sum(axis=1) - 1.0) / (len(names) - 1),
        }
    )
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(pairs, out_table_file)
    if out_vec_file is not None:
        columns = {
            "n_selected": sel.sum(axis=0),
            "differs": np.any(states != states[0], axis=0).astype(np.int32),
        }
        write_unit_columns(prob, columns, out_vec_file, out_vec_lyr)
    return pairs, groups


def compare_selection_frequencies(
    freqs: Mapping[str, Any], *, out_table_file: OutFile = None
) -> pd.DataFrame:
    """
    Compare selection frequencies in pairs, e.g. of two scenarios.

    :param freqs: Dictionary by name of tables from
                  :func:`calc_selection_frequency`, or arrays with one value
                  per unit in the same order.
    :param out_table_file: Optional output table file.
    :return: DataFrame with one row per pair: ``name1``, ``name2``,
             ``pearson``, ``spearman`` (missing if a frequency is constant),
             ``mean_change`` and ``max_change`` (absolute differences).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.compare_selection_frequencies(
            {"with locks": freq1, "without locks": freq2}
        )
    """
    if len(freqs) < 2:
        raise rsgispy.RSGISPyException("At least two frequencies are needed.")
    vals = {
        str(name): np.asarray(
            freq["sel_freq"] if isinstance(freq, pd.DataFrame) else freq,
            dtype=np.float64,
        )
        for name, freq in freqs.items()
    }
    if len({arr.shape for arr in vals.values()}) > 1:
        raise rsgispy.RSGISPyException(
            "The frequencies must be of the same planning units."
        )
    df = pd.DataFrame(vals)
    names = list(vals)
    rows = []
    for i, one in enumerate(names):
        for two in names[i + 1 :]:
            change = (df[one] - df[two]).abs()
            constant = df[one].nunique() < 2 or df[two].nunique() < 2
            ranks = df[[one, two]].rank()
            rows.append(
                {
                    "name1": one,
                    "name2": two,
                    "pearson": np.nan if constant else df[one].corr(df[two]),
                    "spearman": np.nan if constant else ranks[one].corr(ranks[two]),
                    "mean_change": float(change.mean()),
                    "max_change": float(change.max()),
                }
            )
    out = pd.DataFrame(rows)
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(out, out_table_file)
    return out


def _perturb(
    prob: PrioritisationProblem,
    values: pd.DataFrame,
    cost_error: float,
    amount_error: Mapping[str, float],
    rng: Any,
) -> PrioritisationProblem:
    """A copy of the problem with random errors in costs and amounts."""
    factors = {
        ft: np.maximum(1.0 + rng.normal(0.0, amount_error[ft], prob.n_units), 0.0)
        for ft in values.columns
    }
    cost = prob.cost * np.maximum(
        1.0 + rng.normal(0.0, cost_error, (prob.n_units, 1)), 0.0
    )
    totals = {ft: float((values[ft] * factors[ft]).sum()) for ft in values.columns}
    amounts = prob.amounts.copy().astype(np.float64)
    rows = []
    for i, row in enumerate(prob.targets):
        if row.kind == "amount":
            part = slice(amounts.indptr[i], amounts.indptr[i + 1])
            units = amounts.indices[part] // prob.n_zones
            amounts.data[part] *= factors[row.feature][units]
            change = {"total": totals[row.feature]}
            if row.prop is not None:
                change["amount"] = row.prop * totals[row.feature]
            row = dataclasses.replace(row, **change)
        rows.append(row)
    return dataclasses.replace(
        prob, cost=cost, amounts=amounts, targets=tuple(rows), feature_totals=totals
    )


def _drop_features(
    prob: PrioritisationProblem, features: Sequence[str]
) -> PrioritisationProblem:
    """Track a group of features instead of giving them targets."""
    rows = [
        dataclasses.replace(row, amount=0.0, prop=None if row.prop is None else 0.0)
        if row.feature in features
        else row
        for row in prob.targets
    ]
    return dataclasses.replace(prob, targets=tuple(rows))


def run_sensitivity(  # pylint: disable=too-many-arguments,too-many-locals
    prob: PrioritisationProblem,
    blm: float = 0.0,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
    *,
    n_runs: int = 20,
    cost_error: float = 0.1,
    amount_error: Union[float, Mapping[str, float]] = 0.1,
    feature_groups: Optional[Mapping[str, Sequence[str]]] = None,
    blm_factors: Sequence[float] = (0.5, 2.0),
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
    out_table_file: OutFile = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Test how much a solution depends on the data and settings, by solving the
    problem again with

    * random errors in the costs and feature amounts, ``n_runs`` times: each
      value is multiplied by ``1 + a normal error`` (not below 0), independent
      for each unit. Relative targets follow the new totals;
    * each group of features left out in turn, which shows which groups drive
      the cost and the map;
    * the boundary length modifier multiplied by each of ``blm_factors``.

    Errors in real data are often similar in neighbouring units, and then
    matter more than independent ones.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :param out_vec_file: Optional output vector file of the unit table.
    :param out_vec_lyr: Output layer name.
    :param n_runs: Number of solves with random errors (Default = 20).
    :param cost_error: Standard deviation of the relative error of the costs
                       (Default = 0.1).
    :param amount_error: The same for the feature amounts: one value, or a
                         dictionary by feature (0 for those left out).
    :param feature_groups: Optional groups of features to leave out, by name.
    :param blm_factors: Multipliers of ``blm``; not used if ``blm`` is 0.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options.
    :param rnd_seed: Seed of the random errors.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :param out_table_file: Optional output table file of the scenarios.
    :return: Tuple of two DataFrames: the scenarios (``scenario``, ``kind``:
             ``'base'``, ``'error'``, ``'without'`` or ``'blm'``, the columns
             of :func:`calibrate_blm`, ``jaccard``: similarity to the base
             solution, and ``base_targets_met``: targets of the scenario the
             base solution meets) and the units (``pu_id``, ``base``: selected
             in the base solution, ``error_freq``: share of the solutions with
             random errors that select the unit, and ``scenario_freq``: the
             same for every scenario but the base).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        scenarios, units = prioritisation.run_sensitivity(
            prob, blm=0.01, amount_error={"mangrove_ha": 0.15}, rnd_seed=42,
            feature_groups={"marine": ["seagrass_ha", "reef_ha"]},
        )
    """
    values = read_feature_values(prob)
    if isinstance(amount_error, Mapping):
        unknown = sorted(set(amount_error) - set(values.columns))
        if unknown:
            raise rsgispy.RSGISPyException(f"amount_error has no features {unknown}.")
        errors = {ft: float(amount_error.get(ft, 0.0)) for ft in values.columns}
    else:
        errors = {ft: float(amount_error) for ft in values.columns}
    if n_runs < 0 or cost_error < 0 or min(errors.values()) < 0:
        raise rsgispy.RSGISPyException("n_runs and the errors must not be negative.")
    groups = dict(feature_groups or {})
    for name, features in groups.items():
        unknown = sorted(set(features) - set(values.columns))
        if isinstance(features, str) or unknown:
            raise rsgispy.RSGISPyException(
                f"The group '{name}' must be a list of features of the problem."
            )
    rng = np.random.default_rng(rnd_seed)
    scenarios: List[Tuple[str, str, PrioritisationProblem, float]] = [
        ("base", "base", prob, blm)
    ]
    for i in range(n_runs):
        item = _perturb(prob, values, cost_error, errors, rng)
        scenarios.append((f"error {i + 1}", "error", item, blm))
    for name, features in groups.items():
        scenarios.append(
            (f"without {name}", "without", _drop_features(prob, features), blm)
        )
    if blm > 0:
        for val in blm_factors:
            scenarios.append((f"blm x {val:g}", "blm", prob, blm * val))

    rows: List[Dict[str, Any]] = []
    states: List[Optional[np.ndarray]] = []
    tqdm = rsgispy.get_tqdm()
    for name, kind, item, mod in tqdm(scenarios, disable=not use_pbar):
        sol, status = try_solve(item, mod, solver, solver_kwargs)
        if sol is None and kind == "base":
            raise rsgispy.RSGISPyException(f"The problem was not solved: {status}.")
        states.append(None if sol is None else sol.zone)
        base = states[0]
        active = item.target_amounts > 0
        met = calc_targets_met(item, calc_amounts_held(item, base)) & active
        rows.append(
            {
                "scenario": name,
                "kind": kind,
                **describe_solution(item, sol, status),
                "jaccard": (
                    np.nan
                    if sol is None
                    else _jaccard(np.asarray([base, sol.zone]), prob.n_zones)[0, 1]
                ),
                "base_targets_met": int(met.sum()),
            }
        )
    df = pd.DataFrame(rows)
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)

    def freq(kinds: Sequence[str]) -> np.ndarray:
        found = [
            state > 0
            for state, kind in zip(states, df["kind"])
            if state is not None and kind in kinds
        ]
        return np.mean(found, axis=0) if found else np.full(prob.n_units, np.nan)

    columns = {
        "base": (states[0] > 0).astype(np.int32),
        "error_freq": freq(["error"]),
        "scenario_freq": freq(["error", "without", "blm"]),
    }
    if out_vec_file is not None:
        write_unit_columns(prob, columns, out_vec_file, out_vec_lyr)
    units = pd.DataFrame(columns)
    units.insert(0, "pu_id", prob.pu_ids)
    return df, units


def calc_lock_cost(
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
) -> pd.DataFrame:
    """
    Calculate the extra cost caused by locked-in and locked-out units, by
    solving the problem with and without them.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options. The differences are only reliable to
                          about the ``gap`` of the exact solver.
    :param out_table_file: Optional output table file.
    :return: DataFrame with one row per case (``'no locks'``,
             ``'locked in only'``, ``'locked out only'``, ``'all locks'``;
             only those that apply): ``case``, the columns of
             :func:`calibrate_blm`, and ``extra_cost`` and
             ``extra_cost_percent`` compared with no locks.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calc_lock_cost(prob, solver_kwargs={"gap": 0.01})
    """
    has_in, has_out = bool(np.any(prob.lock_zone > 0)), bool(np.any(prob.lock_out))
    if not has_in and not has_out:
        raise rsgispy.RSGISPyException("The problem has no locked units.")
    cases = [("no locks", False, False)]
    if has_in and has_out:
        cases += [("locked in only", True, False), ("locked out only", False, True)]
    cases.append(("all locks", has_in, has_out))
    rows = []
    for name, keep_in, keep_out in cases:
        item = dataclasses.replace(
            prob,
            lock_zone=prob.lock_zone if keep_in else np.zeros_like(prob.lock_zone),
            lock_out=prob.lock_out if keep_out else np.zeros_like(prob.lock_out),
        )
        sol, status = try_solve(item, blm, solver, solver_kwargs)
        rows.append({"case": name, **describe_solution(item, sol, status)})
    df = pd.DataFrame(rows)
    df["extra_cost"] = df["cost"] - df["cost"].iloc[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["extra_cost_percent"] = 100.0 * df["extra_cost"] / df["cost"].iloc[0]
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    return df


__all__ = [
    "calc_lock_cost",
    "compare_selection_frequencies",
    "compare_solutions",
    "run_sensitivity",
]
