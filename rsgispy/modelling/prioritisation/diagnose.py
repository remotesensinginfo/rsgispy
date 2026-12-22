"""
Finding out why a prioritisation problem has no solution.
"""

import dataclasses
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from rsgispy.modelling.prioritisation._calc import calc_amounts_held
from rsgispy.modelling.prioritisation.exact import InfeasibleError, solve_exact
from rsgispy.modelling.prioritisation.problem import PrioritisationProblem

_Change = Callable[[PrioritisationProblem], PrioritisationProblem]


def _drop_target(index: int) -> _Change:
    def change(prob: PrioritisationProblem) -> PrioritisationProblem:
        rows = list(prob.targets)
        rows[index] = dataclasses.replace(rows[index], amount=0.0)
        return dataclasses.replace(prob, targets=tuple(rows))

    return change


def _drop_constraint(value: int) -> _Change:
    """Remove one linear constraint, found by identity."""

    def change(prob: PrioritisationProblem) -> PrioritisationProblem:
        keep = [i for i, limit in enumerate(prob.constraints) if id(limit) != value]
        return dataclasses.replace(
            prob,
            constraints=tuple(prob.constraints[i] for i in keep),
            constraint_vals=tuple(prob.constraint_vals[i] for i in keep),
        )

    return change


def _set(**kwargs: Any) -> _Change:
    return lambda prob: dataclasses.replace(prob, **kwargs)


def _list_items(prob: PrioritisationProblem) -> List[Tuple[str, str, _Change]]:
    """Every part of the problem that can cause a conflict."""
    items: List[Tuple[str, str, _Change]] = []
    if np.any(prob.lock_zone > 0):
        zero = np.zeros_like(prob.lock_zone)
        items.append(("locked in", "lock", _set(lock_zone=zero)))
    if np.any(prob.lock_out):
        none = np.zeros_like(prob.lock_out)
        items.append(("locked out", "lock", _set(lock_out=none)))
    if prob.max_cost is not None:
        items.append((f"max_cost {prob.max_cost:g}", "limit", _set(max_cost=None)))
    if prob.budget is not None:
        items.append(("budget", "limit", _set(budget=float(prob.cost.sum()))))
    if prob.min_neighbours is not None:
        items.append(
            (
                f"min_neighbours {prob.min_neighbours}",
                "limit",
                _set(min_neighbours=None),
            )
        )
    if prob.allocate_all:
        items.append(("allocate_all", "limit", _set(allocate_all=False)))
    for limit in prob.constraints:
        name = f"{limit.col or 'number of units'} {limit.sense} {limit.value:g}"
        if limit.zones is not None:
            name += f" [{', '.join(limit.zones)}]"
        items.append((name, "limit", _drop_constraint(id(limit))))
    if prob.objective == "min_set":
        for i, row in enumerate(prob.targets):
            if row.amount > 0:
                items.append((row.label, "target", _drop_target(i)))
    return items


def _is_feasible(prob: PrioritisationProblem, time_limit: float) -> bool:
    """Whether any selection satisfies the problem, whatever it costs."""
    try:
        solve_exact(prob, 0.0, gap=0.99, time_limit=time_limit)
    except InfeasibleError:
        return False
    return True


def _most_achievable(
    prob: PrioritisationProblem, index: int, time_limit: float
) -> float:
    """Most of one target under the locks and limits, ignoring the others."""
    rows = [
        dataclasses.replace(row, kind="amount", weight=float(i == index), amount=0.0)
        for i, row in enumerate(prob.targets)
    ]
    budget = prob.budget if prob.budget is not None else float(prob.cost.sum())
    alone = dataclasses.replace(
        prob,
        targets=tuple(rows),
        objective="max_utility",
        budget=budget,
        penalties={},
        connectivity=None,
    )
    try:
        sol = solve_exact(alone, 0.0, gap=0.001, time_limit=time_limit)
    except InfeasibleError:
        return float("nan")
    return float(calc_amounts_held(prob, sol.zone)[index])


def diagnose_infeasibility(
    prob: PrioritisationProblem, *, time_limit: float = 60.0
) -> pd.DataFrame:
    """
    Explain why a problem has no solution. Finds a smallest set of targets,
    locks and limits that conflict: relaxing any one of them removes that
    conflict (others may remain). Also gives the most of each target that is
    possible with the locks and limits, ignoring the other targets.

    Make the problem with ``check_targets=False`` if :func:`create_problem`
    rejects its targets.

    :param prob: The problem.
    :param time_limit: Time limit in seconds of each of the solves. There is
                       up to about one per target, lock type and limit, and
                       one more per target (Default = 60).
    :return: DataFrame with one row per target, lock type and limit:
             ``item``, ``kind`` (``'target'``, ``'lock'`` or ``'limit'``),
             ``in_conflict``, ``target``, ``achievable`` (amounts) and
             ``achievable_prop`` (of the feature's total). Nothing is in
             conflict if the problem can be solved. ``achievable`` is missing
             if the locks and limits conflict on their own.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prob = prioritisation.create_problem(
            "pus.gpkg", "pus", {"mangrove_ha": 0.9}, lock_out_col="urban",
            max_cost=100, check_targets=False,
        )
        report = prioritisation.diagnose_infeasibility(prob)
        print(report[report["in_conflict"]])
    """
    items = _list_items(prob)
    in_conflict: Dict[str, bool] = {}
    current = prob
    if _is_feasible(prob, time_limit):
        in_conflict = {name: False for name, _, _ in items}
    else:
        # Drop each item in turn: if the rest still conflict it is not needed.
        for name, _, change in items:
            reduced = change(current)
            if _is_feasible(reduced, time_limit):
                in_conflict[name] = True
            else:
                in_conflict[name] = False
                current = reduced
    rows = []
    index = {row.label: i for i, row in enumerate(prob.targets)}
    for name, kind, _ in items:
        out = {"item": name, "kind": kind, "in_conflict": in_conflict[name]}
        if kind == "target":
            row = prob.targets[index[name]]
            best = _most_achievable(prob, index[name], time_limit)
            out["target"] = row.amount
            out["achievable"] = best
            out["achievable_prop"] = best / row.total if row.total > 0 else np.nan
        rows.append(out)
    return pd.DataFrame(
        rows,
        columns=[
            "item",
            "kind",
            "in_conflict",
            "target",
            "achievable",
            "achievable_prop",
        ],
    )


__all__ = ["diagnose_infeasibility"]
