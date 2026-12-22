"""
Solving prioritisation problems and writing solutions.
"""

import dataclasses
import os
from typing import Any, Dict, List, Mapping, Optional, Union
import warnings

import numpy as np

import rsgispy
import rsgispy.tools.jsonio
from rsgispy.modelling.prioritisation.annealing import (
    make_run_table,
    solve_problem_annealing,
    solve_problem_greedy,
)
from rsgispy.modelling.prioritisation.exact import (
    InfeasibleError,
    NoSolutionError,
    objective_terms,
    solve_exact,
)
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
    create_problem,
    write_unit_columns,
    zone_to_columns,
)
from rsgispy.modelling.prioritisation.targets import TargetInput
from rsgispy.vectorprocess import VectorInput

SOLVERS = ("exact", "annealing", "greedy")


def _warn_large(prob: PrioritisationProblem, blm: float) -> None:
    """Warn when the exact solver is unlikely to finish."""
    if blm <= 0 and prob.connectivity is None:
        return
    limit = 20000 if prob.n_zones == 1 else 2500
    if prob.n_units > limit:
        warnings.warn(
            f"The exact solver may find no solution for {prob.n_units} units and "
            f"{prob.n_zones} zone(s) with a boundary or connectivity penalty, and may "
            "run past its time limit. Consider solver='annealing'.",
            RuntimeWarning,
            stacklevel=3,
        )


def solve_problem(
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    solver: str = "exact",
    gap: float = 0.05,
    time_limit: Optional[float] = None,
    **solver_kwargs: Any,
) -> PrioritisationSolution:
    """
    Solve a prioritisation problem.

    :param prob: The problem, from :func:`create_problem`.
    :param blm: Boundary length modifier: the cost of one unit of boundary
                length. 0 (Default) ignores the boundary.
    :param solver: ``'exact'`` (Default), a mixed integer linear programme
                   that reports how far the solution can be from the best one;
                   ``'annealing'`` (:func:`solve_problem_annealing`), for
                   large problems and selection frequencies; or ``'greedy'``
                   (:func:`solve_problem_greedy`), a quick baseline.
    :param gap: Exact solver: stop when the solution is proven to be within
                this proportion of the best possible value (Default = 0.05).
    :param time_limit: Exact solver: time limit in seconds. Large problems can
                       run past it. A solution found by then is returned with
                       a warning; if there is none an error is raised.
    :param solver_kwargs: Options of the annealing or greedy solver.
    :return: :class:`PrioritisationSolution`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prob = prioritisation.create_problem(
            "pus.gpkg", "pus", {"mangrove_ha": 0.3}, cost_col="cost"
        )
        sol = prioritisation.solve_problem(prob, blm=0.01, gap=0.02)
    """
    if solver == "exact":
        _warn_large(prob, blm)
        return solve_exact(prob, blm, gap=gap, time_limit=time_limit, **solver_kwargs)
    if solver == "annealing":
        return solve_problem_annealing(prob, blm, **solver_kwargs)
    if solver == "greedy":
        return solve_problem_greedy(prob, blm, **solver_kwargs)
    raise rsgispy.RSGISPyException(f"solver must be one of {SOLVERS}, not '{solver}'.")


def gen_solution_portfolio(  # pylint: disable=too-many-locals
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    n_solutions: int = 10,
    min_difference: float = 0.05,
    max_increase: Optional[float] = None,
    gap: float = 0.05,
    time_limit: Optional[float] = None,
    use_pbar: bool = True,
) -> PrioritisationSolution:
    """
    Find several different good solutions with the exact solver, by excluding
    the solutions found so far and solving again.

    The share of a portfolio that selects a unit is not the same as Marxan's
    selection frequency, which comes from independent random runs.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :param n_solutions: Number of solutions to find (Default = 10).
    :param min_difference: Difference from each earlier solution (selected
                           units that leave their zone, and units added): a
                           share of the units selected in the first solution
                           if below 1 (Default = 0.05), otherwise a number of
                           units. At least one unit always differs.
    :param max_increase: Optionally stop when the objective is worse than that
                         of the first solution by more than this proportion.
    :param gap: Relative gap of each solve (Default = 0.05). A solution can be
                better than an earlier one, by up to about this.
    :param time_limit: Time limit of each solve in seconds.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: The best :class:`PrioritisationSolution`, with all of them in
             ``run_zones`` and ``run_table`` (``score`` is the objective,
             negative if it is maximised). There can be fewer than asked for.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        sol = prioritisation.gen_solution_portfolio(prob, n_solutions=5)
        prioritisation.write_solution(prob, sol, "sols.gpkg", "sols", n_best=5)
    """
    if n_solutions < 1 or min_difference < 0:
        raise rsgispy.RSGISPyException(
            "n_solutions must be at least 1 and min_difference not negative."
        )
    _warn_large(prob, blm)
    sign = -1.0 if prob.objective in ("max_features", "max_utility") else 1.0
    sols: List[PrioritisationSolution] = []
    differ = 1
    tqdm = rsgispy.get_tqdm()
    for i in tqdm(range(n_solutions), disable=not use_pbar):
        try:
            sol = solve_exact(
                prob,
                blm,
                gap=gap,
                time_limit=time_limit,
                exclude=[item.zone for item in sols],
                min_difference=differ,
            )
        except (InfeasibleError, NoSolutionError) as err:
            if i == 0:
                raise
            reason = (
                "no other solution differs enough"
                if isinstance(err, InfeasibleError)
                else "the time limit was reached"
            )
            warnings.warn(
                f"The portfolio has {i} solutions, not {n_solutions}: {reason}.",
                UserWarning,
                stacklevel=2,
            )
            break
        if i == 0:
            if min_difference < 1:
                differ = max(int(np.ceil(min_difference * sol.n_selected)), 1)
            else:
                differ = int(min_difference)
        elif max_increase is not None:
            first = sols[0].objective_value
            worse = sign * (sol.objective_value - first)
            if worse > max_increase * abs(first) + 1e-9:
                break
        sols.append(sol)
    states = np.asarray([sol.zone for sol in sols], dtype=np.int16)
    table = make_run_table(
        prob,
        states.astype(np.int64),
        objective_terms(prob, blm),
        np.zeros(len(prob.targets)),
    )
    table["score"] = [sign * sol.objective_value for sol in sols]
    best = int(table["score"].argmin())
    table["best"] = table["lowest_score"] = np.arange(len(sols)) == best
    return dataclasses.replace(
        sols[best],
        run_time=float(sum(sol.run_time for sol in sols)),
        settings={
            **sols[best].settings,
            "n_solutions": n_solutions,
            "min_difference": differ,
            "max_increase": max_increase,
        },
        run_zones=states,
        run_table=table,
    )


def _settings_record(
    prob: PrioritisationProblem, sol: PrioritisationSolution
) -> Dict[str, Any]:
    """Everything needed to describe and repeat a solution."""
    return {
        "rsgispy_version": rsgispy.__version__,
        "solver": {
            "name": sol.solver,
            "status": sol.status,
            "blm": sol.blm,
            "gap": sol.gap,
            "run_time_s": sol.run_time,
            "rnd_seed": sol.rnd_seed,
            "settings": sol.settings,
        },
        "problem": {
            "n_units": prob.n_units,
            "zones": list(prob.zone_names) if prob.has_zones else None,
            "zone_compat": prob.zone_compat if prob.has_zones else None,
            "allocate_all": prob.allocate_all,
            "objective": prob.objective,
            "budget": prob.budget,
            "max_cost": prob.max_cost,
            "penalties": dict(prob.penalties),
            "linear_constraints": [
                {
                    "col": limit.col,
                    "sense": limit.sense,
                    "value": limit.value,
                    "zones": limit.zones,
                }
                for limit in prob.constraints
            ],
            "min_neighbours": prob.min_neighbours,
            "edge_factor": prob.edge_factor,
            "connectivity_weight": (
                prob.connectivity_weight if prob.connectivity is not None else None
            ),
            "n_locked_in": int((prob.lock_zone > 0).sum()),
            "n_locked_out": int(prob.lock_out.all(axis=1).sum()),
        },
        "targets": [
            {
                "label": row.label,
                "feature": row.feature,
                "kind": row.kind,
                "amount": row.amount,
                "proportion": row.prop,
                "total": row.total,
                "spf": row.spf,
                "weight": row.weight,
                "met": bool(met),
            }
            for row, met in zip(prob.targets, sol.targets_met)
        ],
        "result": {
            "n_selected": sol.n_selected,
            "cost": sol.cost,
            "boundary": sol.boundary,
            "objective_value": sol.objective_value,
        },
    }


def _next_best(sol: PrioritisationSolution, number: int) -> List[np.ndarray]:
    """The best runs after the solution itself that differ from each other."""
    if sol.run_zones is None or sol.run_table is None:
        raise rsgispy.RSGISPyException(
            "n_best needs a solution with several runs (annealing or a portfolio)."
        )
    table = sol.run_table.sort_values(
        ["all_targets_met", "score"], ascending=[False, True], kind="stable"
    )
    found = [np.asarray(sol.zone)]
    for i in table.index:
        state = sol.run_zones[i].astype(np.int64)
        if not any(np.array_equal(state, other) for other in found):
            found.append(state)
        if len(found) > number:
            break
    if len(found) <= number:
        warnings.warn(
            f"There are only {len(found)} different solutions to write.",
            UserWarning,
            stacklevel=3,
        )
    return found[1:]


def write_solution(
    prob: PrioritisationProblem,
    sol: PrioritisationSolution,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    selected_col: str = "selected",
    zone_col: str = "zone",
    n_best: int = 1,
    out_settings_file: Optional[Union[str, os.PathLike]] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> Optional[Any]:
    """
    Write a solution to a copy of the planning units: a 0/1 column and, with
    management zones, a text column with the zone names.

    :param prob: The problem.
    :param sol: The solution.
    :param out_vec_file: Output vector file, or ``None`` to return a
                         :class:`geopandas.GeoDataFrame`.
    :param out_vec_lyr: Output layer name.
    :param selected_col: Name of the 0/1 column (Default = ``'selected'``).
    :param zone_col: Name of the zone column (Default = ``'zone'``).
    :param n_best: Also write the next best runs of an annealing solution, or
                   members of a portfolio, up to this number in all, as
                   ``<selected_col>_2`` (and ``<zone_col>_2``) and so on. The
                   best solution is one of many good ones, so it is good
                   practice to show several (Default = 1).
    :param out_settings_file: Optional JSON file recording the settings,
                              targets and result, so the run can be repeated.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: GeoDataFrame if ``out_vec_file`` is ``None``, else ``None``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prioritisation.write_solution(
            prob, sol, "solution.gpkg", "solution", out_settings_file="run.json"
        )
    """
    if out_settings_file is not None:
        rsgispy.tools.jsonio.write_dict_to_json(
            rsgispy.tools.jsonio.to_json_compatible(_settings_record(prob, sol)),
            os.fspath(out_settings_file),
        )
    columns = zone_to_columns(prob, sol.zone, selected_col, zone_col)
    if n_best > 1:
        for i, state in enumerate(_next_best(sol, n_best - 1)):
            columns.update(
                zone_to_columns(
                    prob, state, f"{selected_col}_{i + 2}", f"{zone_col}_{i + 2}"
                )
            )
    return write_unit_columns(
        prob,
        columns,
        out_vec_file,
        out_vec_lyr,
        out_format,
        out_compress,
    )


def run_prioritisation(  # pylint: disable=too-many-arguments
    vec_file: VectorInput,
    vec_lyr: Optional[str],
    targets: Mapping[str, TargetInput],
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    cost_col: Optional[str] = None,
    lock_in_col: Optional[str] = None,
    lock_out_col: Optional[str] = None,
    blm: float = 0.0,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    selected_col: str = "selected",
    zone_col: str = "zone",
    out_settings_file: Optional[Union[str, os.PathLike]] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
    **problem_kwargs: Any,
) -> Optional[Any]:
    """
    Select planning units that meet the targets, in one call:
    :func:`create_problem`, :func:`solve_problem` and :func:`write_solution`.

    :param vec_file: Planning units: a vector file path or
                     :class:`geopandas.GeoDataFrame`.
    :param vec_lyr: Layer name, or ``None``.
    :param targets: Dictionary of feature column to its target.
    :param out_vec_file: Output vector file, or ``None`` to return a
                         :class:`geopandas.GeoDataFrame`.
    :param out_vec_lyr: Output layer name.
    :param cost_col: Cost column (Default = a cost of 1 for every unit).
    :param lock_in_col: Binary column of units that must be selected.
    :param lock_out_col: Binary column of units that cannot be selected.
    :param blm: Boundary length modifier (Default = 0).
    :param solver: The solver, as in :func:`solve_problem`.
    :param solver_kwargs: Optional dictionary of solver options.
    :param selected_col: Name of the 0/1 output column.
    :param zone_col: Name of the output column of zone names.
    :param out_settings_file: Optional JSON file recording the settings.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :param problem_kwargs: Other options of :func:`create_problem`, such as
                           ``zones`` and ``edge_factor``.
    :return: GeoDataFrame if ``out_vec_file`` is ``None``, else ``None``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prioritisation.run_prioritisation(
            "planning_units.gpkg",
            "pus",
            targets={"mangrove_ha": 0.3, "seagrass_ha": 0.2},
            out_vec_file="solution.gpkg",
            out_vec_lyr="solution",
            cost_col="cost",
            lock_in_col="protected",
            blm=0.01,
        )
    """
    prob = create_problem(
        vec_file,
        vec_lyr,
        targets,
        cost_col=cost_col,
        lock_in_col=lock_in_col,
        lock_out_col=lock_out_col,
        **problem_kwargs,
    )
    sol = solve_problem(prob, blm, solver=solver, **dict(solver_kwargs or {}))
    return write_solution(
        prob,
        sol,
        out_vec_file,
        out_vec_lyr,
        selected_col=selected_col,
        zone_col=zone_col,
        out_settings_file=out_settings_file,
        out_format=out_format,
        out_compress=out_compress,
    )
