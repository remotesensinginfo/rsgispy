"""
Calibrating the parameters of prioritisation problems: the boundary length
modifier, species penalty factors, annealing settings, targets, penalties and
zone compatibility.
"""

# pylint: disable=too-many-lines,too-many-arguments,too-many-locals
import dataclasses
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import shapely

import rsgispy
import rsgispy.tools.tables
from rsgispy.modelling.prioritisation import plots
from rsgispy.modelling.prioritisation._calc import (
    calc_n_patches,
    calc_targets_met,
    can_calc_boundary,
)
from rsgispy.modelling.prioritisation.annealing import solve_problem_annealing
from rsgispy.modelling.prioritisation.evaluate import calc_zone_adjacency
from rsgispy.modelling.prioritisation.exact import (
    InfeasibleError,
    NoSolutionError,
    solve_exact,
)
from rsgispy.modelling.prioritisation.importance import get_runs
from rsgispy.modelling.prioritisation.problem import (
    SINGLE_ZONE,
    PrioritisationProblem,
    PrioritisationSolution,
    TargetRow,
    make_compat_matrix,
    with_targets,
    write_unit_columns,
    zone_to_columns,
)
from rsgispy.modelling.prioritisation.solve import solve_problem

OutFile = Optional[Union[str, os.PathLike]]


# --- shared helpers ----------------------------------------------------------


def try_solve(
    prob: PrioritisationProblem, blm: float, solver: str, solver_kwargs: Any
) -> Tuple[Optional[PrioritisationSolution], str]:
    """Solve, returning ``None`` and the reason when there is no solution."""
    kwargs = dict(solver_kwargs or {})
    if solver == "annealing":
        kwargs.setdefault("use_pbar", False)
    try:
        with warnings.catch_warnings():
            # The status column reports these instead.
            warnings.filterwarnings("ignore", category=RuntimeWarning, module="rsgispy")
            warnings.filterwarnings("ignore", message="No run meets every target")
            warnings.filterwarnings("ignore", message="The exact solver stopped")
            sol = solve_problem(prob, blm, solver=solver, **kwargs)
    except InfeasibleError:
        return None, "infeasible"
    except NoSolutionError:
        return None, "no_solution"
    return sol, sol.status


def _state_stats(prob: PrioritisationProblem, state: np.ndarray) -> Dict[str, float]:
    """Area and number of patches of a selection."""
    area = np.nan_to_num(shapely.area(np.asarray(prob.gdf.geometry.array)))
    return {
        "area": float(area[state > 0].sum()),
        "n_patches": (
            float(calc_n_patches(prob, state).max(initial=0))
            if can_calc_boundary(prob)
            else np.nan
        ),
    }


def describe_solution(
    prob: PrioritisationProblem, sol: Optional[PrioritisationSolution], status: str
) -> Dict[str, Any]:
    """
    One row of a calibration table. For annealing the values are means over
    the runs that meet every target (all runs if none does).
    """
    active = int(np.sum(prob.target_amounts > 0))
    out: Dict[str, Any] = {
        "status": status,
        "cost": np.nan,
        "boundary": np.nan,
        "area": np.nan,
        "n_units": np.nan,
        "n_patches": np.nan,
        "targets_met": np.nan,
        "n_targets": active,
        "success_rate": np.nan,
        "gap": np.nan,
    }
    if sol is None:
        return out
    has = prob.target_amounts > 0
    if sol.run_table is None or sol.run_zones is None:
        out.update(
            cost=sol.cost,
            boundary=np.nan if sol.boundary is None else sol.boundary,
            n_units=sol.n_selected,
            targets_met=int(np.sum(sol.targets_met & has)),
            success_rate=float(np.all(sol.targets_met)),
            gap=np.nan if sol.gap is None else sol.gap,
            **_state_stats(prob, sol.zone),
        )
    else:
        table = sol.run_table
        use = table["all_targets_met"].to_numpy(dtype=bool)
        out["success_rate"] = float(use.mean())
        if not use.any():
            use = np.ones(len(table), dtype=bool)
        stats = pd.DataFrame(
            [_state_stats(prob, st.astype(np.int64)) for st in sol.run_zones[use]]
        )
        out.update(
            cost=float(table["cost"][use].mean()),
            boundary=float(table["boundary"][use].mean()),
            n_units=float(table["n_units"][use].mean()),
            targets_met=float((active - table["targets_missed"][use]).mean()),
            area=float(stats["area"].mean()),
            n_patches=float(stats["n_patches"].mean()),
        )
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            out[f"n_units_{name}"] = int(np.sum(sol.zone == i + 1))
            out[f"cost_{name}"] = float(prob.cost[sol.zone == i + 1, i].sum())
    return out


def find_knee(x_vals: Any, y_vals: Any) -> int:
    """
    Position of the knee of a trade-off curve: the point furthest below the
    straight line between its two ends, with both axes scaled to 0-1.

    :param x_vals: Values of one objective, e.g. boundary length.
    :param y_vals: Values of the other, e.g. cost.
    :return: Position of the knee, or -1 if there is none.
    """
    x_arr = np.asarray(x_vals, dtype=np.float64)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    good = np.isfinite(x_arr) & np.isfinite(y_arr)
    if good.sum() < 3 or np.ptp(x_arr[good]) == 0 or np.ptp(y_arr[good]) == 0:
        return -1
    x_arr = (x_arr - x_arr[good].min()) / np.ptp(x_arr[good])
    y_arr = (y_arr - y_arr[good].min()) / np.ptp(y_arr[good])
    # The ends of the trade-off are at (0, 1) and (1, 0).
    dist = np.where(good, 1.0 - x_arr - y_arr, -np.inf)
    best = int(np.argmax(dist))
    return best if dist[best] > 1e-9 else -1


def _finish(
    prob: PrioritisationProblem,
    df: pd.DataFrame,
    sols: Mapping[str, Optional[PrioritisationSolution]],
    out_table_file: OutFile,
    out_vec_file: OutFile,
    out_vec_lyr: Optional[str],
) -> pd.DataFrame:
    """Write the table and the solutions, one column each."""
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    if out_vec_file is not None:
        columns: Dict[str, Any] = {}
        for name, sol in sols.items():
            if sol is not None:
                cols = zone_to_columns(prob, sol.zone, f"sel_{name}", f"zone_{name}")
                columns.update(cols)
        write_unit_columns(prob, columns, out_vec_file, out_vec_lyr)
    return df


def _check_values(values: Sequence[float], name: str) -> List[float]:
    """Validate a list of parameter values and sort it."""
    vals = [float(val) for val in values]
    if not vals or not all(np.isfinite(val) and val >= 0 for val in vals):
        raise rsgispy.RSGISPyException(
            f"{name} must hold at least one value, finite and not negative."
        )
    return sorted(set(vals))


def _need_min_set(prob: PrioritisationProblem, name: str) -> None:
    if prob.objective != "min_set":
        raise rsgispy.RSGISPyException(
            f"{name} needs the 'min_set' objective, not '{prob.objective}'."
        )


# --- boundary length modifier ------------------------------------------------


def estimate_blm_range(
    prob: PrioritisationProblem,
    *,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    tolerance: float = 0.02,
    max_steps: int = 6,
) -> Tuple[float, float]:
    """
    Estimate the range of the boundary length modifier (BLM) that matters:
    below it the boundary is as if there were no modifier, and above it the
    boundary hardly falls any more.

    Starts at the highest unit cost divided by the longest shared edge (the
    guide in the Marxan User Manual) and changes it tenfold at a time.

    :param prob: The problem.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options. By default the exact solver uses a
                          gap of 0.02 and 30 seconds for each solve. A larger
                          gap makes the lowest value unreliable.
    :param tolerance: Relative change in boundary length treated as none.
    :param max_steps: Most steps in each direction.
    :return: Tuple ``(lowest, highest)``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        low, high = prioritisation.estimate_blm_range(prob)
    """
    if solver_kwargs is None and solver == "exact":
        solver_kwargs = {"gap": 0.02, "time_limit": 30.0}
    bnd = prob.boundary
    if len(bnd.length) == 0:
        raise rsgispy.RSGISPyException(
            "No planning units share an edge, so the BLM has no effect."
        )
    if not np.any(prob.cost > 0) and prob.objective == "min_set":
        raise rsgispy.RSGISPyException("Every cost is 0, so there is no trade-off.")
    start = 1.0
    if prob.objective == "min_set":
        start = float(prob.cost.max())
    start /= float(bnd.length.max())

    cache: Dict[float, float] = {}

    def boundary(blm: float) -> float:
        if blm not in cache:
            sol, status = try_solve(prob, blm, solver, solver_kwargs)
            cache[blm] = describe_solution(prob, sol, status)["boundary"]
        return cache[blm]

    base = boundary(0.0)
    if not np.isfinite(base):
        raise rsgispy.RSGISPyException(
            "The problem has no solution without a boundary penalty."
        )
    low = start
    for _ in range(max_steps):
        val = boundary(low)
        if np.isfinite(val) and val >= base * (1.0 - tolerance):
            break
        low /= 10.0
    high = start
    for _ in range(max_steps):
        now, following = boundary(high), boundary(high * 10.0)
        if not np.isfinite(following) or not np.isfinite(now):
            break
        if now < base * (1.0 - tolerance) and following >= now * (1.0 - tolerance):
            break
        high *= 10.0
    return float(low), float(high)


def calibrate_blm(
    prob: PrioritisationProblem,
    blms: Optional[Sequence[float]] = None,
    *,
    n_vals: int = 10,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Solve a problem for a range of boundary length modifiers (BLM), to choose
    between low cost and compact solutions.

    The column ``knee`` marks the point where a further fall in boundary
    starts to cost much more. It depends on how the axes are scaled, so treat
    it as a suggestion and look at the maps (``out_vec_file``) as well.

    With the annealing solver each row holds means over the runs that meet
    every target, and missed targets make a row unreliable: calibrate the
    species penalty factors first (:func:`calibrate_spf`) and check
    ``success_rate``.

    :param prob: The problem.
    :param blms: BLM values. By default ``n_vals`` values, evenly spaced on a
                 logarithmic scale over :func:`estimate_blm_range`. 0 is always
                 added.
    :param n_vals: Number of values above 0 to use if ``blms`` is not given.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of cost against boundary length.
    :param out_vec_file: Optional output vector file of the planning units
                         with one column per solution (``sel_1`` for the first
                         row, ...).
    :param out_vec_lyr: Output layer name.
    :return: DataFrame with one row per BLM: ``blm``, ``status``, ``cost``,
             ``boundary``, ``area``, ``n_units``, ``n_patches``,
             ``targets_met``, ``n_targets``, ``success_rate``, ``gap`` and
             ``knee``, and with zones the units and cost of each zone.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_blm(prob, out_plot_file="blm.png")
        blm = df.loc[df["knee"], "blm"].item()
    """
    if blms is None:
        low, high = estimate_blm_range(
            prob, solver=solver, solver_kwargs=solver_kwargs
        )
        blms = np.geomspace(low, high, n_vals) if n_vals > 1 else [low]
    vals = _check_values([0.0, *blms], "blms")
    rows, sols = [], {}
    for i, blm in enumerate(vals):
        sol, status = try_solve(prob, blm, solver, solver_kwargs)
        rows.append({"blm": blm, **describe_solution(prob, sol, status)})
        sols[str(i + 1)] = sol
    df = pd.DataFrame(rows)
    df["knee"] = np.arange(len(df)) == find_knee(df["boundary"], df["cost"])
    if out_plot_file is not None:
        plots.plot_trade_off(df, label_col="blm", out_plot_file=out_plot_file)
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


def _solve_ends(
    prob: PrioritisationProblem,
    other: PrioritisationProblem,
    other_blm: float,
    solver: str,
    solver_kwargs: Mapping[str, Any],
) -> Tuple[Any, Any]:
    """Least-cost solution and the solution that ignores the cost."""
    out = []
    for item, blm in ((prob, 0.0), (other, other_blm)):
        sol, status = try_solve(item, blm, solver, solver_kwargs)
        if sol is None:
            raise rsgispy.RSGISPyException(
                f"An extreme solution of the trade-off was not found: {status}."
            )
        out.append(sol)
    return out[0], out[1]


def calibrate_blm_cohon(
    prob: PrioritisationProblem,
    *,
    robust: bool = True,
    n_refine: int = 0,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Calculate one balanced boundary length modifier (BLM) from the two extreme
    solutions (Cohon et al., 1979; Ardron et al., 2010): the one with the
    least cost and the one with the least boundary. The BLM is::

        (cost_2 - cost_1) / (boundary_1 - boundary_2)

    The problem is then solved with it. ``n_refine`` repeats the calculation
    between neighbouring solutions, filling in the trade-off curve without
    guessing values.

    :param prob: The problem. The objective must be ``'min_set'``.
    :param robust: Exact solver only: break ties, so that the first solution
                   has the least boundary for its cost and the second the
                   least cost for its boundary (Default = ``True``). This adds
                   two solves.
    :param n_refine: Number of further points (Default = 0).
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options. A small ``gap`` matters here.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of cost against boundary length.
    :param out_vec_file: Optional output vector file of the solutions.
    :param out_vec_lyr: Output layer name.
    :return: DataFrame as from :func:`calibrate_blm`, in order of BLM, with
             the column ``recommended`` marking the calculated BLM. The BLM of
             the least-boundary solution is given as infinite.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_blm_cohon(prob, solver_kwargs={"gap": 0.01})
        blm = df.loc[df["recommended"], "blm"].item()
    """
    _need_min_set(prob, "calibrate_blm_cohon")
    kwargs = dict(solver_kwargs or {})
    if solver == "exact":
        limits = {key: kwargs[key] for key in ("gap", "time_limit") if key in kwargs}
        first, _ = _solve_ends(prob, prob, 0.0, solver, limits)
        least = solve_exact(prob, 1.0, cost_weight=0.0, **limits)
        if robust:
            slack = 1.0 + 1e-6
            first = solve_exact(
                dataclasses.replace(prob, max_cost=first.cost * slack),
                1.0,
                cost_weight=0.0,
                **limits,
            )
            least = solve_exact(prob, 0.0, max_boundary=least.boundary * slack, **limits)
    else:
        free = dataclasses.replace(prob, cost=np.zeros_like(prob.cost), penalties={})
        first, least = _solve_ends(prob, free, 1.0, solver, kwargs)

    points: List[Tuple[float, Dict[str, Any], Any]] = [
        (0.0, describe_solution(prob, first, first.status), first)
    ]
    end = describe_solution(prob, _recost(prob, least), least.status)
    points.append((np.inf, end, least))

    def slope(one: Dict[str, Any], two: Dict[str, Any]) -> Optional[float]:
        fall = one["boundary"] - two["boundary"]
        rise = two["cost"] - one["cost"]
        if fall <= 1e-9 * max(one["boundary"], 1.0) or rise <= 0:
            return None
        return float(rise / fall)

    blm = slope(points[0][1], points[1][1])
    if blm is None:
        raise rsgispy.RSGISPyException(
            "The least-cost solution also has the least boundary, so there is no "
            "trade-off and any BLM gives the same result."
        )
    for i in range(1 + max(int(n_refine), 0)):
        if i > 0:
            # Split the widest gap in the curve that gives a new value.
            points.sort(key=lambda pt: pt[0])
            cost_range = end["cost"] - points[0][1]["cost"]
            edge_range = points[0][1]["boundary"] - end["boundary"]
            best = None
            for one, two in zip(points[:-1], points[1:]):
                new = slope(one[1], two[1])
                if new is None or any(
                    np.isfinite(pt[0]) and np.isclose(new, pt[0], rtol=1e-3)
                    for pt in points
                ):
                    continue
                size = np.hypot(
                    (two[1]["cost"] - one[1]["cost"]) / cost_range,
                    (one[1]["boundary"] - two[1]["boundary"]) / edge_range,
                )
                if best is None or size > best[0]:
                    best = (size, new)
            if best is None:
                break
            value = best[1]
        else:
            value = blm
        sol, status = try_solve(prob, value, solver, kwargs)
        points.append((value, describe_solution(prob, sol, status), sol))
    points.sort(key=lambda pt: pt[0])
    df = pd.DataFrame([{"blm": pt[0], **pt[1]} for pt in points])
    df["recommended"] = df["blm"] == blm
    if out_plot_file is not None:
        plots.plot_trade_off(
            df, label_col="blm", mark_col="recommended", out_plot_file=out_plot_file
        )
    sols = {str(i + 1): pt[2] for i, pt in enumerate(points)}
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


def _recost(
    prob: PrioritisationProblem, sol: PrioritisationSolution
) -> PrioritisationSolution:
    """Give a solution of a problem without costs the costs of ``prob``."""
    index = np.arange(prob.n_units)

    def cost(state: np.ndarray) -> float:
        sel = state > 0
        return float(prob.cost[index[sel], state[sel] - 1].sum())

    table = sol.run_table
    if table is not None and sol.run_zones is not None:
        table = table.assign(cost=[cost(state) for state in sol.run_zones])
    return dataclasses.replace(sol, cost=cost(sol.zone), run_table=table)


def calibrate_cost_increase(
    prob: PrioritisationProblem,
    increases: Sequence[float] = (0.0, 0.05, 0.1, 0.2),
    *,
    gap: float = 0.05,
    time_limit: Optional[float] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Find the least boundary for each permitted increase in cost above the
    cheapest solution. An increase of, say, 10 % is easier to discuss than a
    boundary length modifier. Uses the exact solver. (Not related to Marxan's
    cost threshold.)

    :param prob: The problem. The objective must be ``'min_set'``.
    :param increases: Permitted proportional increases (0.1 = 10 %).
    :param gap: Relative gap at which each solve stops (Default = 0.05).
    :param time_limit: Time limit of each solve in seconds.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of cost against boundary length.
    :param out_vec_file: Optional output vector file of the solutions.
    :param out_vec_lyr: Output layer name.
    :return: DataFrame with the column ``increase`` and those of
             :func:`calibrate_blm`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_cost_increase(prob, [0, 0.05, 0.1])
    """
    _need_min_set(prob, "calibrate_cost_increase")
    vals = _check_values(increases, "increases")
    cheapest = solve_exact(prob, 0.0, gap=min(gap, 0.01), time_limit=time_limit)
    rows, sols = [], {}
    for i, val in enumerate(vals):
        limit = cheapest.cost * (1.0 + val) * (1.0 + 1e-6)
        if prob.max_cost is not None:
            limit = min(limit, prob.max_cost)
        sol, status = None, "no_solution"
        try:
            sol = solve_exact(
                dataclasses.replace(prob, max_cost=limit),
                1.0,
                cost_weight=0.0,
                gap=gap,
                time_limit=time_limit,
            )
            status = sol.status
        except NoSolutionError:
            pass
        rows.append({"increase": val, **describe_solution(prob, sol, status)})
        sols[str(i + 1)] = sol
    df = pd.DataFrame(rows)
    if out_plot_file is not None:
        plots.plot_trade_off(df, label_col="increase", out_plot_file=out_plot_file)
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


# --- annealing settings ------------------------------------------------------


def _missed_share(prob: PrioritisationProblem, sol: PrioritisationSolution) -> np.ndarray:
    """Share of the runs that miss each target."""
    n_runs = len(sol.run_zones)
    flat = np.zeros((prob.n_units * prob.n_zones, n_runs))
    for i, state in enumerate(sol.run_zones):
        sel = np.nonzero(state)[0]
        flat[sel * prob.n_zones + state[sel] - 1, i] = 1.0
    held = np.asarray(prob.amounts @ flat)
    tol = sol.settings.get("target_tolerance", 1.0)
    met = np.column_stack(
        [calc_targets_met(prob, held[:, i], tol) for i in range(n_runs)]
    )
    return 1.0 - met.mean(axis=1)


def calibrate_spf(
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    target_success: float = 0.8,
    start: float = 1.0,
    factor: float = 4.0,
    n_steps: int = 6,
    max_rounds: int = 30,
    n_runs: int = 100,
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Find species penalty factors (SPF) that are just high enough for the
    annealing runs to meet the targets. Factors that are too low miss
    targets; factors that are too high restrict the search and give costlier
    solutions.

    1. One factor for every target is multiplied (while too many runs miss a
       target) or divided by ``factor``, to find a high value that works and
       a low one that does not.
    2. Every target starts at the low value, and only the factors of targets
       that are still missed are raised, in ``n_steps`` equal ratios from low
       to high, until enough runs meet every target.

    The result depends on the boundary length modifier, costs, targets and
    locks, so check it again when they change.

    :param prob: The problem. The objective must be ``'min_set'``.
    :param blm: Boundary length modifier. Start with 0, then repeat this with
                the BLM you choose.
    :param target_success: Share of runs that must meet every target
                           (Default = 0.8; 0.7-0.9 is usual).
    :param start: First factor to try (Default = 1).
    :param factor: Change of the factor in the first stage (Default = 4).
    :param n_steps: Steps between the low and the high factor (Default = 6).
    :param max_rounds: Most rounds of runs in total (Default = 30).
    :param n_runs: Number of runs in each round (Default = 100).
    :param solver_kwargs: Other options of :func:`solve_problem_annealing`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of cost and success in each round.
    :return: Tuple of a DataFrame with one row per round (``stage``,
             ``spf_min``, ``spf_max``, ``success_rate``, ``mean_cost``,
             ``mean_missed``, ``missed_targets`` and ``recommended``) and the
             recommended factors, a dictionary by target label for
             :func:`with_targets`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df, spf = prioritisation.calibrate_spf(
            prob, solver_kwargs={"n_iters": 100000, "n_jobs": 4}
        )
        prob = prioritisation.with_targets(prob, spf=spf)
    """
    _need_min_set(prob, "calibrate_spf")
    if not 0 < target_success <= 1 or factor <= 1 or start <= 0 or n_steps < 1:
        raise rsgispy.RSGISPyException(
            "target_success must be above 0 up to 1, factor above 1, start above 0 "
            "and n_steps at least 1."
        )
    kwargs = {"use_pbar": False, **dict(solver_kwargs or {}), "n_runs": n_runs}
    labels = [row.label for row in prob.targets]
    active = prob.target_amounts > 0
    rows: List[Dict[str, Any]] = []
    tried: List[np.ndarray] = []

    def run(spf: np.ndarray, stage: str) -> Tuple[float, np.ndarray]:
        item = with_targets(prob, spf=dict(zip(labels, spf)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No run meets every target")
            sol = solve_problem_annealing(item, blm, **kwargs)
        missed = np.where(active, _missed_share(item, sol), 0.0)
        table = sol.run_table
        success = float(table["all_targets_met"].mean())
        rows.append(
            {
                "round": len(rows) + 1,
                "stage": stage,
                "spf_min": float(spf[active].min(initial=np.inf)),
                "spf_max": float(spf[active].max(initial=0.0)),
                "success_rate": success,
                "mean_cost": float(table["cost"].mean()),
                "mean_missed": float(table["targets_missed"].mean()),
                "missed_targets": ", ".join(
                    name for name, val in zip(labels, missed) if val > 0
                ),
            }
        )
        tried.append(spf.copy())
        return success, missed

    uniform = np.full(len(labels), float(start))
    success, _ = run(uniform, "uniform")
    low = high = float(start)
    found = False
    if success >= target_success:
        found = True
        for _ in range(8):
            if len(rows) >= max_rounds:
                break
            low /= factor
            success, _ = run(np.full(len(labels), low), "uniform")
            if success < target_success:
                break
            high = low
    else:
        for _ in range(8):
            if len(rows) >= max_rounds:
                break
            high *= factor
            success, _ = run(np.full(len(labels), high), "uniform")
            if success >= target_success:
                found = True
                break
            low = high
    chosen = next(
        (i for i, spf in enumerate(tried) if spf[0] == high and found), len(tried) - 1
    )
    if found and low < high:
        step = (high / low) ** (1.0 / n_steps)
        spf = np.full(len(labels), low)
        missed = None
        while len(rows) < max_rounds:
            if missed is None:
                # The low value again, to see which targets are missed.
                success, missed = run(spf, "individual")
            if success >= target_success:
                chosen = len(rows) - 1
                break
            often = missed > (1.0 - target_success)
            raise_these = often if np.any(often) else missed > 0
            spf = np.where(raise_these, spf * step, spf)
            success, missed = run(spf, "individual")
    if not found:
        warnings.warn(
            "No species penalty factor made enough runs meet every target. Use more "
            "iterations, or check that the targets are realistic.",
            RuntimeWarning,
            stacklevel=2,
        )
    df = pd.DataFrame(rows)
    df["recommended"] = np.arange(len(df)) == chosen
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    if out_plot_file is not None:
        plots.plot_calibration(
            df, "round", ["mean_cost", "success_rate"], out_plot_file=out_plot_file
        )
    return df, {name: float(val) for name, val in zip(labels, tried[chosen])}


def calibrate_annealing_iters(
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    start_iters: int = 10_000,
    max_iters: int = 100_000_000,
    factor: int = 10,
    tolerance: float = 0.01,
    n_runs: int = 100,
    compare_exact: Optional[bool] = None,
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
) -> pd.DataFrame:
    """
    Find how many annealing iterations are needed: they are multiplied by
    ``factor`` until neither the median nor the 90th percentile of the score
    improves by more than ``tolerance``. Only runs that meet every target
    count, if there are any.

    :param prob: The problem. The objective must be ``'min_set'``.
    :param blm: Boundary length modifier.
    :param start_iters: First number of iterations (Default = 10,000).
    :param max_iters: Most iterations to try (Default = 100,000,000). The run
                      time grows in proportion.
    :param factor: Multiplier between steps (Default = 10).
    :param tolerance: Relative improvement treated as none (Default = 0.01).
    :param n_runs: Number of runs at each step (Default = 100).
    :param compare_exact: Also compare with the exact optimum. By default only
                          for problems of up to 1000 units and one zone.
    :param solver_kwargs: Other options of :func:`solve_problem_annealing`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of the cumulative distributions of the
                          scores.
    :return: DataFrame with one row per number of iterations: ``n_iters``,
             ``success_rate``, ``best_score``, ``median_score``,
             ``p90_score``, ``n_different`` (solutions), ``run_time``,
             ``recommended`` and, with an exact comparison, ``best_excess``
             and ``median_excess`` (proportions above the optimum).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_annealing_iters(prob, blm=0.01)
        n_iters = int(df.loc[df["recommended"], "n_iters"].item())
    """
    _need_min_set(prob, "calibrate_annealing_iters")
    if factor < 2 or start_iters < 1 or max_iters < start_iters:
        raise rsgispy.RSGISPyException(
            "factor must be at least 2 and max_iters at least start_iters (1 or more)."
        )
    optimum = None
    if compare_exact is None:
        compare_exact = prob.n_units <= 1000 and prob.n_zones == 1
    if compare_exact:
        sol, _ = try_solve(prob, blm, "exact", {"gap": 0.001, "time_limit": 60.0})
        optimum = None if sol is None else sol.objective_value
    kwargs = {"use_pbar": False, **dict(solver_kwargs or {}), "n_runs": n_runs}
    rows: List[Dict[str, Any]] = []
    scores: Dict[str, np.ndarray] = {}
    n_iters = int(start_iters)
    chosen = -1
    while n_iters <= max_iters:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No run meets every target")
            sol = solve_problem_annealing(prob, blm, **{**kwargs, "n_iters": n_iters})
        table = sol.run_table
        use = table["all_targets_met"].to_numpy(dtype=bool)
        vals = table["score"].to_numpy()[use if use.any() else slice(None)]
        scores[f"{n_iters:,} iterations"] = np.sort(vals)
        row = {
            "n_iters": n_iters,
            "success_rate": float(use.mean()),
            "best_score": float(vals.min()),
            "median_score": float(np.median(vals)),
            "p90_score": float(np.percentile(vals, 90)),
            "n_different": len(np.unique(sol.run_zones, axis=0)),
            "run_time": sol.run_time,
        }
        if optimum is not None and optimum > 0:
            row["best_excess"] = row["best_score"] / optimum - 1.0
            row["median_excess"] = row["median_score"] / optimum - 1.0
        rows.append(row)
        if len(rows) > 1:
            before = rows[-2]
            better = max(
                (before[key] - row[key]) / max(abs(before[key]), 1e-12)
                for key in ("median_score", "p90_score")
            )
            # Meeting targets more often also counts as an improvement.
            more = row["success_rate"] - before["success_rate"]
            if better <= tolerance and more <= 0.05:
                chosen = len(rows) - 2
                break
        n_iters *= int(factor)
    if chosen < 0:
        chosen = len(rows) - 1
        warnings.warn(
            "The scores were still improving at the largest number of iterations.",
            UserWarning,
            stacklevel=2,
        )
    df = pd.DataFrame(rows)
    df["recommended"] = np.arange(len(df)) == chosen
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    if out_plot_file is not None:
        plots.plot_score_distribution(scores, out_plot_file=out_plot_file)
    return df


def calibrate_n_runs(
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    batch: int = 100,
    max_runs: int = 1600,
    tolerance: float = 0.02,
    feasible_only: bool = True,
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
) -> pd.DataFrame:
    """
    Find how many annealing runs a stable selection frequency needs: the
    number of runs is doubled until the frequency changes little.

    :param prob: The problem. The objective must be ``'min_set'``.
    :param blm: Boundary length modifier.
    :param batch: Number of runs to start with (Default = 100).
    :param max_runs: Most runs to make (Default = 1600).
    :param tolerance: Mean absolute change in the frequency of the units that
                      are selected by any run, treated as none (Default =
                      0.02).
    :param feasible_only: Count only runs that meet every target.
    :param solver_kwargs: Other options of :func:`solve_problem_annealing`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of the change against the runs.
    :return: DataFrame with one row per doubling: ``n_runs``, ``n_counted``,
             ``mean_change`` and ``max_change`` (from half as many runs),
             ``correlation``, ``n_different`` (solutions) and
             ``recommended``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_n_runs(prob, blm=0.01)
    """
    _need_min_set(prob, "calibrate_n_runs")
    if batch < 1 or max_runs < 2 * batch:
        raise rsgispy.RSGISPyException("max_runs must be at least twice batch.")
    kwargs = {"use_pbar": False, **dict(solver_kwargs or {})}
    seed = kwargs.pop("rnd_seed", None)
    seeds = np.random.SeedSequence(seed)
    zones: List[np.ndarray] = []
    tables: List[pd.DataFrame] = []
    sol = None
    rows: List[Dict[str, Any]] = []
    previous = None
    n_runs, chosen = batch, -1
    while n_runs <= max_runs:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No run meets every target")
            sol = solve_problem_annealing(
                prob,
                blm,
                **{
                    **kwargs,
                    "n_runs": n_runs - sum(len(arr) for arr in zones),
                    "rnd_seed": int(seeds.spawn(1)[0].generate_state(1)[0]),
                },
            )
        zones.append(sol.run_zones)
        tables.append(sol.run_table)
        runs = np.concatenate(zones)
        merged = dataclasses.replace(
            sol, run_zones=runs, run_table=pd.concat(tables, ignore_index=True)
        )
        pos = get_runs(merged, feasible_only)
        freq = np.mean(runs[pos] > 0, axis=0)
        row: Dict[str, Any] = {
            "n_runs": n_runs,
            "n_counted": len(pos),
            "mean_change": np.nan,
            "max_change": np.nan,
            "correlation": np.nan,
            "n_different": len(np.unique(runs[pos], axis=0)),
        }
        if previous is not None:
            used = (freq > 0) | (previous > 0)
            change = np.abs(freq - previous)[used]
            row["mean_change"] = float(change.mean()) if change.size else 0.0
            row["max_change"] = float(change.max(initial=0.0))
            if np.std(freq) > 0 and np.std(previous) > 0:
                row["correlation"] = float(np.corrcoef(freq, previous)[0, 1])
        rows.append(row)
        previous = freq
        if row["mean_change"] <= tolerance:
            chosen = len(rows) - 2
            break
        n_runs *= 2
    if chosen < 0:
        chosen = len(rows) - 1
        warnings.warn(
            "The selection frequency was still changing at the largest number of runs.",
            UserWarning,
            stacklevel=2,
        )
    df = pd.DataFrame(rows)
    df["recommended"] = np.arange(len(df)) == chosen
    if df["n_different"].iloc[-1] < 0.1 * df["n_counted"].iloc[-1]:
        warnings.warn(
            f"The {df['n_counted'].iloc[-1]} runs give only "
            f"{df['n_different'].iloc[-1]} different solutions, so the selection "
            "frequency says little about alternatives. Use fewer iterations.",
            UserWarning,
            stacklevel=2,
        )
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    if out_plot_file is not None:
        plots.plot_calibration(
            df, "n_runs", ["mean_change", "max_change"], out_plot_file=out_plot_file
        )
    return df


def _uniform_problem(
    prob: PrioritisationProblem, amount: np.ndarray, target: float
) -> PrioritisationProblem:
    """A problem on the same units with one feature and no locks."""
    from scipy import sparse  # pylint: disable=import-outside-toplevel

    cost = amount * float(prob.cost.mean()) / float(amount.mean())
    total = float(amount.sum())
    row = TargetRow(
        label="uniform",
        feature="uniform",
        group=0,
        kind="amount",
        amount=target * total,
        total=total,
        prop=target,
        spf=10.0,
        weight=1.0,
        zones=(0,),
    )
    return PrioritisationProblem(
        gdf=prob.gdf,
        pu_ids=prob.pu_ids,
        zone_names=(SINGLE_ZONE,),
        has_zones=False,
        cost=cost[:, None],
        targets=(row,),
        amounts=sparse.csr_matrix(amount[None, :]),
        feature_totals={"uniform": total},
        lock_zone=np.zeros(prob.n_units, dtype=np.int64),
        lock_out=np.zeros((prob.n_units, 1), dtype=bool),
        edge_factor=prob.edge_factor,
        _cache=prob._cache,  # pylint: disable=protected-access
    )


def check_selection_bias(
    prob: PrioritisationProblem,
    blm: float,
    *,
    edge_factors: Sequence[float] = (1.0, 0.5, 0.25, 0.125, 0.0),
    target: float = 0.3,
    n_runs: int = 100,
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
) -> pd.DataFrame:
    """
    Test whether annealing selects some planning units more often because of
    their position or size alone (Ardron et al., 2010, Boxes 7.4 and 8.1). The
    features, costs and locks are replaced by one feature spread evenly over
    the units, so every unit should be selected equally often.

    * ``edge``: units on the edge of the study area against the others, at
      ``blm`` and for each edge factor. Use the ``edge_factor`` with a ratio
      nearest to 1 in :func:`create_problem`.
    * ``size``: the larger half of the units against the smaller half,
      without a boundary penalty. Only made if the units differ in area.

    :param prob: The problem.
    :param blm: Boundary length modifier, near the final value. Costs are set
                to the mean cost of the problem, so it has a similar effect.
    :param edge_factors: Edge factors to test.
    :param target: Relative target of the even feature (Default = 0.3).
    :param n_runs: Number of runs of each test (Default = 100).
    :param solver_kwargs: Other options of :func:`solve_problem_annealing`.
    :param out_table_file: Optional output table file (e.g. CSV).
    :return: DataFrame with the columns ``test``, ``edge_factor``,
             ``freq_group`` (edge or larger units), ``freq_others``,
             ``ratio``, ``n_group`` and ``least_biased`` (edge test only).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.check_selection_bias(prob, blm=0.01)
        edge_factor = df.loc[df["least_biased"], "edge_factor"].item()
    """
    kwargs = {"use_pbar": False, **dict(solver_kwargs or {}), "n_runs": n_runs}
    rows: List[Dict[str, Any]] = []

    def test(item: PrioritisationProblem, mod: float, group: Any, **info: Any) -> None:
        sol = solve_problem_annealing(item, mod, **kwargs)
        freq = np.mean(sol.run_zones > 0, axis=0)
        one, two = float(freq[group].mean()), float(freq[~group].mean())
        rows.append(
            {
                **info,
                "freq_group": one,
                "freq_others": two,
                "ratio": one / two if two > 0 else np.inf,
                "n_group": int(group.sum()),
            }
        )

    on_edge = prob.boundary.exposed > 0
    if blm > 0 and np.any(on_edge) and not np.all(on_edge):
        even = _uniform_problem(prob, np.ones(prob.n_units), target)
        for val in edge_factors:
            item = dataclasses.replace(even, edge_factor=float(val))
            test(item, blm, on_edge, test="edge", edge_factor=float(val))
    area = shapely.area(np.asarray(prob.gdf.geometry.array))
    if area.min() > 0 and area.std() / area.mean() > 0.05:
        large = area > np.median(area)
        if not np.any(large):
            large = area >= np.median(area)
        if not np.all(large):
            even = _uniform_problem(prob, area, target)
            test(even, 0.0, large, test="size", edge_factor=np.nan)
    df = pd.DataFrame(
        rows,
        columns=[
            "test",
            "edge_factor",
            "freq_group",
            "freq_others",
            "ratio",
            "n_group",
        ],
    )
    df["least_biased"] = False
    is_edge = df["test"] == "edge"
    if is_edge.any():
        with np.errstate(divide="ignore"):
            off = np.abs(np.log(df.loc[is_edge, "ratio"].astype(float)))
        df.loc[off.idxmin(), "least_biased"] = True
    if out_table_file is not None:
        rsgispy.tools.tables.write_dataframe_table(df, out_table_file)
    return df


# --- targets, penalties and zones --------------------------------------------


def calibrate_targets(
    prob: PrioritisationProblem,
    props: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
    labels: Optional[Sequence[str]] = None,
    *,
    blm: float = 0.0,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Solve a problem for a range of relative targets, to show how cost and
    area grow with them and which targets drive the cost.

    :param prob: The problem.
    :param props: Relative targets (0-1).
    :param labels: Targets to change, by label; the others stay as they are
                   (Default = all). Call the function once per target to
                   compare them.
    :param blm: Boundary length modifier.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of cost against the target.
    :param out_vec_file: Optional output vector file of the solutions.
    :param out_vec_lyr: Output layer name.
    :return: DataFrame with the column ``target`` and those of
             :func:`calibrate_blm`. Targets that cannot be met have the
             ``status`` ``'infeasible'``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_targets(prob, [0.1, 0.3, 0.5])
    """
    vals = _check_values(props, "props")
    rows, sols = [], {}
    for i, val in enumerate(vals):
        change = val if labels is None else {name: val for name in labels}
        sol, status = try_solve(
            with_targets(prob, props=change), blm, solver, solver_kwargs
        )
        rows.append({"target": val, **describe_solution(prob, sol, status)})
        if sol is not None and sol.run_table is None:
            rows[-1]["targets_met"] = int(
                np.sum(sol.targets_met & (prob.target_amounts > 0))
            )
        sols[str(i + 1)] = sol
    df = pd.DataFrame(rows)
    if out_plot_file is not None:
        plots.plot_calibration(
            df, "target", ["cost", "area"], out_plot_file=out_plot_file
        )
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


def calibrate_penalty(
    prob: PrioritisationProblem,
    name: str,
    values: Optional[Sequence[float]] = None,
    *,
    blm: float = 0.0,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Solve a problem for a range of multipliers of a linear penalty or of the
    connectivity penalty, e.g. to balance two measures of cost.

    :param prob: The problem.
    :param name: The penalty column, or ``'connectivity'``.
    :param values: Multipliers. By default 0 and the multiplier given by the
                   method of :func:`calibrate_blm_cohon` (without breaking
                   ties), with a quarter, half, twice and four times it. This
                   needs the ``'min_set'`` objective.
    :param blm: Boundary length modifier.
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of the cost against the amount of the
                          penalty.
    :param out_vec_file: Optional output vector file of the solutions.
    :param out_vec_lyr: Output layer name.
    :return: DataFrame with the columns ``multiplier``, ``amount`` (the sum of
             the penalty column, or the connectivity that is split), those of
             :func:`calibrate_blm`, and ``knee``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_penalty(prob, "human_pressure")
    """
    if name == "connectivity":
        if prob.connectivity is None:
            raise rsgispy.RSGISPyException("The problem has no connectivity.")
    elif name not in prob.penalties:
        raise rsgispy.RSGISPyException(
            f"The problem has no penalty '{name}'; it has {list(prob.penalties)}."
        )

    def change(item: PrioritisationProblem, mult: float) -> PrioritisationProblem:
        if name == "connectivity":
            return dataclasses.replace(item, connectivity_weight=float(mult))
        return dataclasses.replace(item, penalties={**item.penalties, name: float(mult)})

    def amount(state: np.ndarray) -> float:
        if name != "connectivity":
            return float(prob.penalty_vals[name][state > 0].sum())
        link = prob.connectivity
        one, two = state[link.id1] > 0, state[link.id2] > 0
        split = one != two if link.symmetric else one & ~two
        return float(link.value[split].sum())

    if values is None:
        _need_min_set(prob, "calibrate_penalty without values")
        others = {} if name != "connectivity" else {"penalties": {}}
        alone = dataclasses.replace(prob, cost=np.zeros_like(prob.cost), **others)
        if name != "connectivity":
            alone = dataclasses.replace(
                alone, penalties={name: 1.0}, connectivity_weight=0.0
            )
        first, least = _solve_ends(
            change(prob, 0.0), change(alone, 1.0), 0.0, solver, solver_kwargs or {}
        )
        fall = amount(first.zone) - amount(least.zone)
        rise = _recost(prob, least).cost - first.cost
        if fall <= 0 or rise <= 0:
            raise rsgispy.RSGISPyException(
                f"The least-cost solution also has the least '{name}', so there is no "
                "trade-off. Give the values to try."
            )
        base = rise / fall
        values = [0.0, base / 4, base / 2, base, base * 2, base * 4]
    vals = _check_values(values, "values")
    rows, sols = [], {}
    for i, val in enumerate(vals):
        sol, status = try_solve(change(prob, val), blm, solver, solver_kwargs)
        total = np.nan
        if sol is not None:
            total = amount(sol.zone)
            if sol.run_zones is not None:
                good = sol.run_table["all_targets_met"].to_numpy(dtype=bool)
                use = sol.run_zones[good] if good.any() else sol.run_zones
                total = float(np.mean([amount(state) for state in use]))
        rows.append(
            {"multiplier": val, "amount": total, **describe_solution(prob, sol, status)}
        )
        sols[str(i + 1)] = sol
    df = pd.DataFrame(rows)
    df["knee"] = np.arange(len(df)) == find_knee(df["amount"], df["cost"])
    if out_plot_file is not None:
        plots.plot_trade_off(
            df,
            x_col="amount",
            label_col="multiplier",
            x_label=name.replace("_", " ").capitalize(),
            out_plot_file=out_plot_file,
        )
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


def calibrate_zone_compat(
    prob: PrioritisationProblem,
    zone1: str,
    zone2: str,
    blm: float,
    values: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    *,
    solver: str = "exact",
    solver_kwargs: Optional[Mapping[str, Any]] = None,
    out_table_file: OutFile = None,
    out_plot_file: OutFile = None,
    out_vec_file: OutFile = None,
    out_vec_lyr: Optional[str] = None,
) -> pd.DataFrame:
    """
    Solve a problem for a range of compatibilities between two zones. The
    higher the value, the less an edge between them costs.

    :param prob: A problem with management zones.
    :param zone1: Name of one zone.
    :param zone2: Name of the other zone.
    :param blm: Boundary length modifier (above 0).
    :param values: Compatibilities (0-1).
    :param solver: The solver (Default = ``'exact'``).
    :param solver_kwargs: Solver options.
    :param out_table_file: Optional output table file (e.g. CSV).
    :param out_plot_file: Optional plot of the cost and the shared edge.
    :param out_vec_file: Optional output vector file of the solutions.
    :param out_vec_lyr: Output layer name.
    :return: DataFrame with the columns ``compat``, ``shared_edge`` (length
             of edge between the two zones) and those of
             :func:`calibrate_blm`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        df = prioritisation.calibrate_zone_compat(
            prob, "no_take", "sustainable", blm=0.01
        )
    """
    if blm <= 0:
        raise rsgispy.RSGISPyException(
            "Zone compatibility has no effect without a BLM above 0."
        )
    for name in (zone1, zone2):
        if name not in prob.zone_names or not prob.has_zones:
            raise rsgispy.RSGISPyException(f"The problem has no zone '{name}'.")
    if zone1 == zone2:
        raise rsgispy.RSGISPyException("zone1 and zone2 must differ.")
    one, two = prob.zone_names.index(zone1), prob.zone_names.index(zone2)
    vals = _check_values(values, "values")
    rows, sols = [], {}
    for i, val in enumerate(vals):
        compat = np.array(prob.zone_compat)
        compat[one, two] = compat[two, one] = val
        item = dataclasses.replace(
            prob, zone_compat=make_compat_matrix(prob.zone_names, compat)
        )
        sol, status = try_solve(item, blm, solver, solver_kwargs)
        shared = np.nan
        if sol is not None:
            adj = calc_zone_adjacency(item, sol)
            pair = adj["zone1"].isin([zone1, zone2]) & adj["zone2"].isin([zone1, zone2])
            pair &= adj["zone1"] != adj["zone2"]
            shared = float(adj.loc[pair, "length"].sum())
        rows.append(
            {"compat": val, "shared_edge": shared, **describe_solution(item, sol, status)}
        )
        sols[str(i + 1)] = sol
    df = pd.DataFrame(rows)
    if out_plot_file is not None:
        plots.plot_calibration(
            df, "compat", ["cost", "shared_edge"], out_plot_file=out_plot_file
        )
    return _finish(prob, df, sols, out_table_file, out_vec_file, out_vec_lyr)


__all__ = [
    "calibrate_annealing_iters",
    "calibrate_blm",
    "calibrate_blm_cohon",
    "calibrate_cost_increase",
    "calibrate_n_runs",
    "calibrate_penalty",
    "calibrate_spf",
    "calibrate_targets",
    "calibrate_zone_compat",
    "check_selection_bias",
    "estimate_blm_range",
]
