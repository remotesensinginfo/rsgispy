"""
Simulated annealing, following Marxan (Ball et al., 2009), and greedy
heuristics for minimum set problems.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.modelling.prioritisation import _annealing_kernels as kernels
from rsgispy.modelling.prioritisation._calc import (
    ObjectiveTerms,
    calc_amounts_held,
    calc_boundary_length,
    calc_cost,
    calc_shortfalls,
    calc_targets_met,
    calc_terms_value,
    can_calc_boundary,
)
from rsgispy.modelling.prioritisation.exact import make_solution, objective_terms
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
)

IMPROVEMENTS = (None, "normal", "swap")
GREEDY_METHODS = ("greedy", "richness", "sum_rarity")
_CHUNK = 200000


def _check_supported(prob: PrioritisationProblem, name: str) -> None:
    """Raise an error for what only the exact solver can do."""
    if prob.objective != "min_set":
        raise rsgispy.RSGISPyException(
            f"The {name} solver only supports the 'min_set' objective, not "
            f"'{prob.objective}'. Use the exact solver, or a cost_threshold with "
            "annealing."
        )
    unsupported = [
        label
        for label, given in (
            ("max_cost", prob.max_cost is not None),
            ("min_neighbours", prob.min_neighbours is not None),
            ("linear_constraints", len(prob.constraints) > 0),
        )
        if given
    ]
    if unsupported:
        raise rsgispy.RSGISPyException(
            f"The {name} solver does not support {', '.join(unsupported)}; use the "
            "exact solver."
        )


def calc_base_penalties(prob: PrioritisationProblem, blm: float = 0.0) -> np.ndarray:
    """
    Estimate the cost of meeting each target on its own, which scales the
    penalty for missing it (Marxan's base penalty). Units are added in order
    of lowest cost (including ``blm`` times the whole perimeter) per amount
    that still counts until the target is met; locked-in units come first.

    The penalties depend on ``blm``, so they change in a BLM calibration.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :return: Array with one value per target (0 for tracked features).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        base = prioritisation.calc_base_penalties(prob, blm=0.01)
    """
    n_zones = prob.n_zones
    price = np.maximum(prob.cost + prob.penalty[:, None], 0.0)
    if blm > 0:
        price = price + blm * prob.boundary.perimeter[:, None]
    price = np.where(prob.allowed, price, np.inf).ravel()
    locked = prob.lock_zone > 0
    typical = float(np.mean(price[np.isfinite(price)])) if np.any(
        np.isfinite(price)
    ) else 1.0
    out = np.zeros(len(prob.targets))
    for i, target in enumerate(prob.targets):
        if target.amount <= 0:
            continue
        line = prob.amounts.getrow(i)
        amount, cost = line.data.astype(np.float64), price[line.indices]
        unit = line.indices // n_zones
        keep = np.isfinite(cost) & (amount > 0)
        amount, cost, unit = amount[keep], cost[keep], unit[keep]
        if n_zones > 1 and len(unit):
            # Each unit counts once, in its best zone for this target.
            order = np.lexsort((cost / amount, unit))
            first = np.unique(unit[order], return_index=True)[1]
            amount, cost, unit = (arr[order][first] for arr in (amount, cost, unit))
        fixed = locked[unit]
        total = float(cost[fixed].sum())
        need = target.amount - float(amount[fixed].sum())
        amount, cost = amount[~fixed], cost[~fixed]
        while need > 1e-9 * target.amount and len(amount):
            ratio = cost / np.minimum(amount, need)
            order = np.argsort(ratio, kind="stable")
            # While no unit holds more than is needed, the order stays the same.
            left = need - np.concatenate([[0.0], np.cumsum(amount[order])[:-1]])
            n_take = max(int(np.sum(left >= amount.max())), 1)
            take = order[:n_take]
            total += float(cost[take].sum())
            need -= float(amount[take].sum())
            rest = np.ones(len(amount), dtype=bool)
            rest[take] = False
            amount, cost = amount[rest], cost[rest]
        if need > 1e-9 * target.amount:
            # The target cannot be met: scale up what can be had.
            total *= target.amount / max(target.amount - need, 1e-3 * target.amount)
        out[i] = total if total > 0 else max(typical, 1e-12)
    return out


@dataclass
class _Arrays:
    """The problem as arrays for the kernels."""

    linear: np.ndarray
    cost: np.ndarray
    amounts: Tuple[np.ndarray, np.ndarray, np.ndarray]
    neighbours: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    compat: np.ndarray
    target: np.ndarray
    fpf: np.ndarray
    c_ptr: np.ndarray
    c_val: np.ndarray
    free: np.ndarray


def _make_arrays(
    prob: PrioritisationProblem, terms: ObjectiveTerms, blm: float
) -> _Arrays:
    """Convert a problem to the arrays the kernels use."""
    n_units, n_zones = prob.n_units, prob.n_zones
    zero = np.zeros((n_units, 1))
    by_unit = prob.amounts.T.tocsr()
    by_unit.eliminate_zeros()
    by_unit.sort_indices()

    one = np.concatenate([terms.id1, terms.id2])
    two = np.concatenate([terms.id2, terms.id1])
    order = np.argsort(one, kind="stable")
    n_ptr = np.concatenate([[0], np.cumsum(np.bincount(one, minlength=n_units))])

    compat = np.zeros((n_zones + 1, n_zones + 1))
    compat[1:, 1:] = prob.zone_compat

    can = np.column_stack([prob.can_be_free, prob.allowed])
    # A unit locked out of every zone can only be unselected.
    c_ptr = np.concatenate([[0], np.cumsum(can.sum(axis=1))])
    c_val = np.nonzero(can)[1]

    spf = np.asarray([row.spf for row in prob.targets], dtype=np.float64)
    return _Arrays(
        linear=kernels.as_f8(np.hstack([zero, terms.linear])),
        cost=kernels.as_f8(np.hstack([zero, prob.cost])),
        amounts=(
            kernels.as_i8(by_unit.indptr),
            kernels.as_i8(by_unit.indices),
            kernels.as_f8(by_unit.data),
        ),
        neighbours=(
            kernels.as_i8(n_ptr),
            kernels.as_i8(two[order]),
            kernels.as_f8(np.concatenate([terms.bound, terms.bound])[order]),
            kernels.as_f8(np.concatenate([terms.conn, terms.conn])[order]),
        ),
        compat=compat,
        target=kernels.as_f8(prob.target_amounts),
        fpf=kernels.as_f8(spf * calc_base_penalties(prob, blm)),
        c_ptr=kernels.as_i8(c_ptr),
        c_val=kernels.as_i8(c_val),
        free=kernels.as_i8(np.nonzero(np.diff(c_ptr) > 1)[0]),
    )


def _fixed_state(prob: PrioritisationProblem) -> np.ndarray:
    """Starting state with the locks applied and nothing else selected."""
    state = prob.lock_zone.astype(np.int64).copy()
    if prob.allocate_all:
        open_units = state == 0
        price = np.where(prob.allowed, prob.cost, np.inf)
        state[open_units] = price[open_units].argmin(axis=1) + 1
    return state


def _start_state(
    prob: PrioritisationProblem, arrs: _Arrays, init_prop: float, rng: Any
) -> np.ndarray:
    """Starting state of a run: the given selection, or a random one."""
    state = _fixed_state(prob)
    free = arrs.free
    if prob.init_zone is not None:
        wanted = prob.init_zone[free]
        allowed = np.column_stack([prob.can_be_free, prob.allowed])
        good = allowed[free, wanted]
        state[free[good]] = wanted[good]
        return state
    chosen = np.ones(len(free), bool) if prob.allocate_all else (
        rng.random(len(free)) < init_prop
    )
    pick = rng.random(len(free))
    first = arrs.c_ptr[free] + (0 if prob.allocate_all else 1)
    n_state = arrs.c_ptr[free + 1] - first
    zone = arrs.c_val[first + np.minimum((pick * n_state).astype(np.int64), n_state - 1)]
    state[free[chosen]] = zone[chosen]
    return state


def _calc_penalty(prob: PrioritisationProblem, fpf: np.ndarray, held: Any) -> float:
    """Total penalty for missed targets."""
    return float(np.sum(fpf * calc_shortfalls(prob, held)))


def _run_once(  # pylint: disable=too-many-arguments,too-many-locals,too-many-positional-arguments
    prob: PrioritisationProblem,
    terms: ObjectiveTerms,
    arrs: _Arrays,
    seed: Any,
    opts: Dict[str, Any],
) -> Tuple[np.ndarray, float, float]:
    """One annealing run; returns the state and the temperatures used."""
    rng = np.random.default_rng(seed)
    state = _start_state(prob, arrs, opts["init_prop"], rng)
    n_free, n_iters = len(arrs.free), opts["n_iters"]
    shared = (*arrs.amounts, *arrs.neighbours, arrs.compat, arrs.target, arrs.fpf)
    choices = (arrs.c_ptr, arrs.c_val)
    held = calc_amounts_held(prob, state)
    temp0, temp1 = opts["temperatures"] or (0.0, 0.0)
    if n_free and n_iters:
        if opts["temperatures"] is None:
            n_smpls = max(n_iters // 100, 100)
            low, high = kernels.sample_changes(
                state.copy(),
                held.copy(),
                arrs.free[rng.integers(0, n_free, n_smpls)],
                rng.random(n_smpls),
                *choices,
                arrs.linear,
                prob.n_zones,
                *shared,
            )
            temp0 = low + 0.1 * (high - low)
            # The smallest increase can be next to nothing, which would leave
            # most of the run too cold to change anything.
            temp1 = max(low, 0.01 * temp0)
        n_temps = min(opts["n_temps"], n_iters)
        cooling = (
            (temp1 / temp0) ** (1.0 / max(n_temps - 1, 1)) if temp0 > 0 else 1.0
        )
        totals = np.array([0.0, calc_cost(prob, state)])
        for start in range(0, n_iters, _CHUNK):
            size = min(_CHUNK, n_iters - start)
            kernels.anneal_chunk(
                state,
                held,
                totals,
                start,
                n_iters,
                n_temps,
                temp0,
                cooling,
                arrs.free[rng.integers(0, n_free, size)],
                rng.random(size),
                rng.random(size),
                *choices,
                arrs.linear,
                arrs.cost,
                prob.n_zones,
                *shared,
                *opts["threshold"],
            )
    if n_free and opts["improvement"] is not None:
        # Start from exact amounts, without the rounding of many changes.
        held = calc_amounts_held(prob, state)
        score = calc_terms_value(prob, terms, state) + _calc_penalty(
            prob, arrs.fpf, held
        )
        threshold, thresh_a, thresh_b = opts["threshold"]
        kernels.improve(
            state,
            held,
            np.array([score, calc_cost(prob, state)]),
            arrs.free[rng.permutation(n_free)],
            opts["improvement"] == "swap",
            1e-9 * max(abs(score), 1e-6),
            *choices,
            arrs.linear,
            arrs.cost,
            prob.n_zones,
            *shared,
            threshold,
            thresh_a * math.exp(thresh_b) - thresh_a,
            1000,
        )
    return state, temp0, temp1


def make_run_table(
    prob: PrioritisationProblem,
    states: Sequence[np.ndarray],
    terms: ObjectiveTerms,
    fpf: np.ndarray,
    target_tolerance: float = 1.0,
    threshold: Tuple[float, float, float] = (math.inf, 0.0, 0.0),
) -> pd.DataFrame:
    """
    Tabulate a set of runs, as Marxan's summary file does.

    :param prob: The problem.
    :param states: Zone of each unit in each run.
    :param terms: Objective terms.
    :param fpf: Full penalty of each target.
    :param target_tolerance: Proportion of a target at which it is met.
    :param threshold: Cost threshold and its two penalty parameters.
    :return: DataFrame with one row per run.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    active = prob.target_amounts > 0
    with_boundary = can_calc_boundary(prob)
    rows: List[Dict[str, Any]] = []
    for i, state in enumerate(states):
        held = calc_amounts_held(prob, state)
        short = calc_shortfalls(prob, held)
        missed = active & ~calc_targets_met(prob, held, target_tolerance)
        cost = calc_cost(prob, state)
        penalty = _calc_penalty(prob, fpf, held)
        over = max(cost - threshold[0], 0.0)
        extra = over * (threshold[1] * math.exp(threshold[2]) - threshold[1])
        rows.append(
            {
                "run": i + 1,
                "score": calc_terms_value(prob, terms, state) + penalty + extra,
                "cost": cost,
                "n_units": int(np.count_nonzero(state)),
                "boundary": (
                    calc_boundary_length(prob, state) if with_boundary else np.nan
                ),
                "penalty": penalty,
                "shortfall": float(np.sum(short * prob.target_amounts)),
                "targets_missed": int(missed.sum()),
                "min_prop_met": float(1.0 - short.max(initial=0.0)),
                "over_threshold": bool(over > 0),
            }
        )
    df = pd.DataFrame(rows)
    df["all_targets_met"] = df["targets_missed"] == 0
    df["lowest_score"] = np.arange(len(df)) == int(df["score"].argmin())
    good = df["all_targets_met"] & ~df["over_threshold"]
    if not good.any():
        good = ~df["over_threshold"]
    best = -1
    if good.any():
        best = int(df["score"].where(good).argmin())
    df["best"] = np.arange(len(df)) == best
    return df


def solve_problem_annealing(  # pylint: disable=too-many-arguments,too-many-locals
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    n_runs: int = 100,
    n_iters: int = 1_000_000,
    n_temps: int = 10_000,
    init_prop: float = 0.5,
    temperatures: Optional[Tuple[float, float]] = None,
    improvement: Optional[str] = "normal",
    target_tolerance: float = 1.0,
    cost_threshold: Optional[float] = None,
    threshold_penalty: Tuple[float, float] = (14.0, 1.0),
    n_jobs: int = 1,
    rnd_seed: Optional[int] = None,
    use_pbar: bool = True,
) -> PrioritisationSolution:
    """
    Solve a minimum set problem many times by simulated annealing, as Marxan
    does. It gives good solutions rather than the proven best one, copes with
    larger problems than the exact solver, and the repeated runs show how
    often each unit is selected (:func:`calc_selection_frequency`).

    Targets are not strict: missing one adds a penalty of its species penalty
    factor (``spf``) times the approximate cost of meeting it times the
    proportion missed. Calibrate the factors with :func:`calibrate_spf`.

    The best run is the one with the lowest score among those that meet every
    target. If none does it is the lowest score, with a warning. (Marxan
    always reports the lowest score; ``run_table`` marks that run too.)

    :param prob: The problem. The objective must be ``'min_set'``.
    :param blm: Boundary length modifier (Default = 0).
    :param n_runs: Number of runs (Default = 100).
    :param n_iters: Iterations of each run (Default = 1,000,000).
    :param n_temps: Number of steps in which the temperature falls.
    :param init_prop: Share of the free units selected at random at the start
                      of each run, unless the problem has a starting
                      selection.
    :param temperatures: Optional start and end temperature. By default they
                         are set for each run from the increases in score of
                         a random sample of changes: the end is the smallest
                         increase (at least 1 % of the start) and the start is
                         the smallest plus a tenth of their range.
    :param improvement: What follows annealing: ``'normal'`` (Default) tries
                        changing each unit until nothing improves, ``'swap'``
                        also tries exchanging pairs of units (slow for large
                        problems) and ``None`` does nothing.
    :param target_tolerance: Proportion of a target at which it is reported as
                             met. It does not affect the search.
    :param cost_threshold: Optional cost above which a penalty applies. It can
                           still be exceeded, so the fixed-budget objectives
                           of the exact solver are usually better.
    :param threshold_penalty: The parameters A and b of the threshold penalty
                              ``(cost - threshold) * (A exp(b t) - A)``, where
                              t goes from 0 to 1 during a run.
    :param n_jobs: Number of runs made at the same time (threads; needs
                   ``numba`` to be faster). Results do not depend on it.
    :param rnd_seed: Seed of the random numbers; the one used is recorded in
                     the solution.
    :param use_pbar: Show a progress bar (Default = ``True``).
    :return: :class:`PrioritisationSolution` of the best run, with every run
             in ``run_zones`` and ``run_table``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        sol = prioritisation.solve_problem_annealing(
            prob, blm=0.01, n_runs=100, n_jobs=4, rnd_seed=42
        )
        print(sol.run_table.sort_values("score").head())
    """
    _check_supported(prob, "annealing")
    if n_runs < 1 or n_iters < 0 or n_temps < 1 or n_jobs < 1:
        raise rsgispy.RSGISPyException(
            "n_runs, n_temps and n_jobs must be at least 1, and n_iters at least 0."
        )
    if not 0 <= init_prop <= 1:
        raise rsgispy.RSGISPyException("init_prop must be between 0 and 1.")
    if improvement not in IMPROVEMENTS:
        raise rsgispy.RSGISPyException(
            f"improvement must be one of {IMPROVEMENTS}, not {improvement!r}."
        )
    if not 0 < target_tolerance <= 1:
        raise rsgispy.RSGISPyException("target_tolerance must be above 0, up to 1.")
    if target_tolerance < 0.95:
        warnings.warn(
            "A target_tolerance below 0.95 reports targets as met that are clearly "
            "missed.",
            UserWarning,
            stacklevel=2,
        )
    if temperatures is not None and not temperatures[0] >= temperatures[1] > 0:
        raise rsgispy.RSGISPyException(
            "temperatures must be a start and an end above 0, the start not lower."
        )
    if rnd_seed is None:
        rnd_seed = int(np.random.default_rng().integers(2**31))

    begin = time.perf_counter()
    terms = objective_terms(prob, blm)
    arrs = _make_arrays(prob, terms, blm)
    threshold = (
        math.inf if cost_threshold is None else float(cost_threshold),
        float(threshold_penalty[0]),
        float(threshold_penalty[1]),
    )
    opts = {
        "n_iters": int(n_iters),
        "n_temps": int(n_temps),
        "init_prop": float(init_prop),
        "temperatures": temperatures,
        "improvement": improvement,
        "threshold": threshold,
    }
    seeds = np.random.SeedSequence(rnd_seed).spawn(n_runs)

    def run(seed: Any) -> Tuple[np.ndarray, float, float]:
        return _run_once(prob, terms, arrs, seed, opts)

    tqdm = rsgispy.get_tqdm()
    if n_jobs == 1:
        results = [run(sd) for sd in tqdm(seeds, disable=not use_pbar)]
    else:
        # The first run compiles the kernels.
        results = [run(seeds[0])]
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            results += list(
                tqdm(
                    pool.map(run, seeds[1:]), total=n_runs - 1, disable=not use_pbar
                )
            )
    states = np.asarray([res[0] for res in results], dtype=np.int16)
    run_time = time.perf_counter() - begin

    table = make_run_table(
        prob, states.astype(np.int64), terms, arrs.fpf, target_tolerance, threshold
    )
    if table["best"].any():
        best = int(table["best"].argmax())
    else:
        best = int(table["score"].argmin())
        warnings.warn(
            "Every run exceeds the cost threshold.", RuntimeWarning, stacklevel=2
        )
    if table.loc[best, "targets_missed"] > 0:
        held = calc_amounts_held(prob, states[best].astype(np.int64))
        met = calc_targets_met(prob, held, target_tolerance)
        names = [row.label for row, good in zip(prob.targets, met) if not good]
        warnings.warn(
            f"No run meets every target; the best one misses: {', '.join(names)}. "
            "Raise their spf (see calibrate_spf) or use more iterations.",
            RuntimeWarning,
            stacklevel=2,
        )
    settings = {
        "n_runs": n_runs,
        "target_tolerance": target_tolerance,
        "cost_threshold": cost_threshold,
        "threshold_penalty": threshold_penalty,
        "score": float(table.loc[best, "score"]),
        **{key: val for key, val in opts.items() if key != "threshold"},
    }
    settings["temperatures"] = [results[best][1], results[best][2]]
    return make_solution(
        prob,
        states[best].astype(np.int64),
        blm,
        terms,
        solver="annealing",
        status=(
            "targets_met"
            if table.loc[best, "targets_missed"] == 0
            else "targets_missed"
        ),
        run_time=run_time,
        rnd_seed=rnd_seed,
        settings=settings,
        run_zones=states,
        run_table=table,
    )


def solve_problem_greedy(
    prob: PrioritisationProblem, blm: float = 0.0, *, method: str = "greedy"
) -> PrioritisationSolution:
    """
    Solve a minimum set problem quickly by adding one unit at a time. The
    result is a baseline or a starting point, usually clearly worse than the
    other solvers.

    :param prob: The problem. The objective must be ``'min_set'``.
    :param blm: Boundary length modifier (Default = 0).
    :param method: ``'greedy'`` (Default) takes the unit that lowers the
                   annealing score most, then the cheapest units that fill the
                   remaining shortfalls; ``'richness'`` the unit holding the
                   most features with an unmet target; ``'sum_rarity'`` the
                   unit with the largest share of the total of those features.
    :return: :class:`PrioritisationSolution`; ``order`` gives the order in
             which units were added (0 = locked in or not selected).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        sol = prioritisation.solve_problem_greedy(prob, method="sum_rarity")
    """
    _check_supported(prob, "greedy")
    if method not in GREEDY_METHODS:
        raise rsgispy.RSGISPyException(
            f"method must be one of {GREEDY_METHODS}, not '{method}'."
        )
    begin = time.perf_counter()
    terms = objective_terms(prob, blm)
    arrs = _make_arrays(prob, terms, blm)
    state = _fixed_state(prob)
    order = np.zeros(prob.n_units, dtype=np.int64)
    held = calc_amounts_held(prob, state)
    total = np.maximum(np.asarray([row.total for row in prob.targets]), 1e-300)
    kernels.greedy_moves(
        state,
        held,
        order,
        GREEDY_METHODS.index(method),
        1e-9 * max(float(np.abs(terms.linear).max(initial=0.0)), 1e-6),
        arrs.free,
        arrs.c_ptr,
        arrs.c_val,
        arrs.linear,
        prob.n_zones,
        *arrs.amounts,
        *arrs.neighbours,
        arrs.compat,
        arrs.target,
        arrs.fpf,
        kernels.as_f8(total),
    )
    met = calc_targets_met(prob, calc_amounts_held(prob, state))
    return make_solution(
        prob,
        state,
        blm,
        terms,
        solver="greedy",
        status="targets_met" if np.all(met) else "targets_missed",
        run_time=time.perf_counter() - begin,
        settings={"method": method},
        order=order,
    )


__all__ = [
    "calc_base_penalties",
    "make_run_table",
    "solve_problem_annealing",
    "solve_problem_greedy",
]
