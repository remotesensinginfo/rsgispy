"""
Exact solutions of prioritisation problems by mixed integer linear programming
with ``scipy.optimize.milp`` (HiGHS).
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np

import rsgispy
from rsgispy.modelling.prioritisation._calc import (
    ObjectiveTerms,
    boundary_linear,
    build_terms,
    calc_amounts_held,
    calc_boundary_optional,
    calc_cost,
    calc_shortfalls,
    calc_targets_met,
    calc_terms_value,
)
from rsgispy.modelling.prioritisation.problem import (
    HAVE_SCIPY,
    PrioritisationProblem,
    PrioritisationSolution,
)

try:
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError:  # pragma: no cover
    sparse = None  # type: ignore[assignment]


class InfeasibleError(rsgispy.RSGISPyException):
    """The problem has no solution that satisfies every target and limit."""


class NoSolutionError(rsgispy.RSGISPyException):
    """The solver stopped at its time limit before finding a solution."""


@dataclass
class _Rows:
    """Constraint rows collected as sparse triplets."""

    row: List[np.ndarray] = field(default_factory=list)
    col: List[np.ndarray] = field(default_factory=list)
    val: List[np.ndarray] = field(default_factory=list)
    lower: List[np.ndarray] = field(default_factory=list)
    upper: List[np.ndarray] = field(default_factory=list)
    n_rows: int = 0

    def add(self, row: Any, col: Any, val: Any, lower: Any, upper: Any) -> None:
        """Add a block of rows; ``row`` is relative to the block."""
        lower = np.atleast_1d(np.asarray(lower, dtype=np.float64))
        upper = np.atleast_1d(np.asarray(upper, dtype=np.float64))
        self.row.append(np.asarray(row, dtype=np.int64) + self.n_rows)
        self.col.append(np.asarray(col, dtype=np.int64))
        self.val.append(np.asarray(val, dtype=np.float64))
        self.lower.append(lower)
        self.upper.append(upper)
        self.n_rows += len(lower)

    def add_one(self, col: Any, val: Any, lower: float, upper: float) -> None:
        """Add one row, scaled so that its largest coefficient is 1."""
        val = np.asarray(val, dtype=np.float64)
        keep = val != 0
        val, col = val[keep], np.asarray(col)[keep]
        scale = np.abs(val).max() if val.size else 1.0
        self.add(np.zeros(len(col)), col, val / scale, lower / scale, upper / scale)


def _zone_groups(compat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Group zones that count as one in the boundary (equal compatibility)."""
    _, first, group = np.unique(
        np.round(compat, 12), axis=0, return_index=True, return_inverse=True
    )
    group = np.asarray(group).ravel()
    return group, compat[np.ix_(first, first)]


def _add_pairs(
    prob: PrioritisationProblem,
    terms: ObjectiveTerms,
    rows: _Rows,
    n_vars: int,
) -> np.ndarray:
    """
    Add one variable per pair of units and pair of zone groups. Each is the
    product of two selections, and the objective pushes it to its limit.
    Returns the objective coefficients of the new variables.
    """
    n_zones = prob.n_zones
    group, compat = _zone_groups(prob.zone_compat)
    n_groups = compat.shape[0]
    coefs: List[np.ndarray] = []
    parts: List[Tuple[np.ndarray, List[Tuple[int, int, np.ndarray]]]] = []
    if n_groups == 1:
        val = terms.bound * compat[0, 0] + terms.conn
        keep = np.nonzero(val > 0)[0]
        parts.append((keep, [(0, 0, val[keep])]))
    else:
        keep = np.nonzero(terms.bound > 0)[0]
        combos = [
            (grp1, grp2, terms.bound[keep] * compat[grp1, grp2])
            for grp1 in range(n_groups)
            for grp2 in range(n_groups)
            if compat[grp1, grp2] > 0
        ]
        parts.append((keep, combos))
        keep = np.nonzero(terms.conn > 0)[0]
        parts.append((keep, [(-1, -1, terms.conn[keep])]))

    for keep, combos in parts:
        if len(keep) == 0:
            continue
        n_pairs = len(keep)
        start = {}
        for i, (_, _, val) in enumerate(combos):
            start[i] = n_vars
            coefs.append(-val)
            n_vars += n_pairs
        for side, unit in ((0, terms.id1[keep]), (1, terms.id2[keep])):
            for grp in sorted({combo[side] for combo in combos}):
                zones = np.arange(n_zones) if grp < 0 else np.nonzero(group == grp)[0]
                row, col, val = [], [], []
                for i, combo in enumerate(combos):
                    if combo[side] == grp:
                        row.append(np.arange(n_pairs))
                        col.append(start[i] + np.arange(n_pairs))
                        val.append(np.ones(n_pairs))
                for zone in zones:
                    row.append(np.arange(n_pairs))
                    col.append(unit * n_zones + zone)
                    val.append(-np.ones(n_pairs))
                rows.add(
                    np.concatenate(row),
                    np.concatenate(col),
                    np.concatenate(val),
                    np.full(n_pairs, -np.inf),
                    np.zeros(n_pairs),
                )
    return np.concatenate(coefs) if coefs else np.zeros(0)


def _add_limits(prob: PrioritisationProblem, rows: _Rows) -> None:
    """Add the budget, cost ceiling, linear and neighbour constraints."""
    n_units, n_zones = prob.n_units, prob.n_zones
    every = np.arange(n_units * n_zones)
    if prob.budget is not None:
        if isinstance(prob.budget, tuple):
            for zone, limit in enumerate(prob.budget):
                if np.isfinite(limit):
                    rows.add_one(
                        np.arange(n_units) * n_zones + zone,
                        prob.cost[:, zone],
                        -np.inf,
                        limit,
                    )
        else:
            rows.add_one(every, prob.cost.ravel(), -np.inf, prob.budget)
    if prob.max_cost is not None:
        rows.add_one(every, prob.cost.ravel(), -np.inf, prob.max_cost)
    for limit, vals in zip(prob.constraints, prob.constraint_vals):
        coef = np.zeros((n_units, n_zones))
        for zone, name in enumerate(prob.zone_names):
            if limit.zones is None or name in limit.zones:
                coef[:, zone] = vals
        rows.add_one(
            every,
            coef.ravel(),
            limit.value if limit.sense in (">=", "==") else -np.inf,
            limit.value if limit.sense in ("<=", "==") else np.inf,
        )
    if prob.min_neighbours is not None:
        bnd = prob.boundary
        unit = np.concatenate([bnd.id1, bnd.id2])
        near = np.concatenate([bnd.id2, bnd.id1])
        for zone in range(n_zones):
            rows.add(
                np.concatenate([np.arange(n_units), unit]),
                np.concatenate(
                    [np.arange(n_units) * n_zones + zone, near * n_zones + zone]
                ),
                np.concatenate(
                    [
                        np.full(n_units, -float(prob.min_neighbours)),
                        np.ones(len(unit)),
                    ]
                ),
                np.zeros(n_units),
                np.full(n_units, np.inf),
            )


@dataclass
class _Extra:
    """Variables added by the objective."""

    coef: np.ndarray
    upper: np.ndarray
    integer: np.ndarray


def _add_objective(
    prob: PrioritisationProblem, rows: _Rows, n_vars: int
) -> Tuple[_Extra, np.ndarray]:
    """
    Add the target rows and the variables of the objective. Returns them and
    the coefficients of the selection variables (utility only).
    """
    # pylint: disable=too-many-locals
    n_sel = prob.n_units * prob.n_zones
    utility = np.zeros(n_sel)
    none = _Extra(np.zeros(0), np.zeros(0), np.zeros(0))
    amounts = prob.amounts
    if prob.objective == "max_utility":
        for i, row in enumerate(prob.targets):
            if row.kind == "amount":
                line = amounts.getrow(i)
                utility[line.indices] -= row.weight * line.data
        return none, utility

    # Tracked features (a target of 0) take no part.
    active = [i for i, row in enumerate(prob.targets) if row.amount > 0]
    groups = sorted({prob.targets[i].group for i in active})
    if prob.objective == "min_set" or not active:
        extra, extra_col = none, {}
    elif prob.objective == "min_largest_shortfall":
        extra = _Extra(np.ones(1), np.ones(1), np.zeros(1))
        extra_col = {i: (0, 1.0) for i in active}
    elif prob.objective == "min_shortfall":
        extra = _Extra(
            np.asarray([prob.targets[i].weight for i in active]),
            np.ones(len(active)),
            np.zeros(len(active)),
        )
        extra_col = {i: (pos, 1.0) for pos, i in enumerate(active)}
    else:  # max_features
        weight = {prob.targets[i].group: prob.targets[i].weight for i in active}
        extra = _Extra(
            -np.asarray([weight[grp] for grp in groups]),
            np.ones(len(groups)),
            np.ones(len(groups)),
        )
        extra_col = {i: (groups.index(prob.targets[i].group), -1.0) for i in active}
    for i in active:
        line = amounts.getrow(i)
        amount = prob.targets[i].amount
        col, val = line.indices.astype(np.int64), line.data / amount
        need = 1.0
        if i in extra_col:
            pos, coef = extra_col[i]
            col = np.append(col, n_vars + pos)
            val = np.append(val, coef)
            need = 0.0 if prob.objective == "max_features" else 1.0
        # A unit holding more than the target meets it: capping its coefficient
        # does not change the solutions but gives the solver a tighter problem.
        val = np.minimum(val, 1.0)
        rows.add(np.zeros(len(col)), col, val, need, np.inf)
    return extra, utility


def calc_objective_value(
    prob: PrioritisationProblem, terms: ObjectiveTerms, state: np.ndarray
) -> float:
    """
    Value of the problem's objective for a selection, in the original units.
    Penalties are added to a minimisation and taken from a maximisation.

    :param prob: The problem.
    :param terms: Objective terms (without cost for budget objectives).
    :param state: Zone of each unit.
    :return: The value.
    """
    held = calc_amounts_held(prob, state)
    value = calc_terms_value(prob, terms, state)
    if prob.objective == "min_set":
        return value
    short = calc_shortfalls(prob, held)
    active = np.asarray([row.amount > 0 for row in prob.targets])
    weight = np.asarray([row.weight for row in prob.targets])
    if prob.objective == "min_shortfall":
        return value + float(np.sum(short * weight * active))
    if prob.objective == "min_largest_shortfall":
        return value + float(short.max(initial=0.0))
    if prob.objective == "max_features":
        met = calc_targets_met(prob, held)
        total = 0.0
        for grp in {row.group for row in prob.targets if row.amount > 0}:
            idx = [i for i, row in enumerate(prob.targets) if row.group == grp]
            total += prob.targets[idx[0]].weight * bool(np.all(met[idx]))
        return total - value
    kind = np.asarray([row.kind == "amount" for row in prob.targets])
    return float(np.sum(held * weight * kind)) - value


def solve_exact(  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
    prob: PrioritisationProblem,
    blm: float = 0.0,
    *,
    gap: float = 0.05,
    time_limit: Optional[float] = None,
    cost_weight: Optional[float] = None,
    max_boundary: Optional[float] = None,
    exclude: Sequence[np.ndarray] = (),
    min_difference: int = 1,
    verbose: bool = False,
) -> PrioritisationSolution:
    """
    Solve a problem exactly. :func:`solve_problem` is the public interface; the
    extra options here serve the calibration and portfolio functions.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :param gap: Relative gap to the best possible solution at which to stop.
    :param time_limit: Time limit in seconds.
    :param cost_weight: Multiplier of the cost in the objective (Default = 1
                        for ``min_set`` and 0 for the budget objectives,
                        where linear penalties still count).
    :param max_boundary: Upper limit on the boundary length.
    :param exclude: Selections the solution must differ from.
    :param min_difference: Number of units that must differ from each of them.
    :param verbose: Print the solver's progress.
    :return: :class:`PrioritisationSolution`.
    """
    rsgispy.check_optional_dep(HAVE_SCIPY, "solve_exact", "scipy>=1.9", "modelling")
    if not 0 <= gap < 1:
        raise rsgispy.RSGISPyException("gap must be at least 0 and below 1.")
    if time_limit is not None and time_limit <= 0:
        raise rsgispy.RSGISPyException("time_limit must be above 0 seconds.")
    n_units, n_zones = prob.n_units, prob.n_zones
    n_sel = n_units * n_zones

    terms = objective_terms(prob, blm, cost_weight)
    rows = _Rows()

    pair_coef = _add_pairs(prob, terms, rows, n_sel)
    n_vars = n_sel + len(pair_coef)
    extra, utility = _add_objective(prob, rows, n_vars)
    _add_limits(prob, rows)
    if n_zones > 1 or prob.allocate_all:
        rows.add(
            np.repeat(np.arange(n_units), n_zones),
            np.arange(n_sel),
            np.ones(n_sel),
            np.full(n_units, 1.0 if prob.allocate_all else 0.0),
            np.ones(n_units),
        )
    if max_boundary is not None:
        plain = ObjectiveTerms(
            linear=boundary_linear(prob),
            id1=prob.boundary.id1,
            id2=prob.boundary.id2,
            bound=2.0 * prob.boundary.length,
            conn=np.zeros(len(prob.boundary.id1)),
        )
        start = n_vars + len(extra.coef)
        saving = _add_pairs(prob, plain, rows, start)
        extra = _Extra(
            np.append(extra.coef, np.zeros(len(saving))),
            np.append(extra.upper, np.ones(len(saving))),
            np.append(extra.integer, np.zeros(len(saving))),
        )
        rows.add_one(
            np.concatenate([np.arange(n_sel), start + np.arange(len(saving))]),
            np.concatenate([plain.linear.ravel(), saving]),
            -np.inf,
            max_boundary,
        )
    for other in exclude:
        # Units that differ: selected ones that leave their zone, and
        # unselected ones that enter any zone.
        coef = np.ones((n_units, n_zones))
        sel = np.nonzero(other)[0]
        coef[sel] = 0.0
        coef[sel, other[sel] - 1] = -1.0
        rows.add_one(
            np.arange(n_sel), coef.ravel(), float(min_difference) - len(sel), np.inf
        )

    coef = np.concatenate([terms.linear.ravel() + utility, pair_coef, extra.coef])
    n_vars = len(coef)
    lower = np.zeros(n_vars)
    upper = np.concatenate(
        [prob.allowed.ravel().astype(np.float64), np.ones(len(pair_coef)), extra.upper]
    )
    lower[:n_sel][prob.lock_zone.repeat(n_zones) > 0] = upper[:n_sel][
        prob.lock_zone.repeat(n_zones) > 0
    ]
    integer = np.concatenate([np.ones(n_sel), np.zeros(len(pair_coef)), extra.integer])
    scale = np.abs(coef).max(initial=0.0) or 1.0

    limits = []
    if rows.n_rows:
        mat = sparse.csr_matrix(
            (
                np.concatenate(rows.val),
                (np.concatenate(rows.row), np.concatenate(rows.col)),
            ),
            shape=(rows.n_rows, n_vars),
        )
        limits = [
            LinearConstraint(
                mat, np.concatenate(rows.lower), np.concatenate(rows.upper)
            )
        ]
    options: Dict[str, Any] = {"mip_rel_gap": gap, "disp": verbose}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    begin = time.perf_counter()
    res = milp(
        coef / scale,
        integrality=integer,
        bounds=Bounds(lower, upper),
        constraints=limits,
        options=options,
    )
    run_time = time.perf_counter() - begin

    if res.x is None:
        if res.status == 2:
            raise InfeasibleError(
                "No selection satisfies every target and limit. "
                "diagnose_infeasibility can find the conflict."
            )
        if res.status == 1:
            raise NoSolutionError(
                f"The exact solver found no solution in {run_time:.0f} s. Allow more "
                "time, use a larger gap or a smaller BLM, or use the annealing solver."
            )
        raise rsgispy.RSGISPyException(f"The exact solver failed: {res.message}")

    chosen = res.x[:n_sel].reshape(n_units, n_zones) > 0.5
    state = np.where(chosen.any(axis=1), chosen.argmax(axis=1) + 1, 0).astype(np.int64)
    achieved = None if res.mip_gap is None else float(res.mip_gap)
    if res.status == 0:
        status = "optimal"
    else:
        status = "time_limit"
        warnings.warn(
            f"The exact solver stopped at its time limit after {run_time:.0f} s with "
            f"a gap of {100 * (achieved or 0.0):.1f} % (requested: {100 * gap:g} %).",
            RuntimeWarning,
            stacklevel=3,
        )
    return make_solution(
        prob,
        state,
        blm,
        terms,
        solver="exact",
        status=status,
        gap=achieved,
        run_time=run_time,
        settings={"gap": gap, "time_limit": time_limit},
    )


def objective_terms(
    prob: PrioritisationProblem, blm: float, cost_weight: Optional[float] = None
) -> ObjectiveTerms:
    """Objective terms, in which the budget objectives leave out the cost."""
    if cost_weight is None and prob.objective != "min_set":
        terms = build_terms(prob, blm, 0.0)
        return ObjectiveTerms(
            linear=terms.linear + prob.penalty[:, None],
            id1=terms.id1,
            id2=terms.id2,
            bound=terms.bound,
            conn=terms.conn,
        )
    return build_terms(prob, blm, 1.0 if cost_weight is None else cost_weight)


def make_solution(
    prob: PrioritisationProblem,
    state: np.ndarray,
    blm: float,
    terms: Optional[ObjectiveTerms] = None,
    **kwargs: Any,
) -> PrioritisationSolution:
    """Build a solution, recalculating every value from the selection."""
    if terms is None:
        terms = objective_terms(prob, blm)
    held = calc_amounts_held(prob, state)
    met = calc_targets_met(prob, held)
    if kwargs.get("solver") == "exact" and prob.objective == "min_set":
        if not np.all(met):
            warnings.warn(
                "Rounding left a target of the exact solution very slightly missed.",
                RuntimeWarning,
                stacklevel=4,
            )
    kwargs.setdefault("objective_value", calc_objective_value(prob, terms, state))
    return PrioritisationSolution(
        zone=state,
        zone_names=prob.zone_names,
        cost=calc_cost(prob, state),
        boundary=calc_boundary_optional(prob, state),
        targets_met=met,
        blm=float(blm),
        **kwargs,
    )
