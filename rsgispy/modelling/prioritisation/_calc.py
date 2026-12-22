"""
Costs, boundaries, amounts and scores of a selection, shared by the solvers and
the evaluation functions.
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

import rsgispy
from rsgispy.modelling.prioritisation.problem import (
    TARGET_TOL,
    PrioritisationProblem,
)


@dataclass(frozen=True)
class ObjectiveTerms:
    """
    The objective without targets: ``linear[i, z]`` is added when unit ``i`` is
    in zone ``z``, and for each pair of units in zones ``z`` and ``v``
    ``bound * compat[z, v] + conn`` is taken off.
    """

    linear: np.ndarray
    id1: np.ndarray
    id2: np.ndarray
    bound: np.ndarray
    conn: np.ndarray


def boundary_linear(prob: PrioritisationProblem) -> np.ndarray:
    """Boundary of each unit in each zone when it has no selected neighbour."""
    bnd = prob.boundary
    outer = bnd.perimeter - (1.0 - prob.edge_factor) * bnd.exposed
    return outer[:, None] * np.diag(prob.zone_compat)[None, :]


def _merge_pairs(n_units: int, *parts: Any) -> Any:
    """Merge lists of pairs, giving one value column per list."""
    keys = np.concatenate([np.asarray(p[0]) * n_units + np.asarray(p[1]) for p in parts])
    uniq, inverse = np.unique(keys, return_inverse=True)
    vals = np.zeros((len(uniq), len(parts)))
    start = 0
    for i, part in enumerate(parts):
        stop = start + len(part[0])
        np.add.at(vals[:, i], inverse[start:stop], part[2])
        start = stop
    return uniq // n_units, uniq % n_units, vals


def build_terms(
    prob: PrioritisationProblem, blm: float, cost_weight: float = 1.0
) -> ObjectiveTerms:
    """
    Build the linear and pairwise terms of the objective.

    :param prob: The problem.
    :param blm: Boundary length modifier.
    :param cost_weight: Multiplier of the cost and the linear penalties.
    :return: :class:`ObjectiveTerms`.
    """
    if not np.isfinite(blm) or blm < 0:
        raise rsgispy.RSGISPyException("blm must be finite and not negative.")
    linear = cost_weight * (prob.cost + prob.penalty[:, None])
    empty = np.zeros(0, dtype=np.int64)
    bound = (empty, empty, np.zeros(0))
    conn = (empty, empty, np.zeros(0))
    if blm > 0:
        bnd = prob.boundary
        linear = linear + blm * boundary_linear(prob)
        bound = (bnd.id1, bnd.id2, 2.0 * blm * bnd.length)
    if prob.connectivity is not None and prob.connectivity_weight > 0:
        link = prob.connectivity
        vals = prob.connectivity_weight * link.value
        out = np.bincount(link.id1, weights=vals, minlength=prob.n_units)
        if link.symmetric:
            out += np.bincount(link.id2, weights=vals, minlength=prob.n_units)
            vals = 2.0 * vals
        linear = linear + out[:, None]
        conn = (
            np.minimum(link.id1, link.id2),
            np.maximum(link.id1, link.id2),
            vals,
        )
    id1, id2, vals = _merge_pairs(prob.n_units, bound, conn)
    return ObjectiveTerms(
        linear=linear, id1=id1, id2=id2, bound=vals[:, 0], conn=vals[:, 1]
    )


def calc_terms_value(
    prob: PrioritisationProblem, terms: ObjectiveTerms, state: np.ndarray
) -> float:
    """Value of the objective terms for a selection."""
    sel = np.nonzero(state)[0]
    val = terms.linear[sel, state[sel] - 1].sum()
    zn1, zn2 = state[terms.id1], state[terms.id2]
    both = (zn1 > 0) & (zn2 > 0)
    compat = prob.zone_compat[zn1[both] - 1, zn2[both] - 1]
    return float(val - np.sum(terms.bound[both] * compat + terms.conn[both]))


def calc_cost(prob: PrioritisationProblem, state: np.ndarray) -> float:
    """Total cost of a selection, without penalties."""
    sel = np.nonzero(state)[0]
    return float(prob.cost[sel, state[sel] - 1].sum())


def calc_boundary_length(prob: PrioritisationProblem, state: np.ndarray) -> float:
    """Boundary length of a selection, with the edge factor and compatibility."""
    sel = np.nonzero(state)[0]
    val = boundary_linear(prob)[sel, state[sel] - 1].sum()
    bnd = prob.boundary
    zn1, zn2 = state[bnd.id1], state[bnd.id2]
    both = (zn1 > 0) & (zn2 > 0)
    compat = prob.zone_compat[zn1[both] - 1, zn2[both] - 1]
    # Rounding can leave a tiny negative value when there is no boundary.
    return max(float(val - 2.0 * np.sum(bnd.length[both] * compat)), 0.0)


def can_calc_boundary(prob: PrioritisationProblem) -> bool:
    """Whether the planning units have a usable boundary."""
    if "boundary" in prob._cache:  # pylint: disable=protected-access
        return True
    crs = prob.gdf.crs
    types = set(prob.gdf.geometry.geom_type.dropna())
    return not (crs is not None and crs.is_geographic) and types <= {
        "Polygon",
        "MultiPolygon",
    }


def calc_boundary_optional(
    prob: PrioritisationProblem, state: np.ndarray
) -> Optional[float]:
    """Boundary length, or ``None`` when the units have no usable boundary."""
    return calc_boundary_length(prob, state) if can_calc_boundary(prob) else None


def calc_amounts_held(prob: PrioritisationProblem, state: np.ndarray) -> np.ndarray:
    """Amount of each target held by a selection."""
    flat = np.zeros(prob.n_units * prob.n_zones)
    sel = np.nonzero(state)[0]
    flat[sel * prob.n_zones + state[sel] - 1] = 1.0
    return np.asarray(prob.amounts @ flat).ravel()


def calc_targets_met(
    prob: PrioritisationProblem, held: np.ndarray, target_tolerance: float = 1.0
) -> np.ndarray:
    """Whether each target is met."""
    return held >= prob.target_amounts * target_tolerance * (1.0 - 2 * TARGET_TOL)


def calc_shortfalls(prob: PrioritisationProblem, held: np.ndarray) -> np.ndarray:
    """Proportional shortfall of each target (0 = met, 1 = nothing held)."""
    amount = prob.target_amounts
    out = np.zeros_like(amount)
    has = amount > 0
    out[has] = np.clip((amount[has] - held[has]) / amount[has], 0.0, 1.0)
    out[out <= 2 * TARGET_TOL] = 0.0
    return out


def calc_n_patches(prob: PrioritisationProblem, state: np.ndarray) -> np.ndarray:
    """Patch number (from 1) of each selected unit; 0 for the others."""
    from scipy import sparse  # pylint: disable=import-outside-toplevel
    from scipy.sparse import csgraph  # pylint: disable=import-outside-toplevel

    bnd = prob.boundary
    keep = (state[bnd.id1] > 0) & (state[bnd.id2] > 0)
    graph = sparse.coo_matrix(
        (np.ones(int(keep.sum())), (bnd.id1[keep], bnd.id2[keep])),
        shape=(prob.n_units, prob.n_units),
    )
    _, labels = csgraph.connected_components(graph, directed=False)
    out = np.zeros(prob.n_units, dtype=np.int64)
    sel = state > 0
    out[sel] = np.unique(labels[sel], return_inverse=True)[1] + 1
    return out
