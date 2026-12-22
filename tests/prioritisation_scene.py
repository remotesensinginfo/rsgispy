"""Synthetic planning units and a brute-force solver for the prioritisation tests."""

import itertools

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box

CRS = "EPSG:32630"
X0, Y0 = 500000.0, 5200000.0


def square_units(n_cols, n_rows, size=100.0):
    """Square planning units, row by row."""
    return [
        box(X0 + c * size, Y0 + r * size, X0 + (c + 1) * size, Y0 + (r + 1) * size)
        for r in range(n_rows)
        for c in range(n_cols)
    ]


def hexagon_units(n_cols, n_rows, radius=57.3):
    """Flat-topped hexagons whose shared vertices differ by rounding."""
    height = np.sqrt(3) * radius
    return [
        Polygon(
            [
                (
                    X0 + 1.5 * radius * c + radius * np.cos(k * np.pi / 3),
                    Y0 + height * (r + 0.5 * (c % 2)) + radius * np.sin(k * np.pi / 3),
                )
                for k in range(6)
            ]
        )
        for r in range(n_rows)
        for c in range(n_cols)
    ]


def make_units(n_cols=3, n_rows=3, rnd_seed=0, n_features=2, geoms=None):
    """Planning units with a cost, sparse features ``f1..fn`` and zone costs."""
    rng = np.random.default_rng(rnd_seed)
    geoms = square_units(n_cols, n_rows) if geoms is None else geoms
    n_units = len(geoms)
    data = {"pu": np.arange(n_units) + 100, "cost": rng.uniform(1, 5, n_units)}
    for i in range(n_features):
        data[f"f{i + 1}"] = np.round(
            rng.uniform(0, 10, n_units) * (rng.random(n_units) < 0.7), 2
        )
        data[f"f{i + 1}"][i % n_units] = 5.0
    data["cost_a"] = rng.uniform(1, 5, n_units)
    data["cost_b"] = rng.uniform(1, 5, n_units)
    data["cost_c"] = rng.uniform(1, 5, n_units)
    return gpd.GeoDataFrame(data, geometry=geoms, crs=CRS)


def all_states(prob):
    """Every allocation of units to zones that the locks allow."""
    allowed, free = prob.allowed, prob.can_be_free
    choices = [
        ([0] if free[i] else []) + [z + 1 for z in range(prob.n_zones) if allowed[i, z]]
        for i in range(prob.n_units)
    ]
    return (np.asarray(state) for state in itertools.product(*choices))


def direct_boundary(prob, state):
    """Boundary with zone compatibility, from the edge costs in the docs."""
    bnd, compat = prob.boundary, prob.zone_compat
    total = 0.0
    for i in np.nonzero(state)[0]:
        total += compat[state[i] - 1, state[i] - 1] * prob.edge_factor * bnd.exposed[i]
    for i, k, length in zip(bnd.id1, bnd.id2, bnd.length):
        one, two = state[i], state[k]
        if one and two:
            cost = (
                compat[one - 1, one - 1]
                + compat[two - 1, two - 1]
                - 2 * compat[one - 1, two - 1]
            )
        elif one or two:
            zone = (one or two) - 1
            cost = compat[zone, zone]
        else:
            cost = 0.0
        total += cost * length
    return total


def direct_values(prob, state):
    """Amounts held, cost, penalties and connectivity by plain loops."""
    dense = prob.amounts.toarray().reshape(len(prob.targets), prob.n_units, prob.n_zones)
    held = np.zeros(len(prob.targets))
    cost = penalty = 0.0
    for i in np.nonzero(state)[0]:
        held += dense[:, i, state[i] - 1]
        cost += prob.cost[i, state[i] - 1]
        penalty += prob.penalty[i]
    if prob.connectivity is not None:
        link = prob.connectivity
        for i, k, val in zip(link.id1, link.id2, link.value):
            split = (state[i] > 0) and not state[k]
            if link.symmetric:
                split = (state[i] > 0) != (state[k] > 0)
            penalty += prob.connectivity_weight * val * split
    return held, cost, penalty


def is_allowed(prob, state, held, cost):
    """Whether a state satisfies the targets (min_set) and every limit."""
    if prob.objective == "min_set" and np.any(held < prob.target_amounts - 1e-9):
        return False
    if prob.max_cost is not None and cost > prob.max_cost + 1e-9:
        return False
    if isinstance(prob.budget, tuple):
        for zone, limit in enumerate(prob.budget):
            if prob.cost[state == zone + 1, zone].sum() > limit + 1e-9:
                return False
    elif prob.budget is not None and cost > prob.budget + 1e-9:
        return False
    for limit, vals in zip(prob.constraints, prob.constraint_vals):
        keep = np.zeros(prob.n_units, dtype=bool)
        for zone, name in enumerate(prob.zone_names):
            if limit.zones is None or name in limit.zones:
                keep |= state == zone + 1
        total = vals[keep].sum()
        if limit.sense in ("<=", "==") and total > limit.value + 1e-9:
            return False
        if limit.sense in (">=", "==") and total < limit.value - 1e-9:
            return False
    if prob.min_neighbours is not None:
        near = np.zeros(prob.n_units)
        for i, k in zip(prob.boundary.id1, prob.boundary.id2):
            if state[i] and state[i] == state[k]:
                near[i] += 1
                near[k] += 1
        if np.any(near[state > 0] < prob.min_neighbours):
            return False
    return True


def direct_objective(prob, state, blm):
    """Objective value of a state (to minimise), or None if not allowed."""
    held, cost, penalty = direct_values(prob, state)
    if not is_allowed(prob, state, held, cost):
        return None
    extra = penalty + (blm * direct_boundary(prob, state) if blm else 0.0)
    if prob.objective == "min_set":
        return cost + extra
    amount = prob.target_amounts
    weight = np.asarray([row.weight for row in prob.targets])
    with np.errstate(divide="ignore", invalid="ignore"):
        short = np.where(amount > 0, np.clip(1 - held / amount, 0, None), 0.0)
    if prob.objective == "min_shortfall":
        return float(np.sum(weight * short)) + extra
    if prob.objective == "min_largest_shortfall":
        return float(short.max()) + extra
    if prob.objective == "max_features":
        total = 0.0
        for grp in {row.group for row in prob.targets if row.amount > 0}:
            idx = [i for i, row in enumerate(prob.targets) if row.group == grp]
            total += weight[idx[0]] * bool(np.all(short[idx] < 1e-9))
        return extra - total
    kind = np.asarray([row.kind == "amount" for row in prob.targets])
    return extra - float(np.sum(held * weight * kind))


def brute_force(prob, blm=0.0):
    """Best objective value over every allocation, or None if none is allowed."""
    best = None
    for state in all_states(prob):
        val = direct_objective(prob, state, blm)
        if val is not None and (best is None or val < best):
            best = val
    return best
