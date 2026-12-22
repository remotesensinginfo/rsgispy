"""Tests of the fixed-budget objectives, penalties, limits and the diagnosis of
infeasible prioritisation problems, against brute force."""

import numpy as np
import pandas as pd
import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import make_units
from test_prioritisation_exact import _check

pytest.importorskip("scipy")

BUDGET_OBJECTIVES = [
    "min_shortfall",
    "min_largest_shortfall",
    "max_features",
    "max_utility",
]
ZONES = {"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")}


@pytest.mark.parametrize("objective", BUDGET_OBJECTIVES)
@pytest.mark.parametrize("seed", range(3))
def test_budget_objectives(objective, seed):
    gdf = make_units(4, 3, seed, n_features=4)
    targets = {
        "f1": 0.5,
        "f2": prio.FeatureTarget(0.6, weight=2.5),
        "f3": prio.FeatureTarget(0.4, min_occurrences=4),
        "f4": 0,
    }
    prob = prio.create_problem(
        gdf, None, targets, cost_col="cost", objective=objective, budget=9.0
    )
    for blm in (0.0, 1e-4):
        sol = _check(prob, blm)
        assert sol.cost <= 9.0 + 1e-6


@pytest.mark.parametrize("objective", BUDGET_OBJECTIVES)
def test_budget_by_zone(objective):
    prob = prio.create_problem(
        make_units(3, 2),
        None,
        {"f1": 0.6, "f2": [0.5, prio.FeatureTarget(0.3, zones=["a"])]},
        zones=ZONES,
        objective=objective,
        budget={"a": 4.0, "b": 5.0},
    )
    _check(prob, 1e-4)


def test_a_larger_budget_is_never_worse():
    gdf = make_units(4, 3)
    vals = []
    for budget in (0, 3, 6, 12, 100):
        prob = prio.create_problem(
            gdf,
            None,
            {"f1": 0.6, "f2": 0.6},
            cost_col="cost",
            objective="min_shortfall",
            budget=budget,
        )
        vals.append(prio.solve_problem(prob, gap=0).objective_value)
    assert vals[0] == pytest.approx(2.0) and vals[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(vals) <= 1e-6)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("symmetric", [True, False])
def test_connectivity_and_linear_penalties(seed, symmetric):
    rng = np.random.default_rng(seed)
    gdf = make_units(4, 3, seed)
    gdf["pressure"] = rng.uniform(-1, 2, 12)
    pairs = rng.choice(66, 15, replace=False)
    one, two = np.triu_indices(12, 1)
    links = pd.DataFrame(
        {"id1": one[pairs], "id2": two[pairs], "value": rng.uniform(0, 3, 15)}
    )
    for zones in (None, ZONES):
        if zones is not None:
            gdf = gdf.iloc[:6]
            links = links[(links["id1"] < 6) & (links["id2"] < 6)]
        prob = prio.create_problem(
            gdf,
            None,
            {"f1": 0.4, "f2": 0.3},
            cost_col="cost" if zones is None else None,
            zones=zones,
            penalty_cols={"pressure": 0.7},
            connectivity=links,
            connectivity_symmetric=symmetric,
            connectivity_weight=0.8,
        )
        for blm in (0.0, 0.005):
            _check(prob, blm)


@pytest.mark.parametrize("seed", range(3))
def test_limits(seed):
    gdf = make_units(4, 3, seed)
    gdf["west"] = (np.arange(12) % 4 < 2).astype(int)
    prob = prio.create_problem(
        gdf,
        None,
        {"f1": 0.4, "f2": 0.3},
        cost_col="cost",
        max_cost=25,
        min_neighbours=1,
        linear_constraints=[
            prio.LinearConstraint("west", ">=", 3),
            prio.LinearConstraint(None, "<=", 8),
        ],
    )
    sol = _check(prob, 0.002)
    if sol is not None:
        assert gdf["west"][sol.selected].sum() >= 3


def test_limits_by_zone():
    prob = prio.create_problem(
        make_units(3, 2),
        None,
        {"f1": 0.4, "f2": 0.3},
        zones=ZONES,
        min_neighbours=1,
        linear_constraints=[prio.LinearConstraint(None, "==", 2, zones="b")],
    )
    assert np.sum(_check(prob, 0.002).zone == 2) == 2


def test_bad_limits():
    for kwargs in ({"sense": "<"}, {"value": np.inf}):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.LinearConstraint(**{"col": None, "sense": "<=", "value": 1, **kwargs})
    gdf = make_units()
    for kwargs in (
        {"min_neighbours": 0},
        {"max_cost": -1},
        {"edge_factor": 1.1},
        {"connectivity_weight": -1},
        {"linear_constraints": [prio.LinearConstraint(None, "<=", 1, zones="a")]},
        {"objective": "min_shortfall", "budget": {"a": 1}},
        {"objective": "min_shortfall", "budget": -1},
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.create_problem(gdf, None, {"f1": 0.1}, **kwargs)


def test_diagnosis_finds_the_conflict():
    gdf = make_units(4, 3)
    gdf["out"] = (gdf["f1"] > 3).astype(int)
    prob = prio.create_problem(
        gdf,
        None,
        {"f1": 0.9, "f2": 0.1},
        cost_col="cost",
        lock_out_col="out",
        max_cost=1000,
        check_targets=False,
    )
    df = prio.diagnose_infeasibility(prob).set_index("item")
    assert set(df.index[df["in_conflict"]]) == {"f1", "locked out"}
    left = gdf.loc[gdf["out"] == 0, "f1"].sum()
    assert df.loc["f1", "achievable"] == pytest.approx(left, rel=0.01)
    assert df.loc["f1", "achievable_prop"] == pytest.approx(
        left / gdf["f1"].sum(), rel=0.01
    )


def test_diagnosis_of_limits_and_of_a_feasible_problem():
    gdf = make_units(4, 3)
    limits = [
        prio.LinearConstraint(None, "<=", 1),
        prio.LinearConstraint("cost", ">=", 0),
    ]
    prob = prio.create_problem(
        gdf, None, {"f1": 0.9, "f2": 0.0}, cost_col="cost", linear_constraints=limits
    )
    df = prio.diagnose_infeasibility(prob).set_index("item")
    assert set(df.index[df["in_conflict"]]) == {"f1", "number of units <= 1"}
    best = gdf["f1"].max() / gdf["f1"].sum()
    assert df.loc["f1", "achievable_prop"] == pytest.approx(best, rel=0.01)
    fine = prio.create_problem(gdf, None, {"f1": 0.4}, cost_col="cost")
    assert not prio.diagnose_infeasibility(fine)["in_conflict"].any()
