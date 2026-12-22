"""Tests of the exact prioritisation solver against brute force."""

import dataclasses

import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import brute_force, make_units

pytest.importorskip("scipy")

TARGETS = {"f1": 0.4, "f2": 0.3}
A, B, C = (prio.Zone(cost_col=f"cost_{name}") for name in "abc")


def _check(prob, blm=0.0):
    """Compare the exact solution with the best of every allocation."""
    best = brute_force(prob, blm)
    if best is None:
        with pytest.raises(prio.InfeasibleError):
            prio.solve_problem(prob, blm, gap=0)
        return None
    sol = prio.solve_problem(prob, blm, gap=0)
    sign = -1.0 if prob.objective.startswith("max") else 1.0
    assert sign * sol.objective_value == pytest.approx(best, abs=1e-5)
    assert sol.status == "optimal"
    return sol


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("blm", [0.0, 0.004, 0.05])
def test_single_zone(seed, blm):
    gdf = make_units(4, 3, seed)
    gdf["in"] = 0
    gdf.loc[seed, "in"] = 1
    gdf["out"] = 0
    gdf.loc[seed + 5, "out"] = 1
    prob = prio.create_problem(
        gdf,
        None,
        TARGETS,
        cost_col="cost",
        lock_in_col="in",
        lock_out_col="out",
        edge_factor=[0.0, 0.5, 1.0, 1.0][seed],
        check_targets=False,
    )
    _check(prob, blm)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("compat", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("allocate_all", [False, True])
def test_two_zones(seed, compat, allocate_all):
    zones = {
        "a": A,
        "b": dataclasses.replace(B, contribution={"f1": 0.6}),
    }
    targets = {
        "f1": [0.4, prio.FeatureTarget(0.15, zones=["a"])],
        "f2": prio.FeatureTarget(0.3, min_occurrences=2),
    }
    prob = prio.create_problem(
        make_units(3, 2, seed),
        None,
        targets,
        zones=zones,
        zone_compat={("a", "b"): compat},
        allocate_all=allocate_all,
        check_targets=False,
    )
    for blm in (0.0, 0.01):
        _check(prob, blm)


@pytest.mark.parametrize("seed", range(3))
def test_three_zones(seed):
    gdf = make_units(3, 2, seed)
    gdf["restored"] = gdf["f1"] + 2
    gdf["fixed"] = [None, "b", None, "", None, None]
    zones = {
        "a": A,
        "b": B,
        "c": dataclasses.replace(C, feature_cols={"f1": "restored"}, contribution=0.5),
    }
    prob = prio.create_problem(
        gdf,
        None,
        TARGETS,
        zones=zones,
        zone_compat={("a", "b"): 0.3, ("b", "c"): 1.0},
        lock_zone_col="fixed",
        check_targets=False,
    )
    assert _check(prob, 0.01).zone[1] == 2


def test_equivalent_zone_problems():
    gdf = make_units(4, 3)
    plain = prio.create_problem(gdf, None, TARGETS, cost_col="cost")
    cost = prio.Zone(cost_col="cost")
    one = prio.create_problem(gdf, None, TARGETS, zones={"a": cost})
    two = prio.create_problem(
        gdf, None, TARGETS, zones={"a": cost, "b": cost}, zone_compat={("a", "b"): 1.0}
    )
    vals = [
        prio.solve_problem(prob, 0.01, gap=0).objective_value
        for prob in (plain, one, two)
    ]
    assert vals[1] == pytest.approx(vals[0]) and vals[2] == pytest.approx(vals[0])


def test_zone_order_does_not_matter():
    gdf = make_units(4, 3)
    zones = {"a": A, "b": B, "c": C}
    compat = {("a", "b"): 0.4, ("a", "c"): 0.1}
    vals = []
    for names in ("abc", "cab"):
        prob = prio.create_problem(
            gdf,
            None,
            TARGETS,
            zones={name: zones[name] for name in names},
            zone_compat=compat,
        )
        vals.append(prio.solve_problem(prob, 0.01, gap=0).objective_value)
    assert vals[0] == pytest.approx(vals[1])


def test_tracked_feature_changes_nothing():
    gdf = make_units(4, 3)
    base = prio.create_problem(gdf, None, {"f1": 0.4}, cost_col="cost")
    more = prio.create_problem(gdf, None, {"f1": 0.4, "f2": 0}, cost_col="cost")
    one, two = (prio.solve_problem(prob, gap=0) for prob in (base, more))
    assert one.objective_value == pytest.approx(two.objective_value)
    df = prio.calc_target_coverage(more, two).set_index("target_label")
    assert df.loc["f2", "met"] and df.loc["f2", "shortfall_prop"] == 0


def test_time_limit_without_solution():
    gdf = make_units(30, 30, n_features=8)
    prob = prio.create_problem(
        gdf, None, {f"f{i + 1}": 0.3 for i in range(8)}, cost_col="cost"
    )
    with pytest.raises(prio.NoSolutionError, match="annealing"):
        prio.solve_problem(prob, 0.01, gap=0, time_limit=1e-3)


def test_time_limit_with_solution_warns(monkeypatch):
    """The solver's result is replaced, as real timings are not repeatable."""
    from rsgispy.modelling.prioritisation import exact

    real = exact.milp

    def limited(*args, **kwargs):
        res = real(*args, **kwargs)
        res.status, res.mip_gap = 1, 0.12
        return res

    monkeypatch.setattr(exact, "milp", limited)
    prob = prio.create_problem(make_units(), None, TARGETS, cost_col="cost")
    with pytest.warns(RuntimeWarning, match="gap of 12.0 %"):
        sol = prio.solve_problem(prob, time_limit=5)
    assert sol.status == "time_limit" and sol.gap == 0.12


def test_infeasible_and_bad_options():
    gdf = make_units()
    gdf["out"] = (gdf["f1"] > 0).astype(int)
    prob = prio.create_problem(
        gdf, None, TARGETS, cost_col="cost", lock_out_col="out", check_targets=False
    )
    with pytest.raises(prio.InfeasibleError, match="diagnose_infeasibility"):
        prio.solve_problem(prob)
    for args in (
        {"blm": -1},
        {"gap": 1},
        {"gap": -0.1},
        {"time_limit": 0},
        {"solver": "nope"},
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.solve_problem(prob, **args)
