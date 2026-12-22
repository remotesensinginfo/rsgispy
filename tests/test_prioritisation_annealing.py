"""Tests of the annealing and greedy prioritisation solvers."""

import dataclasses
import os
import subprocess
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import direct_boundary, direct_values, make_units, square_units
from rsgispy.modelling.prioritisation import _annealing_kernels as kernels
from rsgispy.modelling.prioritisation import annealing
from rsgispy.modelling.prioritisation._calc import calc_amounts_held, calc_terms_value

pytest.importorskip("scipy")

TARGETS = {
    "f1": prio.FeatureTarget(0.4, spf=3),
    "f2": prio.FeatureTarget(0.3, spf=3, min_occurrences=3),
}
QUICK = {"n_runs": 10, "n_iters": 20000, "n_temps": 1000, "rnd_seed": 1, "use_pbar": False}


def _zones(names="ab"):
    return {name: prio.Zone(cost_col=f"cost_{name}") for name in names}


def _problem(n_cols=5, n_rows=4, seed=0, zoned=False, **kwargs):
    gdf = make_units(n_cols, n_rows, seed)
    if zoned:
        kwargs.update(zones=_zones("abc"), zone_compat={("a", "b"): 0.5, ("b", "c"): 0.2})
    else:
        kwargs["cost_col"] = "cost"
    return prio.create_problem(gdf, None, TARGETS, **kwargs)


def _marxan_example():
    """The worked example of the Marxan User Manual, Appendix B-1.3."""
    gdf = gpd.GeoDataFrame(
        {"cost": [2.0, 4.0, 5.0, 8.0], "amount": [3.0, 5.0, 5.0, 6.0]},
        geometry=square_units(4, 1),
        crs="EPSG:32630",
    )
    targets = {"amount": prio.FeatureTarget(10, "absolute")}
    return prio.create_problem(gdf, None, targets, cost_col="cost")


def test_base_penalty_of_the_marxan_manual():
    prob = _marxan_example()
    assert prio.calc_base_penalties(prob) == pytest.approx([11.0])
    table = annealing.make_run_table(
        prob,
        [np.array([1, 0, 0, 1])],
        annealing.objective_terms(prob, 0.0),
        prio.calc_base_penalties(prob),
    )
    assert table.loc[0, "penalty"] == pytest.approx(1.1)
    assert table.loc[0, "score"] == pytest.approx(11.1)
    assert table.loc[0, "min_prop_met"] == pytest.approx(0.9)


def test_base_penalty_includes_the_boundary():
    prob = _marxan_example()
    # With a perimeter of 400 each the costs are 6, 8, 9 and 12, so units 2 and 3
    # are now the cheapest per amount and meet the target together.
    assert prio.calc_base_penalties(prob, blm=0.01) == pytest.approx([8.0 + 9.0])


def test_base_penalty_counts_locked_units_first():
    prob = _marxan_example()
    lock = np.array([0, 0, 0, 1])
    locked = dataclasses.replace(prob, lock_zone=lock)
    # Unit 4 holds 6; 4 more need units 2 (4/4) or 1 and another (2/3 first).
    assert prio.calc_base_penalties(locked) == pytest.approx([8.0 + 2.0 + 4.0])


@pytest.mark.parametrize("zoned", [False, True])
def test_kernel_score_changes_match_a_full_recalculation(zoned):
    links = pd.DataFrame({"id1": [0, 3, 7], "id2": [9, 1, 12], "value": [2.0, 1.0, 3.0]})
    prob = _problem(zoned=zoned, connectivity=links, edge_factor=0.5)
    terms = annealing.objective_terms(prob, 0.01)
    arrs = annealing._make_arrays(prob, terms, 0.01)
    rng = np.random.default_rng(0)
    state = annealing._start_state(prob, arrs, 0.5, rng)
    held = calc_amounts_held(prob, state)

    def score(arr):
        amounts = calc_amounts_held(prob, arr)
        return calc_terms_value(prob, terms, arr) + annealing._calc_penalty(
            prob, arrs.fpf, amounts
        )

    # A very high temperature accepts nearly every change.
    totals = np.array([score(state), 0.0])
    size = 3000
    kernels.anneal_chunk(
        state, held, totals, 0, size, 10, 1e6, 1.0,
        arrs.free[rng.integers(0, len(arrs.free), size)], rng.random(size),
        rng.random(size), arrs.c_ptr, arrs.c_val, arrs.linear, arrs.cost, prob.n_zones,
        *arrs.amounts, *arrs.neighbours, arrs.compat, arrs.target, arrs.fpf,
        np.inf, 0.0, 0.0,
    )
    assert totals[0] == pytest.approx(score(state), rel=1e-9)
    assert held == pytest.approx(calc_amounts_held(prob, state), abs=1e-9)
    # The terms themselves agree with plain loops over units and edges.
    _, cost, penalty = direct_values(prob, state)
    assert calc_terms_value(prob, terms, state) == pytest.approx(
        cost + penalty + 0.01 * direct_boundary(prob, state)
    )


@pytest.mark.parametrize("zoned", [False, True])
@pytest.mark.parametrize("blm", [0.0, 0.01])
def test_annealing_is_close_to_the_exact_optimum(zoned, blm):
    prob = _problem(8, 8, zoned=zoned)
    exact = prio.solve_problem(prob, blm, gap=0.001)
    sol = prio.solve_problem(prob, blm, solver="annealing", **{**QUICK, "n_iters": 200000})
    assert sol.all_targets_met
    assert exact.objective_value * 0.998 <= sol.objective_value
    assert sol.objective_value <= exact.objective_value * 1.05


@pytest.mark.parametrize("improvement", [None, "normal", "swap"])
def test_improvement(improvement):
    prob = _problem()
    opts = {**QUICK, "n_iters": 200, "improvement": improvement}
    sol = prio.solve_problem_annealing(prob, 0.01, **opts)
    none = prio.solve_problem_annealing(prob, 0.01, **{**opts, "improvement": None})
    assert np.all(sol.run_table["score"] <= none.run_table["score"] + 1e-9)
    if improvement == "swap":
        normal = prio.solve_problem_annealing(
            prob, 0.01, **{**opts, "improvement": "normal"}
        )
        assert sol.run_table["score"].mean() < normal.run_table["score"].mean()


def test_locks_and_allocate_all():
    gdf = make_units(5, 4)
    gdf["fixed"] = ["b", None, "a"] + [None] * 17
    gdf["out"] = [0] * 19 + [1]
    prob = prio.create_problem(
        gdf, None, TARGETS, zones=_zones(), lock_zone_col="fixed", lock_out_col="out"
    )
    sol = prio.solve_problem_annealing(prob, 0.0, **QUICK)
    assert np.all(sol.run_zones[:, 0] == 2) and np.all(sol.run_zones[:, 2] == 1)
    assert np.all(sol.run_zones[:, 19] == 0)
    full = prio.create_problem(gdf, None, TARGETS, zones=_zones(), allocate_all=True)
    for solver in ("annealing", "greedy"):
        kwargs = QUICK if solver == "annealing" else {}
        assert np.all(prio.solve_problem(full, 0.01, solver=solver, **kwargs).zone > 0)


def test_starting_selection():
    gdf = make_units(5, 4)
    gdf["start"] = [1, 0] * 10
    prob = prio.create_problem(gdf, None, TARGETS, cost_col="cost", init_col="start")
    sol = prio.solve_problem_annealing(
        prob, 0.0, **{**QUICK, "n_iters": 0, "improvement": None}
    )
    assert np.all(sol.run_zones == gdf["start"].to_numpy())


def test_workers_do_not_change_the_result():
    prob = _problem(zoned=True)
    one = prio.solve_problem_annealing(prob, 0.01, **QUICK)
    four = prio.solve_problem_annealing(prob, 0.01, n_jobs=4, **QUICK)
    np.testing.assert_array_equal(one.run_zones, four.run_zones)
    pd.testing.assert_frame_equal(one.run_table, four.run_table)


def test_same_result_without_numba():
    """Runs in a new process, since numba can only be disabled at import."""
    code = (
        "import sys, warnings; warnings.simplefilter('ignore')\n"
        "sys.path[:0] = ['tests', '.']\n"
        "import test_prioritisation_annealing as t\n"
        "import rsgispy.modelling.prioritisation as prio\n"
        "for zoned in (False, True):\n"
        "    prob = t._problem(zoned=zoned)\n"
        "    opts = dict(t.QUICK, n_runs=2, n_iters=3000, improvement='swap')\n"
        "    sol = prio.solve_problem_annealing(prob, 0.01, **opts)\n"
        "    print(sol.run_zones.tolist())\n"
        "    print(prio.solve_problem_greedy(prob, 0.01).order.tolist())\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outs = [
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            cwd=root,
            env={**os.environ, "RSGISPY_DISABLE_NUMBA": flag},
        ).stdout
        for flag in ("0", "1")
    ]
    assert outs[0] == outs[1] and len(outs[0]) > 100


def test_best_run_meets_the_targets():
    prob = prio.with_targets(_problem(), spf=0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = prio.solve_problem_annealing(prob, 0.0, **{**QUICK, "n_runs": 40})
    table = sol.run_table
    assert table["lowest_score"].sum() == 1 and table["best"].sum() == 1
    if table["all_targets_met"].any():
        met = table[table["all_targets_met"]]
        assert table.loc[table["best"], "score"].item() == met["score"].min()


def test_missed_targets_warn():
    prob = prio.with_targets(_problem(), spf=0.0)
    with pytest.warns(RuntimeWarning, match="misses: f1, f2"):
        sol = prio.solve_problem_annealing(prob, **QUICK)
    assert sol.status == "targets_missed" and sol.n_selected == 0
    with pytest.raises(rsgispy.RSGISPyException, match="No run meets"):
        prio.calc_selection_frequency(prob, sol)


def test_cost_threshold():
    prob = _problem()
    free = prio.solve_problem_annealing(prob, **QUICK)
    limit = 0.6 * free.cost
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = prio.solve_problem_annealing(prob, cost_threshold=limit, **QUICK)
    assert sol.run_table["cost"].mean() < free.run_table["cost"].mean()
    assert not sol.run_table.loc[sol.run_table["best"], "over_threshold"].any()
    # The penalty is 0 at the start of a run.
    assert kernels._over_cost(10.0, 5.0, 14.0 * np.exp(0.0) - 14.0) == 0.0


def test_target_tolerance_does_not_change_the_search():
    prob = _problem()
    one = prio.solve_problem_annealing(prob, **QUICK)
    two = prio.solve_problem_annealing(prob, target_tolerance=0.95, **QUICK)
    np.testing.assert_array_equal(one.run_zones, two.run_zones)
    assert (two.run_table["targets_missed"] <= one.run_table["targets_missed"]).all()
    with pytest.warns(UserWarning, match="0.95"):
        prio.solve_problem_annealing(prob, target_tolerance=0.9, **QUICK)


def test_unsupported_problems_and_options():
    gdf = make_units()
    limits = _problem(max_cost=50)
    budget = prio.create_problem(
        gdf, None, {"f1": 0.4}, objective="min_shortfall", budget=5
    )
    for solver in ("annealing", "greedy"):
        with pytest.raises(rsgispy.RSGISPyException, match="max_cost"):
            prio.solve_problem(limits, solver=solver)
        with pytest.raises(rsgispy.RSGISPyException, match="min_set"):
            prio.solve_problem(budget, solver=solver)
    prob = _problem()
    for kwargs in (
        {"n_runs": 0},
        {"init_prop": 2},
        {"improvement": "two_step"},
        {"target_tolerance": 0},
        {"temperatures": (0.1, 1.0)},
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.solve_problem_annealing(prob, **kwargs)
    with pytest.raises(rsgispy.RSGISPyException, match="method"):
        prio.solve_problem_greedy(prob, method="nope")


@pytest.mark.parametrize("method", ["greedy", "richness", "sum_rarity"])
@pytest.mark.parametrize("zoned", [False, True])
def test_greedy(method, zoned):
    prob = _problem(8, 8, zoned=zoned)
    sol = prio.solve_problem_greedy(prob, 0.005, method=method)
    assert sol.all_targets_met
    order = sol.order[sol.selected]
    assert sorted(order) == sorted(set(order)) and order.min() >= 1
    assert np.all(sol.order[~sol.selected] == 0)
    exact = prio.solve_problem(prob, 0.005, gap=0.001)
    assert sol.objective_value >= exact.objective_value * 0.998


def test_greedy_meets_targets_with_a_low_penalty():
    prob = prio.with_targets(_problem(8, 8), spf=0.5)
    assert prio.solve_problem_greedy(prob).all_targets_met


def test_everything_locked():
    gdf = make_units()
    gdf["in"] = 1
    prob = prio.create_problem(gdf, None, TARGETS, cost_col="cost", lock_in_col="in")
    for solver in ("annealing", "greedy", "exact"):
        kwargs = QUICK if solver == "annealing" else {}
        assert prio.solve_problem(prob, 0.01, solver=solver, **kwargs).n_selected == 9


def test_selection_frequency(tmp_path):
    prob = _problem(zoned=True)
    sol = prio.solve_problem_annealing(prob, **{**QUICK, "n_runs": 20, "n_iters": 500})
    table = sol.run_table
    table["all_targets_met"] = np.arange(20) < 12
    out = tmp_path / "freq.gpkg"
    df = prio.calc_selection_frequency(prob, sol, out, "freq")
    assert df.attrs["n_runs"] == 12
    np.testing.assert_allclose(df["sel_freq"], np.mean(sol.run_zones[:12] > 0, axis=0))
    np.testing.assert_allclose(
        df[["freq_a", "freq_b", "freq_c"]].sum(axis=1), df["sel_freq"]
    )
    np.testing.assert_allclose(gpd.read_file(out)["sel_freq"], df["sel_freq"])
    # Marxan counts every run.
    df = prio.calc_selection_frequency(prob, sol, feasible_only=False)
    np.testing.assert_allclose(df["sel_freq"], np.mean(sol.run_zones > 0, axis=0))
    top = table["score"].nsmallest(10).index
    df = prio.calc_selection_frequency(prob, sol, feasible_only=False, top_prop=0.5)
    np.testing.assert_allclose(df["sel_freq"], np.mean(sol.run_zones[top] > 0, axis=0))
    with pytest.raises(rsgispy.RSGISPyException, match="several runs"):
        prio.calc_selection_frequency(prob, prio.solve_problem(prob))


def test_write_several_solutions():
    prob = _problem(8, 8)
    sol = prio.solve_problem_annealing(prob, **{**QUICK, "n_iters": 300})
    out = prio.write_solution(prob, sol, n_best=3)
    cols = out[["selected", "selected_2", "selected_3"]].to_numpy()
    assert not np.array_equal(cols[:, 0], cols[:, 1])
    assert not np.array_equal(cols[:, 1], cols[:, 2])
    with pytest.raises(rsgispy.RSGISPyException, match="n_best"):
        prio.write_solution(prob, prio.solve_problem(prob), n_best=2)
