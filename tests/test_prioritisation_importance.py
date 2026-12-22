"""Tests of the importance, comparison, portfolio and sensitivity functions."""

import dataclasses
import itertools

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import direct_objective, all_states, make_units, square_units
from rsgispy.modelling.prioritisation.importance import _prob_enough

pytest.importorskip("scipy")

TARGETS = {"f1": 0.4, "f2": 0.3}
ZONES = {"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")}


def _problem(n_cols=4, n_rows=3, seed=0, targets=None, **kwargs):
    if "zones" not in kwargs:
        kwargs.setdefault("cost_col", "cost")
    gdf = make_units(n_cols, n_rows, seed)
    return prio.create_problem(gdf, None, targets or TARGETS, **kwargs)


def _simple(**cols):
    """Four units in a row."""
    gdf = gpd.GeoDataFrame(cols, geometry=square_units(4, 1), crs=32630)
    return gdf


# --- replacement cost ----------------------------------------------------------


def test_replacement_cost_by_hand():
    gdf = _simple(
        cost=[1.0, 2.0, 5.0, 9.0], f1=[1.0, 1.0, 1.0, 0.0], f2=[0.0, 0.0, 0.0, 1.0]
    )
    targets = {"f1": prio.FeatureTarget(1, "absolute"), "f2": 1.0}
    prob = prio.create_problem(gdf, None, targets, cost_col="cost")
    sol = prio.solve_problem(prob, gap=0)
    df = prio.calc_replacement_cost(prob, sol, gap=0, use_pbar=False)
    assert df["selected"].tolist() == [1, 0, 0, 1]
    # Unit 2 replaces unit 1 for 1 more; only unit 4 holds f2.
    np.testing.assert_allclose(df["replace_cost"], [1.0, np.nan, np.nan, np.inf])


@pytest.mark.parametrize("any_zone", [True, False])
def test_replacement_cost_against_brute_force(any_zone):
    prob = _problem(3, 2, zones=ZONES)
    sol = prio.solve_problem(prob, 0.002, gap=0)
    df = prio.calc_replacement_cost(
        prob, sol, gap=0, any_zone=any_zone, use_pbar=False
    )
    for i in np.nonzero(sol.zone)[0]:
        vals = [
            direct_objective(prob, state, 0.002)
            for state in all_states(prob)
            if state[i] != sol.zone[i] and not (any_zone and state[i])
        ]
        best = min((val for val in vals if val is not None), default=np.inf)
        assert df["replace_cost"][i] == pytest.approx(best - sol.objective_value, abs=1e-6)


def test_replacement_cost_of_maximised_objectives_and_locks():
    gdf = make_units(4, 3)
    gdf["in"] = [1] + [0] * 11
    prob = prio.create_problem(
        gdf, None, TARGETS, cost_col="cost", objective="max_utility", budget=8,
        lock_in_col="in",
    )
    sol = prio.solve_problem(prob, gap=0)
    df = prio.calc_replacement_cost(prob, sol, gap=0, use_pbar=False)
    vals = df["replace_cost"].dropna()
    assert len(vals) == sol.n_selected
    # Lifting a lock can improve the solution; losing any other unit cannot.
    assert np.all(vals.iloc[1:] >= -1e-6)


def test_replacement_cost_of_some_units(tmp_path):
    prob = _problem()
    sol = prio.solve_problem(prob, gap=0)
    ids = prob.pu_ids[sol.selected]
    out = tmp_path / "rep.gpkg"
    df = prio.calc_replacement_cost(
        prob, sol, out, "rep", pu_ids=[ids[1]], gap=0, use_pbar=False
    )
    assert df["replace_cost"].notna().sum() == 1
    assert "replace_cost" in gpd.read_file(out).columns
    for bad in (["nope"], [prob.pu_ids[~sol.selected][0]]):
        with pytest.raises(rsgispy.RSGISPyException, match="pu_ids"):
            prio.calc_replacement_cost(prob, sol, pu_ids=bad)


# --- rarity, priority and irreplaceability ---------------------------------------


def test_rarity_richness_by_hand():
    gdf = _simple(f1=[1.0, 1.0, 2.0, 0.0], f2=[0.0, 0.0, 5.0, np.nan], f3=[0.0] * 4)
    with pytest.warns(UserWarning):
        prob = prio.create_problem(
            gdf, None, {"f1": 0.1, "f2": 0.1, "f3": 0.1}, fill_missing=0.0
        )
    df = prio.calc_rarity_richness(prob)
    assert df["richness"].tolist() == [1, 1, 2, 0]
    np.testing.assert_allclose(df["rarity_richness"], [0.25, 0.25, 1.5, 0.0])
    df = prio.calc_rarity_richness(prob, presence=True)
    np.testing.assert_allclose(df["rarity_richness"], [1 / 3, 1 / 3, 4 / 3, 0.0])


def test_priority_rank_by_hand():
    gdf = _simple(cost=[1.0] * 4, f1=[1.0, 4.0, 2.0, 3.0])
    prob = prio.create_problem(gdf, None, {"f1": 1.0}, cost_col="cost")
    units, steps = prio.calc_priority_rank(prob, np.ones(4, int), n_steps=4, gap=0)
    assert units["priority"].tolist() == [4, 1, 3, 2]
    np.testing.assert_allclose(steps["mean_shortfall"], [0.6, 0.3, 0.1, 0.0], atol=1e-9)
    assert steps["targets_met"].tolist() == [0, 0, 0, 1]


def test_priority_rank_keeps_to_the_solution(tmp_path):
    prob = _problem(6, 6, zones=ZONES)
    sol = prio.solve_problem(prob, 0.002)
    units, steps = prio.calc_priority_rank(
        prob, sol, n_steps=5, out_table_file=tmp_path / "steps.csv"
    )
    np.testing.assert_array_equal(units["priority"] > 0, sol.selected)
    assert np.all(steps["cost"] <= steps["budget"] * (1 + 1e-6))
    assert np.all(np.diff(steps["mean_shortfall"]) <= 1e-9)
    assert steps["cost"].iloc[-1] == pytest.approx(sol.cost)
    with pytest.raises(rsgispy.RSGISPyException, match="empty"):
        prio.calc_priority_rank(prob, np.zeros(36, int))


def _enumerate_irreplaceability(amount, target, number):
    """Ferrier's definition, over every combination."""
    n_units = len(amount)
    needed, total = np.zeros(n_units), 0
    for combo in itertools.combinations(range(n_units), number):
        held = amount[list(combo)].sum()
        if held < target - 1e-9:
            continue
        total += 1
        for i in combo:
            needed[i] += held - amount[i] < target - 1e-9
    return needed / total


@pytest.mark.parametrize("number,prop", [(5, 0.4), (7, 0.55), (8, 0.5), (14, 0.9)])
def test_ferrier_importance_against_enumeration(number, prop):
    rng = np.random.default_rng(3)
    gdf = gpd.GeoDataFrame(
        {"f1": rng.uniform(0, 10, 14)}, geometry=square_units(14, 1), crs=32630
    )
    prob = prio.create_problem(gdf, None, {"f1": prop})
    df = prio.calc_ferrier_importance(prob, n_select=number)
    exact = _enumerate_irreplaceability(
        gdf["f1"].to_numpy(), prop * gdf["f1"].sum(), number
    )
    np.testing.assert_allclose(df["irr_f1"], exact, atol=0.06)
    assert np.corrcoef(df["irr_f1"], exact)[0, 1] > 0.99


def test_ferrier_importance_extremes():
    gdf = _simple(f1=[5.0, 1.0, 1.0, 0.0], f2=[0.0, 1.0, 1.0, 1.0], out=[0, 0, 0, 1])
    prob = prio.create_problem(gdf, None, {"f1": 0.8, "f2": 0.3}, lock_out_col="out")
    df = prio.calc_ferrier_importance(prob, n_select=2)
    # Only unit 1 holds enough of f1, and unit 4 is locked out.
    assert df["irr_f1"][0] == 1 and df["irr_f1"][3] == 0
    np.testing.assert_allclose(df["irr_sum"], df["irr_f1"] + df["irr_f2"])
    # Two units cannot hold all of f1.
    whole = prio.create_problem(gdf, None, {"f1": 1.0})
    assert prio.calc_ferrier_importance(whole, n_select=2)["irr_f1"].isna().all()


def test_ferrier_importance_arguments():
    prob = _problem()
    sol = prio.solve_problem(prob)
    one = prio.calc_ferrier_importance(prob, sol)
    two = prio.calc_ferrier_importance(prob, n_select=sol.n_selected)
    pd.testing.assert_frame_equal(one, two)
    for kwargs in ({}, {"sol": sol, "n_select": 2}, {"n_select": 0}, {"n_select": 99}):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.calc_ferrier_importance(prob, **kwargs)
    with pytest.raises(rsgispy.RSGISPyException, match="zones"):
        prio.calc_ferrier_importance(_problem(zones=ZONES), n_select=2)


def test_prob_enough_limits():
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    # Drawing 3 of the other 3 units gives their sum exactly.
    np.testing.assert_allclose(
        _prob_enough(np.full(4, 7.0), vals, 3), [1.0, 1.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(_prob_enough(np.full(4, 0.0), vals, 0), 1.0)


# --- portfolios ------------------------------------------------------------------


@pytest.mark.parametrize("zoned", [False, True])
def test_portfolio_against_brute_force(zoned):
    prob = _problem(3, 2, zones=ZONES) if zoned else _problem(4, 3)
    sol = prio.gen_solution_portfolio(
        prob, 0.002, n_solutions=5, min_difference=0, gap=0, use_pbar=False
    )
    vals = sorted(
        val
        for val in (direct_objective(prob, st, 0.002) for st in all_states(prob))
        if val is not None
    )
    np.testing.assert_allclose(sol.run_table["score"], vals[:5], rtol=1e-6)
    assert len(np.unique(sol.run_zones, axis=0)) == 5
    assert sol.objective_value == pytest.approx(vals[0])
    freq = prio.calc_selection_frequency(prob, sol)
    np.testing.assert_allclose(freq["sel_freq"], np.mean(sol.run_zones > 0, axis=0))


@pytest.mark.parametrize("min_difference,least", [(4, 4), (0.5, None)])
def test_portfolio_difference(min_difference, least):
    prob = _problem(6, 6)
    sol = prio.gen_solution_portfolio(
        prob, n_solutions=4, min_difference=min_difference, use_pbar=False
    )
    if least is None:
        least = int(np.ceil(0.5 * np.count_nonzero(sol.run_zones[0])))
    for one, two in itertools.combinations(sol.run_zones, 2):
        assert np.sum(one != two) >= least
    out = prio.write_solution(prob, sol, n_best=3)
    assert "selected_3" in out.columns


def test_portfolio_limits():
    gdf = _simple(cost=[1.0, 2.0, 5.0, 9.0], f1=[1.0] * 4)
    targets = {"f1": prio.FeatureTarget(1, "absolute")}
    prob = prio.create_problem(gdf, None, targets, cost_col="cost")
    kwargs = {"min_difference": 0, "gap": 0, "use_pbar": False}
    sol = prio.gen_solution_portfolio(prob, max_increase=1.0, **kwargs)
    assert sol.run_table["score"].tolist() == [1.0, 2.0]
    with pytest.warns(UserWarning, match="has 15 solutions"):
        sol = prio.gen_solution_portfolio(prob, n_solutions=50, **kwargs)
    assert len(sol.run_zones) == 15
    none = dataclasses.replace(prob, max_cost=0.5)
    with pytest.raises(prio.InfeasibleError):
        prio.gen_solution_portfolio(none, **kwargs)


def test_portfolio_of_a_maximised_objective():
    prob = _problem(objective="max_utility", budget=8)
    sol = prio.gen_solution_portfolio(prob, n_solutions=3, gap=0, use_pbar=False)
    score = sol.run_table["score"]
    assert np.all(np.diff(score) >= -1e-6)
    assert -score.iloc[0] == pytest.approx(sol.objective_value)


# --- comparison ------------------------------------------------------------------


def test_compare_by_hand(tmp_path):
    prob = _problem(5, 2)
    one, two = np.zeros(10, int), np.zeros(10, int)
    one[:5] = 1
    two[1:6] = 1
    out = tmp_path / "diff.gpkg"
    pairs, groups = prio.compare_solutions(
        prob, {"one": one, "two": two, "same": one}, out, "diff"
    )
    row = pairs.iloc[0]
    assert (row["n_both"], row["n_only1"], row["n_only2"]) == (4, 1, 1)
    assert row["jaccard"] == pytest.approx(4 / 6)
    # Observed agreement 0.8, by chance 0.5.
    assert row["kappa"] == pytest.approx(0.6)
    same = pairs[(pairs["name1"] == "one") & (pairs["name2"] == "same")].iloc[0]
    assert same["jaccard"] == same["kappa"] == 1
    assert groups["group"].nunique() == 1
    layer = gpd.read_file(out)
    assert layer["n_selected"].tolist() == [2, 3, 3, 3, 3, 1, 0, 0, 0, 0]
    assert layer["differs"].tolist() == [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]


def test_compare_groups_and_zones():
    prob = _problem(5, 2, zones=ZONES)
    one, two = np.zeros(10, int), np.zeros(10, int)
    one[:5] = 1
    two[:5] = 2
    near = one.copy()
    near[4] = 2
    pairs, groups = prio.compare_solutions(prob, {"a": one, "b": two, "c": near})
    assert pairs["jaccard"].tolist() == pytest.approx([0.0, 0.8, 0.2])
    label = groups.set_index("name")["group"]
    assert label["a"] == label["c"] != label["b"]
    _, groups = prio.compare_solutions(prob, {"a": one, "b": two}, n_groups=1)
    assert groups["group"].tolist() == [1, 1]


def test_compare_runs_and_columns():
    gdf = make_units(4, 3)
    gdf["existing"] = [1, 1] + [0] * 10
    prob = prio.create_problem(gdf, None, TARGETS, cost_col="cost")
    sol = prio.solve_problem_annealing(
        prob, n_runs=6, n_iters=200, rnd_seed=1, use_pbar=False
    )
    pairs, groups = prio.compare_solutions(prob, sol)
    assert len(pairs) == 15 and len(groups) == 6
    whole = np.ones(12, int)
    with pytest.warns(UserWarning, match="kappa is unreliable"):
        prio.compare_solutions(prob, {"existing": "existing", "whole": whole})
    for bad in ({"sol": sol}, prio.solve_problem(prob)):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.compare_solutions(prob, bad)


def test_compare_selection_frequencies():
    base = np.array([0.0, 0.2, 0.5, 1.0])
    df = prio.compare_selection_frequencies(
        {"base": pd.DataFrame({"sel_freq": base}), "sq": base**2, "flat": np.ones(4)}
    ).set_index(["name1", "name2"])
    row = df.loc[("base", "sq")]
    assert row["spearman"] == pytest.approx(1)
    assert row["pearson"] == pytest.approx(np.corrcoef(base, base**2)[0, 1])
    assert row["max_change"] == pytest.approx(0.25)
    assert np.isnan(df.loc[("base", "flat"), "pearson"])
    with pytest.raises(rsgispy.RSGISPyException, match="same planning units"):
        prio.compare_selection_frequencies({"a": base, "b": base[:2]})


# --- sensitivity and locks -------------------------------------------------------


def test_sensitivity(tmp_path):
    prob = _problem(6, 6)
    out = tmp_path / "sens.gpkg"
    df, units = prio.run_sensitivity(
        prob,
        0.002,
        out,
        "sens",
        n_runs=5,
        feature_groups={"first": ["f1"]},
        rnd_seed=1,
        use_pbar=False,
    )
    assert df["kind"].tolist() == ["base"] + ["error"] * 5 + ["without"] + ["blm"] * 2
    assert df["jaccard"][0] == 1 and df["base_targets_met"][0] == 2
    without = df[df["kind"] == "without"].iloc[0]
    assert without["cost"] < df["cost"][0] and without["n_targets"] == 1
    base = prio.solve_problem(prob, 0.002)
    np.testing.assert_array_equal(units["base"], base.selected)
    assert units["error_freq"].between(0, 1).all()
    assert "error_freq" in gpd.read_file(out).columns
    again, _ = prio.run_sensitivity(
        prob, 0.002, n_runs=5, feature_groups={"first": ["f1"]}, rnd_seed=1,
        use_pbar=False,
    )
    pd.testing.assert_frame_equal(df, again)


def test_sensitivity_without_errors_gives_the_base_solution():
    prob = _problem(6, 6)
    df, units = prio.run_sensitivity(
        prob, n_runs=2, cost_error=0, amount_error={"f1": 0.0}, use_pbar=False
    )
    assert (df["jaccard"] == 1).all()
    np.testing.assert_allclose(units["error_freq"], units["base"])


def test_sensitivity_perturbs_consistently():
    """The relative targets follow the amounts in the matrix."""
    from rsgispy.modelling.prioritisation import compare, importance

    prob = _problem(3, 2, targets={"f1": 0.4, "f2": prio.FeatureTarget(3, "absolute")},
                    zones=ZONES)
    vals = importance.read_feature_values(prob)
    rng = np.random.default_rng(0)
    item = compare._perturb(prob, vals, 0.1, {"f1": 0.2, "f2": 0.2}, rng)
    dense = item.amounts.toarray().reshape(2, 6, 2)
    assert item.targets[0].amount == pytest.approx(0.4 * dense[0, :, 0].sum())
    assert item.targets[1].amount == 3
    np.testing.assert_allclose(dense[:, :, 0], dense[:, :, 1])
    ratio = item.cost / prob.cost
    np.testing.assert_allclose(ratio[:, 0], ratio[:, 1])
    # The original is untouched.
    np.testing.assert_allclose(prob.amounts.toarray()[0, ::2], vals["f1"])


def test_sensitivity_arguments():
    prob = _problem()
    for kwargs in (
        {"amount_error": {"nope": 0.1}},
        {"cost_error": -1},
        {"feature_groups": {"a": "f1"}},
        {"feature_groups": {"a": ["nope"]}},
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.run_sensitivity(prob, use_pbar=False, **kwargs)


def test_lock_cost():
    gdf = make_units(5, 4)
    gdf["in"] = (gdf["cost"] > 4.2).astype(int)
    gdf["out"] = (gdf["cost"] < 1.5).astype(int)
    prob = prio.create_problem(
        gdf, None, TARGETS, cost_col="cost", lock_in_col="in", lock_out_col="out"
    )
    df = prio.calc_lock_cost(prob, solver_kwargs={"gap": 0}).set_index("case")
    assert list(df.index) == ["no locks", "locked in only", "locked out only", "all locks"]
    assert df["extra_cost"].iloc[0] == 0 and (df["extra_cost"].iloc[1:] >= -1e-9).all()
    assert df["extra_cost"].iloc[-1] >= df["extra_cost"].iloc[1:3].max() - 1e-9
    free = prio.solve_problem(prio.create_problem(gdf, None, TARGETS, cost_col="cost"), gap=0)
    assert df["cost"].iloc[0] == pytest.approx(free.cost)
    with pytest.raises(rsgispy.RSGISPyException, match="no locked"):
        prio.calc_lock_cost(_problem())
