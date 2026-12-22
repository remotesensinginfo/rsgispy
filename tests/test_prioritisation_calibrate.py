"""Tests of the calibration of prioritisation problems."""

import dataclasses
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import direct_boundary, make_units, square_units
from rsgispy.modelling.prioritisation.calibrate import find_knee

pytest.importorskip("scipy")

TARGETS = {"f1": 0.4, "f2": 0.3}
FAST = {"n_iters": 5000, "n_temps": 500, "rnd_seed": 1}
EXACT = {"gap": 0.0}


def _problem(n_cols=6, n_rows=6, seed=0, **kwargs):
    kwargs.setdefault("cost_col", "cost")
    return prio.create_problem(make_units(n_cols, n_rows, seed), None, TARGETS, **kwargs)


@pytest.fixture(scope="module", name="prob")
def fixture_prob():
    """A problem with a clear trade-off."""
    return _problem()


def test_find_knee():
    assert find_knee([10, 2, 1, 0], [0, 1, 5, 10]) == 1
    assert find_knee([0, 5, 10], [10, 5, 0]) == -1
    assert find_knee([1, 1, 1], [1, 2, 3]) == -1
    assert find_knee([10, np.nan, 2, 0], [0, np.nan, 1, 10]) == 2


def test_blm_range_covers_the_trade_off(prob):
    low, high = prio.estimate_blm_range(prob)
    assert 0 < low < high
    vals = [
        prio.solve_problem(prob, blm, gap=0.0).boundary
        for blm in (0.0, low, high, 10 * high)
    ]
    assert vals[1] >= 0.85 * vals[0]
    assert vals[2] < vals[0]
    assert vals[3] >= 0.85 * vals[2]


def test_calibrate_blm(prob, tmp_path):
    files = [tmp_path / name for name in ("blm.csv", "blm.png", "blm.gpkg")]
    df = prio.calibrate_blm(
        prob,
        [0.1, 0.001, 0.01],
        solver_kwargs=EXACT,
        out_table_file=files[0],
        out_plot_file=files[1],
        out_vec_file=files[2],
        out_vec_lyr="blm",
    )
    assert df["blm"].tolist() == [0.0, 0.001, 0.01, 0.1]
    # A higher BLM never gives a longer boundary or a lower cost.
    assert np.all(np.diff(df["boundary"]) <= 1e-6)
    assert np.all(np.diff(df["cost"]) >= -1e-6)
    assert df["knee"].sum() <= 1 and (df["success_rate"] == 1).all()
    assert (df["targets_met"] == 2).all()
    assert all(path.exists() for path in files)
    assert len(pd.read_csv(files[0])) == 4
    layer = gpd.read_file(files[2])
    assert int(layer["sel_1"].sum()) == df["n_units"][0]
    assert int(layer["sel_4"].sum()) == df["n_units"][3]


def test_calibrate_blm_with_default_values_and_zones():
    prob = prio.create_problem(
        make_units(4, 3),
        None,
        TARGETS,
        zones={"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")},
    )
    df = prio.calibrate_blm(prob, n_vals=3)
    assert len(df) == 4
    np.testing.assert_allclose(df["n_units_a"] + df["n_units_b"], df["n_units"])
    np.testing.assert_allclose(df["cost_a"] + df["cost_b"], df["cost"])


def test_calibrate_blm_with_annealing(prob):
    kwargs = {**FAST, "n_runs": 8}
    df = prio.calibrate_blm(prob, [0.01], solver="annealing", solver_kwargs=kwargs)
    sol = prio.solve_problem_annealing(prob, 0.01, use_pbar=False, **kwargs)
    good = sol.run_table[sol.run_table["all_targets_met"]]
    assert df["cost"][1] == pytest.approx(good["cost"].mean())
    assert df["success_rate"][1] == pytest.approx(len(good) / 8)


@pytest.mark.parametrize("robust", [True, False])
def test_cohon(prob, robust):
    df = prio.calibrate_blm_cohon(prob, robust=robust, solver_kwargs=EXACT)
    first, last = df.iloc[0], df.iloc[-1]
    assert first["blm"] == 0 and np.isinf(last["blm"]) and len(df) == 3
    blm = (last["cost"] - first["cost"]) / (first["boundary"] - last["boundary"])
    assert df.loc[df["recommended"], "blm"].item() == pytest.approx(blm)
    cheapest = prio.solve_problem(prob, 0.0, gap=0.0)
    assert first["cost"] == pytest.approx(cheapest.cost, rel=1e-5)
    # Nothing has less boundary than the last solution.
    free = dataclasses.replace(prob, cost=np.zeros_like(prob.cost))
    assert last["boundary"] == pytest.approx(prio.solve_problem(free, 1, gap=0.0).boundary)


def test_cohon_refined_points_are_on_the_curve(prob):
    df = prio.calibrate_blm_cohon(prob, n_refine=3, solver_kwargs=EXACT)
    assert 3 < len(df) <= 6
    assert np.all(np.diff(df["blm"]) > 0)
    assert np.all(np.diff(df["boundary"]) <= 1e-6)
    assert np.all(np.diff(df["cost"]) >= -1e-6)


def test_cohon_with_annealing(prob):
    df = prio.calibrate_blm_cohon(
        prob, solver="annealing", solver_kwargs={**FAST, "n_runs": 5}
    )
    assert df["cost"].iloc[-1] > df["cost"].iloc[0] > 0
    assert df["recommended"].sum() == 1


def test_cohon_without_a_trade_off():
    gdf = gpd.GeoDataFrame(
        {"cost": [1.0, 5.0], "f1": [1.0, 1.0]}, geometry=square_units(2, 1), crs=32630
    )
    prob = prio.create_problem(gdf, None, {"f1": 0.5}, cost_col="cost")
    with pytest.raises(rsgispy.RSGISPyException, match="no trade-off"):
        prio.calibrate_blm_cohon(prob, solver_kwargs=EXACT)


def test_cost_increase(prob):
    df = prio.calibrate_cost_increase(prob, [0.0, 0.1, 0.5], gap=0.0)
    cheapest = prio.solve_problem(prob, 0.0, gap=0.0).cost
    limit = cheapest * (1 + df["increase"]) * (1 + 1e-5)
    assert np.all(df["cost"] <= limit)
    assert np.all(np.diff(df["boundary"]) <= 1e-6)
    assert df["boundary"].iloc[-1] < df["boundary"].iloc[0]


def test_spf(prob, tmp_path):
    df, spf = prio.calibrate_spf(
        prob,
        n_runs=20,
        start=0.05,
        solver_kwargs=FAST,
        out_table_file=tmp_path / "spf.csv",
        out_plot_file=tmp_path / "spf.png",
    )
    assert set(spf) == {"f1", "f2"} and df["recommended"].sum() == 1
    row = df[df["recommended"]].iloc[0]
    assert row["success_rate"] >= 0.8
    # The first value was too low, so the search went up and found both ends.
    uniform = df[df["stage"] == "uniform"]
    assert uniform["success_rate"].iloc[0] < 0.8 <= uniform["success_rate"].iloc[-1]
    assert row["spf_max"] <= uniform["spf_max"].max() * 1.0001
    sol = prio.solve_problem_annealing(
        prio.with_targets(prob, spf=spf), n_runs=20, use_pbar=False, **FAST
    )
    assert sol.run_table["all_targets_met"].mean() == pytest.approx(row["success_rate"])


def test_spf_raises_only_the_missed_targets():
    """A feature every unit holds plenty of never needs a higher factor."""
    gdf = make_units(6, 6)
    gdf["easy"] = 1.0
    prob = prio.create_problem(
        gdf, None, {"f1": 0.5, "easy": 0.01}, cost_col="cost"
    )
    _, spf = prio.calibrate_spf(prob, n_runs=20, start=0.05, solver_kwargs=FAST)
    assert spf["f1"] > spf["easy"]


def test_spf_that_cannot_work():
    gdf = make_units(4, 3)
    gdf["out"] = [1] * 6 + [0] * 6
    prob = prio.create_problem(
        gdf, None, {"f1": 0.99}, cost_col="cost", lock_out_col="out", check_targets=False
    )
    with pytest.warns(RuntimeWarning, match="species penalty"):
        prio.calibrate_spf(prob, n_runs=3, solver_kwargs=FAST)


def test_annealing_iters(prob, tmp_path):
    df = prio.calibrate_annealing_iters(
        prio.with_targets(prob, spf=3),
        0.01,
        start_iters=100,
        max_iters=1_000_000,
        n_runs=20,
        solver_kwargs={"rnd_seed": 1, "improvement": None},
        out_plot_file=tmp_path / "iters.png",
    )
    assert df["recommended"].sum() == 1
    assert df["median_score"].iloc[-1] < df["median_score"].iloc[0]
    assert df["best_excess"].min() >= -0.002
    assert df["best_excess"].iloc[-1] < 0.05
    assert (tmp_path / "iters.png").exists()


def test_n_runs(prob):
    kwargs = {"n_iters": 1000, "rnd_seed": 3}
    df = prio.calibrate_n_runs(
        prio.with_targets(prob, spf=3),
        batch=50,
        max_runs=800,
        tolerance=0.03,
        solver_kwargs=kwargs,
    )
    assert df["n_runs"].tolist() == [50 * 2**i for i in range(len(df))]
    assert np.isnan(df["mean_change"][0]) and df["recommended"].sum() == 1
    assert df["mean_change"].iloc[-1] <= 0.03


def test_selection_bias():
    prob = _problem(10, 10)
    kwargs = {"n_iters": 20000, "rnd_seed": 1}
    df = prio.check_selection_bias(
        prob, 0.02, edge_factors=(1.0, 0.0), n_runs=40, solver_kwargs=kwargs
    )
    # Counting the outer edge puts units there at a disadvantage and ignoring
    # it favours them. Equal squares need no test of size.
    assert df["test"].tolist() == ["edge", "edge"]
    assert df["ratio"][0] < 1 < df["ratio"][1]
    assert df["n_group"].tolist() == [36, 36] and df["least_biased"].sum() == 1


def test_selection_bias_by_size():
    gdf = make_units(6, 6)
    left = gdf.geometry.iloc[::2].buffer(-20)
    gdf.loc[left.index, "geometry"] = left
    prob = prio.create_problem(gdf, None, TARGETS, cost_col="cost")
    df = prio.check_selection_bias(prob, 0.0, n_runs=10, solver_kwargs=FAST)
    assert df["test"].tolist() == ["size"] and not df["least_biased"].any()


def test_targets(prob, tmp_path):
    df = prio.calibrate_targets(
        prob, [0.5, 0.1, 0.3], solver_kwargs=EXACT, out_plot_file=tmp_path / "t.png"
    )
    assert df["target"].tolist() == [0.1, 0.3, 0.5]
    assert np.all(np.diff(df["cost"]) > 0) and (df["targets_met"] == 2).all()
    one = prio.calibrate_targets(prob, [0.5], ["f1"], solver_kwargs=EXACT)
    assert one["cost"][0] <= df["cost"][2]


def test_targets_that_cannot_be_met():
    gdf = make_units()
    gdf["out"] = [1] + [0] * 8
    prob = prio.create_problem(gdf, None, {"f1": 0.1}, lock_out_col="out")
    df = prio.calibrate_targets(prob, [0.1, 1.0])
    assert df["status"].tolist()[1] == "infeasible" and np.isnan(df["cost"][1])


def test_penalty(tmp_path):
    gdf = make_units(6, 6)
    gdf["pressure"] = np.random.default_rng(1).uniform(0, 5, 36)
    prob = prio.create_problem(
        gdf, None, TARGETS, cost_col="cost", penalty_cols={"pressure": 1.0}
    )
    df = prio.calibrate_penalty(
        prob, "pressure", solver_kwargs=EXACT, out_plot_file=tmp_path / "p.png"
    )
    assert len(df) == 6 and df["multiplier"][0] == 0
    assert np.all(np.diff(df["amount"]) <= 1e-6) and np.all(np.diff(df["cost"]) >= -1e-6)
    assert df["amount"].iloc[-1] < df["amount"].iloc[0]
    with pytest.raises(rsgispy.RSGISPyException, match="no penalty"):
        prio.calibrate_penalty(prob, "nope")


@pytest.mark.parametrize("symmetric", [True, False])
def test_connectivity_penalty(symmetric):
    rng = np.random.default_rng(2)
    links = pd.DataFrame(
        {"id1": np.arange(30), "id2": np.arange(30) + 6, "value": rng.uniform(1, 3, 30)}
    )
    prob = _problem(connectivity=links, connectivity_symmetric=symmetric)
    df = prio.calibrate_penalty(prob, "connectivity", solver_kwargs=EXACT)
    assert np.all(np.diff(df["amount"]) <= 1e-6)
    assert df["amount"].iloc[-1] < df["amount"].iloc[0]
    with pytest.raises(rsgispy.RSGISPyException, match="no connectivity"):
        prio.calibrate_penalty(_problem(), "connectivity")


def test_zone_compat():
    prob = prio.create_problem(
        make_units(4, 3),
        None,
        {
            "f1": prio.FeatureTarget(0.3, zones=["a"]),
            "f2": prio.FeatureTarget(0.3, zones=["b"]),
        },
        zones={"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")},
    )
    df = prio.calibrate_zone_compat(
        prob, "a", "b", 0.02, [0.0, 1.0], solver_kwargs=EXACT
    )
    assert df["shared_edge"][1] >= df["shared_edge"][0]
    sol = prio.solve_problem(prob, 0.02, gap=0.0)
    assert df["boundary"][0] == pytest.approx(direct_boundary(prob, sol.zone))
    for args in (("a", "c", 0.1), ("a", "a", 0.1), ("a", "b", 0.0)):
        with pytest.raises(rsgispy.RSGISPyException):
            prio.calibrate_zone_compat(prob, *args)


def test_bad_arguments(prob):
    budget = _problem(objective="min_shortfall", budget=5)
    for func, args, kwargs in (
        (prio.calibrate_blm, (prob, [-1]), {}),
        (prio.calibrate_blm_cohon, (budget,), {}),
        (prio.calibrate_cost_increase, (budget,), {}),
        (prio.calibrate_spf, (budget,), {}),
        (prio.calibrate_spf, (prob,), {"factor": 1}),
        (prio.calibrate_annealing_iters, (prob,), {"factor": 1}),
        (prio.calibrate_n_runs, (prob,), {"max_runs": 10}),
        (prio.calibrate_targets, (prob, []), {}),
    ):
        with pytest.raises(rsgispy.RSGISPyException):
            func(*args, **kwargs)


def test_no_shared_edges():
    gdf = make_units()
    gdf["geometry"] = gdf.geometry.buffer(-10)
    prob = prio.create_problem(gdf, None, TARGETS, cost_col="cost")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(rsgispy.RSGISPyException, match="share an edge"):
            prio.estimate_blm_range(prob)
