"""Tests of problem definition, targets, boundaries and evaluation
(:mod:`rsgispy.modelling.prioritisation`)."""

import json
import subprocess
import sys
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Point, box

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import (
    CRS,
    X0,
    Y0,
    all_states,
    direct_boundary,
    hexagon_units,
    make_units,
    square_units,
)
from rsgispy.modelling.prioritisation._calc import calc_boundary_length

pytest.importorskip("scipy")

TARGETS = {"f1": 0.4, "f2": 0.3}


def _problem(gdf=None, targets=None, **kwargs):
    gdf = make_units() if gdf is None else gdf
    if "zones" not in kwargs:
        kwargs.setdefault("cost_col", "cost")
    return prio.create_problem(gdf, None, targets or TARGETS, **kwargs)


# --- targets ---------------------------------------------------------------


def test_relative_target_above_one_suggests_percent():
    with pytest.raises(rsgispy.RSGISPyException, match="use 0.3"):
        prio.FeatureTarget(30)
    with pytest.raises(rsgispy.RSGISPyException, match="f1.*use 0.3"):
        _problem(targets={"f1": 30})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": -1},
        {"target": float("nan")},
        {"target": True},
        {"target": "0.3"},
        {"target": 0.3, "target_type": "percent"},
        {"target": 0.3, "spf": -1},
        {"target": 0.3, "min_occurrences": 0},
        {"target": 0.3, "min_occurrences": 1.5},
        {"target": 0.3, "zones": []},
    ],
)
def test_bad_targets(kwargs):
    with pytest.raises(rsgispy.RSGISPyException):
        prio.FeatureTarget(**kwargs)


def test_target_amounts():
    gdf = make_units()
    prob = _problem(
        gdf,
        {"f1": 0.4, "f2": prio.FeatureTarget(6, "absolute", min_occurrences=2)},
    )
    assert [row.label for row in prob.targets] == ["f1", "f2", "f2 occurrences"]
    assert prob.targets[0].amount == pytest.approx(0.4 * gdf["f1"].sum())
    assert prob.targets[1].amount == 6
    assert prob.targets[2].amount == 2


def test_read_targets_table(tmp_path):
    path = tmp_path / "targets.csv"
    path.write_text(
        "feature,target,target_type,spf,min_occurrences,zones\n"
        "f1,0.3,,,,\nf1,0.1,,,,a;b\nf2,500,absolute,2,3,\n"
    )
    targets = prio.read_targets_table(path)
    assert targets["f1"] == [
        prio.FeatureTarget(0.3),
        prio.FeatureTarget(0.1, zones=("a", "b")),
    ]
    assert targets["f2"] == [
        prio.FeatureTarget(500, "absolute", spf=2.0, min_occurrences=3)
    ]
    with pytest.raises(rsgispy.RSGISPyException, match="no 'target' column"):
        prio.read_targets_table(pd.DataFrame({"feature": ["a"]}))


def test_scaled_targets_sqrt():
    """The worked example of the Marxan Good Practices Handbook, Box 4.1."""
    out = prio.calc_scaled_targets(
        {"rare": 1000, "common": 1_000_000}, method="sqrt", ref_amount=1000, ref_target=0.3
    )
    assert out["rare"] == pytest.approx(0.3)
    assert out["common"] * 1_000_000 == pytest.approx(9487, abs=1)


def test_scaled_targets_log_linear():
    out = prio.calc_scaled_targets(
        {"a": 5, "b": 10, "c": 100, "d": 1000, "e": 1e6},
        rare_amount=10,
        common_amount=1000,
        rare_target=1.0,
        common_target=0.2,
    )
    assert list(out.values()) == pytest.approx([1.0, 1.0, 0.6, 0.2, 0.2])
    with pytest.raises(rsgispy.RSGISPyException, match="rare_amount"):
        prio.calc_scaled_targets({"a": 5})


# --- validation ------------------------------------------------------------


def test_missing_column():
    with pytest.raises(rsgispy.RSGISPyException, match="'nope'"):
        _problem(targets={"nope": 0.1})
    with pytest.raises(rsgispy.RSGISPyException, match="'nope'"):
        _problem(cost_col="nope")


def test_missing_values_are_not_zero():
    gdf = make_units()
    gdf.loc[2, "f1"] = np.nan
    with pytest.raises(rsgispy.RSGISPyException, match="1 missing"):
        _problem(gdf)
    assert _problem(gdf, fill_missing=0.0).feature_totals["f1"] == pytest.approx(
        gdf["f1"].sum()
    )
    gdf.loc[0, "cost"] = np.nan
    with pytest.raises(rsgispy.RSGISPyException, match="cost.*missing"):
        _problem(gdf, fill_missing=0.0)


def test_negative_infinite_and_text_values():
    for col, val, match in (
        ("cost", -1.0, "negative"),
        ("f1", -1.0, "negative"),
        ("f1", np.inf, "infinite"),
    ):
        gdf = make_units()
        gdf.loc[1, col] = val
        with pytest.raises(rsgispy.RSGISPyException, match=match):
            _problem(gdf)
    gdf = make_units()
    gdf["f1"] = "a"
    with pytest.raises(rsgispy.RSGISPyException, match="not numeric"):
        _problem(gdf)


def test_lock_columns():
    gdf = make_units()
    gdf["in"] = [1] + [0] * 8
    gdf["out"] = [False] * 8 + [True]
    prob = _problem(gdf, lock_in_col="in", lock_out_col="out")
    assert prob.lock_zone[0] == 1 and not prob.can_be_free[0]
    assert not prob.allowed[8, 0]
    sol = prio.solve_problem(prob)
    assert sol.selected[0] and not sol.selected[8]
    gdf["out"] = [1] + [0] * 8
    with pytest.raises(rsgispy.RSGISPyException, match="both in and out"):
        _problem(gdf, lock_in_col="in", lock_out_col="out")
    gdf["in"] = 2
    with pytest.raises(rsgispy.RSGISPyException, match="only 0 and 1"):
        _problem(gdf, lock_in_col="in")


def test_impossible_target_is_named():
    gdf = make_units()
    gdf["out"] = (gdf["f1"] > 0).astype(int)
    with pytest.raises(rsgispy.RSGISPyException, match="'f1'.*most achievable 0"):
        _problem(gdf, {"f1": 0.4}, lock_out_col="out")
    _problem(gdf, {"f1": 0.4}, lock_out_col="out", check_targets=False)


def test_feature_with_no_occurrences_warns():
    gdf = make_units()
    gdf["f1"] = 0.0
    with pytest.warns(UserWarning, match="total amount of 0"):
        _problem(gdf)


def test_identifiers_must_be_unique():
    gdf = make_units()
    gdf["pu"] = 1
    with pytest.raises(rsgispy.RSGISPyException, match="unique"):
        _problem(gdf, pu_id_col="pu")


def test_zone_validation():
    zones = {"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")}
    gdf = make_units()
    for kwargs, match in (
        ({"cost_col": "cost"}, "in each Zone"),
        ({"zone_compat": {("a", "x"): 0.5}}, "unknown zone"),
        ({"zone_compat": {("a", "b"): 1.5}}, "between 0 and 1"),
        ({"zone_compat": {("a", "a"): 0.2, ("a", "b"): 0.9}}, "negative edge cost"),
        ({"targets": {"f1": prio.FeatureTarget(0.1, zones=["x"])}}, "unknown zone"),
        ({"zones": {"selected": prio.Zone()}}, "output column"),
        ({"zones": {"a": prio.Zone(contribution={"zz": 1})}}, "without a target"),
    ):
        with pytest.raises(rsgispy.RSGISPyException, match=match):
            _problem(gdf, **{"zones": zones, **kwargs})
    for kwargs in ({"zone_compat": {}}, {"allocate_all": True}, {"lock_zone_col": "f1"}):
        with pytest.raises(rsgispy.RSGISPyException, match="needs zones"):
            _problem(gdf, **kwargs)
    gdf["fixed"] = ["a"] + [None] * 7 + ["zzz"]
    with pytest.raises(rsgispy.RSGISPyException, match="'zzz'"):
        _problem(gdf, zones=zones, lock_zone_col="fixed")
    gdf["fixed"] = ["a"] + [None] * 8
    gdf["in_b"] = [1] + [0] * 8
    both = {"a": zones["a"], "b": prio.Zone(lock_in_col="in_b")}
    with pytest.raises(rsgispy.RSGISPyException, match="more than one zone"):
        _problem(gdf, zones=both, lock_zone_col="fixed")
    gdf["out"] = [1] + [0] * 8
    with pytest.raises(rsgispy.RSGISPyException, match="every zone"):
        _problem(gdf, zones=zones, lock_out_col="out", allocate_all=True)


def test_objective_and_budget_go_together():
    with pytest.raises(rsgispy.RSGISPyException, match="needs a budget"):
        _problem(objective="min_shortfall")
    with pytest.raises(rsgispy.RSGISPyException, match="no budget"):
        _problem(budget=5)
    with pytest.raises(rsgispy.RSGISPyException, match="objective must be"):
        _problem(objective="nope")


def test_connectivity_validation():
    for df, match in (
        (pd.DataFrame({"id1": [0]}), "needs the columns"),
        (pd.DataFrame({"id1": [0], "id2": [99], "value": [1]}), "not in the layer"),
        (pd.DataFrame({"id1": [0], "id2": [1], "value": [-1]}), "not negative"),
        (
            pd.DataFrame({"id1": [0, 1], "id2": [1, 0], "value": [1, 1]}),
            "more than once",
        ),
    ):
        with pytest.raises(rsgispy.RSGISPyException, match=match):
            _problem(connectivity=df)


# --- boundaries ------------------------------------------------------------


@pytest.mark.parametrize("kind", ["square", "hexagon", "irregular"])
def test_boundary_is_the_outline_of_the_selection(kind):
    rng = np.random.default_rng(3)
    if kind == "square":
        geoms = square_units(8, 8)
    elif kind == "hexagon":
        geoms = hexagon_units(8, 8)
    else:
        pts = shapely.MultiPoint(rng.uniform(0, 1000, (60, 2)) + [X0, Y0])
        area = box(X0, Y0, X0 + 1000, Y0 + 1000)
        cells = shapely.get_parts(shapely.voronoi_polygons(pts, extend_to=area))
        geoms = list(shapely.intersection(cells, area))
    prob = _problem(make_units(geoms=geoms))
    for _ in range(10):
        state = (rng.random(len(geoms)) < 0.4).astype(int)
        outline = shapely.union_all(np.asarray(geoms)[state > 0], grid_size=1e-4)
        assert calc_boundary_length(prob, state) == pytest.approx(
            outline.length, rel=1e-5
        )


def test_edges_that_do_not_share_vertices():
    """One large unit beside two small ones shares an edge with each."""
    geoms = [
        box(X0, Y0, X0 + 200, Y0 + 200),
        box(X0 + 200, Y0, X0 + 300, Y0 + 100),
        box(X0 + 200, Y0 + 100, X0 + 300, Y0 + 200),
    ]
    df = prio.calc_shared_boundaries(gpd.GeoDataFrame(geometry=geoms, crs=CRS))
    pairs = df[df["id1"] != df["id2"]].set_index(["id1", "id2"])["boundary"]
    assert pairs.to_dict() == pytest.approx({(0, 1): 100, (0, 2): 100, (1, 2): 100})
    edge = df[df["id1"] == df["id2"]].set_index("id1")["boundary"]
    assert edge.to_dict() == pytest.approx({0: 600, 1: 200, 2: 200})


def test_overlapping_units_warn():
    geoms = [box(X0, Y0, X0 + 100, Y0 + 100)] * 2 + [
        box(X0 + 100, Y0, X0 + 200, Y0 + 100)
    ]
    with pytest.warns(UserWarning, match="overlap"):
        prio.calc_shared_boundaries(gpd.GeoDataFrame(geometry=geoms, crs=CRS))


def test_boundary_needs_projected_polygons():
    gdf = make_units()
    prob = _problem(gdf.to_crs(4326))
    assert prio.solve_problem(prob).boundary is None
    with pytest.raises(rsgispy.RSGISPyException, match="reproj_vec_lyr"):
        prio.solve_problem(prob, blm=0.1)
    pts = gdf.set_geometry([Point(i, i) for i in range(9)], crs=CRS)
    assert prio.solve_problem(_problem(pts)).all_targets_met
    with pytest.raises(rsgispy.RSGISPyException, match="polygon"):
        prio.solve_problem(_problem(pts), blm=0.1)


def test_zone_edge_costs():
    """Edges between zones cost W_zz + W_vv - 2 W_zv per unit of length."""
    zones = {"a": prio.Zone(), "b": prio.Zone()}
    gdf = make_units(2, 1)
    for compat, between in ((0.0, 200.0), (0.5, 100.0), (1.0, 0.0)):
        prob = _problem(gdf, zones=zones, zone_compat={("a", "b"): compat})
        assert calc_boundary_length(prob, np.array([1, 2])) == pytest.approx(
            600 + between
        )
    prob = _problem(gdf, zones=zones)
    assert calc_boundary_length(prob, np.array([1, 0])) == pytest.approx(400)


# --- evaluation ------------------------------------------------------------


def test_coverage_of_an_existing_network():
    gdf = make_units()
    gdf["protected"] = [1, 1, 0, 0, 0, 0, 0, 0, 0]
    prob = _problem(gdf)
    df = prio.calc_target_coverage(prob, "protected").set_index("target_label")
    held = gdf["f1"].iloc[:2].sum()
    assert df.loc["f1", "held"] == pytest.approx(held)
    assert df.loc["f1", "held_percent"] == pytest.approx(100 * held / gdf["f1"].sum())
    assert df.loc["f1", "shortfall"] == pytest.approx(
        max(0.4 * gdf["f1"].sum() - held, 0)
    )


def test_target_tolerance_only_affects_reporting():
    gdf = make_units(4, 1, n_features=1)
    gdf["f1"] = 1.0
    prob = _problem(gdf, {"f1": 1.0})
    state = np.array([1, 1, 1, 0])
    assert not prio.calc_target_coverage(prob, state)["met"][0]
    assert prio.calc_target_coverage(prob, state, target_tolerance=0.7)["met"][0]


def test_summary():
    gdf = make_units(4, 1)
    summary = prio.calc_solution_summary(_problem(gdf), np.array([1, 1, 0, 1])).iloc[0]
    assert summary["n_units"] == 3
    assert summary["area"] == pytest.approx(30000)
    assert summary["boundary"] == pytest.approx(1000)
    assert summary["n_patches"] == 2
    assert summary["median_patch_area"] == pytest.approx(15000)
    assert summary["perimeter_area_ratio"] == pytest.approx(1000 / 30000)


def test_summary_and_adjacency_by_zone(tmp_path):
    zones = {"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")}
    prob = _problem(make_units(4, 1), zones=zones)
    state = np.array([1, 2, 0, 2])
    out = tmp_path / "summary.csv"
    df = prio.calc_solution_summary(prob, state, out_table_file=out).set_index("zone")
    assert out.exists()
    assert df["n_units"].to_dict() == {"all": 3, "a": 1, "b": 2}
    assert df.loc["all", "cost"] == pytest.approx(df.loc[["a", "b"], "cost"].sum())
    adj = prio.calc_zone_adjacency(prob, state).set_index(["zone1", "zone2"])["length"]
    assert adj["a", "b"] == pytest.approx(100)
    assert adj["unselected", "b"] == pytest.approx(200)
    assert adj["unselected", "a"] == 0
    assert adj["a", "exposed"] == pytest.approx(300)


def test_direct_boundary_helper_matches_module():
    zones = {"a": prio.Zone(), "b": prio.Zone()}
    prob = _problem(
        make_units(3, 2), zones=zones, zone_compat={("a", "b"): 0.3}, edge_factor=0.4
    )
    for state in list(all_states(prob))[::37]:
        assert calc_boundary_length(prob, state) == pytest.approx(
            direct_boundary(prob, state), abs=1e-6
        )


def test_check_problem():
    gdf = make_units()
    assert prio.check_problem(_problem(gdf)).empty
    gdf.loc[0, "f1"] = 1e9
    gdf.loc[1, "geometry"] = gdf.geometry[0]
    gdf.loc[2, "geometry"] = gdf.geometry[2].buffer(500)
    gdf["in"] = 1
    with pytest.warns(UserWarning):
        df = prio.check_problem(_problem(gdf, lock_in_col="in"))
    assert {"range", "overlap", "locks"} <= set(df["check"])


# --- outputs ---------------------------------------------------------------


def test_file_and_geodataframe_give_the_same_result(tmp_path):
    gdf = make_units(4, 4)
    before = gdf.copy(deep=True)
    path = tmp_path / "pus.gpkg"
    gdf.to_file(path, layer="pus")
    kwargs = {"targets": TARGETS, "cost_col": "cost", "blm": 0.01}
    mem = prio.run_prioritisation(gdf, None, solver_kwargs={"gap": 0.0}, **kwargs)
    out, settings = tmp_path / "out.gpkg", tmp_path / "run.json"
    res = prio.run_prioritisation(
        path,
        "pus",
        out_vec_file=out,
        out_vec_lyr="solution",
        out_settings_file=settings,
        solver_kwargs={"gap": 0.0},
        **kwargs,
    )
    assert res is None
    disk = gpd.read_file(out, layer="solution")
    assert disk["selected"].tolist() == mem["selected"].tolist()
    assert "zone" not in disk.columns
    pd.testing.assert_frame_equal(gdf, before)
    record = json.loads(settings.read_text())
    assert record["solver"]["blm"] == 0.01
    assert record["rsgispy_version"] == rsgispy.__version__
    assert [row["label"] for row in record["targets"]] == ["f1", "f2"]


def test_zone_column_and_replaced_columns():
    zones = {"a": prio.Zone(cost_col="cost_a"), "b": prio.Zone(cost_col="cost_b")}
    gdf = make_units()
    gdf["zone"] = "old"
    prob = _problem(gdf, zones=zones)
    sol = prio.solve_problem(prob, gap=0)
    with pytest.warns(UserWarning, match="replaced"):
        out = prio.write_solution(prob, sol)
    names = np.array(["", "a", "b"])[sol.zone]
    assert out["zone"].tolist() == names.tolist()
    assert (gdf["zone"] == "old").all()


def test_index_and_identifiers_do_not_matter():
    gdf = make_units(4, 3)
    links = pd.DataFrame({"id1": ["u1", "u7"], "id2": ["u5", "u2"], "value": [3.0, 2.0]})
    gdf["pu"] = [f"u{i}" for i in range(12)]
    vals = []
    for order in (np.arange(12), np.random.default_rng(1).permutation(12)):
        part = gdf.iloc[order].set_index(pd.Index(np.full(12, 7)))
        prob = _problem(part, pu_id_col="pu", connectivity=links)
        sol = prio.solve_problem(prob, blm=0.01, gap=0)
        out = prio.write_solution(prob, sol)
        vals.append(
            (round(sol.objective_value, 6), sorted(out.loc[out["selected"] == 1, "pu"]))
        )
    assert vals[0] == vals[1]


def test_imports_without_scipy_or_numba():
    code = (
        "import sys\n"
        "sys.modules['scipy'] = None\n"
        "sys.modules['numba'] = None\n"
        "import rsgispy, rsgispy.modelling.prioritisation as p\n"
        "try:\n"
        "    p.create_problem(None, None, {'a': 0.1})\n"
        "except rsgispy.RSGISPyException as err:\n"
        "    print('modelling' in str(err))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert res.stdout.strip() == "True"


def test_problem_variants_are_independent():
    prob = _problem()
    other = prio.with_targets(prob, spf={"f1": 9.0}, props=0.1)
    assert prob.targets[0].spf == 1.0 and other.targets[0].spf == 9.0
    assert other.targets[1].amount == pytest.approx(0.1 * other.targets[1].total)
    with pytest.raises(ValueError):
        prob.cost[0, 0] = 5
    with pytest.raises(rsgispy.RSGISPyException, match="no targets named"):
        prio.with_targets(prob, spf={"zz": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prio.solve_problem(other)
