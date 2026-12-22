"""Tests of reading and writing Marxan's input files."""

import dataclasses
import os

import numpy as np
import pandas as pd
import pytest

import rsgispy
import rsgispy.modelling.prioritisation as prio
from prioritisation_scene import make_units

pytest.importorskip("scipy")

TARGETS = {
    "f1": prio.FeatureTarget(0.4, spf=2.5),
    "f2": prio.FeatureTarget(6.0, "absolute", min_occurrences=3),
    "f3": 0,
}


def _problem(targets=None, gdf=None, **kwargs):
    gdf = make_units(4, 3, 0, n_features=3) if gdf is None else gdf
    kwargs.setdefault("cost_col", "cost")
    kwargs.setdefault("pu_id_col", "pu")
    return prio.create_problem(gdf, None, targets or TARGETS, **kwargs)


def _links():
    return pd.DataFrame({"id1": [100, 111], "id2": [107, 101], "value": [2.0, 1.5]})


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("blm", [0.0, 0.003])
def test_round_trip(tmp_path, linked, blm):
    gdf = make_units(4, 3, 0, n_features=3)
    gdf["in"] = [1] + [0] * 11
    gdf["out"] = [0] * 11 + [1]
    kwargs = {"connectivity": _links(), "connectivity_weight": 0.7} if linked else {}
    prob = _problem(
        gdf=gdf, lock_in_col="in", lock_out_col="out", edge_factor=0.5, **kwargs
    )
    path = prio.write_marxan_inputs(prob, tmp_path / "run", blm, n_runs=7, rnd_seed=3)
    back, opts = prio.read_marxan_inputs(path)
    np.testing.assert_array_equal(back.pu_ids, prob.pu_ids)
    np.testing.assert_allclose(back.cost, prob.cost)
    np.testing.assert_allclose(back.target_amounts, prob.target_amounts)
    np.testing.assert_allclose(back.amounts.toarray(), prob.amounts.toarray())
    np.testing.assert_array_equal(back.lock_zone, prob.lock_zone)
    np.testing.assert_array_equal(back.lock_out, prob.lock_out)
    assert [row.spf for row in back.targets] == [row.spf for row in prob.targets]
    assert opts["solver_kwargs"]["n_runs"] == 7
    assert opts["solver_kwargs"]["rnd_seed"] == 3
    # Any selection has the same objective.
    rng = np.random.default_rng(0)
    one = prio.solve_problem(prob, blm, gap=0)
    two = prio.solve_problem(back, opts["blm"], gap=0)
    assert one.objective_value == pytest.approx(two.objective_value)
    from rsgispy.modelling.prioritisation._calc import calc_terms_value
    from rsgispy.modelling.prioritisation.exact import objective_terms

    for _ in range(20):
        state = rng.integers(0, 2, 12)
        assert calc_terms_value(
            prob, objective_terms(prob, blm), state
        ) == pytest.approx(
            calc_terms_value(back, objective_terms(back, opts["blm"]), state)
        )


def test_files(tmp_path):
    gdf = make_units(4, 3, 0, n_features=3).rename(columns={"f1": "man_grove-1/a"})
    gdf["pu"] = [f"unit {i}" for i in range(12)]
    targets = {"man_grove-1/a": 0.4, "f2": [0.2, prio.FeatureTarget(2, "absolute")]}
    prob = _problem(targets, gdf)
    path = prio.write_marxan_inputs(prob, tmp_path, 0.01)
    folder = tmp_path / "input"
    assert (tmp_path / "output").is_dir()
    for name in ("pu.dat", "spec.dat", "puvspr.dat", "bound.dat"):
        text = (folder / name).read_text()
        assert text.endswith("\n") and not text.endswith("\n\n")
    spec = pd.read_csv(folder / "spec.dat")
    assert spec["name"].is_unique and spec["name"].str.isalnum().all()
    amounts = pd.read_csv(folder / "puvspr.dat")
    assert list(amounts.columns) == ["species", "pu", "amount"]
    assert amounts["pu"].is_monotonic_increasing and (amounts["amount"] > 0).all()
    bound = pd.read_csv(folder / "bound.dat")
    assert list(bound.columns) == ["id1", "id2", "boundary"]
    assert set(bound.loc[bound["id1"] == bound["id2"], "id1"]) == set(range(1, 13))
    assert not bound.duplicated(["id1", "id2"]).any()
    lookup = pd.read_csv(tmp_path / "planning_units.csv")
    assert lookup["pu_id"].tolist() == gdf["pu"].tolist()
    features = pd.read_csv(tmp_path / "features.csv")
    assert features["feature"].tolist() == ["man_grove-1/a", "f2", "f2"]
    assert "BLM 0.01\n" in open(path, encoding="utf-8").read()


def test_starting_selection(tmp_path):
    gdf = make_units(4, 3, 0, n_features=3)
    gdf["start"] = [1, 0, 0] * 4
    prob = _problem(gdf=gdf, init_col="start")
    back, opts = prio.read_marxan_inputs(prio.write_marxan_inputs(prob, tmp_path))
    np.testing.assert_array_equal(back.init_zone, gdf["start"])
    assert opts["solver_kwargs"]["init_prop"] == 0


def test_annealing_from_marxan_files_and_a_layer(tmp_path):
    prob = _problem()
    path = prio.write_marxan_inputs(prob, tmp_path, 0.003, n_runs=3, n_iters=5000)
    gdf = make_units(4, 3, 0).iloc[::-1]
    back, opts = prio.read_marxan_inputs(path, gdf, vec_id_col="pu")
    sol = prio.solve_problem_annealing(
        back, opts["blm"], use_pbar=False, **opts["solver_kwargs"]
    )
    assert len(sol.run_table) == 3
    summary = prio.calc_solution_summary(back, sol)
    assert summary["area"][0] == pytest.approx(1e4 * sol.n_selected)
    # Row order of the layer does not matter.
    assert back.gdf.geometry.iloc[0].equals(gdf.geometry.iloc[-1])


def _write(folder, **files):
    os.makedirs(folder / "in put", exist_ok=True)
    base = {
        "input": "Input file\n\nBLM 2\nNUMREPS 5\nSTARTTEMP 10\nCOOLFAC 0.5\n"
        "NUMTEMP 2\nMISSLEVEL 0.95\nCOSTTHRESH 9\nTHRESHPEN1 14\nTHRESHPEN2 1\n"
        "PROP 0.3\nHEURTYPE -1\nINPUTDIR in put\nPUNAME pu.dat\nSPECNAME spec.dat\n"
        "PUVSPRNAME puvspr.dat\nBOUNDNAME bound.dat\n",
        "pu": "id\tcost\tstatus\n3\t1.5\t0\n1\t2\t2\n7\t4\t3\n",
        "spec": "id,prop,target,spf,name\n1,0.5,99,1,big fish\n2,0,3,2,big fish\n",
        "puvspr": "species,pu,amount\n1,1,4\n1,3,2\n2,3,5\n2,7,1\n",
        "bound": "id1 id2 amount\n1 3 10\n3 1 5\n3 7 4\n1 1 2\n",
    }
    base.update(files)
    for name, text in base.items():
        place = folder if name == "input" else folder / "in put"
        (place / f"{name}.dat").write_text(text)
    return folder / "input.dat"


def test_read_hand_written_files(tmp_path):
    prob, opts = prio.read_marxan_inputs(_write(tmp_path))
    assert prob.pu_ids.tolist() == [3, 1, 7]
    assert prob.lock_zone.tolist() == [0, 1, 0]
    assert prob.lock_out.ravel().tolist() == [False, False, True]
    # A proportion wins over an amount.
    assert prob.target_amounts.tolist() == [3.0, 3.0]
    assert [row.feature for row in prob.targets] == ["big fish", "big fish_2"]
    # Pairs listed twice are added.
    bnd = prob.boundary
    assert list(zip(bnd.id1, bnd.id2, bnd.length)) == [(0, 1, 15.0), (0, 2, 4.0)]
    assert bnd.perimeter.tolist() == [19.0, 17.0, 4.0]
    kwargs = opts["solver_kwargs"]
    assert opts["blm"] == 2 and kwargs["n_runs"] == 5 and kwargs["init_prop"] == 0.3
    assert kwargs["temperatures"] == (10.0, 2.5)
    assert kwargs["cost_threshold"] == 9 and kwargs["threshold_penalty"] == (14, 1)
    assert kwargs["target_tolerance"] == 0.95 and opts["ignored"] == ["HEURTYPE"]


def test_missing_penalty_factor_warns(tmp_path):
    path = _write(tmp_path, spec="id,target\n1,3\n2,3\n")
    with pytest.warns(UserWarning, match="Marxan reads as 0"):
        prob, _ = prio.read_marxan_inputs(path)
    assert [row.spf for row in prob.targets] == [0.0, 0.0]
    assert [row.feature for row in prob.targets] == ["spec_1", "spec_2"]


def test_misleading_header_warns(tmp_path):
    path = _write(tmp_path, puvspr="pu,species,amount\n1,1,4\n1,3,2\n2,3,5\n")
    with pytest.warns(UserWarning, match="by position"):
        prob, _ = prio.read_marxan_inputs(path)
    assert prob.gdf["big fish"].tolist() == [2.0, 4.0, 0.0]


@pytest.mark.parametrize(
    "files,match",
    [
        ({"spec": "id,target,spf,sepnum\n1,3,1,2\n2,3,1,0\n"}, "sepnum"),
        ({"spec": "id,target,spf\n1,3,1\n1,3,1\n"}, "more than once"),
        ({"pu": "id,cost,status\n1,1,5\n3,1,0\n7,1,0\n"}, "status"),
        ({"pu": "id,cost\n1,x\n3,1\n7,1\n"}, "non-numeric"),
        ({"puvspr": "species,pu,amount\n1,99,4\n"}, "unknown"),
        ({"bound": "id1,id2,boundary\n1,99,4\n"}, "unknown"),
        ({"input": "BLM 1\nINPUTDIR in put\nBLOCKDEFNAME block.dat\n"}, "block"),
        ({"input": "INPUTDIR in put\nASYMMETRICCONNECTIVITY 1\n"}, "Asymmetric"),
        ({"input": "INPUTDIR nowhere\n"}, "does not exist"),
    ],
)
def test_unsupported_files(tmp_path, files, match):
    with pytest.raises(rsgispy.RSGISPyException, match=match):
        prio.read_marxan_inputs(_write(tmp_path, **files))


def test_unsupported_problems(tmp_path):
    prob = _problem()
    links = dict(connectivity=_links(), connectivity_symmetric=False)
    zones = {"a": prio.Zone(cost_col="cost_a")}
    for bad, match in (
        (dataclasses.replace(prob, max_cost=5.0), "max_cost"),
        (dataclasses.replace(prob, min_neighbours=1), "min_neighbours"),
        (_problem(**links), "asymmetric"),
        (_problem(cost_col=None, zones=zones), "zones"),
        (_problem(objective="min_shortfall", budget=5), "min_shortfall"),
        (_problem(penalty_cols={"cost_a": 1.0}), "penalty"),
    ):
        with pytest.raises(rsgispy.RSGISPyException, match=match):
            prio.write_marxan_inputs(bad, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
