"""
Run the documented prioritisation worked example
(``docs/examples/prioritisation.py``) end-to-end on its demonstration data so
the code shown in ``docs/guides/prioritisation.rst`` stays correct, and check
that the API page lists every public name.
"""

import importlib.util
import os
import re

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import rsgispy.modelling.prioritisation as prio

pytest.importorskip("scipy")
matplotlib.use("Agg")

DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs")


def _load_example():
    path = os.path.join(DOCS, "examples", "prioritisation.py")
    spec = importlib.util.spec_from_file_location("prioritisation_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_worked_example_runs(tmp_path):
    mod = _load_example()
    units = mod.make_demo_units(str(tmp_path / "units.gpkg"))
    out = mod.run_workflow(
        units, str(tmp_path / "out"), n_runs=20, n_iters=20_000, n_jobs=1
    )
    assert not out["gaps"]["met"].all()  # the existing areas are not enough
    assert out["cheapest"].all_targets_met and out["solution"].all_targets_met
    assert out["solution"].boundary < out["cheapest"].boundary
    assert out["cheapest"].cost <= out["solution"].cost
    assert out["blm"] > 0 and out["coverage"]["met"].all()
    assert out["frequency"]["sel_freq"].between(0, 1).all()
    assert out["steps"]["mean_shortfall"].iloc[-1] == pytest.approx(0, abs=1e-9)
    assert out["within"].cost <= out["budget"] * (1 + 1e-6)
    assert set(np.unique(out["zone_solution"].zone)) == {0, 1, 2}
    # The protected units are worth choosing anyway, so the locks cost little.
    assert out["locks"]["case"].iloc[-1] == "all locks"
    assert abs(out["locks"]["extra_cost_percent"].iloc[-1]) < 10
    for name in (
        "blm.csv", "blm.png", "blm.gpkg", "solution.gpkg", "solution.json",
        "solutions.png", "coverage.png", "frequency.gpkg", "frequency.png",
        "zones.png",
    ):
        assert (tmp_path / "out" / name).stat().st_size > 0


def test_planning_units_from_a_class_image(tmp_path):
    img = str(tmp_path / "cover.tif")
    arr = np.full((200, 300), 2, dtype=np.uint8)
    arr[:100, :50] = 1
    with rasterio.open(
        img, "w", driver="GTiff", width=300, height=200, count=1, dtype="uint8",
        crs="EPSG:32630", transform=from_origin(500000, 5200000, 10, 10),
    ) as dst:
        dst.write(arr, 1)
    out = _load_example().make_planning_units(
        img, {"mangrove": 1, "water": 2}, str(tmp_path / "pus.gpkg")
    )
    gdf = gpd.read_file(out, layer="units")
    assert len(gdf) == 6
    np.testing.assert_allclose(sorted(gdf["mangrove_ha"]), [0, 0, 0, 0, 0, 50])
    np.testing.assert_allclose(gdf["mangrove_ha"] + gdf["water_ha"], 100)


def test_api_page_lists_every_public_name():
    with open(
        os.path.join(DOCS, "modelling", "prioritisation.rst"), encoding="utf-8"
    ) as fid:
        listed = re.findall(r"^\.\. auto\w+:: rsgispy\.modelling\.prioritisation\.(\w+)$",
                            fid.read(), re.M)
    assert sorted(listed) == sorted(prio.__all__)
