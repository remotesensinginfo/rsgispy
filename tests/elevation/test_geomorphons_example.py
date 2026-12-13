"""
Run the documented geomorphons worked example
(``docs/examples/geomorphons_example.py``) end-to-end on a small synthetic DEM
so the code shown in ``docs/elevation/geomorphons.rst`` stays correct.
"""

import importlib.util
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

pytest.importorskip("matplotlib")

pytestmark = pytest.mark.slow

EXAMPLE = os.path.join(
    os.path.dirname(__file__),
    os.pardir,
    os.pardir,
    "docs",
    "examples",
    "geomorphons_example.py",
)


def _load_example():
    spec = importlib.util.spec_from_file_location("geomorphons_example", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_hills(path, size=120, res=10.0):
    """Sinusoidal hills rising from a strip of sea (0 m) on the west."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dem = 2.0 * xx + 40.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0) + 30.0
    dem[:, :15] = 0.0
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="float32",
        crs="EPSG:27700",
        transform=from_origin(250000.0, 280000.0, res, res),
        nodata=-32768.0,
    ) as dst:
        dst.write(dem.astype(np.float32), 1)
    return str(path)


def test_worked_example_runs(tmp_path, capsys):
    mod = _load_example()
    dem_img = _write_hills(tmp_path / "dem.tif")
    out = mod.run_example(
        dem_img,
        str(tmp_path / "out"),
        search=10,
        skip=1,
        sea_level=0.0,
        zoom_areas={
            "Hills": (250300.0, 250900.0, 278900.0, 279500.0),
            "Devil's Bridge": (250600.0, 251100.0, 279000.0, 279600.0),
        },
        n_jobs=2,
        use_pbar=False,
    )
    with rasterio.open(out["geom_img"]) as src:
        cls_arr = src.read(1)
    # The sea is no data; the land is classified.
    assert np.all(cls_arr[:, :15] == 0)
    assert np.all(cls_arr[:, 15:] > 0)
    assert sum(out["class_areas"].values()) == pytest.approx(
        np.count_nonzero(cls_arr) * 100.0 / 1e6
    )
    assert "slope" in capsys.readouterr().out
    assert os.path.getsize(out["overview_png"]) > 0
    assert sorted(os.path.basename(f) for f in out["zoom_pngs"].values()) == [
        "geomorphons_zoom_devils_bridge.png",
        "geomorphons_zoom_hills.png",
    ]
    for png in out["zoom_pngs"].values():
        assert os.path.getsize(png) > 0


def test_cli(tmp_path):
    mod = _load_example()
    dem_img = _write_hills(tmp_path / "dem.tif")
    out_dir = tmp_path / "cli"
    mod.main(["--dem", dem_img, "--out-dir", str(out_dir), "--search", "8"])
    assert (out_dir / "geomorphons.tif").exists()
    assert (out_dir / "geomorphons_zoom_centre.png").exists()
    mod.main(
        [
            "--dem",
            dem_img,
            "--out-dir",
            str(out_dir),
            "--search",
            "8",
            "--zoom",
            "Dyfi estuary",
            "250300",
            "250900",
            "278900",
            "279500",
        ]
    )
    assert (out_dir / "geomorphons_zoom_dyfi_estuary.png").exists()
