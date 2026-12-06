"""
Run the documented CNN training chips worked example
(``docs/examples/cnn_training_chips.py``) end-to-end on synthetic data so the
code shown in ``docs/guides/cnn_training_chips.rst`` stays correct.
"""

import importlib.util
import os
import re

import numpy as np
import pytest
from shapely.geometry import box

from rsgispy.ml import chips

from conftest import write_raster, write_vector

pytest.importorskip("pyarrow")

pytestmark = pytest.mark.slow

DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs")
EXAMPLE = os.path.join(DOCS, "examples", "cnn_training_chips.py")
GUIDE = os.path.join(DOCS, "guides", "cnn_training_chips.rst")
CODE = "EPSG:32750"
X0, Y0 = 402560.0, 9012480.0
YEARS = (2018, 2019, 2020)


def _load_example():
    spec = importlib.util.spec_from_file_location("cnn_training_chips", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene(tmp_path, n_pxls=176, aoi_pxls=160):
    """An AOI, annual 'Sentinel-2' composites for 2018-2020 and a mangrove map (10 m pixels)."""
    yy, xx = np.mgrid[0:n_pxls, 0:n_pxls]
    mangrove = (np.sin(xx / 9.0) + np.cos(yy / 7.0)) > 0.3
    gmw = write_raster(tmp_path / "gmw_2020.tif", mangrove.astype("uint8")[None], nodata=None, crs=CODE,
                       origin=(X0, Y0), pixel_size=10.0)
    s2 = {}
    for year in YEARS:
        rng = np.random.default_rng(year)
        bands = [np.full(mangrove.shape, 400.0), np.full(mangrove.shape, 600.0),
                 np.where(mangrove, 300.0, 900.0), np.where(mangrove, 3200.0, 1800.0)]
        data = np.stack([b + rng.normal(0.0, 60.0, b.shape) + 10.0 * (year - 2018) for b in bands])
        s2[year] = str(write_raster(tmp_path / f"s2_{year}.tif", data.astype("uint16"), nodata=0, crs=CODE,
                                    origin=(X0, Y0), pixel_size=10.0))
    span = aoi_pxls * 10.0
    aoi = write_vector(tmp_path / "aoi.gpkg", {"name": ["site"]},
                       geometry=[box(X0, Y0 - span, X0 + span, Y0)], crs=CODE)
    return str(aoi), s2, str(gmw)


def test_worked_example_runs(tmp_path):
    mod = _load_example()
    aoi, s2, gmw = _scene(tmp_path)
    out = mod.run_workflow(aoi, s2, gmw, str(tmp_path / "out"), chip_size=16, block_size=480.0,
                           n_review=10, shard_size=16, use_pbar=False)
    ds = out["dataset"]
    assert out["n_chips"] == len(ds.chips()) >= 30
    assert out["accuracy"]["n_labels"] == 10 and out["accuracy"]["accuracy"] == 1.0
    assert set(out["splits"]["split"]) == {"train", "validate", "test"}
    assert (out["splits"]["n_chips"] > 0).all()
    # every label holds for 2018-2020, so it pairs with the three composites
    packs = {fmt: chips.open_training_pack(path) for fmt, path in out["packs"].items()}
    n_chips = ds.chips()["split"].value_counts()
    for pack in packs.values():
        assert pack.splits == ["train", "validate", "test"]
        for split in pack.splits:
            assert pack.n_samples(split) == 3 * n_chips[split]
        assert pack.manifest["stats"]["s2"]["input"] == "s2"
    for split in packs["zarr"].splits:
        assert ([r["sample_key"] for r in packs["zarr"].sample_records(split)]
                == [r["sample_key"] for r in packs["webdataset"].sample_records(split)])
    smpl = packs["zarr"].read_sample("train", 0)
    assert smpl["inputs"]["s2"].shape == (4, 16, 16) and smpl["label"].shape == (16, 16)
    assert os.path.isfile(out["geoparquet"]) and os.path.isfile(out["stac"])
    if importlib.util.find_spec("webdataset") is not None:
        assert mod.read_with_webdataset(out["packs"]["webdataset"]) == packs["webdataset"].n_samples("train")
    if importlib.util.find_spec("torch") is not None:
        assert mod.train_cnn(out["packs"], epochs=3) > 0.8


def test_guide_includes_existing_steps():
    with open(GUIDE, encoding="utf-8") as fp:
        guide = fp.read()
    with open(EXAMPLE, encoding="utf-8") as fp:
        example = fp.read()
    markers = re.findall(r":start-after: (# \[[a-z0-9-]+\])", guide)
    assert len(markers) >= 10
    for marker in markers:
        assert marker in example, marker
        end = marker.replace("# [", "# [end-")
        assert end in example and f":end-before: {end}" in guide, end
