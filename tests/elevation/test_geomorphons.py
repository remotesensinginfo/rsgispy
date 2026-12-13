"""
Tests for rsgispy.elevation.geomorphons.
"""

import importlib

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import rsgispy
from rsgispy._numba import is_numba_available
from rsgispy.elevation import geomorphons, geomorphons_array
from rsgispy.imageprocess import reset_default_block_size, set_default_block_size
from rsgispy.imageutils.colourtable import get_thematic_classes

# rsgispy.elevation.geomorphons is also the name of the exported function, so
# get the module itself from the import system.
rgeom = importlib.import_module("rsgispy.elevation.geomorphons")

FL, PK, RI, SH, SP, SL, HL, FS, VL, PT = range(1, 11)
RES = 10.0


def _write_dem(path, arr, res=RES, nodata=-9999.0, crs="EPSG:32630"):
    data = np.asarray(arr, dtype=np.float32)
    height, width = data.shape
    xres, yres = (res, res) if np.isscalar(res) else res
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(500000.0, 5200000.0, xres, yres),
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)
    return str(path)


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1), src


def _cone(size=41, height=100.0):
    c = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    return height - np.hypot(yy - c, xx - c) * 2.0


def _rough_dem(size=70, seed=42):
    """Smooth random terrain with some fine noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dem = (
        200.0
        + 15.0 * np.sin(xx / 7.0)
        + 10.0 * np.cos(yy / 5.0)
        + 8.0 * np.sin((xx + yy) / 11.0)
        + 0.5 * xx
    )
    return dem + rng.normal(0.0, 0.3, dem.shape)


def _interior(arr, margin):
    return arr[margin:-margin, margin:-margin]


# --- synthetic surfaces -----------------------------------------------------


def test_cone_peak_and_flanks():
    cone = _cone()
    out = geomorphons_array(cone, RES, RES, search=10)
    assert out.dtype == np.uint8
    assert out[20, 20] == PK
    # Flanks within reach of the apex but away from the image edges.
    yy, xx = np.mgrid[0:41, 0:41]
    dist = np.hypot(yy - 20, xx - 20)
    flank = out[(dist >= 2) & (dist <= 9)]
    assert set(np.unique(flank)) <= {RI, SP, SL}
    assert RI in flank and SL in flank
    # The cells next to the apex along the axes are ridge.
    assert out[19, 20] == RI and out[20, 21] == RI


def test_inverted_cone_pit():
    out = geomorphons_array(-_cone(), RES, RES, search=10)
    assert out[20, 20] == PT


def test_tilted_plane_slope():
    _, xx = np.mgrid[0:40, 0:40]
    plane = 50.0 + 0.2 * xx * RES  # ~11 degrees
    search = 8
    out = geomorphons_array(plane, RES, RES, search=search)
    assert np.all(_interior(out, search) == SL)


def test_flat_plane():
    out = geomorphons_array(np.full((30, 30), 12.5), RES, RES, search=6)
    assert np.all(out == FL)


def test_v_trough_valley():
    _, xx = np.mgrid[0:40, 0:41]
    trough = 100.0 + 0.3 * np.abs(xx - 20) * RES
    search = 8
    out = geomorphons_array(trough, RES, RES, search=search)
    axis = out[search:-search, 20]
    assert np.all(axis == VL)
    # Off the axis the sides are slopes.
    assert np.all(out[search:-search, 25] == SL)


def test_flat_dist_lowers_threshold():
    # Flat ground with a low step 20 cells (200 m) east of the centre, seen
    # at 0.5 degrees: level with t = 1 degree, but with a 20 m flatness
    # distance the threshold at 200 m drops to ~0.1 degrees, so E, NE and SE
    # become higher (+1): a footslope.
    dem = np.zeros((61, 61))
    dem[:, 50:] = np.tan(np.radians(0.5)) * 200.0
    search = 25
    base = geomorphons_array(dem, RES, RES, search=search, flat_thres=1.0)
    lowered = geomorphons_array(
        dem, RES, RES, search=search, flat_thres=1.0, flat_dist=20.0
    )
    assert base[30, 30] == FL
    assert lowered[30, 30] == FS


def test_skip_ignores_near_cells():
    # A one-cell-wide wall next to a flat cell raises E, NE and SE (footslope)
    # with skip=0, and is ignored with skip=1.
    dem = np.zeros((21, 21))
    dem[:, 11] = 50.0
    assert geomorphons_array(dem, RES, RES, search=5)[10, 10] == FS
    assert geomorphons_array(dem, RES, RES, search=5, skip=1)[10, 10] == FL


def test_anisotropic_resolution():
    # Same slope in map units on a grid with different x and y pixel sizes.
    _, xx = np.mgrid[0:30, 0:30]
    plane = 0.2 * xx * 5.0
    out = geomorphons_array(plane, 5.0, 20.0, search=6)
    assert np.all(_interior(out, 6) == SL)


# --- file function, tiling and parallel processing -------------------------


def test_file_matches_array_and_metadata(tmp_path):
    dem = _rough_dem()
    in_img = _write_dem(tmp_path / "dem.tif", dem)
    out_img = str(tmp_path / "geom.tif")
    tern_img = str(tmp_path / "tern.tif")
    geomorphons(
        in_img,
        out_img,
        search=12,
        skip=1,
        output_ternary_img=tern_img,
        use_pbar=False,
    )
    out, _ = _read(out_img)
    exp = geomorphons_array(dem.astype(np.float32), RES, RES, search=12, skip=1)
    np.testing.assert_array_equal(out, exp)
    with rasterio.open(out_img) as src:
        assert src.dtypes[0] == "uint8"
        assert src.nodata == 0
        assert src.descriptions[0] == "geomorphons"
    classes = get_thematic_classes(out_img)
    for val, name in rgeom.GEOMORPHON_CLASS_NAMES.items():
        assert classes[val][0] == name
    tern, _ = _read(tern_img)
    with rasterio.open(tern_img) as src:
        assert src.dtypes[0] == "uint16"
    assert tern.max() <= 3**8 - 1


def test_ternary_codes_peak_and_pit(tmp_path):
    for sign, code in ((1.0, 0), (-1.0, 3**8 - 1)):
        in_img = _write_dem(tmp_path / f"dem{code}.tif", sign * _cone())
        out_img = str(tmp_path / f"geom{code}.tif")
        tern_img = str(tmp_path / f"tern{code}.tif")
        geomorphons(
            in_img, out_img, search=10, output_ternary_img=tern_img, use_pbar=False
        )
        tern, _ = _read(tern_img)
        assert tern[20, 20] == code


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_tiled_equals_single_block(tmp_path, n_jobs):
    dem = _rough_dem(size=90)
    dem[40:44, 10:20] = -9999.0
    in_img = _write_dem(tmp_path / "dem.tif", dem)
    single = str(tmp_path / "single.tif")
    tiled = str(tmp_path / "tiled.tif")
    kwargs = {"search": 15, "skip": 2, "flat_dist": 40.0, "use_pbar": False}
    try:
        set_default_block_size(4096)
        geomorphons(in_img, single, **kwargs)
        set_default_block_size(16)
        geomorphons(in_img, tiled, n_jobs=n_jobs, **kwargs)
    finally:
        reset_default_block_size()
    a, _ = _read(single)
    b, _ = _read(tiled)
    np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not is_numba_available(), reason="numba not installed")
def test_numba_matches_numpy():
    dem = _rough_dem(size=60, seed=7)
    dem[5:9, 30:33] = np.nan
    for kwargs in (
        {"search": 10},
        {"search": 14, "skip": 3, "flat_thres": 0.5, "flat_dist": 35.0},
    ):
        a = geomorphons_array(dem, 10.0, 12.5, use_numba=True, **kwargs)
        b = geomorphons_array(dem, 10.0, 12.5, use_numba=False, **kwargs)
        np.testing.assert_array_equal(a, b)


def test_numba_missing_warns_and_falls_back(monkeypatch):
    monkeypatch.setattr(rgeom, "is_numba_available", lambda: False)
    monkeypatch.setattr(rgeom, "NUMBA_INSTALLED", False)
    with pytest.warns(RuntimeWarning, match="numba"):
        out = geomorphons_array(_cone(), RES, RES, search=10)
    assert out[20, 20] == PK


# --- no data ----------------------------------------------------------------


def test_nodata_array():
    dem = _cone()
    dem[0:5, :] = -9999.0
    dem[20, 25] = -9999.0
    out = geomorphons_array(dem, RES, RES, search=10, no_data_val=-9999.0)
    assert np.all(out[0:5, :] == 0)
    assert out[20, 25] == 0
    # The apex still sees valid terrain in every direction.
    assert out[20, 20] == PK
    nan_dem = np.where(dem == -9999.0, np.nan, dem)
    np.testing.assert_array_equal(geomorphons_array(nan_dem, RES, RES, search=10), out)


def test_nodata_direction_without_samples_is_zero():
    # Everything east of the centre is no data: E/NE/SE have no samples and
    # count as 0, so a flat surface stays flat.
    dem = np.full((21, 21), 5.0)
    dem[:, 11:] = np.nan
    out = geomorphons_array(dem, RES, RES, search=5)
    assert out[10, 10] == FL
    assert np.all(out[:, 11:] == 0)


def test_nodata_file_header_and_override(tmp_path):
    dem = _rough_dem(size=40)
    dem[10:14, 10:14] = -9999.0
    dem[30, 30] = -1.0
    in_img = _write_dem(tmp_path / "dem.tif", dem, nodata=-9999.0)
    out_img = str(tmp_path / "geom.tif")
    geomorphons(in_img, out_img, search=8, use_pbar=False)
    out, _ = _read(out_img)
    assert np.all(out[10:14, 10:14] == 0)
    assert out[30, 30] != 0
    assert np.all(out[(dem != -9999.0)] > 0)

    out2_img = str(tmp_path / "geom2.tif")
    geomorphons(in_img, out2_img, search=8, no_data_val=-1.0, use_pbar=False)
    out2, _ = _read(out2_img)
    assert out2[30, 30] == 0
    # With the override, -9999 is treated as a (very low) elevation.
    assert np.all(out2[10:14, 10:14] > 0)


# --- validation -------------------------------------------------------------


def test_geographic_crs_rejected(tmp_path):
    in_img = _write_dem(tmp_path / "dem.tif", _cone(), res=0.001, crs="EPSG:4326")
    with pytest.raises(rsgispy.RSGISPyException, match="geographic"):
        geomorphons(in_img, str(tmp_path / "out.tif"), search=5, use_pbar=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"search": 5, "skip": 5},
        {"search": 5, "skip": 7},
        {"search": 0},
        {"search": -3},
        {"search": 5, "flat_thres": -0.1},
        {"search": 5, "skip": -1},
        {"search": 5, "flat_dist": -1.0},
    ],
)
def test_invalid_params(tmp_path, kwargs):
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons_array(_cone(), RES, RES, **kwargs)
    in_img = _write_dem(tmp_path / "dem.tif", _cone())
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons(in_img, str(tmp_path / "out.tif"), use_pbar=False, **kwargs)


def test_invalid_array_inputs():
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons_array(np.zeros((3, 4, 5)), RES, RES, search=2)
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons_array(np.zeros((10, 10)), 0.0, RES, search=2)
