"""
Tests for the geomorphons tile-graph node builders
(rsgispy.elevation.geomorphons.geomorphons_node and geomorphons_ternary_node):
equality with the file-based function and the array function, chaining,
no-data handling, tiling and parallel runs, and errors.
"""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import rsgispy
from rsgispy.elevation.geomorphons import (
    GEOMORPHON_CLASSES,
    geomorphons,
    geomorphons_array,
    geomorphons_node,
    geomorphons_ternary_node,
)
from rsgispy.imagefilter.stats import apply_mean_filter, mean_filter_node
from rsgispy.imageprocess import (
    ArraySource,
    DiskSink,
    MemorySink,
    RasterSource,
    SetNoData,
    StackBands,
    TileGraph,
)
from rsgispy.imageutils.colourtable import get_thematic_classes

RES = 10.0
TRANSFORM = from_origin(500000.0, 5200000.0, RES, RES)
CRS = "EPSG:32630"


def _rough_dem(size=70, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    dem = (
        200.0
        + 15.0 * np.sin(xx / 7.0)
        + 10.0 * np.cos(yy / 5.0)
        + 8.0 * np.sin((xx + yy) / 11.0)
        + 0.5 * xx
    )
    return (dem + rng.normal(0.0, 0.3, dem.shape)).astype(np.float32)


def _write_dem(path, arr, nodata=-9999.0, crs=CRS):
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dst:
        dst.write(arr.astype(np.float32), 1)
    return str(path)


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1)


def _run_memory(node, block_size=None, n_jobs=1):
    sink = MemorySink(node, name="out")
    return TileGraph(sink, block_size=block_size).run(use_pbar=False, n_jobs=n_jobs)[
        "out"
    ]


def test_node_disk_sink_equals_file_function(tmp_path):
    dem = _rough_dem()
    dem[30:34, 5:12] = -9999.0
    in_img = _write_dem(tmp_path / "dem.tif", dem)
    file_img = str(tmp_path / "file.tif")
    file_tern = str(tmp_path / "file_tern.tif")
    geomorphons(
        in_img,
        file_img,
        search=12,
        skip=1,
        flat_dist=30.0,
        output_ternary_img=file_tern,
        use_pbar=False,
    )

    src = RasterSource(in_img, bands=1)
    forms = geomorphons_node(src, search=12, skip=1, flat_dist=30.0)
    codes = geomorphons_ternary_node(src, search=12, skip=1, flat_dist=30.0)
    node_img = str(tmp_path / "node.tif")
    node_tern = str(tmp_path / "node_tern.tif")
    graph = TileGraph(
        [
            DiskSink(forms, node_img, classes=GEOMORPHON_CLASSES),
            DiskSink(codes, node_tern),
        ]
    )
    graph.run(use_pbar=False)

    np.testing.assert_array_equal(_read(node_img), _read(file_img))
    np.testing.assert_array_equal(_read(node_tern), _read(file_tern))
    # The data types, no-data values and band names come from the nodes.
    with rasterio.open(node_img) as ds:
        assert ds.dtypes[0] == "uint8"
        assert ds.nodata == 0
        assert ds.descriptions[0] == "geomorphons"
    with rasterio.open(node_tern) as ds:
        assert ds.dtypes[0] == "uint16"
        assert ds.nodata == 65535
        assert ds.descriptions[0] == "geomorphons_ternary"
    assert get_thematic_classes(node_img) == get_thematic_classes(file_img)


def test_node_meta_and_describe():
    src = ArraySource(_rough_dem(), transform=TRANSFORM, crs=CRS)
    forms = geomorphons_node(src, search=7, skip=2)
    codes = geomorphons_ternary_node(src, search=7)
    graph = TileGraph([MemorySink(forms), MemorySink(codes)])
    meta = graph.node_meta[forms]
    assert meta.n_bands == 1 and meta.dtype == np.uint8 and meta.nodata == 0
    assert meta.band_names == ("geomorphons",)
    meta = graph.node_meta[codes]
    assert meta.n_bands == 1 and meta.dtype == np.uint16 and meta.nodata == 65535
    assert forms.halo_radius == (7, 7)
    text = graph.describe()
    assert "search=7" in text and "skip=2" in text


@pytest.mark.parametrize("block_size, n_jobs", [(16, 1), (16, 3), (512, 1)])
def test_node_matches_array_function(block_size, n_jobs):
    dem = _rough_dem(size=80)
    dem[40:45, 60:70] = np.nan
    src = ArraySource(dem, transform=TRANSFORM, crs=CRS)
    out = _run_memory(
        geomorphons_node(src, search=15, skip=2, flat_thres=0.8),
        block_size=block_size,
        n_jobs=n_jobs,
    )
    exp = geomorphons_array(dem, RES, RES, search=15, skip=2, flat_thres=0.8)
    np.testing.assert_array_equal(out[0], exp)


def test_node_chains_after_filter(tmp_path):
    # Smoothing then classifying in one graph equals the two file functions.
    dem = _rough_dem()
    in_img = _write_dem(tmp_path / "dem.tif", dem)
    smooth_img = str(tmp_path / "smooth.tif")
    apply_mean_filter(in_img, smooth_img, 5, use_pbar=False)
    file_img = str(tmp_path / "file.tif")
    geomorphons(smooth_img, file_img, search=10, use_pbar=False)

    smooth = mean_filter_node(RasterSource(in_img, bands=1), 5)
    out = _run_memory(geomorphons_node(smooth, search=10), block_size=24)
    np.testing.assert_array_equal(out[0], _read(file_img))


def test_node_no_data_from_source_and_override():
    dem = _rough_dem(size=40)
    dem[10:14, 10:14] = -9999.0
    dem[30, 30] = -1.0
    src = ArraySource(dem, transform=TRANSFORM, crs=CRS, nodata=-9999.0)

    out = _run_memory(geomorphons_node(src, search=8))[0]
    assert np.all(out[10:14, 10:14] == 0)
    assert out[30, 30] != 0
    np.testing.assert_array_equal(
        out, geomorphons_array(dem, RES, RES, search=8, no_data_val=-9999.0)
    )

    # no_data_val replaces the source's no-data value.
    out = _run_memory(geomorphons_node(src, search=8, no_data_val=-1.0))[0]
    assert out[30, 30] == 0
    assert np.all(out[10:14, 10:14] > 0)

    # Without a no-data value, every cell is valid.
    out = _run_memory(geomorphons_node(SetNoData(src, None), search=8))[0]
    assert np.all(out > 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"search": 5, "skip": 5},
        {"search": 0},
        {"search": 5, "flat_thres": -1.0},
        {"search": 5, "flat_dist": -1.0},
    ],
)
def test_node_invalid_params(kwargs):
    src = ArraySource(_rough_dem(size=20), transform=TRANSFORM, crs=CRS)
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons_node(src, **kwargs)
    with pytest.raises(rsgispy.RSGISPyException):
        geomorphons_ternary_node(src, **kwargs)


def test_node_errors():
    dem = _rough_dem(size=20)
    with pytest.raises(rsgispy.RSGISPyException, match="TileNode"):
        geomorphons_node(dem, search=3)
    # More than one band.
    stack = StackBands(
        [
            ArraySource(dem, transform=TRANSFORM, crs=CRS),
            ArraySource(dem, transform=TRANSFORM, crs=CRS),
        ]
    )
    with pytest.raises(rsgispy.RSGISPyException, match="1 band"):
        TileGraph(MemorySink(geomorphons_node(stack, search=3)))
    # A geographic CRS: the pixel size is in degrees.
    geo = ArraySource(
        dem, transform=from_origin(-4.0, 52.4, 0.0001, 0.0001), crs="EPSG:4326"
    )
    with pytest.raises(rsgispy.RSGISPyException, match="geographic"):
        _run_memory(geomorphons_node(geo, search=3))
    # No transform: no pixel size.
    with pytest.raises(rsgispy.RSGISPyException, match="transform"):
        _run_memory(geomorphons_node(ArraySource(dem), search=3))
