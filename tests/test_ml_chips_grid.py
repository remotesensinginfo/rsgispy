"""Tests for the chip grid, chip ids and adding chips (rsgispy.ml.chips)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import pytest
from shapely.geometry import MultiPolygon, Point, box

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips.grid import (
    box_for_centre,
    boxes_covering,
    chip_footprints,
    make_chip_id,
    native_crs_for_lonlat,
    utm_epsg_for_lonlat,
)
from rsgispy.ml.chips.spec import GridSpec

from chips_scene import basic_spec, box_row


@pytest.fixture
def dataset(tmp_path):
    return chips.create_chip_dataset(str(tmp_path / "ds"), basic_spec())


def test_make_chip_id_matches_the_spec_example():
    grid = GridSpec(10.0, 256, 256)
    assert make_chip_id(32750, 402560.0, 9012480.0, grid) == "32750_40256_901248"
    assert make_chip_id("EPSG:32750", 402560.0, 9012480.0, grid, 128, 256) == "32750_40256_901248_128x256"
    shifted = GridSpec(10.0, 256, 256, origin=(5.0, 5.0))
    assert make_chip_id(32750, 402565.0, 9012485.0, shifted) == "32750_40256_901248"
    assert make_chip_id(6933, -1000.0, -500.0, grid) == "6933_-100_-50"


def test_box_for_centre_snaps_to_the_grid():
    grid = GridSpec(10.0, 16, 16, snap=60.0)
    xmin, ymin, xmax, ymax = box_for_centre(400037.0, 5800021.0, grid)
    assert xmax - xmin == 160 and ymax - ymin == 160
    assert xmin % 60 == 0 and ymax % 60 == 0
    assert xmin <= 400037.0 <= xmax and ymin <= 5800021.0 <= ymax


def test_boxes_covering_and_stride():
    grid = GridSpec(10.0, 16, 16)
    boxes = boxes_covering((1000.0, 1000.0, 1300.0, 1100.0), grid)
    assert boxes.shape == (2 * 1, 4) or boxes.shape[0] >= 2
    assert np.all(boxes[:, 0] <= 1300.0)
    over = boxes_covering((1000.0, 1000.0, 1300.0, 1100.0), grid, stride=8)
    assert over.shape[0] > boxes.shape[0]
    with pytest.raises(rsgispy.RSGISPyException, match="stride"):
        boxes_covering((0.0, 0.0, 100.0, 100.0), GridSpec(10.0, 16, 16, snap=60.0), stride=5)


def test_utm_choice():
    assert utm_epsg_for_lonlat(-4.08, 52.41) == 32630
    assert utm_epsg_for_lonlat(-4.08, -52.41) == 32730
    assert utm_epsg_for_lonlat(179.99, -17.0) == 32760
    assert utm_epsg_for_lonlat(-179.99, -17.0) == 32701
    assert utm_epsg_for_lonlat(7.0, 60.0) == 32632  # Norway exception (32V)
    assert native_crs_for_lonlat("utm", -4.08, 52.41) == "EPSG:32630"
    assert native_crs_for_lonlat(27700, 0, 0) == "EPSG:27700"
    with pytest.raises(rsgispy.RSGISPyException, match="projected"):
        native_crs_for_lonlat("EPSG:4326", 0, 0)


def test_add_chips_ids_duplicates_and_columns(dataset):
    rows = [box_row("EPSG:32630", 400000, 5800160, stratum="a", user_score=2.5),
            box_row("EPSG:32630", 400160, 5800160, stratum="b", user_score=1.0)]
    assert chips.add_chips(dataset, pd.DataFrame(rows)) == 2
    gdf = dataset.chips()
    assert list(gdf["chip_id"]) == ["32630_40000_580016", "32630_40016_580016"]
    assert list(gdf["stratum"]) == ["a", "b"]
    assert list(gdf["user_score"]) == [2.5, 1.0]
    assert list(gdf["active"]) == [1, 1]
    assert gdf.crs.to_epsg() == 4326
    # The same boxes again: skipped, with a warning.
    with pytest.warns(UserWarning, match="already in the dataset"):
        assert chips.add_chips(dataset, pd.DataFrame(rows)) == 0
    # A duplicate within the input is skipped.
    with pytest.warns(UserWarning, match="duplicate"):
        assert chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:32630", 400320, 5800160)] * 2)) == 1
    # An id reused for a different box is an error.
    with pytest.raises(rsgispy.RSGISPyException, match="different box"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:32630", 400480, 5800160,
                                                       chip_id="32630_40000_580016")]))
    # Off-grid boxes, bad ids and unknown columns are errors.
    with pytest.raises(rsgispy.RSGISPyException, match="not on the dataset grid"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:32630", 400005, 5800160)]))
    with pytest.raises(rsgispy.RSGISPyException, match="no dots"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:32630", 400640, 5800160, chip_id="a.b")]))
    with pytest.raises(rsgispy.RSGISPyException, match="user_"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:32630", 400640, 5800160, score=1)]))
    with pytest.raises(rsgispy.RSGISPyException, match="projected"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:4326", 0, 0)]))
    with pytest.raises(rsgispy.RSGISPyException, match="metres"):
        chips.add_chips(dataset, pd.DataFrame([box_row("EPSG:2272", 0, 1600)]))
    # A non-default size gets a size suffix.
    big = box_row("EPSG:32630", 401000, 5800320, size_px=32)
    chips.add_chips(dataset, pd.DataFrame([big]))
    assert "32630_40100_580032_32x32" in set(dataset.chips()["chip_id"])
    assert chips.validate_chip_dataset(dataset).empty


def test_add_chips_from_box_geometries(dataset):
    boxes = gpd.GeoDataFrame(
        {"region": ["x"]}, geometry=[box(400000, 5800000, 400160, 5800160)], crs="EPSG:32630")
    assert chips.add_chips(dataset, boxes) == 1
    row = dataset.chips().iloc[0]
    assert row["chip_id"] == "32630_40000_580016" and row["region"] == "x"


def test_ids_are_deterministic(tmp_path, tmp_vector):
    pts = tmp_vector("pts.gpkg", {"name": ["a", "b"]},
                     geometry=[Point(-4.08, 52.41), Point(-4.0, 52.4)], crs="EPSG:4326")
    ids = []
    for k in range(2):
        ds = chips.create_chip_dataset(str(tmp_path / f"ds{k}"), basic_spec())
        chips.chips_from_points(ds, pts)
        ids.append(list(ds.chips()["chip_id"]))
    assert ids[0] == ids[1] and len(set(ids[0])) == 2


def test_chips_in_two_utm_zones(dataset, tmp_vector):
    aoi = box(-6.02, 52.0, -5.98, 52.01)
    vec = tmp_vector("aoi.gpkg", {"region": ["wales"]}, geometry=[aoi], crs="EPSG:4326")
    n = chips.chips_from_aoi(dataset, vec, min_cover=0.0, attrs=["region"], use_pbar=False)
    gdf = dataset.chips()
    assert n == len(gdf) > 4
    assert set(gdf["proj_code"]) == {"EPSG:32629", "EPSG:32630"}
    assert set(gdf["region"]) == {"wales"}
    for row in gdf.itertuples():
        trans = pyproj.Transformer.from_crs(row.proj_code, "EPSG:4326", always_xy=True)
        lon, _lat = trans.transform((row.proj_xmin + row.proj_xmax) / 2, (row.proj_ymin + row.proj_ymax) / 2)
        zone_west = -180.0 + (int(row.proj_code[-2:]) - 1) * 6.0
        assert zone_west <= lon < zone_west + 6.0
        assert row.chip_id.startswith(row.proj_code[5:] + "_")
    covered = gdf.to_crs("EPSG:3035").union_all().intersection(
        gpd.GeoSeries([aoi], crs="EPSG:4326").to_crs("EPSG:3035").iloc[0]).area
    assert covered / gpd.GeoSeries([aoi], crs="EPSG:4326").to_crs("EPSG:3035").iloc[0].area > 0.999
    assert chips.validate_chip_dataset(dataset).empty


def test_min_cover_filters_edge_chips(dataset, tmp_vector):
    aoi = box(-4.10, 52.40, -4.09, 52.405)
    vec = tmp_vector("aoi.gpkg", {"a": [1]}, geometry=[aoi], crs="EPSG:4326")
    chips.chips_from_aoi(dataset, vec, min_cover=0.0, use_pbar=False)
    n_all = len(dataset.chips())
    ds2 = chips.create_chip_dataset(dataset.dataset_dir + "_b", basic_spec())
    chips.chips_from_aoi(ds2, vec, min_cover=0.99, use_pbar=False)
    assert 0 < len(ds2.chips()) < n_all


def test_chip_across_the_antimeridian(dataset, tmp_vector):
    vec = tmp_vector("pt.gpkg", {"site": ["fiji"]}, geometry=[Point(179.9996, -17.0)], crs="EPSG:4326")
    chips.chips_from_points(dataset, vec, id_col="site")
    row = dataset.chips().iloc[0]
    assert row["chip_id"] == "fiji" and row["proj_code"] == "EPSG:32760"
    geom = row.geometry
    assert isinstance(geom, MultiPolygon) and len(geom.geoms) == 2
    minx, _miny, maxx, _maxy = geom.bounds
    assert minx == pytest.approx(-180.0) and maxx == pytest.approx(180.0)
    west, east = sorted(geom.geoms, key=lambda g: g.bounds[0])
    assert west.bounds[0] == pytest.approx(-180.0) and east.bounds[2] == pytest.approx(180.0)
    # The two parts together have the area of the chip (in a local equal-area CRS).
    laea = pyproj.CRS.from_proj4("+proj=laea +lat_0=-17 +lon_0=180 +datum=WGS84 +units=m")
    area = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(laea).area.iloc[0]
    assert area == pytest.approx(160.0 * 160.0, rel=0.01)
    # Footprints that do not cross stay a single part.
    single = chip_footprints(["EPSG:32760"], [[400000, 8000000, 400160, 8000160]])[0]
    assert isinstance(single, MultiPolygon) and len(single.geoms) == 1


def test_chips_from_polygons(dataset, tmp_vector):
    polys = [box(-4.1, 52.40, -4.09, 52.405), box(-4.0, 52.40, -3.999, 52.4005)]
    vec = tmp_vector("fields.gpkg", {"field": ["f1", "f2"]}, geometry=polys, crs="EPSG:4326")
    assert chips.chips_from_polygons(dataset, vec, attrs={"field": "user_field"}) == 2
    assert sorted(dataset.chips()["user_field"]) == ["f1", "f2"]
    ds2 = chips.create_chip_dataset(dataset.dataset_dir + "_c", basic_spec())
    n_cover = chips.chips_from_polygons(ds2, vec, mode="cover")
    assert n_cover > 2
    with pytest.raises(rsgispy.RSGISPyException, match="mode"):
        chips.chips_from_polygons(ds2, vec, mode="middle")


def test_chips_in_a_fixed_crs(dataset, tmp_vector):
    vec = tmp_vector("pts.gpkg", {"a": [1, 2]}, geometry=[Point(-4.08, 52.41), Point(1.5, 52.5)],
                     crs="EPSG:4326")
    chips.chips_from_points(dataset, vec, crs="EPSG:27700")
    assert set(dataset.chips()["proj_code"]) == {"EPSG:27700"}
