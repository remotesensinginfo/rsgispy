"""
Tests for the GeoParquet and STAC exports of rsgispy.ml.chips.
"""

import datetime
import json
import os

import numpy as np
import pandas as pd
import pytest

import rsgispy
from rsgispy.ml import chips
from rsgispy.ml.chips import _schema, export
from rsgispy.ml.chips.grid import chip_footprints

from chips_scene import basic_spec, box_row, build_train_scene

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

UTC = datetime.timezone.utc
OFFLINE_EXTENSIONS = [export.LABEL_EXTENSION, export.PROJECTION_EXTENSION]


@pytest.fixture
def scene(tmp_path):
    return build_train_scene(tmp_path)


def _read(path):
    tbl = pq.read_table(path)
    return tbl, json.loads(tbl.schema.metadata[b"geo"]), json.loads(tbl.schema.metadata[b"rsgispy_provenance"])


# ---------------------------------------------------------------------------
# GeoParquet
# ---------------------------------------------------------------------------


def test_geoparquet_chips(scene, tmp_path):
    ds, ids = scene
    out = chips.export_geoparquet(ds, tmp_path / "chips.parquet")
    tbl, geo, prov = _read(out)
    want = [c.name for c in _schema.CHIPS_COLUMNS] + ["geometry"]
    assert tbl.column_names == want and tbl.num_rows == 4
    assert sorted(tbl.column("chip_id").to_pylist()) == sorted(ids)
    assert tbl.schema.field("active").type == pa.int64()
    assert tbl.schema.field("proj_xmin").type == pa.float64()
    assert tbl.column("split").to_pylist().count("train") == 3
    assert geo["primary_column"] == "geometry" and geo["columns"]["geometry"]["encoding"] == "WKB"
    assert prov["dataset_id"] == ds.spec.id and prov["target"] is None and prov["stac"] is False
    import geopandas as gpd  # pylint: disable=import-outside-toplevel

    gdf = gpd.read_parquet(out)
    assert gdf.crs.to_epsg() == 4326
    stored = ds.chips().set_index("chip_id").geometry
    for cid, geom in zip(gdf["chip_id"], gdf.geometry, strict=True):
        assert geom.equals_exact(stored[cid], 1e-12)


def test_geoparquet_labels(scene, tmp_path):
    ds, _ = scene
    out = chips.export_geoparquet(ds, tmp_path / "mangrove.parquet", target="mangrove")
    tbl, _, prov = _read(out)
    labels = ds.target("mangrove")
    assert tbl.num_rows == len(labels) == 8 and prov["target"] == "mangrove"
    names = tbl.column_names
    lab_cols = [c.name for c in _schema.target_columns("segmentation")]
    assert names[:len(lab_cols)] == lab_cols
    # the chip columns follow; qa_flags is a label column too, so the chip's gets a prefix
    assert "chip_qa_flags" in names and "split" in names and "proj_code" in names
    assert tbl.schema.field("valid_start").type == pa.date32()
    rows = {r["label_id"]: r for r in tbl.to_pylist()}
    for lab in labels.itertuples():
        row = rows[lab.label_id]
        assert row["valid_start"] == datetime.date.fromisoformat(lab.valid_start)
        assert row["status"] == lab.status and row["label_path"] == lab.label_path
    assert {r["split"] for r in rows.values()} == {"train", "test"}


def test_geoparquet_stac_columns(scene, tmp_path):
    ds, ids = scene
    out = chips.export_geoparquet(ds, tmp_path / "stac.parquet", target="kind", stac=True)
    tbl, geo, prov = _read(out)
    assert prov["stac"] is True
    names = tbl.column_names
    assert names[:9] == ["id", "datetime", "start_datetime", "end_datetime", "proj:code", "proj:bbox",
                         "proj:shape", "ml-aoi:split", "rsgispy:chip_id"]
    assert all(n.startswith("rsgispy:") for n in names[8:-1]) and names[-1] == "geometry"
    assert tbl.schema.field("start_datetime").type == pa.timestamp("ms", tz="UTC")
    row = tbl.to_pylist()[0]
    assert row["datetime"] is None
    assert row["start_datetime"] == datetime.datetime(2007, 1, 1, tzinfo=UTC)
    assert row["end_datetime"] == datetime.datetime(2020, 12, 31, 23, 59, 59, tzinfo=UTC)
    chip = ds.chips().set_index("chip_id").loc[row["rsgispy:chip_id"]]
    assert row["proj:bbox"] == [chip.proj_xmin, chip.proj_ymin, chip.proj_xmax, chip.proj_ymax]
    assert row["proj:shape"] == [16, 16] and row["proj:code"] == "EPSG:32750"
    assert geo["columns"]["geometry"]["crs"]["id"] == {"authority": "OGC", "code": "CRS84"}
    # the chips, with STAC names: no dates
    out = chips.export_geoparquet(ds, tmp_path / "chips_stac.parquet", stac=True)
    tbl, _, _ = _read(out)
    assert tbl.column_names[:6] == ["id", "proj:code", "proj:bbox", "proj:shape", "ml-aoi:split", "rsgispy:fold"]
    assert sorted(tbl.column("id").to_pylist()) == sorted(ids)
    assert "datetime" not in tbl.column_names and "rsgispy:active" in tbl.column_names


def test_geoparquet_single_day_period(scene, tmp_path):
    ds, _ = scene
    chips.set_label_validity(ds, "kind", ds.target("kind")["label_id"].iloc[0], "2015-03-01", "2015-03-01")
    tbl, _, _ = _read(chips.export_geoparquet(ds, tmp_path / "s.parquet", target="kind", stac=True))
    rows = {r["id"]: r for r in tbl.to_pylist()}
    row = rows[ds.target("kind")["label_id"].iloc[0]]
    assert row["datetime"] == row["start_datetime"] == datetime.datetime(2015, 3, 1, tzinfo=UTC)
    assert row["end_datetime"] == datetime.datetime(2015, 3, 1, 23, 59, 59, tzinfo=UTC)


def test_geoparquet_errors_and_overwrite(scene, tmp_path):
    ds, _ = scene
    out = chips.export_geoparquet(ds, tmp_path / "chips.parquet")
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        chips.export_geoparquet(ds, out)
    assert chips.export_geoparquet(ds, out, target="tags", overwrite=True) == out
    assert pq.read_table(out).num_rows == 4
    with pytest.raises(rsgispy.RSGISPyException, match="not defined"):
        chips.export_geoparquet(ds, tmp_path / "x.parquet", target="nope")
    with pytest.raises(rsgispy.RSGISPyException, match="chip index"):
        chips.export_geoparquet(ds, ds.index_path, overwrite=True)


def test_geoparquet_empty_dataset(tmp_path):
    ds = chips.create_chip_dataset(str(tmp_path / "empty"), basic_spec())
    tbl, _, _ = _read(chips.export_geoparquet(ds, tmp_path / "e.parquet", stac=True))
    assert tbl.num_rows == 0 and tbl.column_names[0] == "id"


# ---------------------------------------------------------------------------
# STAC
# ---------------------------------------------------------------------------


def _load(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def _items(root, target):
    coll_dir = os.path.join(root, target)
    coll = _load(os.path.join(coll_dir, "collection.json"))
    items = {}
    for link in coll["links"]:
        if link["rel"] == "item":
            path = os.path.normpath(os.path.join(coll_dir, link["href"]))
            items[os.path.basename(os.path.dirname(path))] = (path, _load(path))
    return coll, items


def test_stac_catalogue(scene, tmp_path):
    ds, ids = scene
    cat_path = chips.export_stac(ds, tmp_path / "stac", use_pbar=False)
    root = os.path.dirname(cat_path)
    cat = _load(cat_path)
    assert cat["type"] == "Catalog" and cat["stac_version"] == "1.1.0" and cat["id"] == ds.spec.id
    children = [link["href"] for link in cat["links"] if link["rel"] == "child"]
    assert children == [f"./{t}/collection.json" for t in ("water", "mangrove", "kind", "tags", "height")]
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".stac")]
    # segmentation: raster labels with the inputs as feature assets
    coll, items = _items(root, "mangrove")
    assert len(items) == 8 and coll["id"] == f"{ds.spec.id}-mangrove"
    assert coll["summaries"]["label:type"] == ["raster"]
    assert coll["summaries"]["ml-aoi:split"] == ["train", "test"]
    assert coll["summaries"]["label:classes"] == [{"name": None, "classes": [0, 1]}]
    assert coll["extent"]["temporal"]["interval"] == [["2007-01-01T00:00:00Z", "2020-12-31T23:59:59Z"]]
    assert coll[f"{export.STAC_PREFIX}classes"][1] == {"value": 1, "name": "mangrove"}
    path, item = items[f"{ids[0]}_1"]
    props = item["properties"]
    assert props["datetime"] is None
    assert (props["start_datetime"], props["end_datetime"]) == ("2007-01-01T00:00:00Z", "2010-05-30T23:59:59Z")
    assert props["label:type"] == "raster" and props["label:properties"] is None
    assert props["label:tasks"] == ["segmentation"] and props["label:methods"] == ["automated"]
    assert props["ml-aoi:split"] == "train" and props["proj:code"] == "EPSG:32750"
    assert props["proj:shape"] == [16, 16] and props["rsgispy:status"] == "confirmed"
    assert props["rsgispy:chip_id"] == ids[0] and "rsgispy:label_path" not in props
    item_dir = os.path.dirname(path)
    label = item["assets"]["labels"]
    assert label["roles"] == ["labels"] and label["ml-aoi:role"] == "label"
    assert label["type"] == export.GEOTIFF_TYPE and label["bands"][0]["nodata"] == 255
    assert os.path.samefile(os.path.join(item_dir, label["href"]), ds.resolve(ds.target("mangrove").set_index(
        "label_id").loc[f"{ids[0]}_1", "label_path"]))
    feats = {k: a for k, a in item["assets"].items() if a.get("ml-aoi:role") == "feature"}
    assert sorted(feats) == [f"palsar_s0_v{k}" for k in range(4)] + ["s2_s0_v0"]
    assert feats["s2_s0_v0"]["start_datetime"] == "2019-07-01T00:00:00Z"
    assert feats["s2_s0_v0"]["end_datetime"] == "2019-07-01T23:59:59Z"
    assert [b["name"] for b in feats["s2_s0_v0"]["bands"]] == ["B04", "B08"]
    assert feats["s2_s0_v0"]["bands"][0]["data_type"] == "uint16"
    for asset in feats.values():
        assert os.path.isfile(os.path.join(item_dir, asset["href"]))
    # the test chip has its split; links resolve
    assert items[f"{ids[3]}_1"][1]["properties"]["ml-aoi:split"] == "test"
    for link in item["links"]:
        assert os.path.isfile(os.path.normpath(os.path.join(item_dir, link["href"])))


@pytest.mark.parametrize("target", ["kind", "tags", "height"])
def test_stac_chip_targets(scene, tmp_path, target):
    ds, ids = scene
    root = os.path.dirname(chips.export_stac(ds, tmp_path / "stac", target=target, use_pbar=False))
    assert [link["href"] for link in _load(os.path.join(root, "catalog.json"))["links"]
            if link["rel"] == "child"] == [f"./{target}/collection.json"]
    coll, items = _items(root, target)
    assert coll["summaries"]["label:type"] == ["vector"]
    for label_id, (path, item) in items.items():
        props = item["properties"]
        assert props["label:type"] == "vector" and props["label:properties"] == [target]
        assert props["label:methods"] == ["manual"]
        doc = _load(os.path.join(os.path.dirname(path), "labels.geojson"))
        assert doc["features"][0]["geometry"] == item["geometry"]
        ref = chips.read_sample(ds, target, label_id, inputs=["palsar"], apply_scale=False)["label"]
        assert doc["features"][0]["properties"][target] == ref
        assert item["assets"]["labels"]["href"] == "./labels.geojson"
    want = {"kind": [{"name": "kind", "classes": [0, 1, 2]}],
            "tags": [{"name": "tags", "classes": [1, 2, 4]}], "height": None}[target]
    assert coll["summaries"].get("label:classes") == want
    assert items[f"{ids[1]}_1"][1]["properties"]["label:tasks"] == (
        ["regression"] if target == "height" else ["classification"])


def test_stac_validates_with_pystac(scene, tmp_path):
    pytest.importorskip("pystac")
    pytest.importorskip("jsonschema")
    import pystac  # pylint: disable=import-outside-toplevel
    import pystac.validation  # pylint: disable=import-outside-toplevel

    ds, _ = scene
    cat_path = chips.export_stac(ds, tmp_path / "stac", use_pbar=False)
    # the core, label and projection schemas ship with pystac (no network);
    # the ml-aoi fields are checked by hand
    n_items = 0
    for dirpath, _, files in os.walk(os.path.dirname(cat_path)):
        for name in files:
            data = _load(os.path.join(dirpath, name))
            if name == "labels.geojson":
                assert data["type"] == "FeatureCollection"
                continue
            exts = [] if data["type"] == "Catalog" else OFFLINE_EXTENSIONS
            pystac.validation.validate_dict(data, extensions=exts)
            if data["type"] == "Feature":
                n_items += 1
                assert set(data["stac_extensions"]) == set(export.STAC_EXTENSIONS)
                assert data["properties"].get("ml-aoi:split", "train") in _schema.SPLITS
                assert {a["ml-aoi:role"] for a in data["assets"].values()} <= {"label", "feature"}
    assert n_items == sum(len(ds.target(t)) for t in ds.spec.targets)
    cat = pystac.Catalog.from_file(cat_path)
    assert len(list(cat.get_items(recursive=True))) == n_items
    item = next(iter(cat.get_items(recursive=True)))
    assert item.get_collection() is not None and item.assets["labels"].roles == ["labels"]


def test_stac_validate_option(scene, tmp_path, monkeypatch):
    pytest.importorskip("pystac")
    pytest.importorskip("jsonschema")
    import pystac.validation  # pylint: disable=import-outside-toplevel

    ds, _ = scene
    seen = []
    real = pystac.validation.validate_dict

    def offline(data, **kwargs):
        seen.append(data["type"])
        kwargs.setdefault("extensions", [] if data["type"] == "Catalog" else OFFLINE_EXTENSIONS)
        return real(data, **kwargs)

    monkeypatch.setattr(pystac.validation, "validate_dict", offline)
    chips.export_stac(ds, tmp_path / "stac", target="tags", validate=True, use_pbar=False)
    assert seen.count("Feature") == 4 and seen.count("Collection") == 1 and seen[-1] == "Catalog"

    def broken(data, **kwargs):
        raise ValueError("bad field")

    monkeypatch.setattr(pystac.validation, "validate_dict", broken)
    with pytest.raises(rsgispy.RSGISPyException, match="is not valid: bad field"):
        chips.export_stac(ds, tmp_path / "bad", validate=True, use_pbar=False)
    assert not os.path.exists(tmp_path / "bad")
    assert not [n for n in os.listdir(tmp_path) if n.startswith(".bad")]


def test_stac_errors_and_overwrite(scene, tmp_path):
    ds, _ = scene
    out = tmp_path / "stac"
    chips.export_stac(ds, out, target="kind", use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="already exists"):
        chips.export_stac(ds, out, target="kind", use_pbar=False)
    chips.export_stac(ds, out, target="tags", overwrite=True, use_pbar=False)
    assert sorted(os.listdir(out)) == ["catalog.json", "tags"]
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(rsgispy.RSGISPyException, match="not a STAC catalogue"):
        chips.export_stac(ds, other, overwrite=True, use_pbar=False)
    assert (other / "keep.txt").exists()
    with pytest.raises(rsgispy.RSGISPyException, match="not defined"):
        chips.export_stac(ds, tmp_path / "x", target="nope", use_pbar=False)
    spec = basic_spec()
    spec["targets"] = {}
    bare = chips.create_chip_dataset(str(tmp_path / "bare"), spec)
    with pytest.raises(rsgispy.RSGISPyException, match="no targets"):
        chips.export_stac(bare, tmp_path / "y", use_pbar=False)


def test_overviews():
    tspec = chips.TargetSpec(task="segmentation", classes=(chips.ClassDef(0, "a"), chips.ClassDef(1, "b")))
    got = export._overviews(tspec, {"class_counts": json.dumps({"0": 10, "1": 6})})
    assert got == [{"counts": [{"name": "0", "count": 10}, {"name": "1", "count": 6}]}]
    reg = chips.TargetSpec(task="pixel_regression", n_outputs=2)
    stats = [{"min": 0.0, "max": 2.0, "mean": 1.0, "std": 0.5}, {"min": None, "max": None, "mean": None,
                                                                  "std": None}]
    got = export._overviews(reg, {"value_stats": json.dumps(stats)})
    assert got == [{"statistics": [{"name": "min_1", "value": 0.0}, {"name": "max_1", "value": 2.0},
                                   {"name": "mean_1", "value": 1.0}, {"name": "std_1", "value": 0.5}]}]
    assert export._overviews(tspec, {"class_counts": None}) is None


def test_antimeridian_footprint_bbox():
    # a chip in UTM zone 60S that crosses 180 degrees
    fp = chip_footprints(["EPSG:32760"], [[817600.0, 8070000.0, 820160.0, 8072560.0]])[0]
    assert len(fp.geoms) == 2
    west, south, east, north = export._lonlat_bbox(fp)
    assert 179.0 < west < 180.0 and -180.0 < east < -179.0 and south < north
    geo = export._geojson(fp)
    assert geo["type"] == "MultiPolygon" and len(geo["coordinates"]) == 2
    single = chip_footprints(["EPSG:32750"], [[402560.0, 9012320.0, 402720.0, 9012480.0]])[0]
    assert export._geojson(single)["type"] == "Polygon"
    assert np.allclose(export._lonlat_bbox(single), single.bounds)


def test_stac_index_crs_not_lonlat(tmp_path):
    spec = basic_spec(index_crs="EPSG:3857")
    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec)
    chips.add_chips(ds, pd.DataFrame([box_row("EPSG:32750", 402560.0, 9012480.0)]))
    tbl, _, _ = _read(chips.export_geoparquet(ds, tmp_path / "c.parquet", stac=True))
    import shapely  # pylint: disable=import-outside-toplevel

    geom = shapely.from_wkb(tbl.column("geometry")[0].as_py())
    want = chip_footprints(["EPSG:32750"], [[402560.0, 9012320.0, 402720.0, 9012480.0]])[0]
    assert geom.equals_exact(want, 1e-9)
    tbl, geo, _ = _read(chips.export_geoparquet(ds, tmp_path / "n.parquet"))
    assert geo["columns"]["geometry"]["crs"]["id"]["code"] == 3857
