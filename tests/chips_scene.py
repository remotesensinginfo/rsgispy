"""
Shared helpers for the ``rsgispy.ml.chips`` tests: small dataset specs and
synthetic scenes.
"""

import copy
import json
import os

import numpy as np
import pandas as pd

from conftest import write_raster

DOCS_FORMATS = os.path.join(os.path.dirname(__file__), os.pardir, "docs", "formats")
EXAMPLE_DATASET_JSON = os.path.join(DOCS_FORMATS, "chip_dataset", "example_dataset.json")

WATER_CLASSES = [
    {"value": 0, "name": "other", "colour": "#cccccc"},
    {"value": 1, "name": "water", "colour": "#1f78b4"},
]


def basic_spec(**overrides):
    """A small dataset spec: 10 m grid, 16 x 16 chips, one input, one target."""
    spec = {
        "id": "test_chips",
        "title": "Test chips",
        "grid": {"res": 10.0, "chip_width": 16, "chip_height": 16},
        "inputs": {
            "s2": {
                "bands": [{"name": "B04", "common_name": "red"}, {"name": "B08", "common_name": "nir"}],
                "dtype": "uint16",
                "nodata": 0,
            }
        },
        "targets": {
            "water": {
                "task": "segmentation",
                "classes": copy.deepcopy(WATER_CLASSES),
                "nodata": 255,
                "ignore_value": 255,
            }
        },
    }
    for key, val in overrides.items():
        spec[key] = val
    return spec


def box_row(code, xmin, ymax, size_px=16, res=10.0, **extra):
    """One row for add_chips: a box of size_px pixels with top-left (xmin, ymax)."""
    span = size_px * res
    row = {
        "proj_code": code,
        "proj_xmin": float(xmin),
        "proj_ymin": float(ymax - span),
        "proj_xmax": float(xmin + span),
        "proj_ymax": float(ymax),
    }
    row.update(extra)
    return row


def label_row(chip_id, k, valid_start, valid_end, **extra):
    """A minimal target_<name> row for a pixel target."""
    row = {
        "label_id": f"{chip_id}_{k}",
        "chip_id": chip_id,
        "valid_start": valid_start,
        "valid_end": valid_end,
        "method": "automated",
        "status": "unchecked",
        "label_path": f"labels/water/auto/{chip_id}_{k}.tif",
        "weight": 1.0,
    }
    row.update(extra)
    return row


def rng_image(shape, seed=0, low=1, high=1000, dtype="uint16"):
    """A random image array."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high, size=shape).astype(dtype)


CODE = "EPSG:32750"
X0, Y0 = 402560.0, 9012480.0
PALSAR_YEARS = (2007, 2008, 2009, 2010)


def insert_labels(ds, target, rows):
    """Insert label rows into a target layer (with the chips' footprints)."""
    from rsgispy.ml.chips import _gpkg, _schema  # pylint: disable=import-outside-toplevel

    geoms = ds.chips().set_index("chip_id").geometry
    with _gpkg.open_index(ds.index_path) as con, _gpkg.transaction(con):
        _gpkg.insert_rows(con, _schema.target_layer(target), rows,
                          geoms=[geoms[r["chip_id"]] for r in rows])


def seg_label(chip_id, k, vs, ve, status, **extra):
    """A target_mangrove (segmentation) row."""
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "automated", "status": status, "weight": 1.0,
           "label_path": f"labels/mangrove/auto/{chip_id}_{k}.tif"}
    row.update(extra)
    return row


def chip_label(chip_id, k, vs, ve, status, **extra):
    """A row of a chip-level target."""
    row = {"label_id": f"{chip_id}_{k}", "chip_id": chip_id, "valid_start": vs, "valid_end": ve,
           "method": "manual", "status": status, "weight": 1.0}
    row.update(extra)
    return row


def train_scene_spec():
    """The spec of the training scene: s2 (scaled), palsar and four targets."""
    spec = basic_spec()
    spec["inputs"]["s2"]["bands"] = [
        {"name": "B04", "common_name": "red", "scale": 0.0001, "offset": -0.1},
        {"name": "B08", "common_name": "nir", "scale": 0.0001, "offset": -0.1},
    ]
    spec["inputs"]["palsar"] = {"bands": ["HH", "HV"], "dtype": "uint16", "nodata": 0, "required": False}
    spec["targets"]["mangrove"] = {
        "task": "segmentation",
        "classes": [{"value": 0, "name": "other"}, {"value": 1, "name": "mangrove"}],
        "nodata": 255, "ignore_value": 254,
    }
    spec["targets"]["kind"] = {"task": "chip_classification",
                               "classes": [{"value": 0, "name": "a"}, {"value": 1, "name": "b"},
                                           {"value": 2, "name": "c"}]}
    spec["targets"]["tags"] = {"task": "chip_multilabel",
                               "classes": [{"value": 1, "name": "x"}, {"value": 2, "name": "y"},
                                           {"value": 4, "name": "z"}]}
    spec["targets"]["height"] = {"task": "chip_regression", "n_outputs": 2}
    return spec


SCENE_SPLITS = ("train", "train", "train", "test")
SECOND_STATUS = ("corrected", "unchecked", "confirmed", "confirmed")


def build_train_scene(tmp_path, spec=None):
    """
    Four chips (three train, one test) with annual PALSAR mosaics 2007-2010,
    one S2 image, two segmentation labels per chip (2007-2010, 2010-2020)
    and a label per chip of each chip-level target.
    """
    from rsgispy.ml import chips  # pylint: disable=import-outside-toplevel
    from rsgispy.ml.chips import _schema  # pylint: disable=import-outside-toplevel

    ds = chips.create_chip_dataset(str(tmp_path / "ds"), spec or train_scene_spec())
    boxes = [(X0 + 320.0 * (k % 2), Y0 - 320.0 * (k // 2)) for k in range(4)]
    chips.add_chips(ds, pd.DataFrame([box_row(CODE, x, y, split=s)
                                      for (x, y), s in zip(boxes, SCENE_SPLITS, strict=True)]))
    ids = list(ds.chips().sort_values(["proj_ymax", "proj_xmin"], ascending=[False, True])["chip_id"])
    for year in PALSAR_YEARS:
        data = rng_image((2, 48, 48), seed=year)
        data[:, 3:6, 2:9] = 0  # nodata pixels inside chip 1
        img = write_raster(tmp_path / f"palsar_{year}.tif", data, nodata=0, crs=CODE, origin=(X0, Y0),
                           pixel_size=10.0)
        chips.assign_input_sources(ds, "palsar", str(img), dates=(f"{year}-06-01", f"{year}-10-31"))
    s2 = rng_image((2, 48, 48), seed=99, low=500, high=4000)
    s2[:, 40:44, 40:44] = 0
    s2_img = write_raster(tmp_path / "s2_2019.tif", s2, nodata=0, crs=CODE, origin=(X0, Y0),
                          pixel_size=10.0)
    chips.assign_input_sources(ds, "s2", str(s2_img), dates="2019-07-01")
    seg, kind, tags, height = [], [], [], []
    for k, cid in enumerate(ids):
        seg += [seg_label(cid, 1, "2007-01-01", "2010-05-30", "confirmed"),
                seg_label(cid, 2, "2010-05-31", "2020-12-31", SECOND_STATUS[k])]
        kind.append(chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed", value=k % 3))
        tags.append(chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed",
                               values=json.dumps([4, 1] if k % 2 else [2])))
        height.append(chip_label(cid, 1, "2007-01-01", "2020-12-31", "confirmed",
                                 values=json.dumps([float(k), 10.0 + k])))
    insert_labels(ds, "mangrove", seg)
    insert_labels(ds, "kind", kind)
    insert_labels(ds, "tags", tags)
    insert_labels(ds, "height", height)
    lab = np.zeros((16, 16), dtype="uint8")
    lab[:8] = 1
    lab[0, :4] = 255
    lab[1, :2] = 254
    for k, cid in enumerate(ids):
        x, y = boxes[k]
        for n in (1, 2):
            chips.extract.write_label_file(ds, "mangrove", f"{cid}_{n}", cid, lab[None],
                                           _schema.label_relpath("mangrove", f"{cid}_{n}"), CODE,
                                           (x, y - 160.0, x + 160.0, y))
    return ds, ids
