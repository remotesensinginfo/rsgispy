"""
Shared helpers for the ``rsgispy.ml.chips`` tests: small dataset specs and
synthetic scenes.
"""

import copy
import os

import numpy as np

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
