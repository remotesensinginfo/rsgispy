"""
Worked example: a chip dataset for training a CNN to map mangroves, from
automated labels to training packs, with :mod:`rsgispy.ml.chips`.

This script is included step by step in the documentation guide
``docs/guides/cnn_training_chips.rst`` and is run end-to-end by the test
suite (``tests/test_cnn_training_chips_example.py``) on small synthetic data,
so the documented code is always tested.

Run it on your own data with, e.g.::

    python cnn_training_chips.py --aoi aoi.gpkg \\
        --s2 2018=s2_2018.tif 2019=s2_2019.tif 2020=s2_2020.tif \\
        --gmw gmw_2020.tif --out-dir mangrove_chips
"""

import argparse
import json
import os
import pathlib
from typing import Any, Dict, Mapping, Optional


def run_workflow(
    aoi_vec: str,
    s2_imgs: Mapping[int, str],
    gmw_img: str,
    out_dir: str,
    chip_size: int = 256,
    stride: Optional[int] = None,
    block_size: float = 20000.0,
    n_review: int = 100,
    shard_size: int = 1000,
    n_jobs: int = 1,
    use_pbar: bool = True,
) -> Dict[str, Any]:
    """
    Run the worked example. ``s2_imgs`` maps each year to an annual
    Sentinel-2 composite (bands B02, B03, B04 and B08, reflectance x 10000)
    and ``gmw_img`` is a mangrove map for 2020 (1 = mangrove) whose labels
    are taken to hold from 2018 to 2020. ``stride`` is the step between
    chips in pixels (Default = 1.5 x ``chip_size``).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-statements,import-outside-toplevel
    os.makedirs(out_dir, exist_ok=True)
    out: Dict[str, Any] = {}

    # [step-1-describe]
    from rsgispy.ml import chips

    spec = {
        "id": "mangrove_chips",
        "title": "Mangrove extent chips",
        "license": "CC-BY-4.0",
        "grid": {"res": 10.0, "chip_width": chip_size, "chip_height": chip_size},
        "inputs": {
            "s2": {
                "description": "Sentinel-2 annual median composites",
                "dtype": "uint16",
                "nodata": 0,
                "bands": [
                    {"name": "B02", "common_name": "blue", "scale": 0.0001},
                    {"name": "B03", "common_name": "green", "scale": 0.0001},
                    {"name": "B04", "common_name": "red", "scale": 0.0001},
                    {"name": "B08", "common_name": "nir", "scale": 0.0001},
                ],
            }
        },
        "targets": {
            "mangrove": {
                "task": "segmentation",
                "description": "Mangrove extent",
                "classes": [
                    {"value": 0, "name": "other", "colour": "#d9d9d9"},
                    {"value": 1, "name": "mangrove", "colour": "#1a9850"},
                ],
                "nodata": 255,
                "ignore_value": 255,
                "auto_sources": {
                    "gmw2020": {
                        "uri": gmw_img,
                        "title": "Mangrove map, 2020",
                        "valid_start": "2018-01-01",  # no change expected over 2018-2020
                        "valid_end": "2020-12-31",
                        "class_map": {"1": 1, "*": 0},
                    }
                },
            }
        },
    }
    # [end-step-1-describe]

    # [step-2-create]
    ds = chips.create_chip_dataset(os.path.join(out_dir, "mangrove_chips"), spec, overwrite=True)
    # chips that touch always share a split, so leave gaps between them
    n_chips = chips.chips_from_aoi(ds, aoi_vec, stride=stride or (chip_size * 3) // 2,
                                   use_pbar=use_pbar)
    print(f"{n_chips} chips")
    # [end-step-2-create]
    out["dataset"] = ds
    out["n_chips"] = n_chips

    # [step-3-inputs]
    for year, s2_img in sorted(s2_imgs.items()):
        chips.assign_input_sources(ds, "s2", s2_img, dates=(f"{year}-01-01", f"{year}-12-31"))
    # optional: write the chips to files (otherwise they are read from the
    # composites whenever they are needed)
    chips.extract_input_chips(ds, "s2", n_jobs=n_jobs, use_pbar=use_pbar)
    # [end-step-3-inputs]

    # [step-4-labels]
    chips.extract_auto_labels(ds, "mangrove", "gmw2020", n_jobs=n_jobs, use_pbar=use_pbar)
    print(chips.review_summary(ds, "mangrove"))
    # [end-step-4-labels]

    # [step-5-review]
    chips.write_qgis_styles(ds)  # styles and forms for reviewing in QGIS
    to_review = chips.select_review_sample(ds, "mangrove", n_review, rnd_seed=42)
    # ... review these labels in QGIS; here we record the reviewer's decisions in code
    chips.set_review_status(ds, "mangrove", to_review, "confirmed", reviewer="example")
    accuracy = chips.estimate_auto_label_accuracy(ds, "mangrove")
    low, high = accuracy["accuracy_ci"]
    print(f"Accuracy of the automated labels: {accuracy['accuracy']:.3f} "
          f"({low:.3f}-{high:.3f}, {accuracy['n_labels']} labels reviewed)")
    # [end-step-5-review]
    out["accuracy"] = accuracy

    # [step-6-splits]
    splits = chips.assign_splits(ds, block_size=block_size,
                                 ratios={"train": 0.6, "validate": 0.2, "test": 0.2}, rnd_seed=42)
    print(splits)
    leaks = chips.check_split_leakage(ds)
    assert leaks.empty, leaks
    # [end-step-6-splits]
    out["splits"] = splits

    # [step-7-stats]
    statuses = ["confirmed", "corrected", "unchecked"]  # every label except rejected ones
    chips.calc_norm_stats(ds, "s2", target="mangrove", splits="train", statuses=statuses,
                          rnd_seed=42, out_file=os.path.join(ds.dataset_dir, "stats", "s2_train.json"),
                          use_pbar=use_pbar)
    # [end-step-7-stats]

    # [step-8-packs]
    exports = os.path.join(ds.dataset_dir, "exports")
    packs = {}
    for fmt in ("webdataset", "zarr"):
        packs[fmt] = chips.export_training_pack(
            ds, os.path.join(exports, f"mangrove_{fmt}"), target="mangrove", fmt=fmt,
            inputs=["s2"], statuses=statuses, stats="s2_train", shard_size=shard_size,
            rnd_seed=42, n_jobs=n_jobs, overwrite=True, use_pbar=use_pbar,
        )
        issues = chips.validate_training_pack(packs[fmt])
        assert issues.empty, issues
    pack = chips.open_training_pack(packs["webdataset"])
    print({split: pack.n_samples(split) for split in pack.splits})
    smpl = next(chips.iter_training_pack(packs["webdataset"], "train"))
    print(smpl["sample_key"], smpl["inputs"]["s2"].shape, smpl["label"].shape)
    # [end-step-8-packs]
    out["packs"] = packs

    # [step-10-exports]
    out["geoparquet"] = chips.export_geoparquet(ds, os.path.join(exports, "mangrove_labels.parquet"),
                                                target="mangrove", overwrite=True)
    out["stac"] = chips.export_stac(ds, os.path.join(exports, "stac"), overwrite=True,
                                    use_pbar=use_pbar)
    # [end-step-10-exports]
    return out


def read_with_webdataset(pack_dir: str, split: str = "train") -> int:
    """Read a split of a WebDataset pack with the ``webdataset`` library."""
    # [step-8-webdataset]
    import webdataset as wds

    with open(os.path.join(pack_dir, "manifest.json"), encoding="utf-8") as fp:
        manifest = json.load(fp)
    # webdataset reads a Windows drive letter as a URL scheme and a backslash
    # as an escape character, so give it a file: URL with / separators
    pack_url = "file:" + pathlib.Path(pack_dir).absolute().as_posix()
    urls = pack_url + "/" + manifest["splits"][split]["shard_pattern"]
    dataset = (
        wds.WebDataset(urls, shardshuffle=False)
        .decode()  # .npy members to arrays, .json to dicts
        .to_tuple("s2.npy", "s2.valid.npy", "label.npy", "json")
    )
    n_smpls = 0
    for image, valid, label, record in dataset:
        assert image.shape[1:] == valid.shape == label.shape
        assert record["split"] == split
        n_smpls += 1
    # [end-step-8-webdataset]
    return n_smpls


def train_cnn(packs: Mapping[str, str], epochs: int = 2, batch_size: int = 16) -> float:
    """
    Train a small fully convolutional network on the WebDataset pack and
    return its pixel accuracy on the ``validate`` split of the Zarr pack.
    """
    # [step-9-train]
    import torch
    from torch.utils.data import DataLoader

    from rsgispy.ml.chips import TorchPackDataset

    torch.manual_seed(42)
    train = TorchPackDataset(packs["webdataset"], "train", stats="pack", rnd_seed=42)
    valid = TorchPackDataset(packs["zarr"], "validate", stats="pack")
    model = torch.nn.Sequential(
        torch.nn.Conv2d(4, 16, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(16, 16, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(16, 2, 1),
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)  # the target's ignore_value
    for epoch in range(epochs):
        train.set_epoch(epoch)  # a new order of the shards in each epoch
        model.train()
        for batch in DataLoader(train, batch_size=batch_size):
            optimiser.zero_grad()
            loss = loss_fn(model(batch["inputs"]["s2"]), batch["label"])
            loss.backward()
            optimiser.step()
    model.eval()
    n_right, n_pxls = 0, 0
    with torch.no_grad():
        for batch in DataLoader(valid, batch_size=batch_size):
            pred = model(batch["inputs"]["s2"]).argmax(dim=1)
            ok = batch["label_valid"]
            n_right += int((pred[ok] == batch["label"][ok]).sum())
            n_pxls += int(ok.sum())
    print(f"Pixel accuracy on the validation split: {n_right / n_pxls:.3f}")
    # [end-step-9-train]
    return n_right / n_pxls


def _year_files(items):
    out = {}
    for item in items:
        year, path = item.split("=", 1)
        out[int(year)] = path
    return out


def main(argv=None):
    """Run the worked example from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--aoi", required=True, help="Areas of interest (polygons).")
    parser.add_argument("--s2", nargs="+", required=True, metavar="YEAR=PATH",
                        help="Annual Sentinel-2 composites (B02, B03, B04, B08).")
    parser.add_argument("--gmw", required=True, help="Mangrove map (1 = mangrove).")
    parser.add_argument("--out-dir", required=True, help="Output folder.")
    parser.add_argument("--chip-size", type=int, default=256, help="Chip size in pixels.")
    parser.add_argument("--block-size", type=float, default=20000.0, help="Split block size (m).")
    parser.add_argument("--epochs", type=int, default=0, help="Train a small CNN for this many epochs.")
    parser.add_argument("-j", "--n-cores", type=int, default=1, help="Worker processes.")
    args = parser.parse_args(argv)
    out = run_workflow(args.aoi, _year_files(args.s2), args.gmw, args.out_dir,
                       chip_size=args.chip_size, block_size=args.block_size, n_jobs=args.n_cores)
    if args.epochs:
        train_cnn(out["packs"], epochs=args.epochs)


if __name__ == "__main__":
    main()
