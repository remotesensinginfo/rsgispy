"""
Tests for the ``rsgischips`` command-line tool (rsgispy.cli.chips).
"""

import json
import os

import pytest
from shapely.geometry import Point

from rsgispy.cli import chips as chips_cli
from rsgispy.cli._common import run_cli
from rsgispy.ml import chips

from chips_scene import basic_spec, build_train_scene
from conftest import write_vector


@pytest.fixture
def scene(tmp_path):
    return build_train_scene(tmp_path)


def _run(argv, capsys):
    code = run_cli(chips_cli.main, argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_parser_and_help(capsys):
    parser = chips_cli.build_chips_parser()
    assert parser.prog == "rsgischips"
    with pytest.raises(SystemExit):
        chips_cli.main(["--help"])
    out = capsys.readouterr().out
    for cmd in ("create", "add-chips", "extract", "status", "validity", "apply-edits", "validate",
                "summary", "export"):
        assert cmd in out
    with pytest.raises(SystemExit):
        chips_cli.main([])


def test_create_and_add_chips(tmp_path, capsys):
    spec_path = tmp_path / "dataset.json"
    spec_path.write_text(json.dumps(basic_spec()))
    out_dir = str(tmp_path / "ds")
    code, out, _ = _run(["create", "-d", out_dir, "--spec", str(spec_path)], capsys)
    assert code == 0 and "Created chip dataset 'test_chips'" in out
    assert os.path.isfile(os.path.join(out_dir, "chips.gpkg"))
    code, _, err = _run(["create", "-d", out_dir, "--spec", str(spec_path)], capsys)
    assert code == 1 and err.startswith("Error:")
    pts = write_vector(tmp_path / "pts.gpkg", {"site": ["a", "b"]},
                       geometry=[Point(115.1, -8.9), Point(115.3, -8.95)], crs="EPSG:4326")
    code, out, _ = _run(["add-chips", "-d", out_dir, "--points", pts, "--attrs", "site"], capsys)
    assert code == 0 and out.strip() == "Added 2 chip(s)."
    assert len(chips.open_chip_dataset(out_dir).chips()) == 2


def test_status_validity_and_summary(scene, tmp_path, capsys):
    ds, ids = scene
    label_ids = [f"{cid}_2" for cid in ids[:2]]
    id_file = tmp_path / "ids.txt"
    id_file.write_text("\n".join(label_ids) + "\n")
    code, out, _ = _run(["status", "-d", ds.dataset_dir, "-t", "mangrove", "--labels", f"@{id_file}",
                         "--status", "rejected", "--reviewer", "pb"], capsys)
    assert code == 0 and "2 label(s)" in out
    lab = ds.target("mangrove").set_index("label_id")
    assert list(lab.loc[label_ids, "status"]) == ["rejected", "rejected"]
    assert list(lab.loc[label_ids, "reviewer"]) == ["pb", "pb"]
    code, out, _ = _run(["validity", "-d", ds.dataset_dir, "-t", "mangrove", "--labels", label_ids[0],
                         "--end", "2015-12-31"], capsys)
    assert code == 0 and "1 label(s)" in out
    assert ds.target("mangrove").set_index("label_id").loc[label_ids[0], "valid_end"] == "2015-12-31"
    code, _, err = _run(["validity", "-d", ds.dataset_dir, "-t", "mangrove", "--labels", label_ids[0]],
                        capsys)
    assert code == 1 and "--start, --end" in err
    code, out, _ = _run(["summary", "-d", ds.dataset_dir, "-t", "mangrove", "--json"], capsys)
    rows = json.loads(out)
    assert code == 0 and {r["target"] for r in rows} == {"mangrove"}
    want = chips.review_summary(ds, "mangrove")
    assert len(rows) == len(want)
    code, out, _ = _run(["summary", "-d", ds.dataset_dir], capsys)
    assert code == 0 and "target" in out.splitlines()[0]


def test_validate_exit_status(scene, capsys):
    ds, _ = scene
    code, out, _ = _run(["validate", "-d", ds.dataset_dir], capsys)
    # the scene has warnings only (labels with no S2 acquisition in their period)
    assert code == 0 and "0 error(s)" in out
    os.remove(ds.resolve(ds.target("mangrove")["label_path"].iloc[0]))
    code, out, _ = _run(["validate", "-d", ds.dataset_dir], capsys)
    assert code == 1 and "error(s)" in out
    code, out, _ = _run(["validate", "-d", ds.dataset_dir, "--json"], capsys)
    issues = json.loads(out)
    assert code == 1 and issues[0]["level"] == "error"
    code, out, _ = _run(["validate", "-d", ds.dataset_dir, "--no-files"], capsys)
    assert code == 0


def test_extract_and_apply_edits(scene, capsys):
    ds, ids = scene
    code, out, _ = _run(["extract", "-d", ds.dataset_dir, "--input", "s2", "--chips", ids[0], "--no-pbar"],
                        capsys)
    assert code == 0 and out.strip() == "Extracted 1 input chip(s)."
    row = ds.inputs("s2", chip_ids=[ids[0]]).iloc[0]
    assert row["path"].startswith("inputs/s2/") and os.path.isfile(ds.resolve(row["path"]))
    code, _, err = _run(["extract", "-d", ds.dataset_dir, "--target", "mangrove"], capsys)
    assert code == 1 and "--target and --source" in err
    code, _, err = _run(["extract", "-d", ds.dataset_dir, "--target", "mangrove", "--source", "x",
                         "--input", "s2"], capsys)
    assert code == 1 and "not both" in err
    code, out, _ = _run(["apply-edits", "-d", ds.dataset_dir, "-t", "mangrove", "--no-pbar"], capsys)
    assert code == 0 and out.strip() == "Applied the edits to 0 label(s)."


@pytest.mark.parametrize("fmt", ["webdataset", "zarr", "geoparquet", "stac"])
def test_export(scene, tmp_path, capsys, fmt):
    if fmt == "geoparquet":
        pytest.importorskip("pyarrow")
    ds, _ = scene
    out_path = str(tmp_path / ("out.parquet" if fmt == "geoparquet" else "out"))
    argv = ["export", "-d", ds.dataset_dir, "-o", out_path, "--fmt", fmt, "-t", "mangrove", "--no-pbar"]
    if fmt in ("webdataset", "zarr"):
        argv += ["--inputs", "palsar", "--splits", "train", "--seed", "3", "--shard-size", "4"]
    code, out, _ = _run(argv, capsys)
    assert code == 0 and out.startswith("Wrote ")
    if fmt in ("webdataset", "zarr"):
        pack = chips.open_training_pack(out_path)
        assert pack.encoding == fmt and pack.splits == ["train"] and pack.n_samples("train") == 11
        assert pack.manifest["selection"]["rnd_seed"] == 3
        code, _, err = _run(argv, capsys)
        assert code == 1 and "overwrite" in err
        code, _, _ = _run(argv + ["--overwrite", "--statuses", "all"], capsys)
        assert code == 0 and chips.open_training_pack(out_path).n_samples("train") == 12
    elif fmt == "geoparquet":
        import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel

        assert pq.read_table(out_path).num_rows == 8
    else:
        assert os.path.isfile(os.path.join(out_path, "catalog.json"))
        assert os.path.isfile(os.path.join(out_path, "mangrove", "collection.json"))


def test_export_pack_needs_a_target(scene, tmp_path, capsys):
    ds, _ = scene
    code, _, err = _run(["export", "-d", ds.dataset_dir, "-o", str(tmp_path / "p")], capsys)
    assert code == 1 and "--target is required" in err
