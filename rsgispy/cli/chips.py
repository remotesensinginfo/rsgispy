"""
Command-line tool ``rsgischips``: create and manage chip datasets for
training CNNs (:mod:`rsgispy.ml.chips`) and export them as training packs,
GeoParquet or STAC.

Subcommands: ``create``, ``add-chips``, ``extract``, ``status``,
``validity``, ``apply-edits``, ``validate``, ``summary`` and ``export``.
Lists of ids can be read from a file with ``@file`` (one argument per line).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from rsgispy import RSGISPyException
from rsgispy.cli._common import (
    add_json_arg,
    add_layer_arg,
    add_n_cores_arg,
    add_no_pbar_arg,
    add_output_arg,
    build_parser,
    format_table,
    run_cli,
)

__all__ = [
    "build_chips_parser",
    "main",
    "cli_main",
]

EXPORT_FORMATS = ("webdataset", "zarr", "geoparquet", "stac")
"""Formats of ``rsgischips export``."""

_EPILOG = """examples:
  rsgischips create -d my_chips --spec dataset.json
  rsgischips add-chips -d my_chips --aoi aoi.gpkg
  rsgischips extract -d my_chips --input s2 -j 8
  rsgischips extract -d my_chips --target mangrove --source gmw
  rsgischips status -d my_chips -t mangrove --labels @confirmed.txt --status confirmed
  rsgischips validity -d my_chips -t mangrove --labels 32750_40256_901248_1 --end 2010-05-30
  rsgischips apply-edits -d my_chips -t mangrove
  rsgischips validate -d my_chips
  rsgischips summary -d my_chips -t mangrove
  rsgischips export -d my_chips -o packs/mangrove -t mangrove --fmt webdataset --splits train validate
"""


def _add_dataset_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-d", "--dataset", type=str, required=True, metavar="DIR",
                        help="The chip dataset folder.")


def _add_target_arg(parser: argparse.ArgumentParser, required: bool = True,
                    help_text: str = "The target.") -> None:
    parser.add_argument("-t", "--target", type=str, required=required, default=None, metavar="NAME",
                        help=help_text)


def _add_labels_arg(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--labels", type=str, nargs="+", required=required, default=None, metavar="ID",
                        help="Label ids (or @file with one id per line).")


def _add_reviewer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reviewer", type=str, default=None, help="Who made the change.")
    parser.add_argument("--notes", type=str, default=None, help="Notes recorded with the change.")


def build_chips_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``rsgischips``."""
    # pylint: disable=too-many-statements
    parser = build_parser(
        prog="rsgischips",
        description="Create and manage chip datasets for training CNNs, and export them as "
                    "training packs (WebDataset or Zarr), GeoParquet or STAC.",
        epilog=_EPILOG,
    )
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.fromfile_prefix_chars = "@"
    subs = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    fmt = argparse.ArgumentDefaultsHelpFormatter

    sub = subs.add_parser("create", help="Create a chip dataset from a dataset.json.", formatter_class=fmt)
    _add_dataset_arg(sub)
    sub.add_argument("--spec", type=str, required=True, metavar="PATH",
                     help="The dataset description: a JSON file with the content of dataset.json "
                          "(housekeeping fields such as created are filled in).")
    sub.add_argument("--overwrite", action="store_true", help="Replace an existing dataset.json and index.")

    sub = subs.add_parser("add-chips", help="Add chips that tile AOIs or sit on points or polygons.",
                          formatter_class=fmt)
    _add_dataset_arg(sub)
    src = sub.add_mutually_exclusive_group(required=True)
    src.add_argument("--aoi", type=str, metavar="PATH", help="Tile the areas of interest in this vector file.")
    src.add_argument("--points", type=str, metavar="PATH", help="A chip centred on each point.")
    src.add_argument("--polygons", type=str, metavar="PATH", help="Chips for each polygon (see --mode).")
    add_layer_arg(sub)
    sub.add_argument("--crs", type=str, default="utm",
                     help="Native CRS of the chips: 'utm' (the zone of each chip) or a CRS.")
    sub.add_argument("--stride", type=int, nargs="+", default=None, metavar="PX",
                     help="--aoi: step between chips in pixels (one value, or x and y; Default = the chip size).")
    sub.add_argument("--min-cover", type=float, default=0.5, help="--aoi: least share of a chip inside the AOI.")
    sub.add_argument("--mode", choices=("centre", "cover"), default="centre",
                     help="--polygons: one chip at each centroid, or every chip touching each polygon.")
    sub.add_argument("--id-col", type=str, default=None, help="--points: a column of chip ids.")
    sub.add_argument("--attrs", type=str, nargs="+", default=None, metavar="COL",
                     help="Columns copied to the chips (e.g. stratum region).")
    add_no_pbar_arg(sub)

    sub = subs.add_parser("extract", help="Extract input chips, or the automated labels of a target.",
                          formatter_class=fmt)
    _add_dataset_arg(sub)
    sub.add_argument("--input", type=str, default=None, metavar="NAME",
                     help="Extract this input (Default = every input, unless --target is given).")
    _add_target_arg(sub, required=False, help_text="Extract the automated labels of this target (with --source).")
    sub.add_argument("--source", type=str, default=None, metavar="NAME",
                     help="The target's auto source to extract labels from.")
    sub.add_argument("--valid-start", type=str, default=None, metavar="DATE",
                     help="Labels: start of the validity period (Default = the source's).")
    sub.add_argument("--valid-end", type=str, default=None, metavar="DATE",
                     help="Labels: end of the validity period (Default = the source's).")
    sub.add_argument("--chips", type=str, nargs="+", default=None, metavar="ID",
                     help="Only these chips (or @file).")
    sub.add_argument("--virtual", action="store_true",
                     help="Inputs: record the statistics and hashes without writing chip files.")
    sub.add_argument("--overwrite", action="store_true", help="Replace chips or labels already extracted.")
    add_n_cores_arg(sub)
    add_no_pbar_arg(sub)

    sub = subs.add_parser("status", help="Set the review status of labels.", formatter_class=fmt)
    _add_dataset_arg(sub)
    _add_target_arg(sub)
    _add_labels_arg(sub)
    sub.add_argument("--status", type=str, required=True,
                     help="unchecked, confirmed, corrected, rejected or uncertain.")
    _add_reviewer_args(sub)

    sub = subs.add_parser("validity", help="Change the validity period of labels.", formatter_class=fmt)
    _add_dataset_arg(sub)
    _add_target_arg(sub)
    _add_labels_arg(sub)
    sub.add_argument("--start", type=str, default=None, metavar="DATE", help="New first valid date.")
    sub.add_argument("--end", type=str, default=None, metavar="DATE", help="New last valid date.")
    _add_reviewer_args(sub)

    sub = subs.add_parser("apply-edits", help="Burn the label_edits polygons into the labels of a target.",
                          formatter_class=fmt)
    _add_dataset_arg(sub)
    _add_target_arg(sub)
    _add_labels_arg(sub, required=False)
    sub.add_argument("--reviewer", type=str, default=None, help="Recorded on the corrected labels.")
    add_n_cores_arg(sub)
    add_no_pbar_arg(sub)

    sub = subs.add_parser("validate", help="Check a dataset against the format (exit status 1 on errors).",
                          formatter_class=fmt)
    _add_dataset_arg(sub)
    sub.add_argument("--no-files", action="store_true", help="Do not check that referenced files exist.")
    sub.add_argument("--content", action="store_true", help="Also check the content hashes (slow).")
    add_json_arg(sub)

    sub = subs.add_parser("summary", help="Count the labels by status.", formatter_class=fmt)
    _add_dataset_arg(sub)
    sub.add_argument("-t", "--target", type=str, nargs="+", default=None, metavar="NAME",
                     help="Targets (Default = every target).")
    sub.add_argument("--by", type=str, nargs="+", default=["split"], metavar="COL",
                     help="Chip columns to group by.")
    add_json_arg(sub)

    sub = subs.add_parser("export", help="Write a training pack, GeoParquet or STAC.", formatter_class=fmt)
    _add_dataset_arg(sub)
    add_output_arg(sub, help_text="Output folder (training pack, STAC) or file (GeoParquet).")
    sub.add_argument("--fmt", choices=EXPORT_FORMATS, default="webdataset", help="Output format.")
    _add_target_arg(sub, required=False,
                    help_text="The target (required for training packs; GeoParquet and STAC: Default = all).")
    sub.add_argument("--inputs", type=str, nargs="+", default=None, metavar="NAME",
                     help="Packs: the inputs (Default = every input).")
    sub.add_argument("--variants", type=str, default="all", choices=("all", "random", "nearest"),
                     help="Packs: which acquisitions to pair with each label.")
    sub.add_argument("--splits", type=str, nargs="+", default=None, metavar="SPLIT",
                     help="Packs: only chips of these splits (Default = every chip).")
    sub.add_argument("--statuses", type=str, nargs="+", default=None, metavar="STATUS",
                     help="Packs: label statuses ('all' for every status; Default = the dataset's accepted).")
    sub.add_argument("--shard-size", type=int, default=1000, metavar="N", help="Packs: samples per shard.")
    sub.add_argument("--shard-max-bytes", type=int, default=None, metavar="N",
                     help="WebDataset: also start a new shard before this size.")
    sub.add_argument("--apply-scale", action="store_true", help="Packs: store scaled (float32) values.")
    sub.add_argument("--no-shuffle", action="store_true", help="Packs: keep the selection order.")
    sub.add_argument("--stats", type=str, nargs="+", default=None, metavar="NAME",
                     help="Packs: normalisation statistics to record (names in dataset.json or files).")
    sub.add_argument("--seed", type=int, default=None, help="Packs: seed of the variant draws and the shuffle.")
    sub.add_argument("--stac", action="store_true", help="GeoParquet: use the STAC column names.")
    sub.add_argument("--validate", action="store_true",
                     help="STAC: validate every object with pystac (fetches the ml-aoi schema).")
    sub.add_argument("--overwrite", action="store_true", help="Replace an existing output of the same kind.")
    add_n_cores_arg(sub)
    add_no_pbar_arg(sub)
    return parser


def _print_frame(frame: pd.DataFrame, as_json: bool) -> None:
    if as_json:
        print(json.dumps(json.loads(frame.to_json(orient="records")), indent=2))
        return
    if frame.empty:
        return
    rows = [["" if pd.isna(v) else v for v in row] for row in frame.itertuples(index=False)]
    print(format_table([str(c) for c in frame.columns], rows))


def _cmd_create(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import create_chip_dataset  # pylint: disable=import-outside-toplevel

    # read as a dict, so missing housekeeping fields (type, schema_version, ...) are filled in
    with open(args.spec, encoding="utf-8") as fp:
        spec = json.load(fp)
    ds = create_chip_dataset(args.dataset, spec, overwrite=args.overwrite)
    print(f"Created chip dataset '{ds.spec.id}' in {ds.dataset_dir}")
    return 0


def _cmd_add_chips(args: argparse.Namespace) -> int:
    # pylint: disable=import-outside-toplevel
    from rsgispy.ml.chips import chips_from_aoi, chips_from_points, chips_from_polygons

    attrs = args.attrs
    if args.aoi:
        stride = None
        if args.stride:
            if len(args.stride) > 2:
                raise RSGISPyException("--stride takes one or two values.")
            stride = args.stride[0] if len(args.stride) == 1 else (args.stride[0], args.stride[1])
        n_new = chips_from_aoi(args.dataset, args.aoi, args.layer, stride=stride, min_cover=args.min_cover,
                               crs=args.crs, attrs=attrs, use_pbar=not args.no_pbar)
    elif args.points:
        n_new = chips_from_points(args.dataset, args.points, args.layer, id_col=args.id_col, crs=args.crs,
                                  attrs=attrs)
    else:
        n_new = chips_from_polygons(args.dataset, args.polygons, args.layer, mode=args.mode, crs=args.crs,
                                    attrs=attrs)
    print(f"Added {n_new} chip(s).")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    # pylint: disable=import-outside-toplevel
    from rsgispy.ml.chips import extract_auto_labels, extract_input_chips

    if args.target is not None or args.source is not None:
        if args.target is None or args.source is None:
            raise RSGISPyException("Extracting labels needs both --target and --source.")
        if args.input is not None:
            raise RSGISPyException("Give --input, or --target and --source, not both.")
        out = extract_auto_labels(args.dataset, args.target, args.source, chip_ids=args.chips,
                                  valid_start=args.valid_start, valid_end=args.valid_end,
                                  overwrite=args.overwrite, n_jobs=args.n_cores, use_pbar=not args.no_pbar)
        print(f"Extracted {len(out)} label(s) of '{args.target}' from '{args.source}'.")
        return 0
    out = extract_input_chips(args.dataset, args.input, chip_ids=args.chips, materialise=not args.virtual,
                              overwrite=args.overwrite, n_jobs=args.n_cores, use_pbar=not args.no_pbar)
    print(f"Extracted {len(out)} input chip(s).")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import set_review_status  # pylint: disable=import-outside-toplevel

    n_changed = set_review_status(args.dataset, args.target, args.labels, args.status,
                                  reviewer=args.reviewer, notes=args.notes)
    print(f"Set the status of {n_changed} label(s) to '{args.status}'.")
    return 0


def _cmd_validity(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import set_label_validity  # pylint: disable=import-outside-toplevel

    if args.start is None and args.end is None:
        raise RSGISPyException("Give --start, --end or both.")
    n_changed = set_label_validity(args.dataset, args.target, args.labels, args.start, args.end,
                                   reviewer=args.reviewer, notes=args.notes)
    print(f"Changed the validity period of {n_changed} label(s).")
    return 0


def _cmd_apply_edits(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import apply_label_edits  # pylint: disable=import-outside-toplevel

    done = apply_label_edits(args.dataset, args.target, label_ids=args.labels, reviewer=args.reviewer,
                             n_jobs=args.n_cores, use_pbar=not args.no_pbar)
    print(f"Applied the edits to {len(done)} label(s).")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import validate_chip_dataset  # pylint: disable=import-outside-toplevel

    issues = validate_chip_dataset(args.dataset, check_files=not args.no_files, check_content=args.content)
    n_errors = int((issues["level"] == "error").sum()) if len(issues) else 0
    _print_frame(issues, args.json)
    if not args.json:
        if issues.empty:
            print("The dataset is valid.")
        else:
            print(f"{n_errors} error(s), {len(issues) - n_errors} warning(s).")
    return 1 if n_errors else 0


def _cmd_summary(args: argparse.Namespace) -> int:
    from rsgispy.ml.chips import review_summary  # pylint: disable=import-outside-toplevel

    _print_frame(review_summary(args.dataset, args.target, by=args.by), args.json)
    return 0


def _pack_stats(names: Optional[List[str]]) -> Any:
    if not names:
        return None
    return names[0] if len(names) == 1 else names


def _cmd_export(args: argparse.Namespace) -> int:
    # pylint: disable=import-outside-toplevel
    from rsgispy.ml.chips import export_geoparquet, export_stac, export_training_pack

    use_pbar = not args.no_pbar
    if args.fmt in ("webdataset", "zarr"):
        if args.target is None:
            raise RSGISPyException(f"--target is required for a {args.fmt} training pack.")
        statuses: Any = args.statuses
        if statuses == ["all"]:
            statuses = "all"
        path = export_training_pack(
            args.dataset, args.output, target=args.target, fmt=args.fmt, inputs=args.inputs,
            variants=args.variants, splits=args.splits, statuses=statuses, shard_size=args.shard_size,
            shard_max_bytes=args.shard_max_bytes, apply_scale=args.apply_scale, shuffle=not args.no_shuffle,
            stats=_pack_stats(args.stats), rnd_seed=args.seed, n_jobs=args.n_cores, overwrite=args.overwrite,
            use_pbar=use_pbar,
        )
    elif args.fmt == "geoparquet":
        path = export_geoparquet(args.dataset, args.output, target=args.target, stac=args.stac,
                                 overwrite=args.overwrite)
    else:
        path = export_stac(args.dataset, args.output, target=args.target, validate=args.validate,
                           overwrite=args.overwrite, use_pbar=use_pbar)
    print(f"Wrote {path}")
    return 0


_COMMANDS: Dict[str, Callable[[argparse.Namespace], int]] = {
    "create": _cmd_create,
    "add-chips": _cmd_add_chips,
    "extract": _cmd_extract,
    "status": _cmd_status,
    "validity": _cmd_validity,
    "apply-edits": _cmd_apply_edits,
    "validate": _cmd_validate,
    "summary": _cmd_summary,
    "export": _cmd_export,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute ``rsgischips`` and return an exit status code."""
    parser = build_chips_parser()
    args = parser.parse_args(argv)
    return _COMMANDS[args.command](args)


def cli_main() -> int:
    """Console script entry point for ``rsgischips``."""
    return run_cli(main)


if __name__ == "__main__":
    sys.exit(cli_main())
