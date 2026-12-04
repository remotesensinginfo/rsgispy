"""
Benchmark the whole-image shift search of
:func:`rsgispy.imageregistration.shift.find_image_offset` (the numba kernel
and the NumPy fallback) and the template matching of
:func:`rsgispy.imageregistration.tiepoints.generate_tie_points`.

The test images are smooth multi-scale textures with noise; the floating
image is the reference shifted by a few pixels (by its geotransform).

Each configuration runs in a fresh Python process (the NumPy fallback with
``RSGISPY_DISABLE_NUMBA=1``), after a small warm-up call so that numba
compilation is not timed. The wall-clock time of the call, the peak resident
set size (RSS) of the process and the growth of the peak RSS during the call
are printed as a Markdown table.

Usage::

    python benchmarks/imageregistration_benchmark.py --sizes 1000 2000 3000 \\
        --search 15 --out-dir /tmp/imreg_bench --backends numba numpy \\
        --metrics correlation mutual_info

``--pyramid-levels 0 3`` times the full search and the coarse-to-fine
search (``pyramid_levels=3``) of ``find_image_offset``.

``--task template`` benchmarks ``generate_tie_points`` (template matching)
instead, with ``--win-size`` and ``--tp-search`` setting the window and the
search area.
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

# Prefer the rsgispy source tree containing this script over an installed copy.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.exists(os.path.join(_REPO, "rsgispy", "__init__.py")):
    sys.path.insert(0, _REPO)

SHIFT_PXL = (3, -2)  # floating-image origin offset in pixels (x, y)


def make_pair(out_dir: str, size: int, seed: int = 0) -> Dict[str, str]:
    """Write a ``size`` x ``size`` reference/floating float32 image pair."""
    # pylint: disable=import-outside-toplevel
    import rasterio
    from rasterio.transform import from_origin

    paths = {
        "ref": os.path.join(out_dir, f"ref_{size}.tif"),
        "flt": os.path.join(out_dir, f"flt_{size}.tif"),
    }
    if all(os.path.exists(p) for p in paths.values()):
        return paths
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    arr = (
        120.0
        + 40.0 * np.sin(xx / 6.5) * np.cos(yy / 7.5)
        + 25.0 * np.sin((xx + yy) / 4.2)
        + 15.0 * np.cos((xx - 1.5 * yy) / 3.1)
        + 10.0 * np.sin(xx / 53.0) * np.cos(yy / 71.0)
        + rng.normal(0.0, 2.5, (size, size))
    ).astype(np.float32)
    for key, (x_off, y_off) in (("ref", (0, 0)), ("flt", SHIFT_PXL)):
        profile = {
            "driver": "GTiff",
            "height": size,
            "width": size,
            "count": 1,
            "dtype": "float32",
            "crs": "EPSG:32630",
            "transform": from_origin(500000 + 10 * x_off, 5200000 + 10 * y_off, 10, 10),
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "nodata": -9999.0,
        }
        with rasterio.open(paths[key], "w", **profile) as dst:
            dst.write(arr, 1)
    return paths


def _peak_rss_mb() -> float:
    """Peak RSS in MB (``ru_maxrss`` is bytes on macOS, kB on Linux)."""
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / 1e6 if sys.platform == "darwin" else val / 1e3


def run_one(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run one configuration (inside a fresh process)."""
    # pylint: disable=import-outside-toplevel
    import rsgispy.imageregistration as imreg
    import rsgispy.imageregistration.shift as imreg_shift
    import rsgispy.imageregistration.tiepoints as imreg_tp

    small = make_pair(cfg["out_dir"], 64)
    out: Dict[str, Any] = dict(cfg)
    if cfg["task"] == "shift":
        # Warm-up (numba compilation), then the timed call.
        imreg_shift.find_image_offset(
            small["ref"], small["flt"], metric_type=cfg["metric"],
            x_search=4, y_search=4,
        )
        # Only pass pyramid_levels when used, so that older versions run too.
        pyr_kwargs = (
            {"pyramid_levels": cfg["levels"]} if cfg.get("levels", 0) > 0 else {}
        )
        rss_0 = _peak_rss_mb()
        t_0 = time.perf_counter()
        res = imreg_shift.find_image_offset(
            cfg["ref"], cfg["flt"], metric_type=cfg["metric"],
            x_search=cfg["search"], y_search=cfg["search"], return_details=True,
            **pyr_kwargs,
        )
        out["time"] = time.perf_counter() - t_0
        out["result"] = [res["x_offset_pxl"], res["y_offset_pxl"], res["metric_value"]]
    else:
        tp_kwargs = dict(
            method=imreg.TIE_METHOD_TEMPLATE_MATCH, metric_type=cfg["metric"],
            win_size=cfg["win_size"], search_area=cfg["tp_search"],
            pixel_gap=cfg["pixel_gap"], use_pbar=False,
        )
        imreg_tp.generate_tie_points(
            small["ref"], small["flt"], **{**tp_kwargs, "win_size": 16,
                                            "search_area": 4, "pixel_gap": 16},
        )
        rss_0 = _peak_rss_mb()
        t_0 = time.perf_counter()
        tie_df = imreg_tp.generate_tie_points(cfg["ref"], cfg["flt"], **tp_kwargs)
        out["time"] = time.perf_counter() - t_0
        out["result"] = [len(tie_df), float(tie_df["dx_pxl"].mean())]
    out["rss_peak_mb"] = _peak_rss_mb()
    out["rss_growth_mb"] = out["rss_peak_mb"] - rss_0
    return out


def _spawn(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run ``cfg`` in a new Python process and return its result."""
    env = dict(os.environ)
    if cfg["backend"] == "numpy":
        env["RSGISPY_DISABLE_NUMBA"] = "1"
    else:
        env.pop("RSGISPY_DISABLE_NUMBA", None)
    res = subprocess.run(
        [sys.executable, __file__, "--run-one", json.dumps(cfg)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(res.stdout.strip().splitlines()[-1])


def main(argv: List[str]) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--task", choices=["shift", "template"], default="shift")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 3000])
    parser.add_argument("--search", type=int, default=15,
                        help="x_search / y_search of find_image_offset.")
    parser.add_argument("--pyramid-levels", type=int, nargs="+", default=[0],
                        help="pyramid_levels of find_image_offset (0 = full search).")
    parser.add_argument("--win-size", type=int, default=64)
    parser.add_argument("--tp-search", type=int, default=15,
                        help="search_area of generate_tie_points.")
    parser.add_argument("--pixel-gap", type=int, default=200)
    parser.add_argument("--out-dir", default="imreg_bench")
    parser.add_argument("--backends", nargs="+", default=["numba", "numpy"],
                        choices=["numba", "numpy"])
    parser.add_argument("--metrics", nargs="+", default=["correlation"])
    parser.add_argument("--run-one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.run_one is not None:
        print(json.dumps(run_one(json.loads(args.run_one))))
        return

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    make_pair(out_dir, 64)
    rows = []
    levels_list = args.pyramid_levels if args.task == "shift" else [0]
    for size in args.sizes:
        paths = make_pair(out_dir, size)
        for metric in args.metrics:
            for backend in args.backends:
                for levels in levels_list:
                    cfg = {
                        "task": args.task, "size": size, "metric": metric,
                        "backend": backend, "search": args.search,
                        "levels": levels, "win_size": args.win_size,
                        "tp_search": args.tp_search, "pixel_gap": args.pixel_gap,
                        "out_dir": out_dir, **paths,
                    }
                    res = _spawn(cfg)
                    rows.append(res)
                    print(json.dumps(res), flush=True)

    print()
    if args.task == "shift":
        print(f"find_image_offset, search ±{args.search} pixels")
    else:
        print(f"generate_tie_points (template matching), win_size {args.win_size}, "
              f"search_area {args.tp_search}, pixel_gap {args.pixel_gap}")
    print()
    print("| Image | Metric | Backend | Levels | Time (s) | Peak RSS (MB) "
          "| RSS growth (MB) | Result |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for res in rows:
        result = ", ".join(f"{v:.4g}" for v in res["result"])
        print(
            f"| {res['size']}² | {res['metric']} | {res['backend']} "
            f"| {res['levels']} | {res['time']:.2f} | {res['rss_peak_mb']:.0f} "
            f"| {res['rss_growth_mb']:.0f} | {result} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
