"""
Command-line tool ``rsgispyinfo``: display information about the installed
``rsgispy`` library, Python runtime, geospatial C libraries, dependencies, and
optional capabilities.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import pkgutil
import platform
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyogrio
import pyproj
import rasterio

import rsgispy
from rsgispy._numba import NUMBA_INSTALLED, is_numba_available
from rsgispy.cli._common import add_json_arg, build_parser, format_table, run_cli
from rsgispy.tools.system import num_process_cores

__all__ = [
    "collect_py_info",
    "format_py_info",
    "build_pyinfo_parser",
    "main",
    "cli_main",
]

_CORE_PACKAGES: Tuple[str, ...] = (
    "affine",
    "geopandas",
    "matplotlib",
    "numpy",
    "pandas",
    "pymu-eval",
    "pyogrio",
    "pyproj",
    "rasterio",
    "shapely",
    "tabulate",
    "tqdm",
)

_OPTIONAL_EXTRAS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("numba", ("numba",)),
    ("classification", ("joblib", "optuna", "pyarrow", "scikit-learn", "scipy")),
    ("regression", ("joblib", "optuna", "pyarrow", "scikit-learn", "scipy")),
    ("xgboost", ("optuna", "scikit-learn", "xgboost")),
    ("lightgbm", ("lightgbm", "optuna", "scikit-learn")),
    ("catboost", ("catboost", "optuna", "scikit-learn")),
    ("changedetect", ("pyod",)),
    ("stats", ("scikit-gstat", "scikit-learn", "scipy")),
    ("vector", ("h3", "openpyxl", "pyarrow", "rtree", "xlsxwriter")),
    ("mapping", ("contextily", "owslib")),
    ("dataaccess", ("beautifulsoup4", "osmnx", "planet", "pycurl", "requests")),
    (
        "imaging",
        ("h5py", "imageio", "pillow", "pymupdf", "qrcode", "scikit-image"),
    ),
    ("unmixing", ("scipy",)),
    ("cloudmask", ("requests", "segmentation-models-pytorch", "torch")),
    ("torch", ("torch",)),
    ("jupyter", ("ipywidgets",)),
    ("modelling", ("SALib", "scikit-learn", "scipy", "shap")),
    ("chips", ("pyarrow", "pystac", "webdataset", "zarr")),
)

_IMPORT_NAME_OVERRIDES: Dict[str, str] = {
    "beautifulsoup4": "bs4",
    "pillow": "PIL",
    "pymu-eval": "pymu_eval",
    "scikit-gstat": "skgstat",
    "scikit-image": "skimage",
    "scikit-learn": "sklearn",
    "segmentation-models-pytorch": "segmentation_models_pytorch",
}


def _get_dist_version(dist_name: str) -> Optional[str]:
    """Return installed distribution version string, or ``None`` if missing."""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _import_name_for_dist(dist_name: str) -> str:
    """Resolve importable top-level module name from a distribution name."""
    if dist_name in _IMPORT_NAME_OVERRIDES:
        return _IMPORT_NAME_OVERRIDES[dist_name]
    return dist_name.replace("-", "_")


def _check_pkg_import(dist_name: str) -> Tuple[bool, Optional[str]]:
    """Attempt importing ``dist_name`` and return ``(ok, error_message)``."""
    mod_name = _import_name_for_dist(dist_name)
    try:
        importlib.import_module(mod_name)
        return True, None
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return False, f"{type(exc).__name__}: {exc}"


def _inspect_package(
    dist_name: str,
    *,
    check_imports: bool,
    import_cache: Dict[str, Tuple[bool, Optional[str]]],
) -> Dict[str, Any]:
    """Build metadata record for a core or optional dependency package."""
    ver = _get_dist_version(dist_name)
    record: Dict[str, Any] = {
        "package": dist_name,
        "installed": ver is not None,
        "version": ver,
    }
    if check_imports and ver is not None:
        if dist_name not in import_cache:
            import_cache[dist_name] = _check_pkg_import(dist_name)
        ok, err = import_cache[dist_name]
        record["importable"] = ok
        record["import_error"] = err
    return record


def _discover_subpackages() -> List[str]:
    """Return sorted public subpackage names under :mod:`rsgispy`."""
    pkg_dir = os.path.dirname(os.path.abspath(rsgispy.__file__))
    return sorted(
        info.name
        for info in pkgutil.iter_modules([pkg_dir])
        if info.ispkg and not info.name.startswith("_")
    )


def _discover_cli_tools() -> List[str]:
    """Return sorted extensionless CLI command names exposed by :mod:`rsgispy.cli`."""
    cli_pkg = importlib.import_module("rsgispy.cli")
    return sorted(f"rsgis{name}" for name in getattr(cli_pkg, "__all__", ()))


def _collect_drivers() -> Dict[str, List[str]]:
    """Collect sorted GDAL raster and OGR vector driver names."""
    with rasterio.Env():
        with rasterio.MemoryFile() as _mem:
            pass
    raster_drivers: List[str] = []
    try:
        from rasterio.drivers import raster_driver_extensions

        raster_drivers = sorted(
            {drv for drv in raster_driver_extensions().values()}
        )
    except Exception:  # pylint: disable=broad-exception-caught
        raster_drivers = []

    vector_drivers: List[str] = []
    try:
        vector_drivers = sorted(pyogrio.list_drivers().keys())
    except Exception:  # pylint: disable=broad-exception-caught
        vector_drivers = []

    return {"raster": raster_drivers, "vector": vector_drivers}


def collect_py_info(
    *,
    check_imports: bool = False,
    include_subpackages: bool = False,
    include_drivers: bool = False,
) -> Dict[str, Any]:
    """
    Collect structured information about ``rsgispy`` and its runtime environment.

    :param check_imports: If ``True``, attempt importing installed optional
                          dependencies and report any import errors.
    :param include_subpackages: If ``True``, include public subpackages and
                                CLI command names.
    :param include_drivers: If ``True``, include available raster and vector
                            GDAL/OGR driver names.
    :return: Dictionary containing library, runtime, geospatial C library,
             Numba, core dependency, and optional extra details.
    """
    pkg_dir = os.path.dirname(os.path.abspath(rsgispy.__file__))
    gdal_ver = getattr(rasterio, "__gdal_version__", None)
    proj_ver = getattr(rasterio, "__proj_version__", None) or getattr(
        pyproj, "proj_version_str", None
    )
    geos_ver = getattr(rasterio, "__geos_version__", None)

    numba_ver = _get_dist_version("numba")
    numba_avail = is_numba_available()
    numba_disabled = bool(NUMBA_INSTALLED and not numba_avail)

    import_cache: Dict[str, Tuple[bool, Optional[str]]] = {}
    core_deps = [
        _inspect_package(
            pkg, check_imports=check_imports, import_cache=import_cache
        )
        for pkg in _CORE_PACKAGES
    ]

    optional_extras: List[Dict[str, Any]] = []
    for extra_name, pkg_names in _OPTIONAL_EXTRAS:
        pkgs = [
            _inspect_package(
                pkg, check_imports=check_imports, import_cache=import_cache
            )
            for pkg in pkg_names
        ]
        all_installed = all(p["installed"] for p in pkgs)
        any_installed = any(p["installed"] for p in pkgs)
        if check_imports:
            all_importable = all(
                p["installed"] and p.get("importable", False) for p in pkgs
            )
            any_error = any(
                p["installed"] and not p.get("importable", True) for p in pkgs
            )
            if any_error:
                status = "import error"
            elif all_importable:
                status = "ready"
            elif any_installed:
                status = "partial"
            else:
                status = "missing"
        else:
            if all_installed:
                status = "installed"
            elif any_installed:
                status = "partial"
            else:
                status = "missing"

        optional_extras.append(
            {
                "extra": extra_name,
                "status": status,
                "packages": pkgs,
            }
        )

    info: Dict[str, Any] = {
        "rsgispy": {
            "version": rsgispy.__version__,
            "install_path": pkg_dir,
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "cpu_cores": num_process_cores(),
        },
        "geospatial_libs": {
            "gdal": gdal_ver,
            "proj": proj_ver,
            "geos": geos_ver,
        },
        "numba": {
            "installed": bool(NUMBA_INSTALLED),
            "available": bool(numba_avail),
            "version": numba_ver,
            "disabled_by_env": numba_disabled,
        },
        "core_dependencies": core_deps,
        "optional_extras": optional_extras,
    }

    if include_subpackages:
        info["subpackages"] = _discover_subpackages()
        info["cli_tools"] = _discover_cli_tools()

    if include_drivers:
        info["drivers"] = _collect_drivers()

    return info


def format_py_info(info: Dict[str, Any]) -> str:
    """
    Format a :func:`collect_py_info` dictionary into a readable terminal report.

    :param info: Dictionary returned by :func:`collect_py_info`.
    :return: Multi-line human-readable report string.
    """
    meta = info["rsgispy"]
    geo = info["geospatial_libs"]
    numba_info = info["numba"]

    if numba_info["available"]:
        ver_str = f" ({numba_info['version']})" if numba_info["version"] else ""
        numba_status = f"available{ver_str}"
    elif numba_info["disabled_by_env"]:
        ver_str = f" ({numba_info['version']})" if numba_info["version"] else ""
        numba_status = f"installed{ver_str}, disabled via RSGISPY_DISABLE_NUMBA"
    elif numba_info["installed"]:
        numba_status = "installed, import failed (pure-Python fallback active)"
    else:
        numba_status = "not installed (pure-Python fallback active)"

    lines: List[str] = [
        f"=== rsgispy {meta['version']} ===",
        f"Install Path       : {meta['install_path']}",
        (
            f"Python             : {meta['python_version']} "
            f"({meta['python_implementation']}) [{meta['python_executable']}]"
        ),
        f"Platform           : {meta['platform']}",
        f"CPU Cores          : {meta['cpu_cores']}",
        f"Numba JIT          : {numba_status}",
        (
            "GDAL / PROJ / GEOS : "
            f"{geo.get('gdal') or '-'} / {geo.get('proj') or '-'} / "
            f"{geo.get('geos') or '-'}"
        ),
        "",
        "Core Dependencies:",
    ]

    core_rows = [
        [
            dep["package"],
            dep["version"] if dep["installed"] else "missing",
        ]
        for dep in info["core_dependencies"]
    ]
    lines.append(format_table(["Package", "Version"], core_rows))
    lines.append("")
    lines.append("Optional Extras:")

    extra_rows: List[List[str]] = []
    import_errors: List[Tuple[str, str]] = []
    seen_errors = set()
    for extra in info["optional_extras"]:
        pkg_strs: List[str] = []
        for pkg in extra["packages"]:
            if not pkg["installed"]:
                pkg_strs.append(f"{pkg['package']} (missing)")
            elif pkg.get("importable") is False:
                pkg_strs.append(f"{pkg['package']} ({pkg['version']} [ERROR])")
                if pkg["package"] not in seen_errors:
                    seen_errors.add(pkg["package"])
                    import_errors.append(
                        (pkg["package"], pkg.get("import_error") or "unknown")
                    )
            else:
                pkg_strs.append(f"{pkg['package']} ({pkg['version']})")
        extra_rows.append(
            [extra["extra"], extra["status"], ", ".join(pkg_strs)]
        )
    lines.append(format_table(["Extra", "Status", "Packages"], extra_rows))

    if import_errors:
        lines.append("")
        lines.append("Import Errors:")
        lines.append(
            format_table(
                ["Package", "Error"],
                [[pkg, err] for pkg, err in import_errors],
            )
        )

    if "subpackages" in info:
        lines.append("")
        lines.append(
            f"Subpackages ({len(info['subpackages'])}): "
            + ", ".join(info["subpackages"])
        )
    if "cli_tools" in info:
        lines.append(
            f"CLI Tools ({len(info['cli_tools'])}): "
            + ", ".join(info["cli_tools"])
        )

    if "drivers" in info:
        raster_drvs = info["drivers"].get("raster", [])
        vector_drvs = info["drivers"].get("vector", [])
        lines.append("")
        lines.append(
            f"Raster Drivers ({len(raster_drvs)}): "
            + (", ".join(raster_drvs) if raster_drvs else "-")
        )
        lines.append(
            f"Vector Drivers ({len(vector_drvs)}): "
            + (", ".join(vector_drvs) if vector_drvs else "-")
        )

    return "\n".join(lines)


def build_pyinfo_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for ``rsgispyinfo``."""
    parser = build_parser(
        prog="rsgispyinfo",
        description=(
            "Display version, runtime environment, C library, and dependency "
            "information for the installed rsgispy library."
        ),
    )
    parser.add_argument(
        "--check-imports",
        action="store_true",
        default=False,
        help="Attempt importing installed optional packages and report any errors.",
    )
    parser.add_argument(
        "--subpackages",
        action="store_true",
        default=False,
        help="Include public rsgispy subpackages and CLI tools.",
    )
    parser.add_argument(
        "--drivers",
        action="store_true",
        default=False,
        help="Include available GDAL raster and OGR vector drivers.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Enable --check-imports, --subpackages, and --drivers.",
    )
    add_json_arg(parser, "Emit library information as JSON.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute ``rsgispyinfo`` and return an exit status code."""
    parser = build_pyinfo_parser()
    args = parser.parse_args(argv)

    check_imports = bool(args.check_imports or args.all)
    include_subpackages = bool(args.subpackages or args.all)
    include_drivers = bool(args.drivers or args.all)

    info = collect_py_info(
        check_imports=check_imports,
        include_subpackages=include_subpackages,
        include_drivers=include_drivers,
    )

    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_py_info(info))
    return 0


def cli_main() -> int:
    """Console script entry point for ``rsgispyinfo``."""
    return run_cli(main)


if __name__ == "__main__":
    sys.exit(cli_main())
