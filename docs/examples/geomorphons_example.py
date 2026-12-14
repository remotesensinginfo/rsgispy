"""
Worked example: geomorphons landform classification of a DEM with rsgispy.

This script is included step by step in the documentation page
``docs/elevation/geomorphons.rst`` and is run end-to-end by the test suite
(``tests/elevation/test_geomorphons_example.py``) on a small synthetic DEM,
so the documented code is always tested.

The figures in the documentation were made from the 10 m DEM of the
Aberystwyth area in the rsgispy tutorials
(https://github.com/remotesensinginfo/rsgispy-tutorials, ``data/dem_10m_osgb.tif``)
with::

    python geomorphons_example.py --dem rsgispy-tutorials/data/dem_10m_osgb.tif \\
        --out-dir geomorphons_out --sea-level 0 \\
        --zoom "Dyfi estuary" 259500 268500 290000 299000 \\
        --zoom Aberystwyth 256000 262000 278500 284500 \\
        --zoom "Devil's Bridge" 270000 278000 273000 281000
"""

import argparse
import os
from collections.abc import Sequence
from typing import Any


def run_example(
    dem_img: str,
    out_dir: str,
    search: int = 30,
    skip: int = 2,
    flat_thres: float = 1.0,
    sea_level: float | None = None,
    zoom_areas: dict[str, tuple[float, float, float, float]] | None = None,
    n_jobs: int | None = -1,
    make_maps: bool = True,
    use_pbar: bool = True,
) -> dict[str, Any]:
    """
    Run the worked example on ``dem_img`` (a DEM in a projected CRS, in
    metres). With ``sea_level``, cells at or below it are set to no data
    first. ``zoom_areas`` maps the names of the areas to map zoomed in to
    their ``(MinX, MaxX, MinY, MaxY)`` bounding boxes (Default = one box of a
    fifth of the DEM's width and height at its centre).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,import-outside-toplevel
    os.makedirs(out_dir, exist_ok=True)
    out: dict[str, Any] = {}

    # [step-1-mask-sea]
    import rsgispy
    from rsgispy.imagecalc.maths import BandDefn, band_maths

    if sea_level is not None:
        # Set the sea (and anything at or below sea level) to no data, so it
        # is not classified as one large flat.
        land_img = os.path.join(out_dir, "dem_land.tif")
        band_maths(
            land_img,
            f"dem <= {sea_level} ? -32768 : dem",
            [BandDefn("dem", dem_img, 1)],
            datatype=rsgispy.TYPE_32FLOAT,
            no_data_val=-32768,
            use_pbar=use_pbar,
        )
        dem_img = land_img
    # [end-step-1-mask-sea]

    # [step-2-geomorphons]
    from rsgispy.elevation.geomorphons import geomorphons

    geom_img = os.path.join(out_dir, "geomorphons.tif")
    geomorphons(
        dem_img,
        geom_img,
        search=search,  # outer radius: 30 cells = 300 m on a 10 m DEM
        skip=skip,  # ignore the nearest 2 cells (small bumps, DEM noise)
        flat_thres=flat_thres,  # degrees
        n_jobs=n_jobs,  # -1: process the blocks on all CPU cores
        use_pbar=use_pbar,
    )
    # [end-step-2-geomorphons]
    out["geom_img"] = geom_img

    # [step-3-class-areas]
    import numpy as np
    import rasterio

    from rsgispy.elevation.geomorphons import GEOMORPHON_CLASS_NAMES

    with rasterio.open(geom_img) as src:
        cls_arr = src.read(1)
        pxl_area = abs(src.res[0] * src.res[1])
    n_valid = np.count_nonzero(cls_arr)
    class_areas = {}
    for cls_val, cls_name in GEOMORPHON_CLASS_NAMES.items():
        n_pxls = int(np.count_nonzero(cls_arr == cls_val))
        class_areas[cls_name] = n_pxls * pxl_area / 1e6  # km2
        print(
            f"{cls_val:>2} {cls_name:<10} {class_areas[cls_name]:8.2f} km2 "
            f"({100.0 * n_pxls / n_valid:4.1f}%)"
        )
    # [end-step-3-class-areas]
    out["class_areas"] = class_areas

    if not make_maps:
        return out

    # [step-4-map-function]
    import re

    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from rsgispy.mapping.raster import (
        add_hillshade,
        create_shaded_cmap_img_map,
        create_thematic_raster_map,
    )

    def map_dem_and_geomorphons(out_png, title, bbox=None, boxes=None):
        """
        Map the shaded DEM (left) and the geomorphons over a hillshade
        (right) for ``bbox`` (Default = the whole DEM). ``boxes`` maps the
        names of areas to outline to their bounding boxes.
        """
        fig, (ax_dem, ax_geom) = plt.subplots(1, 2, figsize=(14, 7.5))
        dem_artist = create_shaded_cmap_img_map(
            ax_dem,
            dem_img,
            dem_img=dem_img,
            bbox=bbox,
            cmap_name="terrain",
            show_colour_bar=False,
            title_str=f"{title}: DEM",
        )
        # A horizontal colour bar under the DEM (as the class legend is under
        # the geomorphons), so nothing sits between the two maps.
        fig.colorbar(
            dem_artist,
            ax=ax_dem,
            orientation="horizontal",
            location="bottom",
            fraction=0.05,
            pad=0.04,
            label="Elevation (m)",
        )
        create_thematic_raster_map(
            ax_geom,
            geom_img,
            bbox=bbox,
            title_str=f"{title}: geomorphons",
            show_map_axis=False,
            show_north_arrow=True,
            show_legend=True,
            legend_position="bottom",
            legend_ncols=5,
        )
        add_hillshade(ax_geom, dem_img=dem_img, bbox=bbox, alpha=0.3)
        for name, (min_x, max_x, min_y, max_y) in (boxes or {}).items():
            for ax in (ax_dem, ax_geom):
                ax.add_patch(
                    Rectangle(
                        (min_x, min_y),
                        max_x - min_x,
                        max_y - min_y,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.5,
                        zorder=5,
                    )
                )
                # The label goes inside the box's top-left corner.
                ax.text(
                    min_x + 0.02 * (max_x - min_x),
                    max_y - 0.02 * (max_y - min_y),
                    name,
                    va="top",
                    fontsize=9,
                    fontweight="bold",
                    zorder=5,
                    bbox={"facecolor": "white", "alpha": 0.7, "pad": 1.5},
                )
        fig.savefig(out_png, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return out_png

    # [end-step-4-map-function]

    if not zoom_areas:
        with rasterio.open(dem_img) as src:
            bnds = src.bounds
        cx = (bnds.left + bnds.right) / 2.0
        cy = (bnds.bottom + bnds.top) / 2.0
        hw = (bnds.right - bnds.left) / 10.0
        hh = (bnds.top - bnds.bottom) / 10.0
        zoom_areas = {"Centre": (cx - hw, cx + hw, cy - hh, cy + hh)}

    # [step-5-maps]
    out["overview_png"] = map_dem_and_geomorphons(
        os.path.join(out_dir, "geomorphons_overview.png"),
        "Overview",
        boxes=zoom_areas,
    )
    out["zoom_pngs"] = {}
    for name, bbox in zoom_areas.items():
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "")).strip("_")
        out["zoom_pngs"][name] = map_dem_and_geomorphons(
            os.path.join(out_dir, f"geomorphons_zoom_{slug}.png"), name, bbox=bbox
        )
    # [end-step-5-maps]
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Command line interface for the worked example."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--dem", required=True, help="Input DEM (projected, metres)")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--search", type=int, default=30, help="Outer radius (cells)")
    parser.add_argument("--skip", type=int, default=2, help="Inner radius (cells)")
    parser.add_argument(
        "--flat-thres", type=float, default=1.0, help="Flatness threshold (degrees)"
    )
    parser.add_argument(
        "--sea-level",
        type=float,
        default=None,
        help="Set cells at or below this elevation to no data",
    )
    parser.add_argument(
        "--zoom",
        nargs=5,
        action="append",
        default=None,
        metavar=("NAME", "MINX", "MAXX", "MINY", "MAXY"),
        help="A named area to map zoomed in (repeat for more areas)",
    )
    args = parser.parse_args(argv)
    run_example(
        args.dem,
        args.out_dir,
        search=args.search,
        skip=args.skip,
        flat_thres=args.flat_thres,
        sea_level=args.sea_level,
        zoom_areas={z[0]: tuple(float(v) for v in z[1:]) for z in args.zoom or []},
    )


if __name__ == "__main__":
    main()
