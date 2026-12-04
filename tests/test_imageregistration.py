"""
Unit tests for rsgispy.imageregistration.
"""

import importlib.util
import math
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import Point

import rsgispy
import rsgispy.imageregistration as imreg
import rsgispy.imageregistration.shift as imreg_shift
import rsgispy.imageregistration.tiepoints as imreg_tp
import rsgispy.imageregistration.warping as imreg_warp
from rsgispy.imageregistration._helpers import read_tie_points_file

from conftest import write_raster


def _make_textured_array(height: int = 128, width: int = 128, seed: int = 123) -> np.ndarray:
    """Create a smooth multi-scale textured array suitable for image matching."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    pattern = (
        40.0 * np.sin(xx / 6.5) * np.cos(yy / 7.5)
        + 25.0 * np.sin((xx + yy) / 4.2)
        + 15.0 * np.cos((xx - 1.5 * yy) / 3.1)
    )
    noise = rng.normal(0.0, 2.5, (height, width))
    return (120.0 + pattern + noise).astype(np.float32)


def _write_raster(
    path: str,
    arr: np.ndarray,
    origin_x: float = 500000.0,
    origin_y: float = 5200000.0,
    res: float = 10.0,
    crs: str = "EPSG:32630",
    nodata: float = -9999.0,
) -> str:
    """Write a 2D or 3D NumPy array as a GeoTIFF."""
    return write_raster(
        path, arr, nodata=nodata, crs=crs, origin=(origin_x, origin_y), pixel_size=res
    )


def test_find_image_offset_and_apply_offset(tmp_path):
    """Test whole-image offset estimation across metrics and apply_offset_to_image."""
    arr = _make_textured_array(128, 128, seed=7)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    # Shift floating image origin +20m east, -30m south -> needs (-20m, +30m) = (-2px, +3px)
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0, res=10.0)

    for metric in (
        rsgispy.METRIC_CORRELATION,
        rsgispy.METRIC_EUCLIDEAN,
        rsgispy.METRIC_MANHATTAN,
        rsgispy.METRIC_SQDIFF,
        rsgispy.METRIC_MUTUAL_INFO,
        rsgispy.METRIC_NORM_MUTUAL_INFO,
        rsgispy.METRIC_PHASE_CORR,
    ):
        res = imreg_shift.find_image_offset(
            ref_img,
            flt_img,
            ref_img_bands=[1],
            flt_img_bands=[1],
            metric_type=metric,
            x_search=5,
            y_search=5,
            sub_pxl_res=4,
            return_details=True,
        )
        assert res["x_offset_pxl"] == pytest.approx(-2.0, abs=0.25)
        assert res["y_offset_pxl"] == pytest.approx(3.0, abs=0.25)
        assert res["x_offset_map"] == pytest.approx(-20.0, abs=2.5)
        assert res["y_offset_map"] == pytest.approx(30.0, abs=2.5)

    # Default tuple return in pixel units
    x_px, y_px = imreg_shift.find_image_offset(
        ref_img,
        flt_img,
        ref_img_bands=[1],
        flt_img_bands=[1],
        metric_type=rsgispy.METRIC_CORRELATION,
        x_search=5,
        y_search=5,
        sub_pxl_res=4,
    )
    assert x_px == pytest.approx(-2.0, abs=0.25)
    assert y_px == pytest.approx(3.0, abs=0.25)

    # Non-linear intensity relationship: Mutual Information still finds true shift
    flt_nl = str(tmp_path / "flt_nonlinear.tif")
    nl_arr = (0.02 * (arr.astype(np.float64) - 120.0) ** 2 + 50.0).astype(np.float32)
    _write_raster(flt_nl, nl_arr, origin_x=500020.0, origin_y=5199970.0, res=10.0)
    x_mi, y_mi = imreg_shift.find_image_offset(
        ref_img,
        flt_nl,
        ref_img_bands=[1],
        flt_img_bands=[1],
        metric_type="mutual_info",
        x_search=5,
        y_search=5,
        sub_pxl_res=4,
    )
    assert x_mi == pytest.approx(-2.0, abs=0.25)
    assert y_mi == pytest.approx(3.0, abs=0.25)

    # Map-unit offset via find_image_offset & apply_offset_to_image
    dx_m, dy_m = imreg_shift.find_image_offset(
        ref_img,
        flt_img,
        metric_type="correlation",
        x_search=5,
        y_search=5,
        out_map_units=True,
    )
    fixed_img = str(tmp_path / "fixed.tif")
    imreg_shift.apply_offset_to_image(
        flt_img,
        fixed_img,
        gdalformat="GTIFF",
        datatype=rsgispy.TYPE_32FLOAT,
        x_offset=dx_m,
        y_offset=dy_m,
        calc_stats=False,
    )
    with rasterio.open(ref_img) as r_src, rasterio.open(fixed_img) as f_src:
        assert f_src.transform.c == pytest.approx(r_src.transform.c, abs=1.0)
        assert f_src.transform.f == pytest.approx(r_src.transform.f, abs=1.0)
        assert np.allclose(f_src.read(1), r_src.read(1))

    # Pixel-unit offset in apply_offset_to_image
    fixed_px = str(tmp_path / "fixed_px.tif")
    imreg_shift.apply_offset_to_image(
        flt_img,
        fixed_px,
        x_offset=-2.0,
        y_offset=3.0,
        in_pxl_units=True,
        calc_stats=False,
    )
    with rasterio.open(ref_img) as r_src, rasterio.open(fixed_px) as f_src:
        assert f_src.transform == r_src.transform


def test_subpixel_phase_correlation_shift(tmp_path):
    """Test sub-pixel shift estimation using FFT phase cross-correlation."""
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)

    # Analytic multi-frequency signal evaluated on sub-pixel shifted grid
    def _eval(gx, gy):
        return (
            100.0
            + 30.0 * np.sin(gx / 5.5) * np.cos(gy / 6.5)
            + 20.0 * np.cos((gx + 0.7 * gy) / 4.3)
        ).astype(np.float32)

    ref_arr = _eval(xx, yy)
    # Evaluate floating image shifted by (+1.5 px in col, -2.25 px in row)
    flt_arr = _eval(xx - 1.5, yy + 2.25)

    ref_img = str(tmp_path / "ref_sub.tif")
    flt_img = str(tmp_path / "flt_sub.tif")
    _write_raster(ref_img, ref_arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    _write_raster(flt_img, flt_arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)

    res = imreg_shift.find_image_offset(
        ref_img,
        flt_img,
        metric_type=rsgispy.METRIC_PHASE_CORR,
        sub_pxl_res=8,
        return_details=True,
    )
    # Feature in flt moved +1.5 cols, -2.25 rows -> header shift is -1.5 px X, -2.25 px Y
    assert res["x_offset_pxl"] == pytest.approx(-1.5, abs=0.25)
    assert res["y_offset_pxl"] == pytest.approx(-2.25, abs=0.25)


def test_generate_tie_points_and_formats(tmp_path):
    """Test phase-correlation & template-matching tie points and I/O formats."""
    arr = _make_textured_array(160, 160, seed=11)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    _write_raster(flt_img, arr, origin_x=500030.0, origin_y=5199980.0, res=10.0)

    # Phase correlation in memory
    tp_pcc = imreg_tp.generate_tie_points(
        ref_img,
        flt_img,
        method=imreg.TIE_METHOD_PHASE_CORR,
        pixel_gap=32,
        win_size=48,
        search_area=8,
        sub_pxl_res=4,
        use_pbar=False,
    )
    assert isinstance(tp_pcc, pd.DataFrame)
    assert len(tp_pcc) >= 4
    assert tp_pcc["dx_map"].median() == pytest.approx(-30.0, abs=2.5)
    assert tp_pcc["dy_map"].median() == pytest.approx(20.0, abs=2.5)

    # Template matching via basic_registration -> RSGIS_IMG2MAP file
    rsgis_txt = str(tmp_path / "tp_rsgis.txt")
    ret = imreg_tp.basic_registration(
        ref_img,
        flt_img,
        rsgis_txt,
        pixel_gap=32,
        threshold=0.5,
        win_size=32,
        search_area=6,
        sd_ref_thres=1.0,
        sd_flt_thres=1.0,
        sub_pxl_res=4,
        metric_type=rsgispy.METRIC_CORRELATION,
        output_type=imreg.TYPE_RSGIS_IMG2MAP,
        use_pbar=False,
    )
    assert ret is None
    df_read = read_tie_points_file(rsgis_txt)
    assert len(df_read) >= 4
    assert {"ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y"}.issubset(df_read.columns)

    # Warp using RSGIS_IMG2MAP text file (tests derivation of flt_x/flt_y)
    shift_from_txt = str(tmp_path / "shift_from_txt.tif")
    shift_info = imreg_warp.warp_with_tie_points(
        ref_img,
        flt_img,
        shift_from_txt,
        rsgis_txt,
        transform_type=imreg.TRANSFORM_SHIFT,
        match_ref_grid=True,
        calc_stats=True,
    )
    assert shift_info["transform_type"] == imreg.TRANSFORM_SHIFT
    assert shift_info["x_offset_map"] == pytest.approx(-30.0, abs=2.5)
    assert shift_info["y_offset_map"] == pytest.approx(20.0, abs=2.5)

    # Test CSV and Parquet tie-point outputs
    csv_out = str(tmp_path / "tp.csv")
    imreg_tp.generate_tie_points(
        ref_img,
        flt_img,
        out_gcp_file=csv_out,
        method=imreg.TIE_METHOD_PHASE_CORR,
        pixel_gap=40,
        win_size=48,
        search_area=8,
        use_pbar=False,
    )
    assert len(read_tie_points_file(csv_out)) >= 4

    if importlib.util.find_spec("pyarrow") is not None:
        pq_out = str(tmp_path / "tp.parquet")
        imreg_tp.generate_tie_points(
            ref_img,
            flt_img,
            out_gcp_file=pq_out,
            method=imreg.TIE_METHOD_PHASE_CORR,
            pixel_gap=40,
            win_size=48,
            search_area=8,
            use_pbar=False,
        )
        assert len(read_tie_points_file(pq_out)) >= 4


def test_filter_tie_points_outliers():
    """Test RANSAC and residual/MAD outlier filtering on affine & poly2 models."""
    rng = np.random.default_rng(99)
    fx = rng.uniform(500000.0, 501000.0, 30)
    fy = rng.uniform(5199000.0, 5200000.0, 30)
    # True affine mapping with slight rotation + scale + translation
    u = fx - 500500.0
    v = fy - 5199500.0
    rx = 500500.0 + 1.002 * u - 0.015 * v - 15.0
    ry = 5199500.0 + 0.015 * u + 0.998 * v + 22.0

    # Inject 5 gross outliers
    rx_noisy = rx.copy()
    ry_noisy = ry.copy()
    outlier_idx = [2, 7, 13, 19, 25]
    rx_noisy[outlier_idx] += np.array([150.0, -220.0, 80.0, -140.0, 300.0])
    ry_noisy[outlier_idx] += np.array([-180.0, 90.0, 210.0, -95.0, -250.0])

    tie_df = pd.DataFrame(
        {
            "ref_x": rx_noisy,
            "ref_y": ry_noisy,
            "flt_x": fx,
            "flt_y": fy,
            "flt_pxl_x": (fx - 500000.0) / 10.0,
            "flt_pxl_y": (5200000.0 - fy) / 10.0,
            "ref_pxl_x": (rx_noisy - 500000.0) / 10.0,
            "ref_pxl_y": (5200000.0 - ry_noisy) / 10.0,
        }
    )

    inliers_ransac, diag_ransac = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=imreg.OUTLIER_METHOD_RANSAC,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.0,
        rnd_seed=42,
        return_model=True,
    )
    assert diag_ransac["n_inliers"] == 25
    assert diag_ransac["n_outliers"] == 5
    assert diag_ransac["rmse"] < 1e-6
    assert "residual" in inliers_ransac.columns

    inliers_res, diag_res = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=imreg.OUTLIER_METHOD_RESIDUAL,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.0,
        return_model=True,
    )
    assert diag_res["n_inliers"] == 25
    assert len(inliers_res) == 25

    inliers_mad, diag_mad = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=imreg.OUTLIER_METHOD_MAD,
        model=imreg.TRANSFORM_POLY2,
        residual_thres=1.0,
        return_model=True,
    )
    assert diag_mad["n_inliers"] == 25
    assert len(inliers_mad) == 25


def test_gcp_embedding_and_coregister_images(tmp_path):
    """Test gcp_to_gdal, vector GCPs, warp_with_gcps, and coregister_images."""
    arr = _make_textured_array(140, 140, seed=55)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    # Floating image shifted by +20m X, -30m Y
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0, res=10.0)

    # 1. End-to-end co-registration with phase correlation + RANSAC + affine warp
    coreg_out = str(tmp_path / "coreg_affine.tif")
    gcp_out = str(tmp_path / "coreg_gcps.csv")
    summary = imreg_warp.coregister_images(
        in_ref_img=ref_img,
        in_float_img=flt_img,
        output_img=coreg_out,
        tie_method=imreg.TIE_METHOD_PHASE_CORR,
        outlier_method=imreg.OUTLIER_METHOD_RANSAC,
        transform_type=imreg.TRANSFORM_AFFINE,
        pixel_gap=30,
        win_size=40,
        search_area=8,
        residual_thres=2.0,
        out_gcp_file=gcp_out,
        rnd_seed=0,
        use_pbar=False,
    )
    assert summary["n_inliers"] >= 4
    assert summary["rmse"] < 2.0

    with rasterio.open(ref_img) as r_src, rasterio.open(coreg_out) as c_src:
        assert c_src.width == r_src.width
        assert c_src.height == r_src.height
        assert c_src.transform == r_src.transform
        r_arr = r_src.read(1)[10:-10, 10:-10]
        c_arr = c_src.read(1)[10:-10, 10:-10]
        mask = np.isfinite(r_arr) & np.isfinite(c_arr) & (c_arr != -9999.0)
        corr = float(np.corrcoef(r_arr[mask], c_arr[mask])[0, 1])
        assert corr > 0.99

    # 2. Vector GCP embedding + warp_with_gcps
    pts_gdf = gpd.GeoDataFrame(
        {
            "x_match": [500000.0, 501400.0, 500000.0, 501400.0],
            "y_match": [5200000.0, 5200000.0, 5198600.0, 5198600.0],
        },
        geometry=[
            Point(500020.0, 5199970.0),
            Point(501420.0, 5199970.0),
            Point(500020.0, 5198570.0),
            Point(501420.0, 5198570.0),
        ],
        crs="EPSG:32630",
    )
    vec_gcps_img = str(tmp_path / "flt_vec_gcps.tif")
    imreg_warp.add_vec_pts_as_gcps_to_img(
        flt_img, vec_gcps_img, pts_gdf, gcp_x_col="x_match", gcp_y_col="y_match"
    )
    warped_vec = str(tmp_path / "warped_vec.tif")
    imreg_warp.warp_with_gcps(
        ref_img,
        vec_gcps_img,
        warped_vec,
        interp_method=rsgispy.INTERP_NEAREST_NEIGHBOUR,
        poly_order=1,
        calc_stats=True,
    )
    with rasterio.open(ref_img) as r_src, rasterio.open(warped_vec) as w_src:
        r_sub = r_src.read(1)[5:-5, 5:-5]
        w_sub = w_src.read(1)[5:-5, 5:-5]
        assert np.allclose(r_sub, w_sub, atol=1e-4)

    # 3. Shift-mode warp_with_tie_points (header-only & calc_stats=True)
    shift_hdr = str(tmp_path / "shift_hdr.tif")
    shift_info = imreg_warp.warp_with_tie_points(
        ref_img,
        flt_img,
        shift_hdr,
        gcp_out,
        transform_type=imreg.TRANSFORM_SHIFT,
        match_ref_grid=False,
        calc_stats=True,
    )
    assert shift_info["transform_type"] == imreg.TRANSFORM_SHIFT
    with rasterio.open(ref_img) as r_src, rasterio.open(shift_hdr) as s_src:
        assert s_src.transform.c == pytest.approx(r_src.transform.c, abs=1.0)
        assert s_src.transform.f == pytest.approx(r_src.transform.f, abs=1.0)

    # 4. Similarity-mode warp_with_tie_points
    sim_out = str(tmp_path / "sim_warped.tif")
    sim_info = imreg_warp.warp_with_tie_points(
        ref_img,
        flt_img,
        sim_out,
        gcp_out,
        transform_type=imreg.TRANSFORM_SIMILARITY,
        calc_stats=False,
    )
    assert sim_info["transform_type"] == imreg.TRANSFORM_SIMILARITY

    # 5. TPS warp_with_tie_points
    tps_out = str(tmp_path / "tps_warped.tif")
    tps_info = imreg_warp.warp_with_tie_points(
        ref_img,
        flt_img,
        tps_out,
        gcp_out,
        transform_type=imreg.TRANSFORM_TPS,
        calc_stats=False,
    )
    assert tps_info["transform_type"] == imreg.TRANSFORM_TPS
    with rasterio.open(ref_img) as r_src, rasterio.open(tps_out) as t_src:
        assert t_src.width == r_src.width
        assert t_src.height == r_src.height


def test_imageregistration_errors(tmp_path):
    """Test error handling for non-overlapping rasters and invalid arguments."""
    arr = _make_textured_array(32, 32, seed=1)
    r1 = str(tmp_path / "r1.tif")
    r2 = str(tmp_path / "r2.tif")
    _write_raster(r1, arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    _write_raster(r2, arr, origin_x=600000.0, origin_y=5200000.0, res=10.0)

    with pytest.raises(rsgispy.RSGISPyException):
        imreg_shift.find_image_offset(r1, r2)
    with pytest.raises(rsgispy.RSGISPyException):
        imreg_shift.find_image_offset(r1, r1, metric_type="unknown_metric")
    with pytest.raises(rsgispy.RSGISPyException):
        imreg_warp.warp_with_gcps(r1, r1, str(tmp_path / "out.tif"))


# ---------------------------------------------------------------------------
# Tie-point text files: RSGISLib / ENVI interoperability
# ---------------------------------------------------------------------------

# Lines from RSGISLib's python_tests/data/imageregistration/reg_gcps.txt.
_RSGISLIB_IMG2MAP_TXT = (
    "# RSGISLib Image to Map GCP File\n"
    "# Reference Map (E,N), Floating Image (x,y), Metric Value\n"
    "#\n"
    "257964.685481742461,282414.327403539442,38.000000000000,43.000000000000,"
    "1.000000000000\n"
    "258464.685481742461,282414.327403539442,88.000000000000,43.000000000000,"
    "1.000000000000\n"
    "257964.685481742461,281914.327403539442,38.000000000000,93.000000000000,"
    "1.000000000000\n"
    "# End Of File\n"
)


def _write_rsgislib_gcp_file(path, tie_df, fmt, flt_transform):
    """
    Write tie points the way RSGISLib's exporters do
    (``RSGISImageRegistration.cpp``): image coordinates are 1-based (GDAL
    pixel/line + 1) and the map-offsets file holds floating-image pixel shifts.
    """
    lines = []
    if fmt == "img2map":
        lines += [
            "# RSGISLib Image to Map GCP File",
            "# Reference Map (E,N), Floating Image (x,y), Metric Value",
            "#",
        ]
        for _, row in tie_df.iterrows():
            lines.append(
                f"{row['ref_x']:.12f},{row['ref_y']:.12f},"
                f"{row['flt_pxl_x'] + 1:.12f},{row['flt_pxl_y'] + 1:.12f},"
                f"{row['metric']:.12f}"
            )
        lines.append("# End Of File")
    elif fmt == "mapoffs":
        lines += [
            "# RSGISLib Map offsets GCP File",
            "# Eastings, Northings, Offset to correct location for floating image "
            "(E,N), Metric Value",
            "#",
        ]
        for _, row in tie_df.iterrows():
            px, py = ~flt_transform @ (row["ref_x"], row["ref_y"])
            lines.append(
                f"{row['ref_x']:.12f},{row['ref_y']:.12f},"
                f"{px - row['flt_pxl_x']:.12f},{py - row['flt_pxl_y']:.12f},"
                f"{row['metric']:.12f}"
            )
        lines.append("# End Of File")
    elif fmt == "envi_img2map":
        lines += [
            "; ENVI Image to Map GCP File",
            "; projection info = ... ",
            "; warp file: ... ",
            "; Map (x,y), Image (x,y)",
            ";",
        ]
        for _, row in tie_df.iterrows():
            lines.append(
                f"\t{row['ref_x']:.12f}\t{row['ref_y']:.12f}"
                f"\t{row['flt_pxl_x'] + 1:.12f}\t{row['flt_pxl_y'] + 1:.12f}"
            )
    elif fmt == "envi_img2img":
        lines += [
            "; ENVI Image to Image GCP File",
            "; base file: ... ",
            "; warp file: ... ",
            "; Base Image (x,y), Warp Image (x,y)",
            ";",
        ]
        for _, row in tie_df.iterrows():
            lines.append(
                f"\t{row['ref_pxl_x'] + 1:.12f}\t{row['ref_pxl_y'] + 1:.12f}"
                f"\t{row['flt_pxl_x'] + 1:.12f}\t{row['flt_pxl_y'] + 1:.12f}"
            )
    else:
        raise ValueError(fmt)
    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    return path


def _synthetic_tie_df(n_pts=6):
    """Tie-point table with every column generate_tie_points writes."""
    rng = np.random.default_rng(3)
    ref_pxl_x = rng.uniform(10.0, 90.0, n_pts)
    ref_pxl_y = rng.uniform(10.0, 90.0, n_pts)
    ref_x = 500000.0 + 10.0 * ref_pxl_x
    ref_y = 5200000.0 - 10.0 * ref_pxl_y
    flt_x = ref_x + 30.0
    flt_y = ref_y - 20.0
    return pd.DataFrame(
        {
            "ref_x": ref_x,
            "ref_y": ref_y,
            "flt_x": flt_x,
            "flt_y": flt_y,
            "ref_pxl_x": ref_pxl_x,
            "ref_pxl_y": ref_pxl_y,
            "flt_pxl_x": (flt_x - 500030.0) / 10.0,
            "flt_pxl_y": (5199980.0 - flt_y) / 10.0,
            "dx_map": ref_x - flt_x,
            "dy_map": ref_y - flt_y,
            "dx_pxl": (ref_x - flt_x) / 10.0,
            "dy_pxl": (ref_y - flt_y) / 10.0,
            "metric": rng.uniform(0.5, 1.0, n_pts),
        }
    )


def test_read_rsgislib_img2map_file_is_one_based(tmp_path):
    """RSGISLib image-to-map files hold 1-based image coordinates."""
    gcp_file = tmp_path / "reg_gcps.txt"
    gcp_file.write_text(_RSGISLIB_IMG2MAP_TXT, encoding="utf-8")
    df = read_tie_points_file(str(gcp_file))
    assert list(df.columns) == ["ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y", "metric"]
    # RSGISLib's gcp_to_gdal (RSGISAddGCPsGDAL) uses imgX - 1 as the GDAL pixel.
    np.testing.assert_allclose(df["flt_pxl_x"], [37.0, 87.0, 37.0])
    np.testing.assert_allclose(df["flt_pxl_y"], [42.0, 42.0, 92.0])
    np.testing.assert_allclose(df["ref_x"], [257964.685481742461, 258464.685481742461,
                                            257964.685481742461])
    np.testing.assert_allclose(df["metric"], 1.0)


def test_read_rsgislib_mapoffs_file_keeps_pixel_shifts(tmp_path):
    """RSGISLib map-offset files hold floating-image pixel shifts, not pixels."""
    tie_df = _synthetic_tie_df()
    flt_transform = rasterio.transform.from_origin(500030.0, 5199980.0, 10.0, 10.0)
    gcp_file = _write_rsgislib_gcp_file(
        str(tmp_path / "mapoffs.txt"), tie_df, "mapoffs", flt_transform
    )
    df = read_tie_points_file(gcp_file)
    assert list(df.columns) == ["ref_x", "ref_y", "shift_pxl_x", "shift_pxl_y", "metric"]
    assert "flt_pxl_x" not in df.columns
    np.testing.assert_allclose(df["ref_x"], tie_df["ref_x"])
    # Floating pixel = floating pixel of (E, N) - shift.
    px, py = ~flt_transform @ (tie_df["ref_x"].to_numpy(), tie_df["ref_y"].to_numpy())
    np.testing.assert_allclose(px - df["shift_pxl_x"], tie_df["flt_pxl_x"], atol=1e-9)
    np.testing.assert_allclose(py - df["shift_pxl_y"], tie_df["flt_pxl_y"], atol=1e-9)


@pytest.mark.parametrize("fmt", ["envi_img2map", "envi_img2img"])
def test_read_envi_gcp_files_are_one_based(tmp_path, fmt):
    """ENVI (and RSGISLib's ENVI) GCP files hold 1-based image coordinates."""
    tie_df = _synthetic_tie_df()
    flt_transform = rasterio.transform.from_origin(500030.0, 5199980.0, 10.0, 10.0)
    gcp_file = _write_rsgislib_gcp_file(
        str(tmp_path / f"{fmt}.pts"), tie_df, fmt, flt_transform
    )
    df = read_tie_points_file(gcp_file)
    np.testing.assert_allclose(df["flt_pxl_x"], tie_df["flt_pxl_x"], atol=1e-9)
    np.testing.assert_allclose(df["flt_pxl_y"], tie_df["flt_pxl_y"], atol=1e-9)
    if fmt == "envi_img2img":
        np.testing.assert_allclose(df["ref_pxl_x"], tie_df["ref_pxl_x"], atol=1e-9)
        np.testing.assert_allclose(df["ref_pxl_y"], tie_df["ref_pxl_y"], atol=1e-9)
    else:
        np.testing.assert_allclose(df["ref_x"], tie_df["ref_x"])


@pytest.mark.parametrize(
    "output_type",
    [
        imreg.TYPE_ENVI_IMG2IMG,
        imreg.TYPE_ENVI_IMG2MAP,
        imreg.TYPE_RSGIS_IMG2MAP,
        imreg.TYPE_RSGIS_MAPOFFS,
    ],
)
def test_tie_point_text_round_trip(tmp_path, output_type):
    """Every text format rsgispy writes reads back with the same coordinates."""
    from rsgispy.imageregistration._helpers import write_tie_points_file

    tie_df = _synthetic_tie_df()
    out_file = str(tmp_path / f"tp_{output_type}.txt")
    write_tie_points_file(tie_df, out_file, output_type=output_type)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = read_tie_points_file(out_file)
    if output_type == imreg.TYPE_ENVI_IMG2IMG:
        cols = ["ref_pxl_x", "ref_pxl_y", "flt_pxl_x", "flt_pxl_y"]
    elif output_type == imreg.TYPE_RSGIS_MAPOFFS:
        cols = ["ref_x", "ref_y", "dx_map", "dy_map", "flt_x", "flt_y", "metric"]
    elif output_type == imreg.TYPE_ENVI_IMG2MAP:
        cols = ["ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y"]
    else:
        cols = ["ref_x", "ref_y", "flt_pxl_x", "flt_pxl_y", "metric"]
    for col in cols:
        np.testing.assert_allclose(df[col], tie_df[col], atol=2e-6)


def test_read_tie_points_header_warnings_and_errors(tmp_path):
    """Header-less files read as image-to-map; unknown headers warn; bad rows raise."""
    rows = "500000.0 5200000.0 10.5 20.5 0.9\n500100.0 5199900.0 20.5 30.5 0.8\n"
    plain = tmp_path / "plain.txt"
    plain.write_text(rows, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = read_tie_points_file(str(plain))
    np.testing.assert_allclose(df["flt_pxl_x"], [10.5, 20.5])

    unknown = tmp_path / "unknown.txt"
    unknown.write_text("# my own GCP list\n" + rows, encoding="utf-8")
    with pytest.warns(UserWarning, match="header"):
        df = read_tie_points_file(str(unknown))
    np.testing.assert_allclose(df["flt_pxl_x"], [10.5, 20.5])

    bad = tmp_path / "bad.txt"
    bad.write_text("#RSGIS_IMG2MAP\n" + rows + "500200.0 abc 1.0 2.0\n", encoding="utf-8")
    with pytest.raises(rsgispy.RSGISPyException, match="line 4"):
        read_tie_points_file(str(bad))


# ---------------------------------------------------------------------------
# GCPs from every tie-point layout (gcp_to_gdal / warp_with_tie_points)
# ---------------------------------------------------------------------------

_GCP_FILE_FORMATS = [
    ("rsgispy", imreg.TYPE_RSGIS_IMG2MAP),
    ("rsgispy", imreg.TYPE_RSGIS_MAPOFFS),
    ("rsgispy", imreg.TYPE_ENVI_IMG2MAP),
    ("rsgispy", imreg.TYPE_ENVI_IMG2IMG),
    ("rsgislib", "img2map"),
    ("rsgislib", "mapoffs"),
    ("rsgislib", "envi_img2map"),
    ("rsgislib", "envi_img2img"),
]


def _make_offset_pair(tmp_path):
    """Reference and floating images 2 px west / 3 px south apart, plus tie points."""
    arr = _make_textured_array(128, 128, seed=7)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr, origin_x=500000.0, origin_y=5200000.0, res=10.0)
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0, res=10.0)
    tie_df = imreg_tp.generate_tie_points(
        ref_img, flt_img, pixel_gap=24, win_size=32, search_area=6, use_pbar=False
    )
    assert len(tie_df) >= 9
    return ref_img, flt_img, tie_df


def _write_gcp_file_in_format(tmp_path, tie_df, writer, fmt, flt_img):
    from rsgispy.imageregistration._helpers import write_tie_points_file

    out_file = str(tmp_path / f"gcps_{writer}_{fmt}.txt")
    if writer == "rsgispy":
        write_tie_points_file(tie_df, out_file, output_type=fmt)
    else:
        with rasterio.open(flt_img) as src:
            flt_transform = src.transform
        _write_rsgislib_gcp_file(out_file, tie_df, fmt, flt_transform)
    return out_file


def _read_gcps(img_path):
    with rasterio.open(img_path) as src:
        gcps, gcp_crs = src.gcps
    return np.array([[g.col, g.row, g.x, g.y] for g in gcps]), gcp_crs


@pytest.mark.parametrize("writer,fmt", _GCP_FILE_FORMATS)
def test_gcp_to_gdal_reads_every_format(tmp_path, writer, fmt):
    """Every GCP file format gives the same GCPs and warp as the DataFrame."""
    ref_img, flt_img, tie_df = _make_offset_pair(tmp_path)
    gcp_file = _write_gcp_file_in_format(tmp_path, tie_df, writer, fmt, flt_img)

    df_gcp_img = str(tmp_path / "df_gcps.tif")
    imreg_warp.gcp_to_gdal(flt_img, df_gcp_img, tie_df, calc_stats=False)
    file_gcp_img = str(tmp_path / "file_gcps.tif")
    imreg_warp.gcp_to_gdal(
        flt_img, file_gcp_img, gcp_file, ref_img=ref_img, calc_stats=False
    )
    df_gcps, df_crs = _read_gcps(df_gcp_img)
    file_gcps, file_crs = _read_gcps(file_gcp_img)
    assert file_crs == df_crs
    np.testing.assert_allclose(file_gcps, df_gcps, atol=1e-5)

    df_out = str(tmp_path / "df_warp.tif")
    file_out = str(tmp_path / "file_warp.tif")
    for gcp_img, out_img in ((df_gcp_img, df_out), (file_gcp_img, file_out)):
        imreg_warp.warp_with_gcps(
            ref_img, gcp_img, out_img, poly_order=1, calc_stats=False, use_pbar=False
        )
    with rasterio.open(df_out) as d_src, rasterio.open(file_out) as f_src:
        np.testing.assert_allclose(f_src.read(1), d_src.read(1), atol=1e-3)


def test_gcp_to_gdal_image_to_image_needs_ref_img(tmp_path):
    """ENVI image-to-image points need the reference image for map coordinates."""
    ref_img, flt_img, tie_df = _make_offset_pair(tmp_path)
    gcp_file = _write_gcp_file_in_format(
        tmp_path, tie_df, "rsgispy", imreg.TYPE_ENVI_IMG2IMG, flt_img
    )
    with pytest.raises(rsgispy.RSGISPyException, match="ref_img"):
        imreg_warp.gcp_to_gdal(
            flt_img, str(tmp_path / "out.tif"), gcp_file, calc_stats=False
        )


@pytest.mark.parametrize("transform_type", [imreg.TRANSFORM_SHIFT, imreg.TRANSFORM_AFFINE])
@pytest.mark.parametrize("writer,fmt", _GCP_FILE_FORMATS)
def test_warp_with_tie_points_reads_every_format(tmp_path, writer, fmt, transform_type):
    """warp_with_tie_points gives the same output from every GCP file format."""
    ref_img, flt_img, tie_df = _make_offset_pair(tmp_path)
    gcp_file = _write_gcp_file_in_format(tmp_path, tie_df, writer, fmt, flt_img)

    df_out = str(tmp_path / "df_warp.tif")
    file_out = str(tmp_path / "file_warp.tif")
    df_summary = imreg_warp.warp_with_tie_points(
        ref_img, flt_img, df_out, tie_df, transform_type=transform_type,
        calc_stats=False, use_pbar=False,
    )
    file_summary = imreg_warp.warp_with_tie_points(
        ref_img, flt_img, file_out, gcp_file, transform_type=transform_type,
        calc_stats=False, use_pbar=False,
    )
    assert file_summary["transform_type"] == df_summary["transform_type"]
    assert file_summary["rmse"] == pytest.approx(df_summary["rmse"], abs=1e-4)
    with rasterio.open(df_out) as d_src, rasterio.open(file_out) as f_src:
        assert f_src.transform.almost_equals(d_src.transform, precision=1e-6)
        np.testing.assert_allclose(f_src.read(1), d_src.read(1), atol=1e-3)


def test_tie_point_coords_cross_crs(tmp_path):
    """flt_x/flt_y are in the reference CRS; flt_pxl_* in the floating image."""
    from rsgispy.imageregistration._helpers import complete_tie_point_coords

    arr = _make_textured_array(128, 128, seed=5)
    ref_img = str(tmp_path / "ref.tif")
    _write_raster(ref_img, arr, origin_x=799000.0, origin_y=5200000.0, res=10.0)
    flt_img = str(tmp_path / "flt_utm31.tif")
    rsgispy.imageutils.warp.gdal_warp(
        ref_img, flt_img, t_srs="EPSG:32631", target_res=(10.0, 10.0),
        interp_method=rsgispy.INTERP_CUBIC, use_pbar=False,
    )
    tie_df = imreg_tp.generate_tie_points(
        ref_img, flt_img, pixel_gap=24, win_size=32, search_area=6, use_pbar=False
    )
    assert len(tie_df) >= 6
    with rasterio.open(ref_img) as r_src, rasterio.open(flt_img) as f_src:
        ref_crs, flt_crs, flt_transform = r_src.crs, f_src.crs, f_src.transform

    no_pxl = complete_tie_point_coords(
        tie_df.drop(columns=["flt_pxl_x", "flt_pxl_y"]), flt_transform, flt_crs, ref_crs
    )
    np.testing.assert_allclose(no_pxl["flt_pxl_x"], tie_df["flt_pxl_x"], atol=1e-6)
    np.testing.assert_allclose(no_pxl["flt_pxl_y"], tie_df["flt_pxl_y"], atol=1e-6)
    no_map = complete_tie_point_coords(
        tie_df.drop(columns=["flt_x", "flt_y"]), flt_transform, flt_crs, ref_crs
    )
    np.testing.assert_allclose(no_map["flt_x"], tie_df["flt_x"], atol=1e-6)
    np.testing.assert_allclose(no_map["flt_y"], tie_df["flt_y"], atol=1e-6)

    full_out = str(tmp_path / "full.tif")
    full = imreg_warp.warp_with_tie_points(
        ref_img, flt_img, full_out, tie_df, calc_stats=False, use_pbar=False
    )
    with rasterio.open(full_out) as src:
        full_arr = src.read(1)
    for drop_cols in (["flt_pxl_x", "flt_pxl_y"], ["flt_x", "flt_y"]):
        out_img = str(tmp_path / f"drop_{drop_cols[0]}.tif")
        summary = imreg_warp.warp_with_tie_points(
            ref_img, flt_img, out_img, tie_df.drop(columns=drop_cols),
            calc_stats=False, use_pbar=False,
        )
        assert summary["rmse"] == pytest.approx(full["rmse"], abs=1e-6)
        with rasterio.open(out_img) as src:
            np.testing.assert_allclose(src.read(1), full_arr, atol=1e-3)


@pytest.mark.parametrize("in_ext", [".gpkg", ".parquet"])
def test_filter_tie_points_keeps_vector_crs(tmp_path, in_ext):
    """The CRS of a vector or GeoParquet tie-point file reaches a vector output."""
    import pyproj

    tie_df = _synthetic_tie_df(12)
    gdf = gpd.GeoDataFrame(
        tie_df,
        geometry=gpd.points_from_xy(tie_df["flt_x"], tie_df["flt_y"]),
        crs="EPSG:32630",
    )
    in_file = str(tmp_path / f"tie_points{in_ext}")
    if in_ext == ".parquet":
        gdf.to_parquet(in_file)
    else:
        gdf.to_file(in_file)

    read_df = read_tie_points_file(in_file)
    assert "geometry" not in read_df.columns
    assert pyproj.CRS.from_user_input(read_df.attrs["crs"]).to_epsg() == 32630

    out_file = str(tmp_path / "filtered.gpkg")
    imreg_tp.filter_tie_points_outliers(in_file, out_gcp_file=out_file, rnd_seed=0)
    out_gdf = gpd.read_file(out_file)
    assert len(out_gdf) == len(tie_df)
    assert out_gdf.crs is not None and out_gdf.crs.to_epsg() == 32630

    # A plain Parquet table keeps the CRS in its pandas metadata.
    pq_file = str(tmp_path / "filtered_table.parquet")
    imreg_tp.filter_tie_points_outliers(in_file, out_gcp_file=pq_file, rnd_seed=0)
    pq_df = read_tie_points_file(pq_file)
    assert pyproj.CRS.from_user_input(pq_df.attrs["crs"]).to_epsg() == 32630


def test_generated_tie_points_carry_crs(tmp_path):
    """Tie points from generate_tie_points are written to vector files with a CRS."""
    _, _, tie_df = _make_offset_pair(tmp_path)
    out_file = str(tmp_path / "filtered.gpkg")
    imreg_tp.filter_tie_points_outliers(tie_df, out_gcp_file=out_file, rnd_seed=0)
    out_gdf = gpd.read_file(out_file)
    assert out_gdf.crs is not None and out_gdf.crs.to_epsg() == 32630


# Template matching: thresholds, metrics and search-window edges
# ---------------------------------------------------------------------------


def _make_gain_offset_pair(tmp_path):
    """Floating = 1.1 * reference + 5 + noise, offset 3 px east and 2 px south."""
    arr = _make_textured_array(128, 128, seed=21)
    rng = np.random.default_rng(4)
    flt_arr = 1.1 * arr.astype(np.float64) + 5.0 + rng.normal(0.0, 1.0, arr.shape)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt_gain.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, flt_arr.astype(np.float32), origin_x=500030.0, origin_y=5199980.0)
    return ref_img, flt_img


@pytest.mark.parametrize(
    "metric", [rsgispy.METRIC_EUCLIDEAN, rsgispy.METRIC_MANHATTAN, rsgispy.METRIC_SQDIFF]
)
def test_template_distance_metric_default_threshold(tmp_path, metric):
    """Minimised metrics apply no score threshold by default."""
    ref_img, flt_img = _make_gain_offset_pair(tmp_path)
    tie_df = imreg_tp.generate_tie_points(
        ref_img,
        flt_img,
        method=imreg.TIE_METHOD_TEMPLATE_MATCH,
        metric_type=metric,
        pixel_gap=24,
        win_size=32,
        search_area=6,
        use_pbar=False,
    )
    assert len(tie_df) >= 9
    if metric != rsgispy.METRIC_MANHATTAN:
        # (The L1 distance is nearly flat here: the +5 bias exceeds most local
        # differences, so Manhattan matches are not accurate on this pair.)
        np.testing.assert_allclose(tie_df["dx_map"], -30.0, atol=2.5)
        np.testing.assert_allclose(tie_df["dy_map"], 20.0, atol=2.5)


def test_coregister_images_distance_metric_default_threshold(tmp_path):
    """coregister_images succeeds with a distance metric and the default threshold."""
    ref_img, flt_img = _make_gain_offset_pair(tmp_path)
    out_img = str(tmp_path / "registered.tif")
    summary = imreg_warp.coregister_images(
        ref_img,
        flt_img,
        out_img,
        tie_method=imreg.TIE_METHOD_TEMPLATE_MATCH,
        transform_type=imreg.TRANSFORM_SHIFT,
        metric_type=rsgispy.METRIC_EUCLIDEAN,
        pixel_gap=24,
        win_size=32,
        search_area=6,
        rnd_seed=0,
        calc_stats=False,
        use_pbar=False,
    )
    assert summary["n_inliers"] >= 9
    with rasterio.open(ref_img) as r_src, rasterio.open(out_img) as o_src:
        assert o_src.transform.almost_equals(r_src.transform)
        out_arr = o_src.read(1).astype(np.float64)
        ref_arr = r_src.read(1).astype(np.float64)
    # The registered floating image (1.1 * ref + 5 + noise) lines up with the
    # reference away from the edges.
    inner = (slice(8, -8), slice(8, -8))
    resid = out_arr[inner] - (1.1 * ref_arr[inner] + 5.0)
    assert float(np.sqrt(np.mean(resid**2))) < 3.0


def test_template_matching_rejects_phase_corr_metric(tmp_path):
    """METRIC_PHASE_CORR is not a template metric: the error points to the method."""
    ref_img, flt_img = _make_gain_offset_pair(tmp_path)
    with pytest.raises(rsgispy.RSGISPyException, match="TIE_METHOD_PHASE_CORR"):
        imreg_tp.generate_tie_points(
            ref_img,
            flt_img,
            method=imreg.TIE_METHOD_TEMPLATE_MATCH,
            metric_type=rsgispy.METRIC_PHASE_CORR,
            use_pbar=False,
        )


def _make_x_offset_pair(tmp_path, x_off_m):
    """Reference and floating images whose features differ by ``x_off_m`` in X."""
    arr = _make_textured_array(128, 128, seed=7)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / f"flt_x{int(x_off_m)}.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500000.0 + x_off_m)
    return ref_img, flt_img


def test_find_image_offset_flags_search_limit(tmp_path):
    """A shift beyond the search window warns and is flagged in the details."""
    ref_img, flt_img = _make_x_offset_pair(tmp_path, 80.0)  # needs -8 px
    with pytest.warns(RuntimeWarning, match="edge of the search window"):
        res = imreg_shift.find_image_offset(
            ref_img, flt_img, x_search=5, y_search=5, return_details=True
        )
    assert res["at_search_limit"] is True
    assert res["x_offset_pxl"] == pytest.approx(-5.0, abs=0.01)
    with pytest.warns(RuntimeWarning, match="edge of the search window"):
        imreg_shift.find_image_offset(ref_img, flt_img, x_search=5, y_search=5)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = imreg_shift.find_image_offset(
            ref_img, flt_img, x_search=10, y_search=5, return_details=True
        )
        assert res["at_search_limit"] is False
        assert res["x_offset_pxl"] == pytest.approx(-8.0, abs=0.25)
        # Phase correlation does not search, so it has no search limit.
        res = imreg_shift.find_image_offset(
            ref_img,
            flt_img,
            metric_type=rsgispy.METRIC_PHASE_CORR,
            x_search=5,
            y_search=5,
            return_details=True,
        )
        assert res["at_search_limit"] is False
        assert res["x_offset_pxl"] == pytest.approx(-8.0, abs=0.25)


def test_template_matching_drops_points_at_search_limit(tmp_path):
    """Template-matching points whose peak is on the search-window edge are dropped."""
    ref_img, flt_img = _make_x_offset_pair(tmp_path, 80.0)  # needs -8 px
    kwargs = dict(
        method=imreg.TIE_METHOD_TEMPLATE_MATCH,
        pixel_gap=24,
        win_size=32,
        use_pbar=False,
    )
    tie_df = imreg_tp.generate_tie_points(ref_img, flt_img, search_area=5, **kwargs)
    assert len(tie_df) == 0
    tie_df = imreg_tp.generate_tie_points(ref_img, flt_img, search_area=10, **kwargs)
    assert len(tie_df) >= 4
    np.testing.assert_allclose(tie_df["dx_map"], -80.0, atol=2.5)


def _noisy_affine_tie_points(seed, n_pts=200, n_outliers=30):
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.0, 1000.0, n_pts)
    fy = rng.uniform(0.0, 1000.0, n_pts)
    rx = 1.001 * fx + 0.002 * fy + 5.0 + rng.normal(0.0, 0.6, n_pts)
    ry = -0.002 * fx + 0.999 * fy - 3.0 + rng.normal(0.0, 0.6, n_pts)
    out_idx = rng.choice(n_pts, n_outliers, replace=False)
    rx[out_idx] += rng.uniform(-50.0, 50.0, n_outliers)
    return pd.DataFrame({"ref_x": rx, "ref_y": ry, "flt_x": fx, "flt_y": fy})


@pytest.mark.parametrize("seed", range(20))
def test_ransac_inliers_match_final_model(seed):
    """RANSAC keeps exactly the points within residual_thres of the final model."""
    tie_df = _noisy_affine_tie_points(seed)
    inliers, diag = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=imreg.OUTLIER_METHOD_RANSAC,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.5,
        max_trials=200,
        rnd_seed=seed,
        return_model=True,
    )
    assert (inliers["residual"] <= 1.5).all()
    px, py = imreg_tp.evaluate_geometric_model(
        diag["model"], tie_df["flt_x"].to_numpy(), tie_df["flt_y"].to_numpy()
    )
    res_all = np.hypot(px - tie_df["ref_x"].to_numpy(), py - tie_df["ref_y"].to_numpy())
    # No excluded point is within residual_thres of the final model.
    assert int(np.count_nonzero(res_all <= 1.5)) == diag["n_inliers"]
    np.testing.assert_allclose(
        np.sort(res_all[res_all <= 1.5]), np.sort(inliers["residual"].to_numpy())
    )

    again = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=imreg.OUTLIER_METHOD_RANSAC,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.5,
        max_trials=200,
        rnd_seed=seed,
    )
    pd.testing.assert_frame_equal(again, inliers)


def _corner_outlier_tie_points(seed, n_pts=100, n_outliers=30, shift=20.0):
    """
    Affine tie points (noise sigma 0.6) whose outliers are the points nearest
    one corner, all shifted by about ``shift`` in x. They pull a least-squares
    fit, so some good points far from them get larger residuals than they do.
    """
    rng = np.random.default_rng(seed)
    fx = rng.uniform(0.0, 1000.0, n_pts)
    fy = rng.uniform(0.0, 1000.0, n_pts)
    rx = 1.001 * fx + 0.002 * fy + 5.0 + rng.normal(0.0, 0.6, n_pts)
    ry = -0.002 * fx + 0.999 * fy - 3.0 + rng.normal(0.0, 0.6, n_pts)
    out_idx = np.argsort(-(fx + fy))[:n_outliers]
    rx[out_idx] += shift + rng.normal(0.0, 2.0, n_outliers)
    return pd.DataFrame({"ref_x": rx, "ref_y": ry, "flt_x": fx, "flt_y": fy})


def _mad_cut(res, residual_thres, mad_scale):
    med = np.median(res)
    mad = np.median(np.abs(res - med)) * 1.4826
    return min(residual_thres, med + mad_scale * max(mad, 1e-6))


@pytest.mark.parametrize(
    "method, mad_scale",
    [(imreg.OUTLIER_METHOD_RESIDUAL, 3.0), (imreg.OUTLIER_METHOD_MAD, 1.5)],
)
@pytest.mark.parametrize("seed", range(20))
def test_residual_and_mad_inliers_match_final_model(seed, method, mad_scale):
    """
    The residual and MAD filters keep exactly the points within their cut of
    the final model, so a point dropped while the outliers skewed the model
    comes back (before, 7 of these seeds lost such points with the residual
    method and 6 with MAD). The MAD cut is min(residual_thres, median +
    mad_scale * 1.4826 * MAD) of the kept points' residuals; mad_scale=1.5
    makes it the smaller in most seeds.
    """
    tie_df = _corner_outlier_tie_points(seed)
    inliers, diag = imreg_tp.filter_tie_points_outliers(
        tie_df,
        method=method,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.5,
        mad_scale=mad_scale,
        return_model=True,
    )
    kept = inliers["residual"].to_numpy()
    if method == imreg.OUTLIER_METHOD_MAD:
        cut = _mad_cut(kept, 1.5, mad_scale)
    else:
        cut = 1.5
    assert (kept <= cut).all()
    px, py = imreg_tp.evaluate_geometric_model(
        diag["model"], tie_df["flt_x"].to_numpy(), tie_df["flt_y"].to_numpy()
    )
    res_all = np.hypot(px - tie_df["ref_x"].to_numpy(), py - tie_df["ref_y"].to_numpy())
    # No excluded point is within the cut of the final model.
    assert int(np.count_nonzero(res_all <= cut)) == diag["n_inliers"]
    np.testing.assert_allclose(np.sort(res_all[res_all <= cut]), np.sort(kept))


@pytest.mark.parametrize("seed", range(5))
def test_ransac_stop_probability(seed):
    """
    With stop_probability RANSAC stops once it has drawn the standard number of
    samples, ceil(log(1 - p) / log(1 - w**3)), for the largest consensus set
    found so far (a fraction w of the points). The samples are those of a full
    run with the same seed, so the result equals max_trials=n_trials. Without
    it, max_trials samples are drawn.
    """
    tie_df = _noisy_affine_tie_points(seed)
    kwargs = dict(
        method=imreg.OUTLIER_METHOD_RANSAC,
        model=imreg.TRANSFORM_AFFINE,
        residual_thres=1.5,
        rnd_seed=seed,
        return_model=True,
    )
    _, full_diag = imreg_tp.filter_tie_points_outliers(
        tie_df, max_trials=300, **kwargs
    )
    assert full_diag["n_trials"] == 300

    stop_df, stop_diag = imreg_tp.filter_tie_points_outliers(
        tie_df, max_trials=300, stop_probability=0.99, **kwargs
    )
    # 85% of the points are inliers, but a model from three noisy points has
    # fewer of them within 1.5: 7 to 22 trials over seeds 0-19.
    assert 1 <= stop_diag["n_trials"] <= 50
    trunc_df, trunc_diag = imreg_tp.filter_tie_points_outliers(
        tie_df, max_trials=stop_diag["n_trials"], **kwargs
    )
    pd.testing.assert_frame_equal(stop_df, trunc_df)
    for key in ("coef_x", "coef_y"):
        np.testing.assert_array_equal(
            stop_diag["model"][key], trunc_diag["model"][key]
        )
    # Same seed, same result.
    again_df, again_diag = imreg_tp.filter_tie_points_outliers(
        tie_df, max_trials=300, stop_probability=0.99, **kwargs
    )
    pd.testing.assert_frame_equal(again_df, stop_df)
    assert again_diag["n_trials"] == stop_diag["n_trials"]
    # The inliers are the points within 1.5 of the model, and within two
    # points of the full run's (the reselection starts from another set).
    px, py = imreg_tp.evaluate_geometric_model(
        stop_diag["model"], tie_df["flt_x"].to_numpy(), tie_df["flt_y"].to_numpy()
    )
    res_all = np.hypot(px - tie_df["ref_x"].to_numpy(), py - tie_df["ref_y"].to_numpy())
    assert int(np.count_nonzero(res_all <= 1.5)) == stop_diag["n_inliers"]
    assert abs(stop_diag["n_inliers"] - full_diag["n_inliers"]) <= 2


def test_ransac_trials_needed():
    """The standard RANSAC count log(1 - p) / log(1 - w**n), and its limits."""
    needed = imreg_tp._ransac_trials_needed(0.85, 3, 0.99)
    assert math.ceil(needed) == 5
    np.testing.assert_allclose(needed, np.log(0.01) / np.log(1 - 0.85**3))
    assert math.ceil(imreg_tp._ransac_trials_needed(0.5, 3, 0.99)) == 35
    assert imreg_tp._ransac_trials_needed(1.0, 3, 0.99) == 1.0
    assert imreg_tp._ransac_trials_needed(0.0, 3, 0.99) == math.inf


@pytest.mark.parametrize("prob", [0.0, 1.0, -0.5, 1.5])
def test_ransac_stop_probability_checked(prob):
    tie_df = _noisy_affine_tie_points(0)
    with pytest.raises(rsgispy.RSGISPyException, match="stop_probability"):
        imreg_tp.filter_tie_points_outliers(tie_df, stop_probability=prob)


@pytest.mark.parametrize(
    "method", [imreg.OUTLIER_METHOD_RESIDUAL, imreg.OUTLIER_METHOD_MAD]
)
def test_residual_and_mad_report_no_trials(method):
    _, diag = imreg_tp.filter_tie_points_outliers(
        _noisy_affine_tie_points(0), method=method, return_model=True
    )
    assert diag["n_trials"] == 0


# ---------------------------------------------------------------------------
# find_image_offset: offsets in the floating image's pixels and CRS
# ---------------------------------------------------------------------------


def test_find_image_offset_pixels_are_floating_pixels(tmp_path):
    """Pixel offsets are in floating-image pixels, so both routes agree."""
    arr = _make_textured_array(128, 128, seed=7)
    ref_img = str(tmp_path / "ref_10m.tif")
    _write_raster(ref_img, arr)
    # The same scene at 20 m, georeferenced 40 m too far east.
    flt_arr = arr.astype(np.float64).reshape(64, 2, 64, 2).mean(axis=(1, 3))
    flt_img = str(tmp_path / "flt_20m.tif")
    _write_raster(flt_img, flt_arr.astype(np.float32), origin_x=500040.0, res=20.0)

    res = imreg_shift.find_image_offset(
        ref_img, flt_img, x_search=8, y_search=8, return_details=True
    )
    assert res["x_offset_map"] == pytest.approx(-40.0, abs=2.5)
    assert res["y_offset_map"] == pytest.approx(0.0, abs=2.5)
    assert res["x_offset_pxl"] == pytest.approx(res["x_offset_map"] / 20.0)
    assert res["y_offset_pxl"] == pytest.approx(res["y_offset_map"] / 20.0)
    assert res["x_offset_ref_pxl"] == pytest.approx(res["x_offset_map"] / 10.0)
    assert res["y_offset_ref_pxl"] == pytest.approx(res["y_offset_map"] / 10.0)
    assert imreg_shift.find_image_offset(
        ref_img, flt_img, x_search=8, y_search=8
    ) == pytest.approx((res["x_offset_pxl"], res["y_offset_pxl"]))

    map_img = str(tmp_path / "fixed_map.tif")
    pxl_img = str(tmp_path / "fixed_pxl.tif")
    imreg_shift.apply_offset_to_image(
        flt_img, map_img, x_offset=res["x_offset_map"], y_offset=res["y_offset_map"],
        calc_stats=False,
    )
    imreg_shift.apply_offset_to_image(
        flt_img, pxl_img, x_offset=res["x_offset_pxl"], y_offset=res["y_offset_pxl"],
        in_pxl_units=True, calc_stats=False,
    )
    with rasterio.open(map_img) as m_src, rasterio.open(pxl_img) as p_src:
        assert p_src.transform.almost_equals(m_src.transform, precision=1e-6)
        assert m_src.transform.c == pytest.approx(500000.0, abs=2.5)


def test_find_image_offset_across_utm_zones(tmp_path):
    """Map offsets are in the floating image's CRS, so applying them works."""
    arr = _make_textured_array(160, 160, seed=11)
    ref_img = str(tmp_path / "ref_utm30.tif")
    # Close to the zone 30 / zone 31 boundary (0 degrees east).
    _write_raster(ref_img, arr, origin_x=726000.0, origin_y=5210000.0)
    true_img = str(tmp_path / "flt_utm31_true.tif")
    rsgispy.imageutils.warp.gdal_warp(
        ref_img, true_img, t_srs="EPSG:32631", target_res=(10.0, 10.0),
        interp_method=rsgispy.INTERP_CUBIC, use_pbar=False,
    )
    # Move the zone 31 image's georeferencing 80 m east and 60 m south.
    flt_img = str(tmp_path / "flt_utm31.tif")
    with rasterio.open(true_img) as src:
        profile = src.profile
        data = src.read()
    profile["transform"] = rasterio.Affine.translation(80.0, -60.0) @ profile["transform"]
    with rasterio.open(flt_img, "w", **profile) as dst:
        dst.write(data)

    res = imreg_shift.find_image_offset(
        ref_img, flt_img, x_search=15, y_search=15, sub_pxl_res=10, return_details=True
    )
    assert res["x_offset_map"] == pytest.approx(-80.0, abs=1.5)
    assert res["y_offset_map"] == pytest.approx(60.0, abs=1.5)

    fixed_img = str(tmp_path / "fixed.tif")
    imreg_shift.apply_offset_to_image(
        flt_img, fixed_img, x_offset=res["x_offset_map"], y_offset=res["y_offset_map"],
        calc_stats=False,
    )
    res2 = imreg_shift.find_image_offset(
        ref_img, fixed_img, x_search=5, y_search=5, sub_pxl_res=10, return_details=True
    )
    assert res2["x_offset_pxl"] == pytest.approx(0.0, abs=0.15)
    assert res2["y_offset_pxl"] == pytest.approx(0.0, abs=0.15)


# Raster outputs: band metadata and in-place updates
# ---------------------------------------------------------------------------

_SCALE_OFFSET_UNITS = ((0.0001, 0.001), (-0.1, 0.0), ("reflectance", "K"))


def _write_scaled_raster(path, origin_x=500000.0, **creation_options):
    """Two-band int16 raster with band scales, offsets and units."""
    arr = _make_textured_array(128, 128, seed=7)
    data = np.stack([arr * 10.0, arr * 5.0]).astype(np.int16)
    write_raster(
        path, data, nodata=-9999.0, crs="EPSG:32630", origin=(origin_x, 5200000.0),
        pixel_size=10.0, **creation_options,
    )
    with rasterio.open(path, "r+") as dst:
        dst.scales, dst.offsets, dst.units = _SCALE_OFFSET_UNITS
    return path


def _scale_offset_units(path):
    with rasterio.open(path) as src:
        return src.scales, src.offsets, src.units


def test_outputs_keep_band_scale_offset_units(tmp_path):
    """Copies keep band scale, offset and units (GeoTIFF and COG outputs)."""
    flt_img = _write_scaled_raster(str(tmp_path / "flt_scaled.tif"))

    for fmt in ("GTIFF", "COG"):
        out_img = str(tmp_path / f"shifted_{fmt}.tif")
        imreg_shift.apply_offset_to_image(
            flt_img, out_img, x_offset=10.0, gdalformat=fmt, calc_stats=False
        )
        assert _scale_offset_units(out_img) == _SCALE_OFFSET_UNITS

    tie_df = pd.DataFrame(
        {
            "ref_x": [500100.0, 501100.0, 500100.0, 501100.0],
            "ref_y": [5199900.0, 5199900.0, 5198900.0, 5198900.0],
            "flt_pxl_x": [10.0, 110.0, 10.0, 110.0],
            "flt_pxl_y": [10.0, 10.0, 110.0, 110.0],
        }
    )
    gcp_img = str(tmp_path / "gcps.tif")
    imreg_warp.gcp_to_gdal(flt_img, gcp_img, tie_df, calc_stats=False)
    assert _scale_offset_units(gcp_img) == _SCALE_OFFSET_UNITS

    ref_img = _write_scaled_raster(str(tmp_path / "ref_scaled.tif"))
    shift_img = str(tmp_path / "shift_header.tif")
    tie_df["flt_x"] = tie_df["ref_x"] + 20.0
    tie_df["flt_y"] = tie_df["ref_y"]
    imreg_warp.warp_with_tie_points(
        ref_img, flt_img, shift_img, tie_df, transform_type=imreg.TRANSFORM_SHIFT,
        match_ref_grid=False, calc_stats=False, use_pbar=False,
    )
    assert _scale_offset_units(shift_img) == _SCALE_OFFSET_UNITS


def test_warps_keep_band_scale_offset_units(tmp_path):
    """
    The resampling warps keep the floating image's band scale, offset and
    units: warp_with_gcps, and warp_with_tie_points for a shift and an affine
    model, on the reference grid or not.
    """
    flt_img = _write_scaled_raster(str(tmp_path / "flt_scaled.tif"))
    ref_img = _write_scaled_raster(str(tmp_path / "ref_scaled.tif"))
    tie_df = pd.DataFrame(
        {
            "ref_x": [500100.0, 501100.0, 500100.0, 501100.0],
            "ref_y": [5199900.0, 5199900.0, 5198900.0, 5198900.0],
            "flt_pxl_x": [12.0, 112.0, 12.0, 112.0],
            "flt_pxl_y": [10.0, 10.0, 110.0, 110.0],
        }
    )  # a 20 m shift in x
    tie_df["flt_x"] = 500000.0 + 10.0 * tie_df["flt_pxl_x"]
    tie_df["flt_y"] = 5200000.0 - 10.0 * tie_df["flt_pxl_y"]
    gcp_img = str(tmp_path / "gcps.tif")
    imreg_warp.gcp_to_gdal(flt_img, gcp_img, tie_df, calc_stats=False)
    out_img = str(tmp_path / "warp_gcps.tif")
    imreg_warp.warp_with_gcps(
        ref_img, gcp_img, out_img, calc_stats=False, use_pbar=False
    )
    assert _scale_offset_units(out_img) == _SCALE_OFFSET_UNITS

    for t_type in (imreg.TRANSFORM_SHIFT, imreg.TRANSFORM_AFFINE):
        for match_ref_grid in (True, False):
            if t_type == imreg.TRANSFORM_SHIFT and not match_ref_grid:
                continue  # a header-only copy, tested above
            out_img = str(tmp_path / f"warp_{t_type}_{match_ref_grid}.tif")
            imreg_warp.warp_with_tie_points(
                ref_img, flt_img, out_img, tie_df, transform_type=t_type,
                match_ref_grid=match_ref_grid, calc_stats=False, use_pbar=False,
            )
            assert _scale_offset_units(out_img) == _SCALE_OFFSET_UNITS, out_img


def test_warp_source_vrt_has_band_scale_offset_units_once(tmp_path):
    """
    The VRT that the warps read the floating image through has each band's
    scale, offset and units once, as create_vrt_band_subset writes them:
    _warp_source_vrt adds no second copy.
    """
    import xml.etree.ElementTree as ET

    flt_img = _write_scaled_raster(str(tmp_path / "flt_scaled.tif"))
    with rasterio.open(flt_img) as src:
        new_transform = rasterio.Affine.translation(20.0, 0.0) @ src.transform
    out_vrt = imreg_warp._warp_source_vrt(
        flt_img, str(tmp_path / "flt.vrt"), new_transform=new_transform
    )
    counts = [
        tuple(len(band.findall(tag)) for tag in ("Scale", "Offset", "UnitType"))
        for band in ET.parse(out_vrt).getroot().findall("VRTRasterBand")
    ]
    # Band 2 has an offset of 0, which is not written.
    assert counts == [(1, 1, 1), (1, 0, 1)]
    assert _scale_offset_units(out_vrt) == _SCALE_OFFSET_UNITS

def test_apply_offset_in_place_updates_header(tmp_path):
    """In place, a transform or nodata change edits the header, not the pixels."""
    import os

    from rsgispy.imageprocess import is_cog_layout

    img = _write_scaled_raster(str(tmp_path / "img.tif"), compress="lzw")
    with rasterio.open(img) as src:
        data = src.read()
        orig_transform = src.transform
    inode = os.stat(img).st_ino
    imreg_shift.apply_offset_to_image(img, img, x_offset=20.0, y_offset=-10.0, calc_stats=False)
    imreg_shift.apply_offset_to_image(img, img, no_data_val=-1, calc_stats=False)
    assert os.stat(img).st_ino == inode
    with rasterio.open(img) as src:
        assert src.transform.almost_equals(
            rasterio.Affine.translation(20.0, -10.0) @ orig_transform
        )
        assert src.nodata == -1
        assert src.compression == rasterio.enums.Compression.lzw
        np.testing.assert_array_equal(src.read(), data)
    assert _scale_offset_units(img) == _SCALE_OFFSET_UNITS
    assert sorted(os.listdir(tmp_path)) == ["img.tif"]

    cog = str(tmp_path / "img_cog.tif")
    imreg_shift.apply_offset_to_image(img, cog, gdalformat="COG", calc_stats=False)
    assert is_cog_layout(cog)
    imreg_shift.apply_offset_to_image(cog, cog, x_offset=-20.0, calc_stats=False)
    assert is_cog_layout(cog)
    with rasterio.open(cog) as src:
        assert src.transform.almost_equals(
            rasterio.Affine.translation(0.0, -10.0) @ orig_transform
        )
        np.testing.assert_array_equal(src.read(), data)
    assert sorted(os.listdir(tmp_path)) == ["img.tif", "img_cog.tif"]


def test_apply_offset_in_place_full_rewrite(tmp_path, monkeypatch):
    """In place, a full rewrite replaces the file only once the new one is written."""
    import os

    import rsgispy.imageregistration._helpers as imreg_helpers
    from rsgispy.imageprocess import is_cog_layout

    img = _write_scaled_raster(str(tmp_path / "img.tif"))
    with rasterio.open(img) as src:
        data = src.read()
        orig_transform = src.transform
    imreg_shift.apply_offset_to_image(
        img, img, x_offset=20.0, datatype=rsgispy.TYPE_32FLOAT, calc_stats=False
    )
    with rasterio.open(img) as src:
        assert src.dtypes == ("float32", "float32")
        assert src.transform.c == pytest.approx(orig_transform.c + 20.0)
        np.testing.assert_array_equal(src.read(), data.astype(np.float32))
    assert _scale_offset_units(img) == _SCALE_OFFSET_UNITS
    assert sorted(os.listdir(tmp_path)) == ["img.tif"]

    cog = str(tmp_path / "img_cog.tif")
    imreg_shift.apply_offset_to_image(img, cog, gdalformat="COG", calc_stats=False)
    imreg_shift.apply_offset_to_image(
        cog, cog, x_offset=-20.0, datatype=rsgispy.TYPE_64FLOAT, gdalformat="COG",
        calc_stats=False,
    )
    assert is_cog_layout(cog)
    with rasterio.open(cog) as src:
        assert src.dtypes == ("float64", "float64")
        assert src.transform.almost_equals(orig_transform)
        np.testing.assert_array_equal(src.read(), data.astype(np.float64))
    assert sorted(os.listdir(tmp_path)) == ["img.tif", "img_cog.tif"]

    # If the rewrite fails before the new file is moved into place, the input
    # is left unchanged and the temporary files are removed.
    def _fail(*args, **kwargs):
        raise OSError("simulated failure")

    monkeypatch.setattr(imreg_helpers, "_replace_dataset_files", _fail)
    with pytest.raises(OSError, match="simulated failure"):
        imreg_shift.apply_offset_to_image(
            img, img, x_offset=5.0, datatype=rsgispy.TYPE_16INT, calc_stats=False
        )
    with rasterio.open(img) as src:
        assert src.dtypes == ("float32", "float32")
        assert src.transform.c == pytest.approx(orig_transform.c + 20.0)
    assert sorted(os.listdir(tmp_path)) == ["img.tif", "img_cog.tif"]


def test_numpy_shift_search_temporaries_stay_small(monkeypatch):
    """
    P1: the NumPy shift search builds the combined mask once per shift and
    works through the overlap a few rows at a time, so its temporary arrays
    stay far smaller than the image (the search of the whole overlap at once
    held several image-sized copies per shift).
    """
    import tracemalloc

    import rsgispy.imageregistration._helpers as imreg_helpers
    from rsgispy._numba import disable_numba

    rng = np.random.default_rng(3)
    ref = rng.normal(size=(1, 600, 600)).cumsum(2)
    flt = np.roll(ref, 1, axis=2) + rng.normal(0.0, 0.01, ref.shape)
    ref_v = np.ones((600, 600), dtype=bool)
    ref_v[::7, ::5] = False
    flt_v = np.ones((600, 600), dtype=bool)
    monkeypatch.setattr(imreg_helpers, "_SHIFT_BLOCK_PXLS", 4096)
    for metric_id in (rsgispy.METRIC_CORRELATION, rsgispy.METRIC_MUTUAL_INFO):
        with disable_numba():
            tracemalloc.start()
            try:
                surface, _ = imreg_helpers.search_shift_surface(
                    ref, flt, ref_v, flt_v, metric_id, True, 1, 1
                )
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        assert np.unravel_index(np.nanargmax(surface), surface.shape) == (1, 0)
        assert peak < ref.nbytes / 2


def test_numpy_template_search_temporaries_stay_small():
    """
    P2: without numba, the template surface of a patch without nodata is
    computed one search row at a time, so the temporary arrays hold about
    (2 * sa + 1) * win**2 values rather than (2 * sa + 1)**2 * win**2.
    """
    import tracemalloc

    from rsgispy._numba import disable_numba

    rng = np.random.default_rng(5)
    win, sa = 48, 12
    flt = rng.normal(size=(win + 2 * sa, win + 2 * sa)).cumsum(0).cumsum(1)
    ref = flt[sa + 1:sa + 1 + win, sa - 2:sa - 2 + win].copy()
    ref_m = np.ones(ref.shape, dtype=bool)
    flt_m = np.ones(flt.shape, dtype=bool)
    all_positions_bytes = (2 * sa + 1) ** 2 * win * win * 8
    for metric_id in (
        rsgispy.METRIC_EUCLIDEAN,
        rsgispy.METRIC_SQDIFF,
        rsgispy.METRIC_MANHATTAN,
        rsgispy.METRIC_CORRELATION,
    ):
        with disable_numba():
            tracemalloc.start()
            try:
                res = imreg_tp._match_template_patch(
                    ref, flt, ref_m, flt_m, sa, metric_id,
                    metric_id == rsgispy.METRIC_CORRELATION, 4, 32,
                )
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        assert res is not None
        assert abs(res[0] + 1.0) <= 0.25 and abs(res[1] - 2.0) <= 0.25
        assert peak < all_positions_bytes / 4


def _vrt_warp_inputs(tmp_path, flt_crs: str):
    """
    A reference image and a two-band floating image (with nodata) whose
    geotransform is off by (+23 m, -17 m), with tie points between them; the
    floating image can be stored in another CRS (``flt_crs``).
    """
    import pyproj

    arr = _make_textured_array(60, 70, seed=21)
    ref_img = _write_raster(str(tmp_path / "ref.tif"), arr)
    flt_arr = np.stack([arr, 2.0 * arr + 5.0])
    flt_arr[:, :6, :9] = -9999.0
    to_flt = pyproj.Transformer.from_crs("EPSG:32630", flt_crs, always_xy=True)
    to_ref = pyproj.Transformer.from_crs(flt_crs, "EPSG:32630", always_xy=True)
    org_x, org_y = to_flt.transform(500000.0 + 23.0, 5200000.0 - 17.0)
    flt_img = _write_raster(
        str(tmp_path / "flt.tif"), flt_arr, origin_x=org_x, origin_y=org_y, crs=flt_crs
    )
    with rasterio.open(ref_img) as ref_src, rasterio.open(flt_img) as flt_src:
        ref_transform = ref_src.transform
        flt_transform = flt_src.transform
    cols, rows = np.meshgrid(np.arange(4.5, 70, 9.0), np.arange(4.5, 60, 9.0))
    cols, rows = cols.ravel(), rows.ravel()
    ref_x, ref_y = ref_transform @ (cols, rows)
    flt_x, flt_y = to_ref.transform(*(flt_transform @ (cols, rows)))
    tie_df = pd.DataFrame(
        {
            "ref_x": ref_x + 0.3 * np.sin(cols),
            "ref_y": ref_y + 0.3 * np.cos(rows),
            "flt_x": flt_x,
            "flt_y": flt_y,
            "flt_pxl_x": cols,
            "flt_pxl_y": rows,
        }
    )
    return ref_img, flt_img, tie_df


@pytest.mark.parametrize(
    "transform_type,match_ref_grid,flt_crs",
    [
        (imreg.TRANSFORM_SHIFT, True, "EPSG:32630"),
        (imreg.TRANSFORM_SIMILARITY, True, "EPSG:32630"),
        (imreg.TRANSFORM_AFFINE, True, "EPSG:32630"),
        (imreg.TRANSFORM_AFFINE, False, "EPSG:32630"),
        (imreg.TRANSFORM_POLY2, True, "EPSG:32630"),
        (imreg.TRANSFORM_TPS, True, "EPSG:32630"),
        (imreg.TRANSFORM_TPS, False, "EPSG:32630"),
        (imreg.TRANSFORM_AFFINE, True, "EPSG:32631"),
        (imreg.TRANSFORM_AFFINE, False, "EPSG:32631"),
    ],
)
def test_warp_with_tie_points_reads_float_image_through_vrt(
    tmp_path, monkeypatch, transform_type, match_ref_grid, flt_crs
):
    """
    E8: the shift warp onto the reference grid and the GCP warps read the
    floating image through a VRT that carries the shifted geotransform or
    the GCPs, write no copy of it, and give the same output as the warp of a
    GeoTIFF copy (the code before E8).
    """
    ref_img, flt_img, tie_df = _vrt_warp_inputs(tmp_path, flt_crs)
    kwargs = dict(
        transform_type=transform_type,
        match_ref_grid=match_ref_grid,
        calc_stats=False,
        use_pbar=False,
    )
    copy_img = str(tmp_path / "from_copy.tif")
    with monkeypatch.context() as patch:
        patch.setattr(imreg_warp, "_keeps_pixel_type", lambda *args: False)
        imreg_warp.warp_with_tie_points(ref_img, flt_img, copy_img, tie_df, **kwargs)

    def _no_copy(*args, **kw):
        raise AssertionError("the floating image was copied")

    monkeypatch.setattr(imreg_warp, "apply_offset_to_image", _no_copy)
    monkeypatch.setattr(imreg_warp, "gcp_to_gdal", _no_copy)
    vrt_img = str(tmp_path / "from_vrt.tif")
    imreg_warp.warp_with_tie_points(ref_img, flt_img, vrt_img, tie_df, **kwargs)
    with rasterio.open(copy_img) as copy_src, rasterio.open(vrt_img) as vrt_src:
        assert vrt_src.crs == copy_src.crs
        assert vrt_src.transform == copy_src.transform
        assert vrt_src.nodatavals == copy_src.nodatavals
        assert vrt_src.dtypes == copy_src.dtypes
        copy_arr = copy_src.read()
        np.testing.assert_array_equal(vrt_src.read(), copy_arr)
    assert np.count_nonzero(copy_arr[0] != -9999.0) > copy_arr[0].size // 2


def test_warp_with_tie_points_copies_when_pixel_type_changes(tmp_path, monkeypatch):
    """
    E8: a ``datatype`` that changes the pixel type still makes the GeoTIFF
    copy, whose NumPy conversion before the warp a VRT cannot reproduce.
    """
    ref_img, flt_img, tie_df = _vrt_warp_inputs(tmp_path, "EPSG:32630")
    datatypes = []
    gcp_to_gdal = imreg_warp.gcp_to_gdal

    def _spy(*args, **kw):
        datatypes.append(kw.get("datatype"))
        return gcp_to_gdal(*args, **kw)

    monkeypatch.setattr(imreg_warp, "gcp_to_gdal", _spy)
    for datatype in (rsgispy.TYPE_32FLOAT, rsgispy.TYPE_16INT):
        imreg_warp.warp_with_tie_points(
            ref_img, flt_img, str(tmp_path / f"out_{datatype}.tif"), tie_df,
            transform_type=imreg.TRANSFORM_AFFINE, datatype=datatype,
            calc_stats=False, use_pbar=False,
        )
    assert datatypes == [rsgispy.TYPE_16INT]


def _shifted_pair(tmp_path, size: int = 64):
    """Reference and floating images whose content is the same, with the
    floating image's origin 20 m east and 30 m south of the reference's."""
    arr = _make_textured_array(size, size, seed=5)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0)
    return ref_img, flt_img


def _grid_tie_points(n: int = 5) -> pd.DataFrame:
    """Tie points on an ``n x n`` grid for :func:`_shifted_pair`."""
    xs = 500000.0 + np.linspace(50.0, 590.0, n)
    ys = 5200000.0 - np.linspace(50.0, 590.0, n)
    gx, gy = np.meshgrid(xs, ys)
    flt_x = gx.ravel() + 20.0
    flt_y = gy.ravel() - 30.0
    return pd.DataFrame(
        {
            "ref_x": gx.ravel(),
            "ref_y": gy.ravel(),
            "flt_x": flt_x,
            "flt_y": flt_y,
            "flt_pxl_x": (flt_x - 500020.0) / 10.0,
            "flt_pxl_y": (5199970.0 - flt_y) / 10.0,
        }
    )


@pytest.mark.parametrize("match_ref_grid", [True, False])
def test_warp_with_tie_points_checks_poly_order_first(tmp_path, monkeypatch, match_ref_grid):
    """
    E7: an unsupported ``poly_order`` is rejected before anything is written
    (it was rejected only after the floating image had been copied with the
    GCPs).
    """
    ref_img, flt_img = _shifted_pair(tmp_path)

    def no_write(*args, **kwargs):
        raise AssertionError("an image was written before poly_order was checked")

    monkeypatch.setattr(imreg_warp, "gcp_to_gdal", no_write)
    monkeypatch.setattr(imreg_warp, "warp_with_gcps", no_write)
    monkeypatch.setattr("rsgispy.imageutils.warp.gdal_warp", no_write)
    out_img = tmp_path / "out.tif"
    with pytest.raises(rsgispy.RSGISPyException, match="poly_order"):
        imreg_warp.warp_with_tie_points(
            ref_img,
            flt_img,
            str(out_img),
            _grid_tie_points(),
            transform_type="polynomial",
            poly_order=4,
            match_ref_grid=match_ref_grid,
        )
    assert not out_img.exists()


@pytest.mark.parametrize(
    "transform_type, extra, exp_type, exp_model",
    [
        (imreg.TRANSFORM_AFFINE, {}, "affine", "affine"),
        (imreg.TRANSFORM_POLY1, {}, "poly1", "poly1"),
        (imreg.TRANSFORM_POLY2, {}, "poly2", "poly2"),
        ("polynomial", {"poly_order": 3}, "poly3", "poly3"),
        (imreg.TRANSFORM_SIMILARITY, {}, "similarity", "similarity"),
        (imreg.TRANSFORM_SHIFT, {"match_ref_grid": False}, "shift", "shift"),
        (imreg.TRANSFORM_TPS, {}, "tps", "affine"),
        (imreg.TRANSFORM_POLY2, {"use_tps": True}, "tps", "poly2"),
    ],
)
def test_warp_with_tie_points_summary_names_models(
    tmp_path, transform_type, extra, exp_type, exp_model
):
    """
    E2: the summary reports ``'affine'`` for affine requests (it reported
    ``'poly1'``), and ``rmse_model`` names the model that ``rmse`` was
    computed with (for TPS, an affine fit).
    """
    ref_img, flt_img = _shifted_pair(tmp_path)
    tie_df = _grid_tie_points()
    # A gentle quadratic distortion, so that each model has a different RMSE.
    u = (tie_df["ref_x"] - 500000.0) / 600.0
    tie_df["flt_x"] += 4.0 * u**2
    summary = imreg_warp.warp_with_tie_points(
        ref_img,
        flt_img,
        str(tmp_path / "out.tif"),
        tie_df,
        transform_type=transform_type,
        calc_stats=False,
        use_pbar=False,
        **extra,
    )
    assert summary["transform_type"] == exp_type
    assert summary["rmse_model"] == exp_model
    model = imreg_tp.fit_geometric_model(
        tie_df["flt_x"], tie_df["flt_y"], tie_df["ref_x"], tie_df["ref_y"], model=exp_model
    )
    px, py = imreg_tp.evaluate_geometric_model(model, tie_df["flt_x"], tie_df["flt_y"])
    exp_rmse = np.sqrt(np.mean((px - tie_df["ref_x"]) ** 2 + (py - tie_df["ref_y"]) ** 2))
    assert summary["rmse"] == pytest.approx(exp_rmse, rel=1e-9)


@pytest.mark.parametrize(
    "transform_type, exp_type, exp_model",
    [
        (imreg.TRANSFORM_AFFINE, "affine", "affine"),
        (imreg.TRANSFORM_TPS, "tps", "affine"),
    ],
)
def test_coregister_images_summary_names_models(tmp_path, transform_type, exp_type, exp_model):
    """
    E2: ``coregister_images`` reports the warp's ``transform_type`` and the
    model of its ``rmse`` (the outlier filter's fit; affine for TPS).
    """
    arr = _make_textured_array(140, 140, seed=55)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0)
    summary = imreg_warp.coregister_images(
        ref_img,
        flt_img,
        str(tmp_path / "out.tif"),
        transform_type=transform_type,
        pixel_gap=30,
        win_size=40,
        search_area=8,
        rnd_seed=0,
        calc_stats=False,
        use_pbar=False,
    )
    assert summary["transform_type"] == exp_type
    assert summary["rmse_model"] == exp_model


def _pair_with_nodata_blocks(tmp_path):
    """
    128 x 128 images, the floating content shifted by (1, 2) pixels, each with
    a block of no data: the reference's covers 31 % of the 32-pixel window
    centred on pixel (16, 16); the floating image's 38 % of the window centred
    on (16, 48) and 30 % of the 40-pixel search area centred on (20, 52).
    """
    base = _make_textured_array(136, 136, seed=21)
    ref_arr = base[4:132, 4:132].copy()
    flt_arr = base[3:131, 2:130].copy()
    ref_arr[0:10, 0:32] = -9999.0
    flt_arr[0:12, 32:72] = -9999.0
    ref_img = str(tmp_path / "ref_nd.tif")
    flt_img = str(tmp_path / "flt_nd.tif")
    _write_raster(ref_img, ref_arr)
    _write_raster(flt_img, flt_arr)
    return ref_img, flt_img


def _tie_point_centres(tie_df: pd.DataFrame) -> set:
    return {
        (round(x - 0.5), round(y - 0.5))
        for x, y in zip(tie_df["ref_pxl_x"], tie_df["ref_pxl_y"], strict=True)
    }


@pytest.mark.parametrize(
    "method, kwargs, partial_centres",
    [
        (imreg.TIE_METHOD_PHASE_CORR, {}, {(16, 16), (48, 16)}),
        (imreg.TIE_METHOD_TEMPLATE_MATCH, {"search_area": 4}, {(52, 20)}),
    ],
)
def test_generate_tie_points_min_valid_frac(tmp_path, method, kwargs, partial_centres):
    """
    E6: ``min_valid_frac`` sets the fraction of valid pixels a candidate's
    windows need (it was fixed at 0.8): the windows that are 62–70 % valid are
    skipped by default and matched with ``min_valid_frac=0.6``.
    """
    ref_img, flt_img = _pair_with_nodata_blocks(tmp_path)
    common = dict(method=method, pixel_gap=32, win_size=32, use_pbar=False, **kwargs)
    default_df = imreg_tp.generate_tie_points(ref_img, flt_img, **common)
    loose_df = imreg_tp.generate_tie_points(ref_img, flt_img, min_valid_frac=0.6, **common)
    default_pts = _tie_point_centres(default_df)
    loose_pts = _tie_point_centres(loose_df)
    assert len(default_pts) >= 5
    assert not partial_centres & default_pts
    assert loose_pts == default_pts | partial_centres
    strict_df = imreg_tp.generate_tie_points(ref_img, flt_img, min_valid_frac=1.0, **common)
    assert _tie_point_centres(strict_df) <= default_pts
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(rsgispy.RSGISPyException, match="min_valid_frac"):
            imreg_tp.generate_tie_points(ref_img, flt_img, min_valid_frac=bad, **common)


def test_coregister_images_passes_min_valid_frac(tmp_path, monkeypatch):
    """E6: ``coregister_images`` passes ``min_valid_frac`` to the tie points."""
    seen = {}

    def fake_generate(*args, **kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(imreg_warp, "generate_tie_points", fake_generate)
    ref_img, flt_img = _shifted_pair(tmp_path)
    with pytest.raises(rsgispy.RSGISPyException, match="No tie points"):
        imreg_warp.coregister_images(
            ref_img, flt_img, str(tmp_path / "out.tif"), min_valid_frac=0.55, use_pbar=False
        )
    assert seen["min_valid_frac"] == 0.55


def test_coregister_images_passes_arguments_on(tmp_path, monkeypatch):
    """
    E1: ``coregister_images`` passes the no-data overrides, ``hist_bins``,
    ``coord_space``, ``max_trials``, ``stop_probability``, ``refine_gcps``,
    ``use_multi_threaded`` and the GCP file format on to the step functions;
    their defaults are the values used before. The summary gives the number
    of RANSAC samples drawn.
    """
    seen = {}

    def spy(name, func):
        def wrapper(*args, **kwargs):
            seen[name] = kwargs
            return func(*args, **kwargs)

        monkeypatch.setattr(imreg_warp, name, wrapper)

    for name in ("generate_tie_points", "filter_tie_points_outliers", "write_tie_points_file"):
        spy(name, getattr(imreg_warp, name))
    spy("warp_with_tie_points", imreg_warp.warp_with_tie_points)

    arr = _make_textured_array(140, 140, seed=55)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500020.0, origin_y=5199970.0)
    common = dict(pixel_gap=30, win_size=40, search_area=8, rnd_seed=0, use_pbar=False)

    gcps_default = tmp_path / "gcps_default.txt"
    summary = imreg_warp.coregister_images(
        ref_img, flt_img, str(tmp_path / "out1.tif"), out_gcp_file=str(gcps_default),
        calc_stats=False, **common
    )
    assert summary["n_trials"] == 1000
    assert seen["filter_tie_points_outliers"]["stop_probability"] is None
    assert {k: seen["generate_tie_points"][k] for k in (
        "ref_no_data", "flt_no_data", "hist_bins", "min_valid_frac")} == {
        "ref_no_data": None, "flt_no_data": None, "hist_bins": 64, "min_valid_frac": 0.8}
    assert seen["filter_tie_points_outliers"]["coord_space"] == "map"
    assert seen["filter_tie_points_outliers"]["max_trials"] == 1000
    assert seen["warp_with_tie_points"]["refine_gcps"] is None
    assert seen["warp_with_tie_points"]["use_multi_threaded"] is True
    assert seen["write_tie_points_file"]["output_type"] == imreg.TYPE_RSGIS_IMG2MAP
    assert gcps_default.read_text().startswith("#")

    def fake_warp(*args, **kwargs):
        seen["warp_with_tie_points"] = kwargs
        return {"transform_type": "affine", "output_img": kwargs["output_img"]}

    monkeypatch.setattr(imreg_warp, "warp_with_tie_points", fake_warp)
    gcps_envi = tmp_path / "gcps_envi.txt"
    summary = imreg_warp.coregister_images(
        ref_img,
        flt_img,
        str(tmp_path / "out2.tif"),
        tie_method=imreg.TIE_METHOD_TEMPLATE_MATCH,
        metric_type=rsgispy.METRIC_MUTUAL_INFO,
        residual_thres=0.5,
        out_gcp_file=str(gcps_envi),
        ref_no_data=-1.0,
        flt_no_data=-2.0,
        hist_bins=32,
        coord_space="pixel",
        max_trials=200,
        stop_probability=0.99,
        refine_gcps=(3.0, 4),
        use_multi_threaded=False,
        gcp_output_type=imreg.TYPE_ENVI_IMG2MAP,
        **common,
    )
    assert summary["n_inliers"] >= 4
    gen_kw = seen["generate_tie_points"]
    assert (gen_kw["ref_no_data"], gen_kw["flt_no_data"], gen_kw["hist_bins"]) == (-1.0, -2.0, 32)
    assert seen["filter_tie_points_outliers"]["coord_space"] == "pixel"
    assert seen["filter_tie_points_outliers"]["max_trials"] == 200
    assert seen["filter_tie_points_outliers"]["stop_probability"] == 0.99
    assert 1 <= summary["n_trials"] < 200
    assert seen["warp_with_tie_points"]["refine_gcps"] == (3.0, 4)
    assert seen["warp_with_tie_points"]["use_multi_threaded"] is False
    assert seen["write_tie_points_file"]["output_type"] == imreg.TYPE_ENVI_IMG2MAP
    assert gcps_envi.read_text().startswith(";")


class _StopAfterChecks(Exception):
    pass


@pytest.mark.parametrize(
    "crs, res, origin, residual_thres, coord_space, warns",
    [
        ("EPSG:4326", 0.0001, (-3.0, 52.0), 2.0, "map", True),
        ("EPSG:32630", 10.0, (500000.0, 5200000.0), 2.0, "map", False),
        ("EPSG:32630", 10.0, (500000.0, 5200000.0), 100.0, "map", False),
        ("EPSG:32630", 10.0, (500000.0, 5200000.0), 101.0, "map", True),
        ("EPSG:32630", 0.1, (500000.0, 5200000.0), 2.0, "map", True),
        ("EPSG:32630", 10.0, (500000.0, 5200000.0), 5.0, "pixel", False),
        ("EPSG:32630", 10.0, (500000.0, 5200000.0), 20.0, "pixel", True),
    ],
)
def test_coregister_images_warns_on_large_residual_thres(
    tmp_path, monkeypatch, crs, res, origin, residual_thres, coord_space, warns
):
    """
    E1: ``residual_thres`` is in map units (``coord_space='map'``); a value of
    more than 10 reference pixels (e.g. the default 2.0 for a geographic CRS,
    about 2 degrees) gives a warning before the tie points are generated.
    """

    def stop(*args, **kwargs):
        raise _StopAfterChecks()

    monkeypatch.setattr(imreg_warp, "generate_tie_points", stop)
    ref_img = str(tmp_path / "ref.tif")
    _write_raster(
        ref_img, _make_textured_array(16, 16), origin_x=origin[0], origin_y=origin[1],
        res=res, crs=crs,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_StopAfterChecks):
            imreg_warp.coregister_images(
                ref_img, ref_img, str(tmp_path / "out.tif"), residual_thres=residual_thres,
                coord_space=coord_space, use_pbar=False,
            )
    thres_warnings = [
        w for w in caught
        if issubclass(w.category, UserWarning) and "residual_thres" in str(w.message)
    ]
    assert len(thres_warnings) == (1 if warns else 0)
    if warns:
        assert thres_warnings[0].filename == __file__


def test_coregister_images_checks_coord_space_first(tmp_path, monkeypatch):
    """E1: an unknown ``coord_space`` is rejected before any matching."""

    def stop(*args, **kwargs):
        raise _StopAfterChecks()

    monkeypatch.setattr(imreg_warp, "generate_tie_points", stop)
    ref_img, flt_img = _shifted_pair(tmp_path)
    with pytest.raises(rsgispy.RSGISPyException, match="coord_space"):
        imreg_warp.coregister_images(
            ref_img, flt_img, str(tmp_path / "out.tif"), coord_space="metres", use_pbar=False
        )


# ---------------------------------------------------------------------------
# Paths that had no tests: CRSs and pixel sizes, no data, warps without the
# reference grid, second and third order polynomials.
# ---------------------------------------------------------------------------


def _texture(x, y):
    """A smooth texture of map coordinates (metres from 500000, 5200000)."""
    return (
        100.0
        + 30.0 * np.sin(x / 37.0) * np.cos(y / 53.0)
        + 20.0 * np.sin((x + y) / 71.0)
        + 10.0 * np.cos((x - 2.0 * y) / 29.0)
    )


def _write_texture_pair(tmp_path, flt_crs: str, flt_res: float, flt_offset):
    """
    A 120 x 120 reference image (EPSG:32630, 10 m) and a floating image of the
    same texture in ``flt_crs`` with ``flt_res`` pixels, whose georeferencing
    is off by ``flt_offset`` (metres in the reference CRS): a feature at
    ``(x, y)`` in the reference is at ``(x, y) - flt_offset`` in the floating
    image. Returns the paths, the floating transform and a transformer from
    the reference CRS to ``flt_crs``.
    """
    import pyproj
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    ref_tf = from_origin(500000.0, 5200000.0, 10.0, 10.0)
    cols, rows = np.meshgrid(np.arange(120) + 0.5, np.arange(120) + 0.5)
    rx, ry = ref_tf @ (cols, rows)
    ref_img = str(tmp_path / "ref_tex.tif")
    _write_raster(ref_img, _texture(rx - 500000.0, ry - 5200000.0).astype(np.float32))

    left, bottom, right, top = transform_bounds(
        "EPSG:32630", flt_crs, 499900.0, 5198700.0, 501300.0, 5200100.0
    )
    flt_tf = from_origin(left, top, flt_res, flt_res)
    width = int(np.ceil((right - left) / flt_res))
    height = int(np.ceil((top - bottom) / flt_res))
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    fx, fy = flt_tf @ (cols, rows)
    to_ref = pyproj.Transformer.from_crs(flt_crs, "EPSG:32630", always_xy=True)
    gx, gy = to_ref.transform(fx, fy)
    flt_arr = _texture(gx + flt_offset[0] - 500000.0, gy + flt_offset[1] - 5200000.0)
    flt_img = str(tmp_path / "flt_tex.tif")
    write_raster(flt_img, flt_arr.astype(np.float32), nodata=-9999.0, crs=flt_crs, transform=flt_tf)
    to_flt = pyproj.Transformer.from_crs("EPSG:32630", flt_crs, always_xy=True)
    return ref_img, flt_img, flt_tf, to_flt


@pytest.mark.parametrize("method", [imreg.TIE_METHOD_PHASE_CORR, imreg.TIE_METHOD_TEMPLATE_MATCH])
@pytest.mark.parametrize(
    "flt_crs, flt_res",
    [("EPSG:32630", 15.0), ("EPSG:32631", 10.0), ("EPSG:32631", 15.0)],
)
def test_tie_points_across_crs_and_pixel_sizes(tmp_path, method, flt_crs, flt_res):
    """
    Tie points between images in different CRSs (the next UTM zone: rotated
    by about 4.4 degrees and scaled) and with different pixel sizes: the
    offsets are those of the misregistration, in the reference CRS, and the
    floating pixel coordinates are where the floating image shows each point.
    """
    offset = (23.0, -17.0)
    ref_img, flt_img, flt_tf, to_flt = _write_texture_pair(tmp_path, flt_crs, flt_res, offset)
    tie_df = imreg_tp.generate_tie_points(
        ref_img, flt_img, method=method, pixel_gap=24, win_size=32, search_area=6,
        use_pbar=False,
    )
    assert len(tie_df) >= 9
    assert np.median(tie_df["dx_map"]) == pytest.approx(offset[0], abs=1.0)
    assert np.median(tie_df["dy_map"]) == pytest.approx(offset[1], abs=1.0)
    assert np.allclose(tie_df["dx_pxl"], tie_df["dx_map"] / 10.0)
    fx, fy = to_flt.transform(
        tie_df["ref_x"].to_numpy() - offset[0], tie_df["ref_y"].to_numpy() - offset[1]
    )
    exp_col, exp_row = ~flt_tf @ (fx, fy)
    err_pxl = np.hypot(tie_df["flt_pxl_x"] - exp_col, tie_df["flt_pxl_y"] - exp_row)
    assert np.median(err_pxl) < 0.1
    assert np.max(err_pxl) < 0.4


def test_no_data_overrides_match_header_no_data(tmp_path):
    """
    ``ref_no_data`` / ``flt_no_data`` treat a value as no data exactly like a
    no-data value in the image header, for tie points and for the whole-image
    offset, where the no-data blocks would otherwise pull the match.
    """
    ref_hdr, flt_hdr = _pair_with_nodata_blocks(tmp_path)
    plain = []
    for path in (ref_hdr, flt_hdr):
        with rasterio.open(path) as src:
            arr = src.read(1)
        out = path.replace(".tif", "_plain.tif")
        write_raster(out, arr, nodata=None, crs="EPSG:32630", origin=(500000.0, 5200000.0),
                     pixel_size=10.0)
        plain.append(out)
    overrides = dict(ref_no_data=-9999.0, flt_no_data=-9999.0)
    for method, kwargs in (
        (imreg.TIE_METHOD_PHASE_CORR, {}),
        (imreg.TIE_METHOD_TEMPLATE_MATCH, {"search_area": 4}),
    ):
        common = dict(method=method, pixel_gap=32, win_size=32, use_pbar=False, **kwargs)
        hdr_df = imreg_tp.generate_tie_points(ref_hdr, flt_hdr, **common)
        ovr_df = imreg_tp.generate_tie_points(*plain, **overrides, **common)
        pd.testing.assert_frame_equal(hdr_df, ovr_df)
        assert len(hdr_df) >= 5

    hdr_off = imreg_shift.find_image_offset(ref_hdr, flt_hdr, return_details=True)
    ovr_off = imreg_shift.find_image_offset(*plain, **overrides, return_details=True)
    assert hdr_off == ovr_off
    assert not hdr_off["at_search_limit"]
    # Without the overrides the no-data blocks pull the match to the edge of
    # the search window, which find_image_offset flags (B6).
    with pytest.warns(RuntimeWarning, match="edge of the search window"):
        no_ovr_off = imreg_shift.find_image_offset(*plain, return_details=True)
    assert no_ovr_off["at_search_limit"]
    assert (no_ovr_off["x_offset_pxl"], no_ovr_off["y_offset_pxl"]) != (
        hdr_off["x_offset_pxl"], hdr_off["y_offset_pxl"])
    # The same offset as for the images without the no-data blocks.
    base = _make_textured_array(136, 136, seed=21)
    clean = []
    for name, arr in (("ref_clean.tif", base[4:132, 4:132]), ("flt_clean.tif", base[3:131, 2:130])):
        clean.append(_write_raster(str(tmp_path / name), arr))
    clean_off = imreg_shift.find_image_offset(*clean, return_details=True)
    assert hdr_off["x_offset_pxl"] == pytest.approx(clean_off["x_offset_pxl"], abs=0.26)
    assert hdr_off["y_offset_pxl"] == pytest.approx(clean_off["y_offset_pxl"], abs=0.26)


@pytest.mark.parametrize(
    "transform_type",
    [imreg.TRANSFORM_AFFINE, imreg.TRANSFORM_SIMILARITY, imreg.TRANSFORM_POLY2, imreg.TRANSFORM_TPS],
)
def test_gcp_warps_without_reference_grid(tmp_path, transform_type):
    """
    ``match_ref_grid=False`` warps the floating image with its GCPs onto a
    grid chosen by GDAL in the reference CRS: the result is aligned with the
    reference image wherever they overlap.
    """
    from rasterio.warp import Resampling, reproject

    ref_img, flt_img = _shifted_pair(tmp_path)
    out_img = str(tmp_path / "out.tif")
    summary = imreg_warp.warp_with_tie_points(
        ref_img, flt_img, out_img, _grid_tie_points(), transform_type=transform_type,
        match_ref_grid=False, interp_method=rsgispy.INTERP_NEAREST_NEIGHBOUR,
        calc_stats=False, use_pbar=False,
    )
    assert summary["rmse"] < 1e-6
    with rasterio.open(ref_img) as r_src, rasterio.open(out_img) as o_src:
        assert o_src.crs == r_src.crs
        assert o_src.res == pytest.approx(r_src.res, rel=0.01)
        ref_arr = r_src.read(1)
        on_ref = np.full(ref_arr.shape, -9999.0, dtype=np.float32)
        reproject(
            o_src.read(1), on_ref, src_transform=o_src.transform, src_crs=o_src.crs,
            src_nodata=o_src.nodata, dst_transform=r_src.transform, dst_crs=r_src.crs,
            dst_nodata=-9999.0, resampling=Resampling.nearest,
        )
    inner = (slice(4, -4), slice(4, -4))
    valid = on_ref[inner] != -9999.0
    assert valid.mean() > 0.95
    assert np.allclose(on_ref[inner][valid], ref_arr[inner][valid], atol=1e-3)


def _polynomial_pair(tmp_path, order: int):
    """
    A 96 x 96 reference image and a floating image related by a known
    polynomial of order ``order`` (up to about 3 pixels from an affine
    transform), with 81 exact tie points. The texture is smoothed (half the
    frequencies of :func:`_texture`) to keep the interpolation error small.
    """
    n = 96

    def texture(x, y):
        return _texture(0.5 * x, 0.5 * y)

    def to_ref_map(u, v):
        s, t = (u - n / 2) / (n / 2), (v - n / 2) / (n / 2)
        if order == 2:
            dx, dy = 18.0 * s * s - 12.0 * s * t, 15.0 * t * t + 9.0 * s * t
        else:
            dx, dy = 18.0 * s**3 - 12.0 * s * t * t, 15.0 * t**3 + 9.0 * s * s * t
        return 500000.0 + 10.0 * u + dx, 5200000.0 - 10.0 * v + dy

    cols, rows = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    ref_x, ref_y = 500000.0 + 10.0 * cols, 5200000.0 - 10.0 * rows
    ref_img = _write_raster(
        str(tmp_path / "ref_poly.tif"),
        texture(ref_x - 500000.0, ref_y - 5200000.0).astype(np.float32),
    )
    gx, gy = to_ref_map(cols, rows)
    flt_img = _write_raster(
        str(tmp_path / "flt_poly.tif"),
        texture(gx - 500000.0, gy - 5200000.0).astype(np.float32),
    )
    gu, gv = np.meshgrid(np.linspace(4.0, n - 4.0, 9), np.linspace(4.0, n - 4.0, 9))
    tx, ty = to_ref_map(gu.ravel(), gv.ravel())
    tie_df = pd.DataFrame(
        {"ref_x": tx, "ref_y": ty, "flt_pxl_x": gu.ravel(), "flt_pxl_y": gv.ravel()}
    )
    return ref_img, flt_img, tie_df


@pytest.mark.parametrize("order", [2, 3])
def test_polynomial_warps_fit_their_order(tmp_path, order):
    """
    ``TRANSFORM_POLY2`` / ``TRANSFORM_POLY3`` warps fit a distortion of their
    order exactly and align the floating image with the reference, which a
    lower order cannot.
    """
    ref_img, flt_img, tie_df = _polynomial_pair(tmp_path, order)
    with rasterio.open(ref_img) as src:
        ref_arr = src.read(1)
    inner = (slice(6, -6), slice(6, -6))
    errors = {}
    for t_order in (order - 1, order):
        out_img = str(tmp_path / f"warp_poly{t_order}.tif")
        summary = imreg_warp.warp_with_tie_points(
            ref_img, flt_img, out_img, tie_df, transform_type=f"poly{t_order}",
            calc_stats=False, use_pbar=False,
        )
        assert summary["transform_type"] == f"poly{t_order}"
        with rasterio.open(out_img) as src:
            out_arr = src.read(1)
        valid = out_arr[inner] != -9999.0
        assert valid.mean() > 0.99
        errors[t_order] = float(np.mean(np.abs(out_arr[inner][valid] - ref_arr[inner][valid])))
        if t_order == order:
            assert summary["rmse"] < 1e-6
        else:
            assert summary["rmse"] > 1.0
    assert errors[order] < 0.3
    assert errors[order] < 0.5 * errors[order - 1]


def _aperiodic_texture(height: int, width: int, seed: int) -> np.ndarray:
    """
    A smooth texture with no repeating pattern: a sum of sinusoids with random
    periods (8 to 200 pixels), directions and phases, so that it also matches
    at the coarse levels of a pyramid search.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.full((height, width), 100.0)
    for _ in range(24):
        period = 8.0 * 25.0 ** rng.random()
        theta = rng.uniform(0.0, np.pi)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        k = 2.0 * np.pi / period
        out += 4.0 * np.sqrt(period) * np.sin(
            k * (xx * np.cos(theta) + yy * np.sin(theta)) + phase
        )
    return out + rng.normal(0.0, 1.0, out.shape)


def _pyramid_pair(tmp_path, height=176, width=192, seed=5, name="pyr"):
    """
    Reference and floating images on the same grid, the floating image's
    content moved by 7 rows and -11 columns, with no-data blocks in both.
    """
    d_row, d_col, pad = 7, -11, 16
    tex = _aperiodic_texture(height + 2 * pad, width + 2 * pad, seed)
    ref = tex[pad:pad + height, pad:pad + width].copy()
    flt = tex[pad + d_row:pad + d_row + height, pad + d_col:pad + d_col + width].copy()
    flt += np.random.default_rng(seed + 1).normal(0.0, 1.0, flt.shape)
    ref[10:30, 120:170] = -9999.0
    flt[140:165, 15:60] = -9999.0
    ref_img = _write_raster(str(tmp_path / f"{name}_ref.tif"), ref.astype(np.float32))
    flt_img = _write_raster(str(tmp_path / f"{name}_flt.tif"), flt.astype(np.float32))
    return ref_img, flt_img


@pytest.mark.parametrize(
    "metric",
    [
        rsgispy.METRIC_CORRELATION,
        rsgispy.METRIC_MUTUAL_INFO,
        rsgispy.METRIC_NORM_MUTUAL_INFO,
        rsgispy.METRIC_EUCLIDEAN,
        rsgispy.METRIC_SQDIFF,
        rsgispy.METRIC_MANHATTAN,
    ],
)
def test_find_image_offset_pyramid_matches_full_search(tmp_path, metric):
    """
    P1: the opt-in coarse-to-fine search (pyramid_levels) gives exactly the
    result of the search over every shift when its coarse levels find the
    right peak, as they do on a textured pair. Asking for more levels than
    the image allows (3 here: 176 / 8 < 32 pixels) uses as many as it does.
    """
    ref_img, flt_img = _pyramid_pair(tmp_path)
    kwargs = dict(metric_type=metric, x_search=14, y_search=14, return_details=True)
    full = imreg_shift.find_image_offset(ref_img, flt_img, **kwargs)
    assert full["x_offset_pxl"] == pytest.approx(-11.0, abs=0.26)
    assert full["y_offset_pxl"] == pytest.approx(-7.0, abs=0.26)
    for levels in (1, 2, 3):
        pyr = imreg_shift.find_image_offset(
            ref_img, flt_img, pyramid_levels=levels, **kwargs
        )
        assert pyr == full, levels


def test_find_image_offset_pyramid_searches_few_shifts(tmp_path, monkeypatch):
    """
    P1: with pyramid_levels=2 the whole search window (+/-14 pixels) is
    searched only at a quarter of the resolution (+/-4). Each finer level
    searches 5 x 5 windows around twice the best shifts of the coarser
    level's candidates, so few of the 29 x 29 shifts are evaluated at full
    resolution.
    """
    import rsgispy.imageregistration._helpers as imreg_helpers

    ref_img, flt_img = _pyramid_pair(tmp_path)
    calls = []
    orig = imreg_helpers.search_shift_surface

    def spy(ref, flt, ref_v, flt_v, metric_id, maximise, x_search, y_search, *args, **kw):
        calls.append((ref_v.shape, 2 * y_search + 1, 2 * x_search + 1))
        return orig(
            ref, flt, ref_v, flt_v, metric_id, maximise, x_search, y_search, *args, **kw
        )

    monkeypatch.setattr(imreg_helpers, "search_shift_surface", spy)
    for metric in (rsgispy.METRIC_CORRELATION, rsgispy.METRIC_MUTUAL_INFO):
        calls.clear()
        imreg_shift.find_image_offset(
            ref_img, flt_img, metric_type=metric, x_search=14, y_search=14,
            pyramid_levels=2,
        )
        assert calls[0] == ((44, 48), 9, 9)
        assert set(calls[1:]) <= {((88, 96), 5, 5), ((176, 192), 5, 5)}
        n_full = calls.count(((176, 192), 5, 5))
        assert 1 <= n_full <= imreg_helpers._PYRAMID_CANDIDATES


@pytest.mark.parametrize("peak, exp", [((-9, 11), (-9, 11)), ((-9, 20), (-9, 14))])
def test_pyramid_shift_search_moves_off_window_edges(monkeypatch, peak, exp):
    """
    P1: when a level's best shift is on the edge of the window searched
    around the coarser level's estimate, the window moves there, until the
    best shift is inside the window or on the edge of the whole search window.
    Here the coarser levels put the peak at (0, 0) and (-1, 1), so the
    full-resolution search has to move from (-2, 2) to ``peak`` (sy, sx), or
    stop at the +/-14 limit.
    """
    import rsgispy.imageregistration._helpers as imreg_helpers

    level_peaks = {128: peak, 64: (-1, 1), 32: (0, 0)}
    centres = []  # of the full-resolution windows

    def fake(ref, flt, ref_v, flt_v, metric_id, maximise, x_search, y_search,
             hist_bins=64, min_valid_pxls=16, *, x_centre=0, y_centre=0):
        if ref_v.shape[0] == 128:
            centres.append((y_centre, x_centre))
        p_y, p_x = level_peaks[ref_v.shape[0]]
        s_y = y_centre + np.arange(-y_search, y_search + 1)[:, None]
        s_x = x_centre + np.arange(-x_search, x_search + 1)[None, :]
        surface = -((s_y - p_y) ** 2 + (s_x - p_x) ** 2).astype(np.float64)
        return surface, np.full(surface.shape, 100, dtype=np.int64)

    monkeypatch.setattr(imreg_helpers, "search_shift_surface", fake)
    arr = np.zeros((1, 128, 128))
    valid = np.ones((128, 128), dtype=bool)
    surface, counts = imreg_helpers.pyramid_shift_search(
        arr, arr, valid, valid, rsgispy.METRIC_CORRELATION, True, 14, 14, 2
    )
    # The frame of the full search, in which only the full-resolution windows
    # are evaluated: the first around twice the coarser estimate, then each
    # moved to the best shift of the one before.
    assert surface.shape == counts.shape == (29, 29)
    assert centres[0] == (-2, 2) and len(centres) > 1
    evaluated = np.zeros((29, 29), dtype=bool)
    for c_y, c_x in centres:
        evaluated[c_y + 12 : c_y + 17, c_x + 12 : c_x + 17] = True
    assert np.array_equal(np.isfinite(surface), evaluated)
    assert np.array_equal(counts > 0, evaluated)
    iy, ix = imreg_helpers.find_surface_extremum(surface, maximise=True)
    assert (iy - 14, ix - 14) == exp


def test_surface_peaks_are_local_extrema_best_first():
    """
    P1: the coarse candidates of the pyramid search are the local extrema of
    the surface, best first; non-finite cells are ignored.
    """
    import rsgispy.imageregistration._helpers as imreg_helpers

    surface = np.array(
        [
            [0.10, 0.20, 0.15, 0.05, 0.30],
            [0.25, 0.90, 0.35, 0.12, 0.22],
            [0.11, 0.40, 0.14, 0.45, 0.13],
            [0.16, 0.17, 0.42, 0.50, np.nan],
            [0.70, 0.18, 0.19, 0.21, 0.24],
        ]
    )
    peaks = [(1, 1), (4, 0), (3, 3), (0, 4)]
    assert imreg_helpers._surface_peaks(surface, True, 5) == peaks
    assert imreg_helpers._surface_peaks(surface, True, 2) == peaks[:2]
    assert imreg_helpers._surface_peaks(-surface, False, 5) == peaks


def test_find_image_offset_pyramid_levels_checked(tmp_path):
    """
    P1: pyramid_levels must be a whole number >= 0. It has no effect with
    phase correlation, which does not search, or on an image too small for a
    coarser level (60 / 2 < 32 pixels).
    """
    ref_img, flt_img = _pyramid_pair(tmp_path)
    for bad in (-1, 1.5, "2", None):
        with pytest.raises(rsgispy.RSGISPyException, match="pyramid_levels"):
            imreg_shift.find_image_offset(ref_img, flt_img, pyramid_levels=bad)
    kwargs = dict(metric_type=rsgispy.METRIC_PHASE_CORR, return_details=True)
    assert imreg_shift.find_image_offset(
        ref_img, flt_img, pyramid_levels=2, **kwargs
    ) == imreg_shift.find_image_offset(ref_img, flt_img, **kwargs)
    small_ref, small_flt = _pyramid_pair(tmp_path, height=60, width=60, name="small")
    kwargs = dict(x_search=8, y_search=8, return_details=True)
    # The pair needs -11 pixels in X, beyond the +/-8 searched (B6).
    with pytest.warns(RuntimeWarning, match="edge of the search window"):
        pyr = imreg_shift.find_image_offset(small_ref, small_flt, pyramid_levels=2, **kwargs)
    with pytest.warns(RuntimeWarning, match="edge of the search window"):
        full = imreg_shift.find_image_offset(small_ref, small_flt, **kwargs)
    assert pyr == full
    assert pyr["at_search_limit"] is True


@pytest.mark.parametrize("metric", [rsgispy.METRIC_CORRELATION, rsgispy.METRIC_MUTUAL_INFO])
def test_find_image_offset_pyramid_repeating_pattern(tmp_path, metric):
    """
    In this texture, shifting the strongest pattern half a period in X and Y
    gives the same pattern, so there is a second peak about (23, 23) pixels
    from the right one. The finer patterns that tell the two apart are
    averaged out at the coarse levels, where the wrong peak scores higher;
    the right one is still among the best coarse peaks, which are all
    followed to full resolution.
    """
    arr = _make_textured_array(192, 192)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500030.0, origin_y=5199980.0)
    for levels in (2, 3):
        res = imreg_shift.find_image_offset(
            ref_img,
            flt_img,
            metric_type=metric,
            x_search=25,
            y_search=25,
            return_details=True,
            pyramid_levels=levels,
        )
        assert res["x_offset_pxl"] == pytest.approx(-3.0, abs=0.26)
        assert res["y_offset_pxl"] == pytest.approx(2.0, abs=0.26)


def test_find_image_offset_pyramid_flags_search_limit(tmp_path):
    """With pyramid_levels, a best shift on the edge of the search window is
    flagged as in the full search (B6), and the details are the same."""
    arr = _aperiodic_texture(128, 128, seed=11)
    ref_img = str(tmp_path / "ref.tif")
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(ref_img, arr)
    _write_raster(flt_img, arr, origin_x=500080.0)  # needs -8 px
    for x_search, at_limit in ((5, True), (10, False)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            full = imreg_shift.find_image_offset(
                ref_img, flt_img, x_search=x_search, y_search=5, return_details=True
            )
            pyr = imreg_shift.find_image_offset(
                ref_img,
                flt_img,
                x_search=x_search,
                y_search=5,
                return_details=True,
                pyramid_levels=2,
            )
        assert pyr == full
        assert pyr["at_search_limit"] is at_limit
        assert pyr["x_offset_pxl"] == pytest.approx(-5.0 if at_limit else -8.0, abs=0.25)
        n_edge = sum("edge of the search window" in str(w.message) for w in caught)
        assert n_edge == (2 if at_limit else 0)


def test_filter_tie_points_outliers_map_offset_table_with_flt_img(tmp_path):
    """
    An RSGISLib map-offset table holds reference map coordinates and
    floating-image pixel shifts, with no floating coordinates. With flt_img
    the filter derives them, as gcp_to_gdal does, and keeps the same points
    as for the full table; without it the error points to flt_img.
    """
    rng = np.random.default_rng(11)
    tie_df = _synthetic_tie_df(40)
    out_idx = np.array([3, 11, 19, 27, 35])
    tie_df.loc[out_idx, "flt_x"] += rng.uniform(50.0, 80.0, out_idx.size)
    tie_df.loc[out_idx, "flt_y"] -= rng.uniform(50.0, 80.0, out_idx.size)
    tie_df["flt_pxl_x"] = (tie_df["flt_x"] - 500030.0) / 10.0
    tie_df["flt_pxl_y"] = (5199980.0 - tie_df["flt_y"]) / 10.0
    flt_transform = rasterio.transform.from_origin(500030.0, 5199980.0, 10.0, 10.0)
    gcp_file = _write_rsgislib_gcp_file(
        str(tmp_path / "mapoffs.txt"), tie_df, "mapoffs", flt_transform
    )
    flt_img = str(tmp_path / "flt.tif")
    _write_raster(
        flt_img, np.zeros((100, 100), dtype=np.float32),
        origin_x=500030.0, origin_y=5199980.0,
    )
    kwargs = dict(model=imreg.TRANSFORM_AFFINE, residual_thres=5.0, rnd_seed=0)

    with pytest.raises(rsgispy.RSGISPyException, match="flt_img"):
        imreg_tp.filter_tie_points_outliers(gcp_file, **kwargs)

    exp_df, exp_diag = imreg_tp.filter_tie_points_outliers(
        tie_df[["ref_x", "ref_y", "flt_x", "flt_y"]], return_model=True, **kwargs
    )
    got_df, got_diag = imreg_tp.filter_tie_points_outliers(
        gcp_file, return_model=True, flt_img=flt_img, **kwargs
    )
    keep = np.setdiff1d(np.arange(40), out_idx)
    assert got_diag["n_inliers"] == exp_diag["n_inliers"] == keep.size
    np.testing.assert_allclose(got_df["ref_x"], tie_df["ref_x"].to_numpy()[keep])
    for col in ("flt_x", "flt_y", "flt_pxl_x", "flt_pxl_y"):
        np.testing.assert_allclose(got_df[col], tie_df[col].to_numpy()[keep], atol=1e-6)
    np.testing.assert_allclose(got_df["residual"], exp_df["residual"], atol=1e-6)


def test_imageregistration_imports_without_pyarrow(tmp_path, monkeypatch):
    """shift, tiepoints, and warping import without pyarrow; Parquet read checks dep."""
    import importlib
    import sys

    helpers_mod = importlib.import_module("rsgispy.imageregistration._helpers")
    for mod_name in list(sys.modules):
        if mod_name == "pyarrow" or mod_name.startswith("pyarrow."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)

    reloaded = importlib.reload(helpers_mod)
    try:
        assert reloaded.HAVE_PYARROW is False
        for submod in ("shift", "tiepoints", "warping"):
            mod = importlib.import_module(f"rsgispy.imageregistration.{submod}")
            importlib.reload(mod)

        pq_file = str(tmp_path / "dummy.parquet")
        with open(pq_file, "wb") as fp:
            fp.write(b"PAR1")
        with pytest.raises(rsgispy.RSGISPyException, match="pyarrow"):
            reloaded.read_tie_points_file(pq_file)
    finally:
        monkeypatch.undo()
        importlib.reload(helpers_mod)
        for submod in ("shift", "tiepoints", "warping"):
            importlib.reload(importlib.import_module(f"rsgispy.imageregistration.{submod}"))
