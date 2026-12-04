"""
Unit tests for rsgispy.imageregistration.
"""

import importlib.util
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
