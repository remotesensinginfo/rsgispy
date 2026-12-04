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
    ``coord_space``, ``max_trials``, ``refine_gcps``, ``use_multi_threaded``
    and the GCP file format on to the step functions; their defaults are the
    values used before.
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
    imreg_warp.coregister_images(
        ref_img, flt_img, str(tmp_path / "out1.tif"), out_gcp_file=str(gcps_default),
        calc_stats=False, **common
    )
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
    no_ovr_off = imreg_shift.find_image_offset(*plain, return_details=True)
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
