"""
Unit tests for rsgispy.imageregistration.
"""

import importlib.util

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
    assert imreg_shift.find_image_offset(
        small_ref, small_flt, pyramid_levels=2, **kwargs
    ) == imreg_shift.find_image_offset(small_ref, small_flt, **kwargs)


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
