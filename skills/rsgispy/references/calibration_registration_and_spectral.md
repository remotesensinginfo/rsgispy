# Image Calibration, Co-Registration, Change Detection & Spectral Processing

Covers `rsgispy.imagecalibration.*`, `rsgispy.imageregistration.*`, `rsgispy.changedetect.*`, and `rsgispy.imagespectral.*` in `rsgispy` v0.6.0.

---

## 1. `rsgispy.imagecalibration.*`

### Radiometry & Solar Geometry (`rsgispy.imagecalibration.radiometry` & top-level `rsgispy.imagecalibration`)
- `LandsatThermalCoeffs(band_name: str, img_band: int, k1: float, k2: float)` (1-based `img_band`)
- `get_julian_day(year: int, month: int, day: int) -> int`
- `calc_solar_distance(julian_day: int | float) -> float` (Earth–Sun distance in AU)
- `get_esun_value(radiance, toa_refl, day, month, year, solar_zenith) -> float`
- `visibility_to_aot(vis: float) -> float`
- `radiance_to_toa_refl(input_img, output_img, scale_factor, year, month, day, solar_zenith, solar_irradiance, *, gdalformat='GTIFF', datatype=9, no_data_val=None, calc_stats=True, use_pbar=True, creation_opts=None)`
  - `solar_irradiance`: sequence of per-band floats (or objects/dicts with `.irradiance` / `['irradiance']`) matching band order.
- `landsat_thermal_rad_to_brightness(input_img, output_img, band_defs: Sequence[LandsatThermalCoeffs], scale_factor=1.0, *, gdalformat='GTIFF', datatype=9, no_data_val=None, calc_stats=True, use_pbar=True, creation_opts=None)`
- `perform_dos_calc(input_img, output_img, non_negative=True, no_data_val=0.0, dark_obj_refl_val=0.0, dark_obj_percentile=1.0, copy_band_names=True, *, gdalformat='GTIFF', datatype=None, calc_stats=True, use_pbar=True, creation_opts=None)`

### Solar Angles (`rsgispy.imagecalibration.solarangles`)
- `get_solar_irr_convention_solar_azimuth_from_usgs(solar_az: float) -> float`
- `get_solar_irr_convention_solar_azimuth_from_trad(solar_az: float) -> float`
- `calc_solar_azimuth_zenith(input_img, img_datetime: datetime.datetime, output_img, gdalformat='GTIFF', *, datatype=9, calc_stats=True, use_pbar=True, creation_opts=None)` — writes 2-band raster `[SolarAzimuth, SolarZenith]` in degrees.

### Landsat Collection 2 & Sentinel-2 L2A Ingestion (`sensorlvl1data`, `sensorlvl2data`)
- `sensorlvl1data.create_stacked_toa_ls_oli_cl2_lv1_img(input_file, out_dir, tmp_dir, scale_factor=10000, gdalformat='GTIFF', delete_inter_data=True, inc_full_qa_pxl_img=False, *, calc_stats=True, use_pbar=True, creation_opts=None)` — pass MTL path (`*_MTL.txt` / `.json`).
- `sensorlvl2data.parse_landsat_c2_qa_pixel_img(input_img, output_img, gdalformat='GTIFF', *, calc_stats=True, use_pbar=True, creation_opts=None)`
- `sensorlvl2data.create_stacked_sref_ls_oli_cl2_lv2_img(input_file, out_dir, tmp_dir, scale_factor=10000, gdalformat='GTIFF', delete_inter_data=True, inc_full_qa_pxl_img=False, *, ...)` (Landsat 8/9 OLI C2 L2)
- `sensorlvl2data.create_stacked_sref_ls_4_5_7_lv2_img(input_file, out_dir, tmp_dir, scale_factor=10000, gdalformat='GTIFF', delete_inter_data=True, inc_full_qa_pxl_img=False, *, ...)` (Landsat 4/5/7 TM/ETM+ C2 L2)
- `sensorlvl2data.create_stacked_sen2_esa_l2a_img(input_safe, out_dir, tmp_dir, out_res_10m=True, sharpen_10m=True, scale_factor=10000, gdalformat='GTIFF', datatype=3, delete_inter_data=True, resample_10m_method=2, resample_20m_method=5, use_multi_core=False, *, inc_cloudsen12_img=False, calc_stats=True, use_pbar=True, creation_opts=None)`
  - Setting `inc_cloudsen12_img=True` additionally writes `*_cloudsen12_sref` in exact 12-band CloudSEN12 L2A order (`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12`).

### CloudSEN12 Cloud Masking (`rsgispy.imagecalibration.cloudmasking`; requires `cloudmask` extra)
- **Classes**: `CLOUDSEN12_NO_DATA = 0`, `CLOUDSEN12_CLEAR = 1`, `CLOUDSEN12_THICK_CLOUD = 2`, `CLOUDSEN12_THIN_CLOUD = 3`, `CLOUDSEN12_CLOUD_SHADOW = 4`.
- **Models & Band Orders**:
  - `CLOUDSEN12_MODELS`: `'UNetMobV2_V1'` (TOA/L1C), `'UNetMobV2_V2'` (TOA/L1C), `'cloudsen12l2a'` (SREF/L2A).
  - `CLOUDSEN12_S2_L1C_BANDS` (13 bands): `('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B10','B11','B12')`.
  - `CLOUDSEN12_S2_L2A_BANDS` (12 bands): `('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12')`.
- **Functions**:
  - `get_cloudsen12_weights_dir() -> str`, `download_cloudsen12_weights(model_name='UNetMobV2_V2', out_dir=None, overwrite=False, use_pbar=True, timeout=60.0) -> str`, `get_cloudsen12_weights(...) -> str`, `get_torch_device(device='cpu')`
  - `apply_cloudsen12_s2_toa_cloud_mask(input_img, output_img, model_name='UNetMobV2_V2', img_bands=None, weights_dir=None, download_weights=True, device='cpu', scale_factor=10000.0, add_offset=0.0, no_data_val=0.0, tile_size=512, tile_overlap=32, *, gdalformat='GTIFF', calc_stats=True, use_pbar=True, creation_opts=None)`
  - `apply_cloudsen12_s2_sref_cloud_mask(input_img, output_img, model_name='cloudsen12l2a', img_bands=None, ...)` (same defaults except `model_name='cloudsen12l2a'`).

---

## 2. `rsgispy.imageregistration.*`

### Constants (`rsgispy.imageregistration`)
- GCP/Output types: `TYPE_ENVI_IMG2IMG = 1`, `TYPE_ENVI_IMG2MAP = 2`, `TYPE_RSGIS_IMG2MAP = 3`, `TYPE_RSGIS_MAPOFFS = 4`
- Tie-point methods: `TIE_METHOD_PHASE_CORR = 'phase_correlation'`, `TIE_METHOD_TEMPLATE_MATCH = 'template_matching'`
- Outlier filters: `OUTLIER_METHOD_RANSAC = 'ransac'`, `OUTLIER_METHOD_RESIDUAL = 'residual'`, `OUTLIER_METHOD_MAD = 'mad'`
- Transforms: `TRANSFORM_SHIFT = 'shift'`, `TRANSFORM_SIMILARITY = 'similarity'`, `TRANSFORM_AFFINE = 'affine'`, `TRANSFORM_POLY1 = 'poly1'`, `TRANSFORM_POLY2 = 'poly2'`, `TRANSFORM_POLY3 = 'poly3'`, `TRANSFORM_TPS = 'tps'`

### Submodules
- **`shift`**:
  - `find_image_offset(in_ref_img, in_float_img, ref_img_bands=None, flt_img_bands=None, metric_type=4, x_search=15, y_search=15, sub_pxl_res=4, hist_bins=64, ref_no_data=None, flt_no_data=None, out_map_units=False, return_details=False) -> (dx, dy) | Dict` (`metric_type`: `rsgispy.METRIC_*` or string; default `4` is `METRIC_MUTUAL_INFO`; `x_search/y_search` unused with `METRIC_PHASE_CORR`; offsets = correction added to the floating origin: map offsets in the floating CRS (converted at the overlap centre when the CRSs differ), pixel offsets in floating pixels; details also `x_offset_ref_pxl/y_offset_ref_pxl` (reference pixels); a best shift on the search-window edge issues a `RuntimeWarning` and sets details `at_search_limit=True`)
  - `apply_offset_to_image(input_img, output_img, x_offset=0.0, y_offset=0.0, in_pxl_units=False, *, gdalformat='GTIFF', datatype=None, no_data_val=None, calc_stats=True, use_pbar=True)`
- **`tiepoints`**:
  - `generate_tie_points(in_ref_img, in_float_img, out_gcp_file=None, method='phase_correlation', ref_band=1, flt_band=1, pixel_gap=50, win_size=64, search_area=15, threshold=None, sd_ref_thres=1.0, sd_flt_thres=1.0, sub_pxl_res=4, metric_type=4, output_type=3, hist_bins=64, ref_no_data=None, flt_no_data=None, use_pbar=True) -> pd.DataFrame | None` (`threshold=None`: 0.15 for phase correlation, 0.4 for template matching with correlation/MI/NMI, none for distance metrics (Euclidean, Manhattan, sqdiff; minimised, in image units); `METRIC_PHASE_CORR` with template matching raises (use `method='phase_correlation'`); template-matching points whose best shift is on the search-window edge are dropped)
  - `basic_registration(in_ref_img, in_float_img, out_gcp_file, pixel_gap, threshold, win_size, search_area, sd_ref_thres, sd_flt_thres, sub_pxl_res, metric_type=4, output_type=3, ref_band=1, flt_band=1, use_pbar=True)`
  - `filter_tie_points_outliers(tie_points, out_gcp_file=None, method='ransac', model='affine', residual_thres=2.0, coord_space='map', max_trials=1000, min_samples=None, mad_scale=3.0, output_type=3, rnd_seed=None, return_model=False, *, stop_probability=None)` (`stop_probability` e.g. 0.99: RANSAC stops after ceil(log(1-p)/log(1-w^n)) samples, w = inlier ratio of the largest set so far, n = sample size, at most `max_trials`; same samples as a full run with the same `rnd_seed`; diagnostics key `n_trials`; RANSAC: after the best consensus set, refit and reselect all points within `residual_thres` until stable, ≤20 iterations; inliers = points within `residual_thres` of the returned model; residual/MAD: drop the worst point until all are within the cut, then reselect the same way, so dropped points can return; MAD cut = min(`residual_thres`, median + `mad_scale`·1.4826·MAD) of the reselected points' residuals)
  - `fit_geometric_model(src_x, src_y, dst_x, dst_y, model='affine') -> Dict[str, Any]`
  - `evaluate_geometric_model(model_dict, src_x, src_y) -> (x_pred, y_pred)`
- **`warping`**:
  - `gcp_to_gdal(input_img, output_img, in_gcp_file, gcp_epsg=None, *, gcp_crs=None, ...)`
  - `add_vec_pts_as_gcps_to_img(input_img, output_img, vec_file, vec_lyr=None, gcp_x_col='x_match', gcp_y_col='y_match', gcp_z_col=None, gcp_epsg=None, *, ...)`
  - `warp_with_gcps(in_ref_img, in_process_img, output_img, interp_method=1, use_tps=False, use_poly=True, poly_order=3, use_multi_threaded=True, refine_gcps=None, *, ...)`
  - `warp_with_tie_points(in_ref_img, in_float_img, output_img, tie_points, interp_method=1, transform_type='affine', poly_order=1, use_tps=False, match_ref_grid=True, refine_gcps=None, use_multi_threaded=True, *, ...) -> Dict[str, Any]`
  - `coregister_images(in_ref_img, in_float_img, output_img, tie_method='phase_correlation', outlier_method='ransac', transform_type='affine', ref_band=1, flt_band=1, pixel_gap=50, win_size=64, search_area=15, threshold=None, sd_ref_thres=1.0, sd_flt_thres=1.0, sub_pxl_res=4, metric_type=4, residual_thres=2.0, interp_method=1, match_ref_grid=True, out_gcp_file=None, rnd_seed=None, *, ...) -> Dict[str, Any]` (end-to-end single-call pipeline).

---

## 3. `rsgispy.changedetect.*`

- **`imgchngmthds`**:
  - `image_difference(in_base_img, in_chng_img, out_diff_img, valid_msk_img=None, valid_msk_val=1, apply_std=False, img_base_bands=None, img_chng_bands=None, *, gdalformat='GTIFF', datatype=None, out_no_data_val=None, base_no_data_val=0, chng_no_data_val=0, calc_stats=True, use_pbar=True)`
  - With no `valid_msk_img`, every change-detection function treats a pixel as valid only when **both** dates have data (any band finite and not no data); pass `valid_msk_img` to add cloud masks.
  - `image_ratio(...)` (same signature except `out_ratio_img`)
  - Tile-graph nodes: `image_difference_node(base, chng, valid_msk_img=None, valid_msk_val=1, std_params=None, *, base_no_data_val=0, chng_no_data_val=0, out_no_data_val=None, name=None)`, `image_ratio_node(...)` — inputs are nodes (e.g. two `calc_indices_node`s); `std_params=(mean_base, std_base, mean_chng, std_chng)` per band replaces `apply_std` (whole-image statistics). float64 blocks.
  - `change_vector_analysis(in_base_img, in_chng_img, out_chng_img, out_chng_dist_img, ..., use_kmeans=False, *, rnd_seed=42, centre_on_threshold=True, gdalformat='GTIFF', datatype=None, out_no_data_val=-9999.0, base_no_data_val=0, chng_no_data_val=0, calc_stats=True, use_pbar=True) -> dict`
  - `slow_feature_analysis(in_base_img, in_chng_img, out_chng_img, out_chng_dist_img, ..., sfa_max_iter=50, sfa_epsilon=1e-6, sfa_norm_trans=False, sfa_regular=False, use_kmeans=False, *, rnd_seed=42, centre_on_threshold=True, ...) -> dict`
  - `multivariate_alteration_detection(in_base_img, in_chng_img, out_chng_img, out_chng_dist_img, out_chng_mads_img, ..., mad_max_iter=50, mad_epsilon=1e-6, use_kmeans=True, *, rnd_seed=42, centre_on_threshold=False, mad_regularisation=0.0, ...) -> dict` (IR-MAD)
  - Outputs of these three: `out_chng_img` is a thematic uint8 map (`0` no change, `1` change, `255` no data) with the colour table `CHANGE_CLR_LUT` and class names; the distance image (float32) has `no_data_val` (default `-9999`) set and, with `centre_on_threshold=True`, is the distance minus the threshold used, so `> 0` equals the change map. `rnd_seed` seeds the K-means threshold (`use_kmeans=True`) for reproducible results.
  - Returned diagnostics: `threshold`, `threshold_method` (`'otsu'` or `'kmeans'`), `n_valid`, `n_change`; SFA adds `eigenvalues`, MAD `canonical_correlations`, both `n_iter`, `converged`, `last_change`. Not converging within `*_max_iter` gives a `UserWarning` (restrict `valid_msk_img` to comparable land cover). E.g. `info = change_vector_analysis("t1.tif", "t2.tif", "cva.tif", "cva_dist.tif"); print(info["n_change"] / info["n_valid"])`.
- **`pxloutlierchng`**:
  - `find_class_pyod_outliers(input_img, valid_msk_img, output_img, pyod_obj, out_scores_img=None, valid_msk_val=1, img_bands=None, *, ...)`
  - `find_class_otsu_outliers(input_img, valid_msk_img, output_img, low_thres, valid_msk_val=1, img_band=1, plot_thres_file=None, *, ...) -> float`
  - `find_class_li_outliers(input_img, valid_msk_img, output_img, low_thres, tolerance=None, init_thres=None, valid_msk_val=1, img_band=1, plot_thres_file=None, *, ...) -> float`
  - `find_class_kurt_skew_outliers(input_img, valid_msk_img, output_img, vld_min, vld_max, init_thres, low_thres, contamination=10.0, only_kurtosis=False, valid_msk_val=1, img_band=1, plot_thres_file=None, *, ...) -> float`

---

## 4. `rsgispy.imagespectral.*`

- **`transforms`**:
  - `get_tasseled_cap_sensors() -> List[str]` (`['landsat5_tm', 'landsat7_etm', 'landsat8_oli', 'landsat9_oli', 'modis_nbar', 'sentinel2_msi']`)
  - `calc_tasseled_cap(input_img, output_img, *, sensor='landsat8_oli', bands=None, coeffs=None, component_names=None, gain=1.0, offset=0.0, valid_msk_img=None, valid_msk_val=1, *, gdalformat='GTIFF', datatype=9, no_data_val=None, out_no_data_val=None, calc_stats=True, use_pbar=True)`
  - `calc_pca(input_img, output_img, n_components=None, valid_msk_img=None, valid_msk_val=1, bands=None, standardise=False, out_stats_json=None, *, ...)` -> `Dict[str, Any]`
  - `calc_mnf(input_img, output_img, n_components=None, valid_msk_img=None, valid_msk_val=1, bands=None, noise_direction='both', out_stats_json=None, *, ...)` -> `Dict[str, Any]`
  - `whiten_image(input_img, output_img, valid_msk_img, valid_msk_val=1, *, gdalformat='GTIFF', use_pbar=True)`
  - Nodes: `calc_tasseled_cap_node(source, *, sensor='landsat8_oli', coeffs=None, component_names=None, gain=1.0, offset=0.0, valid_msk_img=None, valid_msk_val=1, no_data_val=None, out_no_data_val=None, out_dtype=np.float32)` (source must hold the preset's bands in order — use `SelectBands`/`RasterSource(bands=...)`); `pca_projection_node(source, pca_info, *, valid_msk_img=None, ...)` and `mnf_projection_node(source, mnf_info, ...)` apply the dict returned by `calc_pca` / `calc_mnf` (fit = pass 1, apply = tile-local).
  - `histogram_matching(input_img, ref_img, output_img, bands=None, ref_bands=None, n_bins=4096, ref_no_data_val=None, valid_msk_img=None, valid_msk_val=1, ref_valid_msk_img=None, ref_valid_msk_val=1, *, ...)`
- **`preprocessing`**: `spectral_smoothing(..., win_len=5, polyorder=3)`, `mask_outliers_data_values(..., lower=5, upper=95)`, `polyfill_nan_data_values(..., band_vals, valid_msk_img, valid_msk_val=1, polyorder=3, mean_abs_diff=None)`
- **`indices`**: `calc_area_under_curve(input_img, output_img, band_widths, *, ...)`
- **`spectra`**: `calc_continuum_removal(spectrum, wavelengths, start_wvl=None, stop_wvl=None, baseline=1.0) -> dict` (convex hull quotient; keys `wvl, spectrum, crs, continuum, hull_x, hull_y, features`; each feature dict has `id, wvl, crs, cstart_wvl, cstop_wvl, abs_wvl, abs_depth` (min CRS; depth = 1 - abs_depth), `area, cslope, FWHM_x, FWHM_y, FWHM_delta`; range inclusive), `calc_continuum_removal_img(input_img, output_img, wavelengths, start_wvl=None, stop_wvl=None, *, no_data_val=None, gdalformat='GTIFF', datatype=rsgispy.TYPE_32FLOAT, out_no_data_val=None, use_pbar=True, creation_opts=None)` (per pixel, numba kernel), `plot_continuum_removal(cr_info, *, show_features=True, title=None, ..., axs=None, out_plot_file=None) -> (fig, axs)`, `plot_spectra(spectra, wavelengths=None, *, labels=None, colours=None, cmap_name=None, gain=1.0, title=None, x_label='Wavelength (nm)', y_label='Reflectance', legend_title=None, ax=None, out_plot_file=None) -> (fig, ax)` (`spectra`: DataFrame columns (index = wavelengths, or `wavelengths='WL'` column name), `{name: values}` dict or array).
- **`endmembers`**: `extract_avg_endmembers(input_img, vec_file, vec_lyr=None, out_file=None, class_col=None, endmember_names=None, file_format=None, *, all_touched=False, small_poly_fallback=True, no_data_val=None, gain=1.0, per='class'|'polygon'|'pixel') -> pd.DataFrame` (`per='polygon'`/`'pixel'` returns a spectral library) (pixel centres in polygon, or all touched pixels; polygons with no valid pixel fall back to touched pixels, then the pixel under `representative_point()`), `read_endmembers_df`, `write_endmembers_df`, `coerce_endmembers_df`, `prepare_endmembers_array`, `convert_mtxt_to_df`, `plot_endmembers(endmembers, *, endmember_names=None, plot_title=None, gain=1.0, wavelengths=None, ..., ax=None, out_plot_file=None, out_dpi=300) -> (fig, ax)`, `are_endmembers_equal`, `calc_ppi(input_img, output_img, *, n_skewers=1000, lower_thres=0.0, upper_thres=0.0, gain=1.0, no_data_val=None, valid_msk_img=None, valid_msk_val=1, rnd_seed=None, ...)` (isotropic random skewers; values <= 0 are valid, as for MNF input). `gain` (all endmember readers and unmixing functions) must be positive and divides whenever it is not 1
- **`endmember_extract`** (numpy/scipy; stream the image, seeded pixel sample of at most `max_pxls=200000`, block-size independent; valid = finite, not no data, in `valid_msk_img`; values <= 0 allowed, so MNF input works): `estimate_n_endmembers_hysime(input_img, *, no_data_val=None, valid_msk_img=None, valid_msk_val=1, max_pxls=200000, rnd_seed=None, use_pbar=True) -> (n, DataFrame[component, signal_power, noise_power, cost])`, `estimate_n_endmembers_hfc(input_img, *, false_alarm=1e-3, ...) -> (n, DataFrame[component, eig_corr, eig_cov, threshold, signal])`, `extract_endmembers_atgp(input_img, n_endmembers=None, *, endmember_names=None, return_coords=False, no_data_val=None, valid_msk_img=None, valid_msk_val=1, gain=1.0, max_pxls=200000, rnd_seed=None, use_pbar=True)`, `extract_endmembers_vca(...)` (same), `extract_endmembers_nfindr(..., init='atgp'|'random', max_iter=1000, ...)` -> endmember DataFrame (bands x endmembers; image pixel spectra / gain), or `(ems, coords[endmember,row,col,x,y])` with `return_coords=True`; `n_endmembers=None` uses HySime. `select_ppi_endmembers(input_img, ppi_img, n_endmembers, *, min_ppi=1, endmember_names=None, out_vec_file=None, out_vec_lyr=None, out_format=None, ..., n_iter=50, rnd_seed=None)` (k-means++ of the pixels with PPI >= min_ppi; cluster means ordered by size; optional point layer with `endmember, ppi, row, col`). Workflow: `calc_mnf` -> `calc_ppi` (on MNF) -> `select_ppi_endmembers` (on reflectance) -> unmix.
- **Spectral libraries** (`endmembers`): a DataFrame, bands as rows, two-level columns (`class`, `spectrum`) — a class is a bundle of spectra of one material. `make_spectral_library(spectra_df, classes)`, `coerce_spectral_library(lib_or_file, *, gain=1.0, file_format=None)`, `library_classes(lib) -> Series(spectrum -> class)`, `write_spectral_library(lib, out_file)` / `read_spectral_library(file, file_format=None, gain=1.0)` (columns stored as `"<class>::<spectrum>"`).
- **`mesma`** (`rsgispy.imagespectral.mesma`; same pixel rule, `gain`, `out_no_data_val`, `*_node` variants as `unmixing`; results independent of block size):
  - `mesma(input_img, output_img, library, *, levels=(2, 3), shade=None|'zero'|spectrum, solver='fcls'|'sum_to_one', min_frac=-0.05, max_frac=1.05, shade_min=0.0, shade_max=0.8, max_rmse=0.025, max_resid=0.025, n_consec_bands=7, min_rmse_gain=None, shade_normalise=False, out_models_file=None, valid_msk_img=None, ..., max_models_warn=10000) -> model table`; levels = classes per model (with `shade`, level 1 = spectrum + shade); bands: one fraction per class (0 if absent), `shade`, `model` (1-based index of `mesma_models(library, levels=, shade=)`), `RMSE`; no passing model -> no data in every band; `min_rmse_gain` makes a higher level replace a lower one only if it lowers RMSE by that much. `mesma_node(source, library, *, ...)`.
  - Pruning: `calc_library_ear_masa_cob(library, *, shade=True, min_frac=-0.05, max_frac=1.05, max_rmse=0.025) -> DataFrame[class, ear, masa, in_cob, out_cob, cobi, out_ear, out_masa]`, `prune_library(library, *, method='ear'|'masa'|'cob'|'cobi', n_per_class=1)`, `select_library_ies(library, *, criterion='kappa'|'rmse', ref_spectra=None, ref_classes=None, ...) -> (library_subset, history)`.
  - `automcu(input_img, output_img, library, *, n_iter=50, shade=None, solver='fcls', rnd_seed=None, ...)` -> `<class>_mean`, `<class>_std`, `RMSE` (draws seeded per pixel).
  - `sunsal(input_img, output_img, library_or_endmembers, *, lambda_=1e-4, positivity=True, sum_to_one=False, mu=0.01, max_iter=1000, tol=1e-5, sum_classes=False, ...)` (one band per spectrum, or per class; no SUnSAL-TV).
  - `elmm(input_img, output_img, endmembers, *, lambda_psi=0.1, max_outer=20, max_inner=50, ...)` -> abundances, `<em>_scale`, `RMSE` (per-pixel endmember scaling; large `lambda_psi` = FCLS).
- **`classification`**: `spectral_angle_mapper(input_img, output_img, endmembers, *, out_class_img=None, out_min_angle_img=None, file_format=None, degrees=False, max_angle=None, valid_msk_img=None, valid_msk_val=1, ...)` (no gain arguments: angles and correlations are scale-invariant, so image and endmembers may be in different units), `spectral_correlation_mapper(..., out_class_img=None, out_max_corr_img=None, ..., min_corr=None, ...)`. Nodes: `spectral_angle_mapper_node(source, endmembers, *, file_format=None, degrees=False, max_angle=None, valid_msk_img=None (a node), valid_msk_val=1, output='scores', no_data_val=None)` and `spectral_correlation_mapper_node(..., min_corr=None, ...)`; `output`: `'scores'` (float32, one band per endmember, no data -9999), `'best'` (min angle / max corr), `'class'` (uint8/uint16, 0 = unclassified) or `'all'` (float64, scores + best + class).
- **`unmixing`** (NumPy; NNLS/FCLS need `scipy`, from the `unmixing` or `stats` extra):
  - Solvers: `spec_unmix_ucls(input_img, output_img, endmembers, *, valid_msk_img=None, valid_msk_val=1, gain=1.0, weight=None, file_format=None, no_data_val=None, gdalformat='GTIFF', datatype=TYPE_32FLOAT, out_no_data_val=None, calc_stats=True, use_pbar=True, creation_opts=None)`, `spec_unmix_nnls(...)` (same), `spec_unmix_fcls(...)` (no `weight`) — only input, output and endmembers are positional; `out_no_data_val=None` = -9999 for float (a fraction of 0 is valid). Pixels outside the mask, non-finite, equal to the input no data (`no_data_val`, default the header), or with any band ≤ 0 are not unmixed and are written as no data. `gain` divides image and endmembers (only changes the result through the Scarth `weight`).
  - Tile-graph nodes (given endmembers): `spec_unmix_ucls_node(source, endmembers, *, valid_msk_img=None (a node), valid_msk_val=1, gain=1.0, weight=None, file_format=None, no_data_val=None, out_dtype=np.float32, out_no_data_val=None, name=None)`, `spec_unmix_nnls_node(...)`, `spec_unmix_fcls_node(...)` (no `weight`), `predict_refl_linear_unmixing_node(source, endmembers, *, ...)`, `rescale_unmixing_results_node(source, *, ...)`, `calc_unmixing_rmse_residual_err_node(source, unmix, endmembers, *, ...)`; chain e.g. `predict_refl_linear_unmixing_node(spec_unmix_fcls_node(RasterSource('img.tif'), ems), ems)`.
  - Post-unmixing: `rescale_unmixing_results(input_img, output_img, *, ...)`, `predict_refl_linear_unmixing(unmix_img, output_img, endmembers, *, ...)`, `calc_unmixing_rmse_residual_err(input_img, unmix_img, output_img, endmembers, *, ...)` (bands `RMSE`, `RMSPE` (% of each observed band), `Residual` (mean absolute))
