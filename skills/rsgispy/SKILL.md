---
name: rsgispy
description: Generate idiomatic Python code using rsgispy (v0.7.x), the pure-Python replacement for RSGISLib built on rasterio, geopandas, shapely, pyproj, numpy, pandas, and pymu-eval. Use whenever the user asks to write, debug, or migrate remote sensing, Earth observation, GIS, raster processing, satellite radiometric calibration or CloudSEN12 cloud masking, image co-registration, spectral or SAR index calculation (calc_indices, calc_sar_indices), band_maths / vector_maths expressions, zonal statistics, DEM terrain derivatives or hydrology, spatial/SAR filtering, segmentation, spectral unmixing, vector geometry/attribute operations, cartographic mapping, data access, CLI tools, or ML classification/regression/SDM pipelines, or conservation prioritisation (Marxan, prioritizr) using rsgispy or migrating from RSGISLib.
---

# rsgispy Coding Guide

`rsgispy` (v0.7.0) is a **pure-Python** replacement for RSGISLib with **zero** `osgeo` or `rsgislib` dependencies. Full online documentation is available at <https://rsgispy.readthedocs.io>.

> Always verify exact module paths, function names, and parameter names against the tables below or the bundled files in `references/`—do **not** invent RSGISLib-style camelCase names (`bandMath`, `calcSlope`) or guess unverified identifiers.

## Core Conventions (Must Follow)

1. **No `osgeo` / `rsgislib` imports**: `rsgispy` is built on `rasterio`, `geopandas`, `pyogrio`, `shapely`, `pyproj`, `numpy`, `pandas`, `matplotlib`, `tqdm`, and `pymu-eval`.
2. **1-based band indexing**: Raster band indices (`img_band`, `bands`, `band_names={1: "blue", ...}`, `BandDefn(..., img_band=1)`) are **1-based**, matching GDAL/rasterio conventions.
3. **Use `rsgispy` constants, not raw integers**:
   - **Data types**: `rsgispy.TYPE_UNDEFINED`, `TYPE_8INT`, `TYPE_16INT`, `TYPE_32INT`, `TYPE_64INT`, `TYPE_8UINT`, `TYPE_16UINT`, `TYPE_32UINT`, `TYPE_64UINT`, `TYPE_32FLOAT`, `TYPE_64FLOAT`
   - **Resampling**: `rsgispy.INTERP_NEAREST_NEIGHBOUR`, `INTERP_BILINEAR`, `INTERP_CUBIC`, `INTERP_CUBICSPLINE`, `INTERP_LANCZOS`, `INTERP_AVERAGE`, `INTERP_MODE`, `INTERP_MIN`, `INTERP_MAX`, `INTERP_MEDIAN`, `INTERP_Q1`, `INTERP_Q3`, `INTERP_SUM`
   - **Image stretches (mapping)**: `rsgispy.IMG_STRETCH_NONE`, `IMG_STRETCH_USER`, `IMG_STRETCH_LINEAR`, `IMG_STRETCH_STDEV`, `IMG_STRETCH_CUMULATIVE`
   - **Pan-sharpening resolution**: `rsgispy.SHARP_RES_IGNORE`, `SHARP_RES_LOW`, `SHARP_RES_HIGH`
   - **Geometry types**: `rsgispy.GEOM_PT`, `GEOM_LINE`, `GEOM_POLY`, `GEOM_MPT`, `GEOM_MLINE`, `GEOM_MPOLY`
   - **Rounding / Stats / Correlation / Metrics / Variables**: `ROUND_{NEAREST,UP,DOWN}`, `SUMTYPE_{UNDEFINED,MODE,MEAN,MEDIAN,MIN,MAX,STDDEV,COUNT,RANGE,SUM}`, `STATS_CORR_{UNDEFINED,PEARSONS,SPEARMAN,KENDALL_TAU,POINT_BISERIAL}`, `METRIC_{EUCLIDEAN,SQDIFF,MANHATTAN,CORRELATION,MUTUAL_INFO,NORM_MUTUAL_INFO,PHASE_CORR}`, `VAR_TYPE_{UNDEFINED,CONTINUOUS,CATEGORICAL}`
   - **Typed `BBox` (`rsgispy.BBox`)**: Immutable `tuple` subclass storing RSGIS order `(west, east, south, north)` / `(xmin, xmax, ymin, ymax)` with optional `epsg`. Use `bbox.as_geo()` for `(minx, miny, maxx, maxy)` (Shapely/Rasterio order) and `BBox.from_geo(bounds, epsg=...)` / `BBox.from_rsgis(bbox, epsg=...)`.
   - **Top-level converters & exceptions**: `rsgispy.RSGISPyException`, `get_rsgis_datatype`, `rsgis_dtype_from_np_dtype`, `get_gdal_datatype_name`, `get_gdal_datatype_enum`, `get_rasterio_datatype`, `get_numpy_datatype`, `get_rsgis_datatype_str`, `get_rasterio_interp_type`, `get_tqdm`, `is_notebook`, `check_optional_dep`, `get_rsgispy_version`.
4. **Standardised keyword-only raster output options**: Most raster-writing functions accept keyword-only options after `*`:
   `*, gdalformat="GTIFF", datatype=..., no_data_val=..., calc_stats=..., use_pbar=..., creation_opts=...`
   (Note: `band_maths` and `image_band_math` take `gdalformat`, `datatype`, `use_pbar`, `creation_opts`, `band_names`, `no_data_val` (written to every output band) and `calc_stats` (default `False`); `calc_indices` / `calc_sar_indices` take `no_data_val` and `out_no_data_val`; `elevation` and `segmentation` functions omit `creation_opts`; default `gdalformat` is `"GTIFF"`, **not** `"KEA"`).
   **Default GeoTIFF creation options**: with nothing configured, GeoTIFFs are written tiled and DEFLATE-compressed (`rsgispy.imageprocess.DEFAULT_IMG_CREATION_OPTS["GTIFF"]` = `TILED=YES`, `COMPRESS=DEFLATE`, `INTERLEAVE=BAND`, `BIGTIFF=IF_SAFER`). The environment variables `RSGISPY_IMG_CRT_OPTS_<FORMAT>` / `RSGISLIB_IMG_CRT_OPTS_<FORMAT>` (set with the `rsgispy.imageutils.envopts.set_env_vars_*` functions or `set_img_creation_opts`) replace the defaults; an empty value means no options; `envopts.reset_img_creation_opts()` restores the defaults; explicit `creation_opts` are merged on top. rsgispy never sets these variables itself. Use `"GTIFF"` in examples.
   **COG outputs** (`gdalformat="COG"`) are written block by block to a temporary tiled GeoTIFF and converted when the writer closes, with statistics calculated before the conversion; in custom block loops, open outputs with `rsgispy.imageprocess.open_output_dataset` and register statistics with `pop_stats_on_close(dst, calc_stats, ...)` inside the `with` block. `pop_img_stats` on an existing COG rebuilds it (`update_cog`) instead of editing it in place.
   **No-data values on open datasets**: use `rsgispy.imageprocess.set_dataset_nodata(dst, value)` rather than `dst.nodata = value`; setting the current value is a no-op, and KEA files cannot change an existing no-data value (a clear `RSGISPyException` is raised).
5. **Dual path / `GeoDataFrame` vector API**: Most functions in `rsgispy.vector.*`, `rsgispy.zonalstats.*`, and `rsgispy.elevation.roughness` accept either a file path (`str | os.PathLike`) or a `geopandas.GeoDataFrame`. Passing `out_vec_file=None` returns an in-memory `GeoDataFrame` instead of writing to disk. GeoParquet (`.parquet` / `.geoparquet`) is supported with `out_compress` (`"snappy"`, `"gzip"`, `"zstd"`, etc.).
6. **Optional extras (`pip install "rsgispy[<extra>]"`)**:
   - Core install covers raster/vector I/O, `imagecalc`, `imagecalibration` (radiometry, solar angles, Landsat C2, Sentinel-2 L2A), `imageregistration`, `imageutils`, `imagefilter` (except GLCM), `imagemorphology`, `elevation`, `changedetect`, `zonalstats`, `droneutils`, and `cli`.
   - Extras: `numba` (JIT hydrology/segmentation/terrain acceleration), `classification` (incl. `joblib`, `tabulate`), `regression`, `xgboost`, `lightgbm`, `catboost`, `gbdt` (`xgboost`+`lightgbm`+`catboost`), `changedetect` (`pyod`), `stats` (`scipy`, `scikit-learn`, `scikit-gstat`), `vector` (`h3`, `openpyxl`, `pyarrow`, `rtree`, `xlsxwriter`), `mapping` (`contextily`, `owslib`), `dataaccess` (`beautifulsoup4`, `osmnx`, `planet`, `pycurl`, `requests`), `imaging` (`h5py`, `imageio`, `pillow`, `pymupdf`, `qrcode`, `scikit-image`—needed for `apply_glcm_filter`), `unmixing` (`scipy`), `cloudmask` (`requests`, `segmentation-models-pytorch`, `torch`—for CloudSEN12), `torch` (`torch`—for `ml.chips.TorchChipDataset`/`TorchPackDataset`), `chips` (`pyarrow`, `pystac`, `webdataset`, `zarr`—`ml.chips` GeoParquet export, STAC validation, and training packs written/read with the `webdataset` library and zarr-python; without them rsgispy uses its own code), `jupyter` (`ipywidgets`), `modelling` (`SALib`, `shap`, `scikit-learn`, `scipy`), `all` (everything except `cloudmask`/`torch`/`test`/`docs`), `dev`.

## Subpackage Routing Table

| Task | Module | Key Entrypoints | Reference File |
| --- | --- | --- | --- |
| Band math (`pymu-eval`) | `rsgispy.imagecalc.maths` | `BandDefn`, `band_maths`, `image_band_math`, `image_math`, `calc_prop_true_exp` | `raster_and_indices.md` |
| Optical (97) & SAR (63) indices | `rsgispy.imagecalc.calcindices` | `calc_indices`, `calc_sar_indices`, `get_available_*`, `get_*_req_bands`, `get_*_equation` | `raster_and_indices.md` |
| Stats, histograms, percentiles | `rsgispy.imagecalc.{stats,percentiles}` | `StatsSummary`, `calc_basic_img_band_stats`, `get_img_histogram`, `get_img_2d_histogram`, `calc_multi_img_band_stats`, `calc_band_percentile` | `raster_and_indices.md` |
| Rescale, compare, fill, dist, encode | `rsgispy.imagecalc.*` | `normalise_img_pxl_vals`, `are_imgs_equal`, `calc_img_similarity_metrics`, `region_growing_fill`, `calc_dist_to_img_vals`, `recode_int_raster`, `perform_least_cost_path_calc`, `calc_pt_smpl_img_vals` | `raster_and_indices.md` |
| Metadata, masking, warp, tile, VRT | `rsgispy.imageutils.*` | `ImageBandInfo`, `mask_img`, `create_valid_mask`, `reproject_image`, `resample_img_to_match`, `gdal_warp`, `gdal_translate`, `rasterise_vec_lyr`, `create_img_mosaic`, `subset`, `stack_img_bands`, `create_tiles`, `pop_img_stats`, `create_img_extent_lut`, `set_thematic_classes`, `get_thematic_classes`, `get_img_band_info` | `raster_and_indices.md` |
| Composites (geomedian, quality mosaic / max NDVI, land/water, medoid, percentiles) | `rsgispy.imageutils.composite` | `create_geomedian_composite`, `create_quality_mosaic`, `create_max_ndvi_composite`, `create_land_water_composite`, `create_max_ndvi_ndwi_composite`, `create_medoid_composite`, `create_percentile_composite`, `*_node` builders | `raster_and_indices.md` |
| Radiometry, L1/L2 ingest, CloudSEN12 | `rsgispy.imagecalibration.*` | `radiance_to_toa_refl`, `landsat_thermal_rad_to_brightness`, `perform_dos_calc`, `calc_solar_azimuth_zenith`, `create_stacked_toa_ls_oli_cl2_lv1_img`, `create_stacked_sref_ls_*`, `create_stacked_sen2_esa_l2a_img`, `apply_cloudsen12_s2_*` | `calibration_registration_and_spectral.md` |
| Image registration & tie points | `rsgispy.imageregistration.*` | `find_image_offset`, `apply_offset_to_image`, `generate_tie_points`, `filter_tie_points_outliers`, `warp_with_gcps`, `warp_with_tie_points`, `coregister_images` | `calibration_registration_and_spectral.md` |
| Change detection & outliers | `rsgispy.changedetect.*` | `image_difference`, `image_ratio`, `change_vector_analysis`, `multivariate_alteration_detection`, `slow_feature_analysis` (CVA/SFA/MAD return diagnostics dicts), `find_class_{otsu,li,kurt_skew,pyod}_outliers` | `calibration_registration_and_spectral.md` |
| Spectral transforms & unmixing | `rsgispy.imagespectral.*` | `calc_tasseled_cap`, `calc_pca`, `calc_mnf`, `histogram_matching`, `spec_unmix_{ucls,nnls,fcls}`, `endmember_extract.{estimate_n_endmembers_hysime,extract_endmembers_vca,extract_endmembers_nfindr,select_ppi_endmembers}`, `mesma.{mesma,prune_library,automcu,sunsal,elmm}`, `make_spectral_library`, `spectral_angle_mapper`, `extract_avg_endmembers`, `spectra.calc_continuum_removal`, `calc_continuum_removal_img`, `plot_spectra`, `plot_continuum_removal` | `calibration_registration_and_spectral.md` |
| DEM terrain, illumination, roughness, landforms | `rsgispy.elevation.*` | `slope`, `aspect`, `categorise_aspect`, `hillshade`, `shadow_mask`, `local_incidence_angle`, `geomorphons`, `fill_dem_soille_gratin_1994`, `fft_dem_fusion`, `calc_all_roughness_profile_metrics` | `elevation_segmentation_and_filters.md` |
| DEM hydrology & flood indices | `rsgispy.elevation.hydrology` | `condition_dem`, `fill_depressions`, `breach_depressions`, `flow_direction`, `flow_accumulation`, `extract_streams`, `stream_order`, `delineate_watersheds`, `calc_hand`, `calc_twi` | `elevation_segmentation_and_filters.md` |
| Spatial, SAR & texture filters | `rsgispy.imagefilter.*` | `apply_gaussian_smooth_filter`, `apply_lee_filter`, `apply_refined_lee_filter`, `apply_mean_filter`, `apply_glcm_filter`, `FilterStep`, `apply_filter_chain`, `median_filter_node`, `lee_filter_node` | `elevation_segmentation_and_filters.md` |
| Morphological operators | `rsgispy.imagemorphology` | `create_circular_op`, `image_dilate`, `image_erode`, `image_opening`, `image_closing`, `image_gradient`, `image_black_top_hat`, `image_white_top_hat` | `elevation_segmentation_and_filters.md` |
| Segmentation & clumping | `rsgispy.segmentation.*` | `shepherd_segmentation`, `region_merge_segmentation`, `slic_segmentation`, `graph_segmentation`, `watershed_segmentation`, `clump.clump`, `relabel_segments`, `polygonise_segments`, `extract_segment_stats` | `elevation_segmentation_and_filters.md` |
| Vector I/O, geoms, attrs, select | `rsgispy.vector.*` | `vector_maths`, `read_vec_columns`, `reproj_vec_lyr`, `polygonise_raster_to_vec_lyr`, `polygonise_raster_tiled`, `clip_vec_lyr`, `calc_vec_area`, `calc_poly_shape_metrics`, `spatial_select`, `create_hex_grid_polys` | `vector_and_zonalstats.md` |
| Zonal statistics (polygon, point, label raster) | `rsgispy.zonalstats.*` | `calc_zonal_band_stats_file`, `calc_zonal_band_stats`, `export_poly_pxls_to_df`, `ext_point_band_values_file`, `calc_label_zonal_stats`, `rasterise_label_values` | `vector_and_zonalstats.md` |
| Shared low-level raster/vector helpers | `rsgispy.{imageprocess,vectorprocess}` | `TileGraph`, `BandMathOp`, `SelectBands`, `StackBands`, `build_valid_mask`, `resolve_out_dtype`, `read_vec_gdf`, `finish_vec_output` | `raster_and_indices.md` / `vector_and_zonalstats.md` |
| Unified ML core (stack, CV, tune) | `rsgispy.ml.*` | `BandSpec`, `ImageFeatureStack`, `FeatureScaler`, `SpatialBlockKFold`, `SpatialBufferCV`, `nested_spatial_cv`, `tune_estimator`, `predict_raster`, `predict_proba_raster`, `predict_vector`, `SegmentFeatureConfig`, `create_segment_features` | `ml_classification_regression_and_sdm.md` |
| CNN training-chip datasets (segmentation, pixel/chip regression, chip classification) with label review in QGIS, training packs and STAC/GeoParquet exports | `rsgispy.ml.chips` | `create_chip_dataset`, `open_chip_dataset`, `DatasetSpec`, `TargetSpec`, `add_target`, `chips_from_aoi`, `chips_from_points`, `add_chips`, `chips_from_class_sample`, `assign_input_sources`, `extract_input_chips`, `extract_auto_labels`, `import_labels`, `select_samples`, `read_sample`, `set_review_status`, `apply_label_edits`, `sync_reviews`, `estimate_auto_label_accuracy`, `write_qgis_styles`, `assign_splits`, `check_split_leakage`, `calc_norm_stats`, `norm_stats_to_scaler`, `iter_samples`, `TorchChipDataset`, `export_training_pack` (WebDataset or Zarr), `open_training_pack`, `validate_training_pack`, `TorchPackDataset`, `export_geoparquet`, `export_stac`, `validate_chip_dataset`, `repair_chip_index` | `ml_classification_regression_and_sdm.md` |
| Supervised & unsupervised classification (pixel & segment) | `rsgispy.classification.*` | `ClassInfoObj`, `ClassificationConfig`, `extract_and_split_class_samples`, `combine_cls_samples`, `train_{sklearn,xgboost,lightgbm,catboost}_*`, `img_pixel_cluster`, `apply_img_pixel_clusterer`, `calc_acc_stats_img`, `apply_majority_filter`, `classsegments.extract_and_split_class_segment_samples`, `apply_*_classifier_segments`, `rasterise_segment_classification` | `ml_classification_regression_and_sdm.md` |
| Continuous regression (pixel & segment) | `rsgispy.regression.*` | `RegressionConfig`, `extract_and_split_reg_samples`, `train_{sklearn,xgboost,lightgbm,catboost}_regressor`, `apply_*_regressor`, `perform_kfold_fit`, `summarise_kfold_metrics`, `perform_jackknife_fit`, `get_linear_model_equation`, `get_linear_model_band_maths_exp`, `calc_reg_metrics`, `regsegments.apply_*_regressor_segments` | `ml_classification_regression_and_sdm.md` |
| Species distribution & XAI | `rsgispy.modelling.species_distribution` | `EnvVarInfo`, `gen_pseudo_absences_smpls`, `extract_env_var_data`, `thin_pts_env_space` (geographic thinning: `vector.geoms.thin_pts_by_raster_grid` / `thin_pts_min_dist`), `create_bias_grid`, `calc_bias_weights`, `calc_sdm_eval_metrics`, `calc_boyce_index`, `calc_mess`, `calc_exdet`, `calc_range_change`, `calc_null_model_auc`, `calc_residual_autocorrelation`, `MaxentClassifier`, `tune_maxent_beta`, `fit_sklearn_mdl`, `fit_sklearn_sgl_cls_mdl`, `shap_sklearn_mdl_explainer`, `salib_sklearn_mdl_sensitivity`, `pred_sklearn_mdl_prob` | `ml_classification_regression_and_sdm.md` |
| Conservation prioritisation (Marxan/prioritizr-style reserve selection, BLM, zones) | `rsgispy.modelling.prioritisation` | `run_prioritisation`, `create_problem`, `FeatureTarget`, `Zone`, `LinearConstraint`, `solve_problem`, `solve_problem_annealing`, `write_solution`, `calibrate_blm`, `calibrate_spf`, `calc_target_coverage`, `calc_selection_frequency`, `calc_replacement_cost`, `run_sensitivity`, `gen_solution_portfolio`, `read_marxan_inputs`, `plot_solution` | `ml_classification_regression_and_sdm.md` |
| Cartographic mapping | `rsgispy.mapping.*` | `create_raster_img_map`, `create_thematic_raster_map`, `create_shaded_cmap_img_map`, `add_hillshade`, `create_vec_lyr_map`, `layout.create_map_panels` (maps side by side, one legend), `add_contextily_basemap`, `add_categorical_legend`, `MapScaleBar`, `MapNorthArrow` | `tools_mapping_dataaccess_and_cli.md` |
| Satellite / OSM data access | `rsgispy.dataaccess.*` | `copernicus_odata`, `nasa_cmr`, `openstreetmap`, `planet_data_api`, `usgs_m2m` | `tools_mapping_dataaccess_and_cli.md` |
| Drone flightline & EXIF utilities | `rsgispy.droneutils` | `split_photos_by_time`, `create_flightline_vec`, `define_extern_gps_in_imgs` | `tools_mapping_dataaccess_and_cli.md` |
| General & sensor tools | `rsgispy.tools.*` | `sensors` (`read_landsat_mtl_to_dict`, `read_sen2_l2a_mtd_to_dict`), `geometry`, `utm`, `projection`, `dates`, `files`, `tables`, `thresholding`, `stats`, `plotting` (`plot_img_histogram`, `plot_2d_img_histogram`, `plot_qq`) | `tools_mapping_dataaccess_and_cli.md` |
| Command-line tools | `rsgispy.cli.*` | `rsgispyinfo`, `rsgisimginfo`, `rsgiscalcimgstats`, `rsgisvectools`, `rsgisbatchconvert2cog`, `rsgisbuildimglut`, `rsgischips`, `rsgischkgdalfile`, `rsgisfilehash`, `rsgisproj`, `rsgisuserpassfile`, `rsgiswgs84imgres`, `rsgiscopybandnames` | `tools_mapping_dataaccess_and_cli.md` |

## Essential Patterns

### 1. Band Maths (Single & Multi-Output `pymu-eval`)

Separate multiple output bands with **top-level commas** (commas inside `min(...)`, `max(...)`, `avg(...)` stay function arguments). Both existing band re-assignments and new intermediate variables (`ndvi = ...`) emit an output band and persist for later outputs:

```python
import rsgispy
from rsgispy.imagecalc.maths import BandDefn, band_maths

band_defs = [
    BandDefn(band_name="red", input_img="s2.tif", img_band=3),
    BandDefn(band_name="nir", input_img="s2.tif", img_band=4),
    BandDefn(band_name="swir1", input_img="s2.tif", img_band=5),
]
band_maths(
    output_img="veg_stack.tif",
    exp=(
        "ndvi = (nir - red) / (nir + red + 1e-6), "
        "(nir - swir1) / (nir + swir1 + 1e-6), "
        "ndvi >= 0.5 ? 1 : 0"
    ),
    band_defs=band_defs,
    band_names=["NDVI", "NDWI_Gao", "VegMask"],
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_32FLOAT,
)
```

### 2. Optical & SAR Spectral Indices

```python
import rsgispy
from rsgispy.imagecalc.calcindices import calc_indices, calc_sar_indices

# Optical: Sentinel-2 L2A scaled by 10000 -> int16 scaled by 1000
calc_indices(
    input_img="s2_sr.tif",
    output_img="optical_indices.tif",
    band_names={1: "blue", 2: "green", 3: "red", 4: "re1", 5: "nir", 6: "swir1", 7: "swir2"},
    indices=["NDVI", "NDWI_McFeeters", "MNDWI", "EVI", "MVI", "NDMaI"],
    in_gain=10000.0,
    out_gain=1000.0,
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_16INT,
)

# SAR: Dual-pol Sentinel-1 in dB (auto-converts dB <-> linear power per index)
calc_sar_indices(
    input_img="s1_grd_db.tif",
    output_img="sar_indices.tif",
    band_names={1: "vv", 2: "vh"},
    indices=["RVI_VV_VH", "DpRVIc_VV_VH", "DPSVI", "VDDPI", "CR_VH_VV_dB", "SDWI"],
    in_units="dB",
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_32FLOAT,
)
```

### 3. Sentinel-2 L2A Ingestion & CloudSEN12 Cloud Masking

```python
import rsgispy
from rsgispy.imagecalibration.sensorlvl2data import create_stacked_sen2_esa_l2a_img
from rsgispy.imagecalibration.cloudmasking import apply_cloudsen12_s2_sref_cloud_mask

create_stacked_sen2_esa_l2a_img(
    input_safe="S2A_MSIL2A_...SAFE",
    out_dir="s2_out",
    tmp_dir="s2_tmp",
    inc_cloudsen12_img=True,
)
# Uses the *_cloudsen12_sref.tif (12 bands: B01..B8A, B09, B11, B12)
apply_cloudsen12_s2_sref_cloud_mask(
    input_img="s2_out/scene_cloudsen12_sref.tif",
    output_img="s2_out/scene_cloudsen12_mask.tif",
    model_name="cloudsen12l2a",
    scale_factor=10000.0,
)
```

### 4. Vector Attribute Maths (Single & Multi-Output)

```python
from rsgispy.vector.attrs import vector_maths

vector_maths(
    vec_file="plots.gpkg",
    vec_lyr="plots",
    out_col=["agb_t", "carbon_t"],
    exp="agb = density * area_ha, agb * 0.47",
    out_vec_file="plots_out.gpkg",
    out_vec_lyr="plots",
)
```

### 5. In-Memory `TileGraph` Pipeline (Indices + Filter + Stats in One Pass)

```python
from rsgispy.imagecalc.calcindices import calc_indices_node
from rsgispy.imagefilter.stats import stddev_filter_node
from rsgispy.imageprocess import DiskSink, RasterSource, SelectBands, SetBandNames, StackBands, StatsSink, TileGraph

src = RasterSource("sen2.tif")
indices = calc_indices_node(src, {2: "green", 3: "red", 8: "nir", 9: "swir1"}, ["NDVI", "GMNDWI"])
texture = SetBandNames(stddev_filter_node(SelectBands(src, [8]), filter_size=5), ["NIR_sd5"])
features = StackBands([src, indices, texture], no_data_val=-999)

stats = TileGraph([DiskSink(features, "features.tif"), StatsSink(indices, bins=50, name="idx_stats")]).run(n_jobs=-1)
```

### 6. Supervised Pixel Classification & Thematic Cartography

```python
from sklearn.ensemble import RandomForestClassifier
import rsgispy.classification.classsklearn as csk
import rsgispy.mapping.layout as map_layout
from rsgispy.classification.classdata import ClassificationConfig, ClassInfoObj, ImageBandInfo, extract_and_split_class_samples
from rsgispy.imageutils.metadata import get_band_names

cfg = ClassificationConfig(
    [ImageBandInfo("sen2.tif", name="sen2", bands=list(range(1, 11)), band_names=get_band_names("sen2.tif"))],
    {"Forest": ClassInfoObj(1, "train.gpkg", "Forest", colour=(0, 120, 0)),
     "Water": ClassInfoObj(2, "train.gpkg", "Water", colour=(0, 0, 255))},
)
extract_and_split_class_samples(cfg, test_prop=0.2, valid_prop=0.2, out_train_file="train.parquet", out_test_file="test.parquet", out_valid_file="valid.parquet", rnd_seed=42)
clf = csk.perform_sklearn_classifier_param_search(cfg, RandomForestClassifier(random_state=42), "train.parquet", {"n_estimators": [50, 100]}, cv=5)
csk.train_sklearn_classifier(cfg, clf, "train.parquet", test_data="test.parquet", valid_data="valid.parquet", out_model_file="rf.joblib")
csk.apply_sklearn_classifier(cfg, "rf.joblib", "vmsk.tif", 1, output_img="cls.tif", out_conf_img="conf.tif")
fig, axs = map_layout.create_map_panels([map_layout.MapPanel("rgb", "sen2.tif", bands=[8, 9, 3], title="Sentinel-2"), map_layout.MapPanel("thematic", "cls.tif", title="Land Cover")], legend_title="Class")
```

## RSGISLib Migration Pitfalls (Avoid These Mistakes)

- **Default format**: Default `gdalformat` across `rsgispy` is `"GTIFF"` (not `"KEA"`).
- **British English identifiers**: Several constants, functions, and kwargs use British spelling:
  - `rsgispy.INTERP_NEAREST_NEIGHBOUR` (and `RSGIS_INTERP_*` aliases do not exist; use `rsgispy.INTERP_*`).
  - `keep_centre_on_tie` (`apply_majority_filter`), `copy_colour_table` (`classpostprocess`), `define_colour_table` / `get_colour_tab_info` (`imageutils.colourtable`), `colour` / `alt_colour` / `box_colour` / `swatch_edge_colour` / `colour_lut` (`mapping`, `ClassInfoObj`), `normalise_*` / `equalise_smpls` / `polygonise_*` / `vectorise_*` / `rasterise_*` / `categorise_aspect`.
  - `optimise_*` (`classcatboost`, `classlightgbm`, `classxgboost`, `regcatboost`, `reglightgbm`, `regxgboost`).
- **Single-class SDM naming**: Use `fit_sklearn_sgl_cls_mdl`, `fit_kfold_sklearn_sgl_cls_mdls`, `pred_sklearn_sgl_cls_mdl_prob`, `pred_sklearn_sgl_cls_mdl_cls`, `pred_ensemble_sklearn_sgl_cls_mdls_prob`, `pred_ensemble_sklearn_sgl_cls_mdls_cls` (not `singcls` or `single_class`).
- **Raster maths**: Use `rsgispy.imagecalc.maths.band_maths` / `image_band_math` (not `bandMath` or `imageMath`).
- **Calibration**: Use `rsgispy.imagecalibration` (`radiometry`, `solarangles`, `sensorlvl1data`, `sensorlvl2data`, `cloudmasking`) rather than `rsgislib.imagecalibration`; `radiance_to_toa_refl`, `perform_dos_calc`, and `landsat_thermal_rad_to_brightness` require explicit parameters / `LandsatThermalCoeffs`.
- **Zonal stats**: Use `rsgispy.zonalstats.polygon.calc_zonal_band_stats_file` / `calc_zonal_band_stats` and `rsgispy.zonalstats.point.ext_point_band_values_file` (not `calc_poly_zonal_stats` or `extract_img_vals_at_pts`).
- **Elevation**: Use `rsgispy.elevation.terrain.slope` / `aspect` (not `calc_slope` / `calc_aspect`), and `rsgispy.elevation.hydrology` (note `allow_pure_python=False` raises `RSGISPyException` if Numba is missing for priority-queue/topological kernels unless `allow_pure_python=True`).
- **Image filters**: Prefix `apply_*` in `rsgispy.imagefilter.{stats,smooth,edge,sar,texture}` or fuse in-memory with `FilterStep` + `apply_filter_chain`. To chain filters with other tile-graph nodes, use the node builders (`median_filter_node`, `lee_filter_node`, `sobel_filter_node`, ... — the `apply_*` name without `apply_`, plus `_node`) with `RasterSource` / `SelectBands` / `StackBands` / `BandMathOp` → `DiskSink` → `TileGraph(...).run()`.
- **Block size**: The default processing block size is 256 (`rsgispy.imageprocess.DEFAULT_BLOCK_SIZE`; was 512 up to 0.3); `TileGraph` and `apply_filter_chain` use it when `block_size=None`.
- **Morphology**: Under `rsgispy.imagemorphology` (not `rsgispy.morphology`).
- **Composites**: `rsgislib.imageutils.imagecomp.create_max_ndvi_composite` / `create_max_ndvi_ndwi_composite` are in `rsgispy.imageutils.composite` (`red_band`, `nir_band`, `swir_band` instead of `r_band`, `n_band`, `s_band`; no `tmp_dir` or reference image: inputs must share one grid; `out_ref_img` is a GeoTIFF with a colour table, not a RAT). `rastergis.set_class_names_colours` -> `imageutils.colourtable.set_thematic_classes`; `segmentation.label_pixels_from_cluster_centres` -> `clustersklearn.apply_img_pixel_clusterer`; `imagecalc.get_2d_img_histogram` -> `imagecalc.stats.get_img_2d_histogram` (returns arrays).
- **Vector ops**: Under `rsgispy.vector.{io,create,geoms,attrs,stats,selection}` (not `vectorutils` or `vectorattrs`).
- **Optical index disambiguation**: Use `NDWI_McFeeters` for `(green - nir) / (green + nir)`, `NDWI_Gao` (or `NDMI`) for `(nir - swir1) / (nir + swir1)`, and `NDMaI` for `(swir2 - green) / (swir2 + green)`.

## Tutorial Code Examples

Complete, runnable examples distilled from all 13 sections of the official [rsgispy-tutorials](https://github.com/remotesensinginfo/rsgispy-tutorials) repository live in two bundled reference files:

| Tutorial Section | Topics Covered | Reference File |
| --- | --- | --- |
| `01_getting_started` | Metadata, `band_maths`, `calc_indices`, `set_thematic_classes`, `create_map_panels` | `tutorial_examples_raster_spectral_and_hydro.md` |
| `02_making_maps` | `rsgispy_plot_style`, stretches, `MapPanel`s, north arrows, contextily, choropleths, bboxes | `tutorial_examples_raster_spectral_and_hydro.md` |
| `03_vector_data_and_zonal_stats` | `ext_point_band_values`, polygon zonal stats, random/orthogonal points, semivariograms | `tutorial_examples_raster_spectral_and_hydro.md` |
| `04_image_classification` | Rule-based, KMeans/MeanShift, supervised RF, OBIA (`shepherd_segmentation` + `classsegments`), XGBoost + Boruta/RFECV/Optuna/SHAP/Sobol | `tutorial_examples_ml_and_case_studies.md` |
| `05_regression` | CQV/correlation/VIF/LassoLars feature selection, linear eqs/`band_maths`, jackknife/k-fold, ExtraTrees + residual diagnostics | `tutorial_examples_ml_and_case_studies.md` |
| `06_change_detection` | Class transitions, `find_class_kurt_skew_outliers`, CVA, SFA, IR-MAD, ensemble agreement | `tutorial_examples_raster_spectral_and_hydro.md` |
| `07_spectral_analysis` | Continuum removal, Savitzky-Golay/moving average, MNF, PPI, endmember extraction, FCLS & RMSE | `tutorial_examples_raster_spectral_and_hydro.md` |
| `08_hydrology` | `condition_dem`, flow dir/acc, stream order/vectorisation, pour points, watersheds, HAND, flood, TWI/SPI/LS | `tutorial_examples_raster_spectral_and_hydro.md` |
| `09_tile_graph_workflows` | Single-pass `TileGraph` with indices, texture filter, `SampleSink`, RF `predict_raster_node`, `majority_filter_node`, `StatsSink`, `ZonalStatsSink` | `tutorial_examples_raster_spectral_and_hydro.md` |
| `10_case_study_icesat2_bathymetry` | Medoid/geomedian/percentile/quality composites, ICESat-2 point sampling, per-scene & ensemble RF depth | `tutorial_examples_ml_and_case_studies.md` |
| `11_case_study_species_distribution` | Spatial thinning, pseudo-absences, `SpatialBlockKFold`, MaxEnt AICc tuning, Boyce/null/Moran's I, XAI, MESS/ExDet, climate scenarios | `tutorial_examples_ml_and_case_studies.md` |
| `12_downloading_data` | `copernicus_odata`, `nasa_cmr` (ATL08/GEDI/MODIS), `usgs_m2m`, `planet_data_api` | `tutorial_examples_raster_spectral_and_hydro.md` |
| `13_case_study_wetland_mapping` | TropWet endmembers & unmixing, HySime/HFC/VCA/N-FINDR/PPI, EAR/IES libraries, MESMA, AutoMCU, in-memory `TileGraph` sensitivity | `tutorial_examples_ml_and_case_studies.md` |

## Workflow Guides

For multi-step analyses, follow the step order of the matching guide in the rsgispy docs (`docs/guides/<name>.rst`). Each guide's code comes from a tested script in `docs/examples/<name>.py` with a `run_workflow(...)` function, so the call sequences there are known to work:

| Task | Guide |
| --- | --- |
| Port RSGISLib scripts | `migrating_from_rsgislib` |
| Download, stack, cloud-mask Sentinel-2; composites; COGs | `analysis_ready_data` |
| Shift / tie-point / GCP co-registration | `image_coregistration` |
| Pixel classification: feature selection, model interpretation, accuracy | `pixel_classification_workflow` |
| Pixel regression with prediction intervals | `pixel_regression_workflow` |
| Object-based (segment) classification / regression | `segment_ml_workflow` |
| Differencing, CVA, IR-MAD, class outliers | `change_detection` |
| Species distribution modelling | `species_distribution_modelling` |
| Linear unmixing with automatic endmembers; TropWet wetland mapping | `spectral_unmixing` |
| SAR speckle filters, SAR indices, texture | `sar_processing` |
| DEM conditioning, flow, streams, catchments, HAND, TWI | `hydrology_workflow` |
| Multi-criteria analysis with `band_maths` | `multi_criteria_analysis` |
| Polygon / point / label-raster zonal stats, hex grids | `zonal_stats_and_vectors` |
| Map figures, legends, scale bars, insets | `making_maps` |
| Block processing, `TileGraph`, VRTs, tiling, `n_jobs` | `large_rasters` |
| Chaining operations in memory: `*_node` builders, `FilterStep`, custom `WindowOp`/`PointwiseOp`/`TileNode`, `SampleSink`, `StatsSink`/`ZonalStatsSink`, `norm_params_from_stats`, `run(n_jobs=...)` | `tile_graph` |

For step-by-step examples on real data (Sentinel-2, Landsat, a DEM, HyMap, lidar, ICESat-2, species sightings), point users to the rsgispy tutorials: https://github.com/remotesensinginfo/rsgispy-tutorials (Jupyter notebooks, data via Git LFS; `docs/tutorials.rst` lists the notebooks and the matching guides).

Workflow notes from the guides:
- Pass `no_data_val=` (and `calc_stats=True` if wanted) to `band_maths`; the expression must still produce the no-data value (e.g. `"b1 == 0 ? -9999 : b1 * 2"`).
- `hydrology.flow_accumulation` records its units in the raster (tag `RSGISPY_FLOW_ACC_UNITS`); `extract_streams(..., threshold_units=..., acc_units="auto")` converts the threshold, so cells and m² accumulations both work. For an untagged accumulation in m², pass `acc_units="area"`. `calc_twi` / `calc_spi` / `calc_ls_factor` need specific catchment area (m²/m), not a raw accumulation, and raise if given a tagged accumulation.
- `changedetect` functions treat a pixel as valid only when **both** dates have data; pass `valid_msk_img` to add cloud masks; invalid pixels get `out_no_data_val` (-9999 by default). CVA / SFA / IR-MAD return a dict (`threshold`, `threshold_method`, `n_valid`, `n_change`; SFA/MAD also `n_iter`, `converged`, `last_change`) and warn when the iterations do not converge; their binary map is thematic (`0` no change, `1` change, `255` no data) and the distance image is centred on the threshold by default for CVA/SFA (`centre_on_threshold`), not for MAD; K-means thresholds are seeded (`rnd_seed=42`).
- Class maps: name and colour the classes with `imageutils.colourtable.set_thematic_classes(img, {1: ("Water", "#1f78b4"), ...})` (thematic flag, colour table, class names stored in the GeoTIFF, statistics and pyramids in one call; read back with `get_thematic_classes`) instead of `set_img_thematic` + `define_colour_table` + `pop_thmt_img_stats`; in a tile graph pass `classes=` to `DiskSink`.
- Regression assessment: `regsklearn.perform_kfold_fit` (repeated k-fold, `groups=` keeps plots together) + `summarise_kfold_metrics`, or `perform_jackknife_fit` for small samples; `calc_reg_metrics` also gives `mse`, `nrmse`, `nrmse_range`, `nbias` (%).
- Maps side by side (image + classifications, distance + change over the image): `mapping.layout.create_map_panels([...panel dicts...], bbox=..., legend_title=...)` instead of `plt.subplots` + several map calls + a hand-placed legend; spectra plots: `imagespectral.spectra.plot_spectra`; continuum removal: `imagespectral.spectra.calc_continuum_removal`; two images identical: `imagecalc.comparison.are_imgs_equal(a, b, flt_dif=0)` -> `(bool, prop)`.
- Combine segment and pixel training samples with `classdata.combine_cls_samples` / `regdata.combine_reg_samples` (not `pandas.concat`); apply a clusterer fitted on one image to another with `clustersklearn.apply_img_pixel_clusterer`.
- Pixel samples: images/VRTs that mix data types can be sampled. Pass `group_col="train_grp"` to `extract_and_split_class_samples` / `extract_and_split_reg_samples` so whole polygons go to train/test/valid, and pass `rsgispy.ml.cv` splitters to `perform_sklearn_*_param_search` with `groups=` / `coords=`.
- Tile graphs (`large_rasters` step 5; table of all chainable operations in docs `rsgispy_imageprocess` "Chainable operations"):
  - **Tile-local rule**: only operations whose output pixel depends on input pixels within a fixed radius and on parameters known before the run are nodes (filters, indices, value transforms, masks, change detection, terrain/illumination, morphology, majority filter, model prediction). Segmentation, hydrology, distance, sieve, `shadow_mask` and warping are not; whole-image parameters (PCA, normalisation, GLCM range) are computed first (two passes).
  - **Builders**: `<function without apply_>_node(source, <processing params>, *, no_data_val=None, name=None)` next to each file-based function; file options go on `DiskSink`; filters also have `FilterStep` kinds. `no_data_val=None` uses the input node's no-data value (a `RasterSource` has the file's); `SetNoData(src, None)` turns no-data handling off, `SetNoData(src, v)` / `RasterSource(path, nodata=v)` sets one.
  - **Statistics**: `StatsSink(node, bins=..., hist_range=..., name="s")` gives per-band count/min/max/mean/std (+ histogram) in the same pass (`TileGraph(...).run()["s"]`, a `RasterStats`); `ZonalStatsSink(labels, values)` gives a per-label DataFrame. Two-pass normalisation without a file: `norm_params_from_stats(stats, method="zscore")` -> `img_norm_params_node(node, params)`.
  - **Training samples**: `SampleSink(features, labels, max_per_class=5000, name="s")` returns a sample DataFrame (`class_name, out_cls_id, internal_cls_id, x, y, <band names>`) tile by tile; the subset is the same for any block size / `n_jobs`. Give stacked features unique names with `StackBands(..., band_names=[...])` or `SetBandNames`. When stacked inputs have different no-data values (S2 `0`, an index `-999`), pass `StackBands([...], no_data_val=-999)` (or `'auto'`) so every band of a pixel invalid in any input is masked; otherwise the stack has no no-data value (a warning says so).
  - **Output types**: `DiskSink` without `datatype` writes the node's type (integer/float32 kept, float64 -> float32), so class maps from `majority_filter_node(..., dtype=np.uint8)` or thematic `predict_raster_node` are uint8 without `datatype=`. `DiskSink(cls, "cls.tif", classes={1: ("Water", "#1f78b4")})` (or `colour_table=` / `thematic=True`) writes a thematic file with colour table, class names and thematic statistics.
  - **Parallel**: `TileGraph(...).run(n_jobs=4)` runs tiles on threads with identical results (3-7x faster on large images); default `n_jobs=1`.
  - **Block size**: 256 (`get_default_block_size()`), used by `TileGraph`, `apply_filter_chain` and the file-based wrappers.
- Unmixing outputs use `out_no_data_val=-9999.0` (a fraction of 0 is valid); pixels with any band ≤ 0 are not unmixed. `ImageBandRescale.no_data_val=None` uses the input band's no-data value.

## Detailed Reference Documentation

Read the relevant reference file(s) in `references/` when writing non-trivial workflows:
- `references/raster_and_indices.md` — Top-level `BBox` / `imageprocess` / `TileGraph`, `band_maths`, all 97 optical & 63 SAR indices (equations + bands + params), `imagecalc.*` (`stats`, `percentiles`, `rescale`, `comparison`, `distance`, `encoding`, `fill`, `leastcostpath`, `calc_pt_win_smpls`), and all `imageutils.*` submodules.
- `references/calibration_registration_and_spectral.md` — `imagecalibration` (radiometry, solar angles, Landsat C2 L1/L2, Sentinel-2 L2A, CloudSEN12), `imageregistration` (`shift`, `tiepoints`, `warping`), `changedetect`, and `imagespectral`.
- `references/elevation_segmentation_and_filters.md` — `elevation` (`terrain`, `illumination`, `geomorphons`, `filtering`, `fusion`, `roughness`, `hydrology`), `segmentation` (`clump`, `shepherd`, `region_merge`, `slic`, `graph`, `watershed`, `tiling`, `utils`), `imagefilter`, and `imagemorphology`.
- `references/vector_and_zonalstats.md` — `vectorprocess` and all `vector.{io,create,geoms,attrs,stats,selection}` and `zonalstats.{polygon,point}` APIs.
- `references/ml_classification_regression_and_sdm.md` — `ml` (incl. `ml.chips` CNN training-chip datasets), `classification` (sklearn/GBDT/clustering/accuracy/post-processing/features), `regression`, and `modelling.species_distribution`.
- `references/tools_mapping_dataaccess_and_cli.md` — `mapping`, `dataaccess`, `droneutils`, all 29 `tools.*` modules, and all 13 CLI tools with exact flags.
- `references/tutorial_examples_raster_spectral_and_hydro.md` — End-to-end tutorial examples from `01_getting_started`, `02_making_maps`, `03_vector_data_and_zonal_stats`, `06_change_detection`, `07_spectral_analysis`, `08_hydrology`, `09_tile_graph_workflows`, and `12_downloading_data`.
- `references/tutorial_examples_ml_and_case_studies.md` — End-to-end tutorial examples from `04_image_classification`, `05_regression`, `10_case_study_icesat2_bathymetry`, `11_case_study_species_distribution`, and `13_case_study_wetland_mapping`.
