# Tutorial Code Examples: Classification, Regression & Case Studies (Bathymetry, SDM, Wetlands)

Self-contained, runnable examples distilled from sections `04`, `05`, `10`, `11`, and `13` of the official [rsgispy-tutorials](https://github.com/remotesensinginfo/rsgispy-tutorials) notebooks (matching `rsgispy` v0.5.1).

---

## `04_image_classification` — Rule-Based, Unsupervised, Supervised, OBIA & XGBoost XAI

### 4a. Rule-Based & Unsupervised Classification (`01`–`02`)

```python
import rsgispy
import rsgispy.mapping.layout as map_layout
from sklearn.cluster import BisectingKMeans, KMeans, MiniBatchKMeans
from rsgispy.classification.classdata import ImageBandInfo
from rsgispy.classification.clustersklearn import (
    apply_img_pixel_clusterer,
    img_pixel_sample_cluster,
)
from rsgispy.imagecalc.calcindices import calc_indices
from rsgispy.imagecalc.maths import BandDefn, band_maths
from rsgispy.imageutils.colourtable import (
    define_colour_table,
    get_colour_tab_info,
    set_thematic_classes,
)
from rsgispy.imageutils.metadata import get_band_names
from rsgispy.tools.plotting import plot_img_histogram

input_img = "sen2_2018.tif"
vmsk_img = "sen2_2018_vmsk.tif"

# 1. Compute indices and inspect thresholds for rule-based classification
indices_img = "sen2_indices.tif"
calc_indices(
    input_img,
    indices_img,
    band_names={2: "green", 3: "red", 8: "nir", 9: "swir1"},
    indices=["NDVI", "GMNDWI"],
    no_data_val=0,
    out_no_data_val=-999,
)
fig, ax = plot_img_histogram(indices_img, img_band=2, n_bins=200, val_range=(-1, 1), x_label="MNDWI")

band_defns = [
    BandDefn("vmsk", vmsk_img, 1),
    BandDefn("ndvi", indices_img, 1),
    BandDefn("ndwi", indices_img, 2),
    BandDefn("red", input_img, 3),
    BandDefn("nir", input_img, 8),
    BandDefn("swir1", input_img, 9),
]
rule_cls_img = "rule_cls.tif"
band_maths(
    rule_cls_img,
    "vmsk==0 ? 0 : (ndwi>-0.25 ? 9 : ((ndwi>-0.45 && ndvi>0.6) ? 3 : ((ndwi>-0.5 && ndvi<0.5) ? 2 : 0)))",
    band_defns,
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_8UINT,
)
set_thematic_classes(
    rule_cls_img,
    {2: ("Bare_Rock_Sand", "#e31a1c"), 3: ("Conifer_Forest", "#33a02c"), 9: ("Water", "#0000ff")},
)

# 2. Unsupervised pixel clustering (MeanShift bandwidth estimation or KMeans / MiniBatchKMeans / BisectingKMeans)
img_band_info = [ImageBandInfo(input_img, name="sen2", bands=list(range(1, 11)), band_names=get_band_names(input_img))]

ms_model = img_pixel_sample_cluster(
    img_band_info,
    "clusters_meanshift.tif",
    clusterer=None,  # None selects MeanShift
    n_img_smpl=100,
    max_samples=10000,
    no_data_val=0,
    use_mean_shift_est_band_width=True,
    mean_shift_quantile=0.1,
    return_model=True,
)

kmeans_2018_img = "clusters_kmeans_2018.tif"
img_pixel_sample_cluster(
    img_band_info,
    kmeans_2018_img,
    clusterer=KMeans(n_clusters=10, max_iter=200, n_init=10, random_state=42),
    n_img_smpl=100,
    no_data_val=0,
    rnd_seed=42,
    out_model_file="kmeans_model.joblib",
)

# Apply the fitted 2018 clusterer to a 2021 scene and copy the 2018 colour table so cluster IDs match visually
kmeans_2021_img = "clusters_kmeans_2021.tif"
apply_img_pixel_clusterer("sen2_2021.tif", "kmeans_model.joblib", kmeans_2021_img, no_data_val=0)
clrs_2018 = get_colour_tab_info(kmeans_2018_img)
define_colour_table(
    kmeans_2021_img,
    {val: (c["red"], c["green"], c["blue"]) for val, c in clrs_2018.items() if val > 0},
)
```

### 4b. Supervised Pixel & Object-Based (OBIA) Classification (`03`–`04`)

```python
import geopandas
import pandas
from sklearn.ensemble import RandomForestClassifier
import rsgispy.classification.classsegments as cseg
import rsgispy.classification.classsklearn as csk
import rsgispy.mapping.layout as map_layout
from rsgispy.classification.classdata import (
    ClassificationConfig,
    ClassInfoObj,
    ImageBandInfo,
    combine_cls_samples,
    extract_class_training_samples,
    split_class_samples,
    write_cls_config,
)
from rsgispy.imageutils.metadata import get_band_names
from rsgispy.mapping.legend import add_categorical_legend, save_categorical_legend_img
from rsgispy.segmentation.shepherd import shepherd_segmentation
from rsgispy.vector.create import polygonise_raster_to_vec_lyr

input_img = "sen2_2018.tif"
in_msk_img = "sen2_2018_vmsk.tif"
vec_train_file = "training.gpkg"

classes = {
    "Conifer_Forest": (3, "Conifer_Forest", (0, 105, 16)),
    "Deciduous_Forest": (4, "Deciduous_Forest", (62, 168, 78)),
    "Water": (9, "Water_Training", (0, 0, 255)),
}
class_info = {
    name: ClassInfoObj(out_id=cid, vec_file=vec_train_file, vec_lyr=lyr, colour=clr)
    for name, (cid, lyr, clr) in classes.items()
}
img_band_info = [ImageBandInfo(input_img, name="sen2", bands=list(range(1, 11)), band_names=get_band_names(input_img))]

# --- Pixel-based workflow ---
cls_cfg = ClassificationConfig(img_band_info, class_info)
write_cls_config("cls_config.json", cls_cfg)

smpls_df = extract_class_training_samples(cls_cfg, out_file="cls_smpls_all.parquet", poly_id_col="train_grp")
train_df, test_df, valid_df = split_class_samples(
    smpls_df, n_train=350, n_valid=50, n_test=50,
    out_train_file="train.parquet", out_valid_file="valid.parquet", out_test_file="test.parquet", rnd_seed=42,
)

sk_clf = csk.perform_sklearn_classifier_param_search(
    cls_cfg, RandomForestClassifier(random_state=42), "train.parquet",
    param_space={"n_estimators": [50, 100, 200], "max_depth": [4, 8, 12, 16]},
    search_method="grid", cv=5, n_jobs=-1, rnd_seed=42,
)
metrics = csk.train_sklearn_classifier(
    cls_cfg, sk_clf, "train.parquet", test_data="test.parquet", valid_data="valid.parquet",
    out_model_file="rf_classifier.joblib",
)
csk.apply_sklearn_classifier(
    cls_cfg, "rf_classifier.joblib", in_msk_img, 1,
    output_img="pxl_cls.tif", out_score_img="pxl_score.tif", gdalformat="GTIFF",
)
save_categorical_legend_img("legend.png", classes_info=cls_cfg, ncols=2)

# --- Object-based (segment) workflow ---
segs_img = "segs.tif"
shepherd_segmentation(input_img, segs_img, n_clusters=60, min_pixels=50, bands=[8, 9, 3], sampling=100, no_data_val=0, rnd_seed=42)
polygonise_raster_to_vec_lyr(segs_img, "segs.gpkg", "segs", img_band=1, mask_img=segs_img, mask_band=1, out_format="GPKG")

cls_cfg = cseg.create_cls_segment_features(
    cls_cfg, segs_img, "segs_feats.parquet",
    out_cfg_file="cls_seg_config.json", stats=["mean"], shape_metrics=[],
    band_opts={"sen2": {"no_data_val": 0}}, overwrite=True,
)
seg_smpls_df = cseg.extract_class_segment_samples("cls_seg_config.json", out_file="seg_smpls.parquet")

# Optional: augment rare classes by combining segment samples with pixel samples sharing feature names
feat_cols = cls_cfg.seg_info.feature_cols
pxl_band_info = [ImageBandInfo(input_img, name="sen2", bands=list(range(1, 11)), band_names=feat_cols)]
pxl_smpls_df = extract_class_training_samples(pxl_band_info, class_info)
combined_df = combine_cls_samples([seg_smpls_df, pxl_smpls_df], feat_cols=feat_cols, source_names=["segment", "pixel"], source_col="source")

cseg.apply_sklearn_classifier_segments(
    "cls_seg_config.json", "rf_seg_classifier.joblib", "segs_cls.parquet",
    out_probs="max", copy_cols=[], overwrite=True,
)
cseg.rasterise_segment_classification("cls_seg_config.json", "segs_cls.parquet", "seg_cls.tif", gdalformat="GTIFF")
```

### 4c. Mangrove Classification, Feature Selection, Optuna XGBoost & Interpretation (`05`)

From `04_image_classification/05_mangrove_classification_interpretation.ipynb`:

```python
import os
import xgboost
import rsgispy
import rsgispy.classification.classfeatures as cf
import rsgispy.classification.classxgboost as cxgb
from rsgispy.classification.classdata import (
    ClassificationConfig,
    ClassInfoObj,
    ImageBandInfo,
    extract_and_split_class_samples,
)
from rsgispy.imagecalc.calcindices import calc_indices
from rsgispy.imagecalc.maths import BandDefn, band_maths
from rsgispy.imageutils.colourtable import set_thematic_classes
from rsgispy.imageutils.masking import gen_valid_mask
from rsgispy.imageutils.rasterise import rasterise_vec_lyr

input_img = "LS5TM_1997_subset.tif"
refl_names = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
indices = ["NDVI", "EVI", "SAVI", "NDWI", "MNDWI", "NDMI", "NBR", "CMRI", "MVI", "MMRI", "AWEI_sh"]

idx_img = "LS5TM_1997_indices.tif"
calc_indices(input_img, idx_img, band_names={1: "blue", 2: "green", 3: "red", 4: "nir", 5: "swir1", 6: "swir2"}, indices=indices, in_gain=1000)

img_band_info = [
    ImageBandInfo(input_img, name="sref", bands=[1, 2, 3, 4, 5, 6], band_names=refl_names),
    ImageBandInfo(idx_img, name="idx", bands=list(range(1, len(indices) + 1)), band_names=indices),
]
class_info = {
    "mangroves": ClassInfoObj(out_id=1, vec_file="training/mangroves.geojson", colour=(0, 255, 0)),
    "other_terrestrial": ClassInfoObj(out_id=2, vec_file="training/other_terrestrial.geojson", colour=(180, 180, 180)),
    "water": ClassInfoObj(out_id=3, vec_file="training/water.geojson", colour=(0, 0, 255)),
}
cls_cfg = ClassificationConfig(img_band_info, class_info)
train_df, test_df, valid_df = extract_and_split_class_samples(
    cls_cfg, test_prop=0.2, valid_prop=0.2,
    out_train_file="train.parquet", out_test_file="test.parquet", out_valid_file="valid.parquet",
    max_cls_smpls=20000, rnd_seed=42,
)

# Exploratory box plots, Spearman correlation, VIF, Boruta-SHAP & RFECV
cf.comparison_box_plots("train.parquet", cls_cfg, out_dir="feature_plots")
cf.correlation_matrix("train.parquet", cls_cfg, method="spearman", out_plt_file="corr.png")
vif_feats, vif_sel = cf.select_features_vif("train.parquet", cls_cfg, vif_threshold=10.0, return_vif=True)

xgb_tmpl = xgboost.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42)
boruta_feats, boruta_df = cf.select_features_boruta_shap(
    cls_cfg, "train.parquet", sk_classifier=xgb_tmpl, feature_cols=vif_feats,
    n_trials=20, subsample_n_smpls=2000, rnd_seed=42, return_scores=True,
)
rfe_feats, rfe_df = cf.select_features_rfe(
    cls_cfg, xgb_tmpl, "train.parquet", feature_cols=vif_feats,
    use_cv=True, cv=5, scoring="f1_macro", rnd_seed=42, return_scores=True,
)
sel_feats = list(boruta_feats)

# Optuna optimisation, training & prediction within habitat mask
xgb_opt, opt_res = cxgb.optimise_xgboost_multiclass_classifier(
    cls_cfg, "train.parquet", valid_data="valid.parquet", feature_cols=sel_feats,
    n_trials=30, early_stopping_rounds=20, rnd_seed=42, return_results=True,
)
xgb_mdl, sel_metrics = cxgb.train_xgboost_multiclass_classifier(
    cls_cfg, "train.parquet", test_data="test.parquet", xgb_classifier=xgb_opt,
    feature_cols=sel_feats, out_model_file="xgb_mdl.json",
)

rasterise_vec_lyr("mangrove_habitat.geojson", None, input_img, "hab.tif", burn_val=1)
gen_valid_mask(input_img, "vmsk.tif", no_data_val=0.0)
band_maths("analysis_msk.tif", "(vld==1)&&(hab==1)?1:0", [BandDefn("vld", "vmsk.tif", 1), BandDefn("hab", "hab.tif", 1)], datatype=rsgispy.TYPE_8UINT)

cxgb.apply_xgboost_multiclass_classifier(
    cls_cfg, "xgb_mdl.json", "analysis_msk.tif", 1,
    output_img="mangrove_cls.tif", out_score_img="mangrove_score.tif",
)
set_thematic_classes("mangrove_cls.tif", {c.out_id: (k, c.colour) for k, c in class_info.items()})

# Model interpretation: permutation importance, SHAP (per-class), Sobol sensitivity & response curves
perm_df = cf.calc_feature_importance(cls_cfg, xgb_mdl, "test.parquet", feature_cols=sel_feats, method="permutation", scoring="accuracy", n_repeats=10, rnd_seed=42)
shap_df = cf.calc_shap_feature_contributions(
    cls_cfg, xgb_mdl, "train.parquet", feature_cols=sel_feats, target_class="mangroves",
    use_tree_explainer=True, subsample_n_smpls=3000, rnd_seed=42,
    shap_summary_plot="shap_mangroves.png", shap_scatter_plots_dir="shap_scatter",
)
q = train_df[sel_feats].quantile([0.01, 0.99])
interp_df = train_df[((train_df[sel_feats] >= q.loc[0.01]) & (train_df[sel_feats] <= q.loc[0.99])).all(axis=1)]
st_df, s1_df, s2_df = cf.calc_salib_feature_sensitivity(
    cls_cfg, xgb_mdl, interp_df, feature_cols=sel_feats, target_class="mangroves", n_samples=1024, rnd_seed=42,
)
resp_df = cf.calc_feature_response_curves(
    cls_cfg, xgb_mdl, interp_df, feature_cols=sel_feats, n_samples=100, summary_stat="median",
)
```

---

## `05_regression` — Feature Selection, Linear Equations, K-Fold / Jackknife & Multi-Target Regressors

From `05_regression/01`–`06`:

```python
import numpy
import pandas
import rsgispy
import rsgispy.regression.regsklearn as rsk
import sklearn.linear_model
from sklearn.ensemble import ExtraTreesRegressor
from rsgispy.imagecalc.maths import BandDefn, band_maths
from rsgispy.imageutils.masking import ImageBandInfo
from rsgispy.imageutils.metadata import get_band_names
from rsgispy.imageutils.stats import pop_img_stats
from rsgispy.mapping.layout import MapPanel, create_map_panels
from rsgispy.regression.regmetrics import calc_reg_metrics, plot_pred_vs_obs, plot_qq_residuals, plot_residuals
from rsgispy.tools.featureselection import (
    calc_pandas_vif,
    corr_feature_selection,
    cqv_threshold,
    lassolars_feature_selection,
)

df = pandas.read_csv("Forest_Plot_Metrics.csv")
dep_vars = ["Mean DBH", "BA / ha", "Vol / ha"]
ind_vars = list(df.columns)[6:]

# 1. Tabular feature selection (CQV, correlation clustering, VIF, L2-normalised LassoLars)
cqv_cols = cqv_threshold(df, ind_vars, lowthreshold=0.25, highthreshold=0.75)
corr_cols = corr_feature_selection(df, dep_vars, ind_vars, n_max_clusters=12)
vifs = calc_pandas_vif(df, corr_cols)

df_norm = df.copy()
centred = df[ind_vars] - df[ind_vars].mean()
df_norm[ind_vars] = centred / numpy.sqrt((centred**2).sum())
lasso_cols = list(lassolars_feature_selection(df_norm, dep_vars, ind_vars, alpha_val=0.461))

# 2. Multiple linear regression: equation, band_maths export, jackknife & repeated k-fold
x = df[lasso_cols].values
y = df[dep_vars].values
vol_mdl = sklearn.linear_model.LinearRegression().fit(x, df["Vol / ha"].values)
print(rsk.get_linear_model_equation(vol_mdl, lasso_cols, "vol", precision=4))

band_idx = {name: i for i, name in enumerate(get_band_names("Forest_ALS_Metrics.tif"), start=1)}
band_info = [BandDefn("vld_msk", "Forest_ALS_Valid.tif", 1)] + [
    BandDefn(var, "Forest_ALS_Metrics.tif", band_idx[var]) for var in lasso_cols
]
vol_exp = rsk.get_linear_model_band_maths_exp(vol_mdl, lasso_cols, valid_msk_name="vld_msk")
band_maths("Forest_ALS_Volume.tif", vol_exp, band_info, gdalformat="GTIFF", datatype=rsgispy.TYPE_32FLOAT, no_data_val=0)
pop_img_stats("Forest_ALS_Volume.tif", no_data_val=0, calc_pyramids=True)

jk = rsk.perform_jackknife_fit(sklearn.linear_model.LinearRegression(), df[lasso_cols], df[dep_vars], out_dir="jk_out", out_prefix="jk_lasso")
kf_metrics, kf_residuals = rsk.perform_kfold_fit(sklearn.linear_model.LinearRegression(), x, y, dep_vars, n_splits=5, n_repeats=20, rnd_seed=0)
kf_summary = rsk.summarise_kfold_metrics(kf_metrics)

# 3. Multi-target ExtraTrees hyperparameter search, training, diagnostics & raster prediction
et_opt = rsk.perform_sklearn_regressor_param_search(
    None, ExtraTreesRegressor(random_state=0), df,
    target_cols=dep_vars, feature_cols=lasso_cols,
    param_space={"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None], "max_features": [3, 6, 9]},
    search_method="random", n_iter=10, cv=3, n_jobs=2, rnd_seed=0, out_params_json="et_params.json",
)
et_mdl, train_metrics = rsk.train_sklearn_regressor(
    None, et_opt, df, target_cols=dep_vars, feature_cols=lasso_cols,
    out_model_file="Forest_Reg_ET_Model.joblib", return_model=True,
)

obs_pred_df = pandas.DataFrame({
    "obs_0": kf_residuals["Vol / ha"]["y_true"], "pred_0": kf_residuals["Vol / ha"]["y_pred"],
    "obs_1": kf_residuals["BA / ha"]["y_true"], "pred_1": kf_residuals["BA / ha"]["y_pred"],
})
plot_pred_vs_obs(obs_pred_df, ref_cols=["obs_0", "obs_1"], pred_cols=["pred_0", "pred_1"], target_names=["Vol", "BA"])
plot_residuals(obs_pred_df, ref_cols=["obs_0", "obs_1"], pred_cols=["pred_0", "pred_1"], target_names=["Vol", "BA"])
plot_qq_residuals(obs_pred_df, ref_cols=["obs_0", "obs_1"], pred_cols=["pred_0", "pred_1"], target_names=["Vol", "BA"])

img_band_info = [ImageBandInfo("Forest_ALS_Metrics.tif", name="als", bands=[band_idx[v] for v in lasso_cols], band_names=lasso_cols)]
rsk.apply_sklearn_regressor(
    img_band_info, et_mdl, "Forest_ALS_Valid.tif", 1, "ALS_Forest_Estimates.tif",
    target_cols=dep_vars, gdalformat="GTIFF", out_no_data_val=0.0, calc_stats=True,
)
```

---

## `10_case_study_icesat2_bathymetry` — Composites, ICESat-2 Point Sampling & Multi-Scene Depth Estimation

From `10_case_study_icesat2_bathymetry/02`–`04`:

```python
import glob
import os
import geopandas
import rsgispy
import rsgispy.imagecalc.maths
import rsgispy.imagecalc.stats
import rsgispy.imageutils.colourtable
import rsgispy.imageutils.composite
import rsgispy.imageutils.masking
import rsgispy.imageutils.metadata
import rsgispy.imageutils.rasterise
import rsgispy.imageutils.stats
import rsgispy.regression.regmetrics
import rsgispy.regression.regsklearn
import rsgispy.tools.files
import rsgispy.tools.plotting
import rsgispy.vector.io
import rsgispy.vector.selection
import rsgispy.zonalstats.point
from rsgispy.imagecalc.maths import BandDefn
from rsgispy.imageutils.masking import ImageBandInfo
from sklearn.ensemble import RandomForestRegressor

input_imgs = sorted(glob.glob("ls_imgs/*.tif"))

# 1. Image composites (Max-NDVI / Water-Medoid, Geomedian, Percentile, Min-Blue Quality Mosaic)
rsgispy.imageutils.composite.create_max_ndvi_ndwi_composite(
    input_imgs, "comp_ndvi_ndwi.tif",
    red_band=4, nir_band=5, green_band=3, water_rule="b5 <= 500 ? 1 : 0",
    min_water_frac=0.501, water_method="medoid", no_data_val=-9999,
    out_lw_msk_img="comp_lw_msk.tif", out_ref_img="comp_ref.tif", gdalformat="GTIFF",
)
rsgispy.imageutils.composite.create_geomedian_composite(
    input_imgs, "comp_geomedian.tif", no_data_val=-9999, out_count_img="comp_count.tif",
)
rsgispy.imageutils.composite.create_percentile_composite(
    input_imgs, "comp_p50.tif", percentiles=[50], no_data_val=-9999,
)
rsgispy.imageutils.composite.create_quality_mosaic(
    input_imgs, "comp_min_blue.tif", quality=2, mode="min", no_data_val=-9999, out_ref_img="min_blue_ref.tif",
)

# 2. Merge ICESat-2 layers, split train/test, sample composite bands & filter nodata rows
rsgispy.vector.io.merge_vec_file_lyrs("is2_depth.gpkg", out_vec_file="is2_all.gpkg", out_vec_lyr="is2_all")
rsgispy.vector.selection.create_train_test_smpls(
    "is2_all.gpkg", "is2_all", "is2_train.gpkg", "train", "is2_test.gpkg", "test",
    out_format="GPKG", prop_test=0.2, rnd_seed=42, del_exist_vec=True,
)
ind_vars = ["ls_coastal", "ls_blue", "ls_green"]
rsgispy.zonalstats.point.ext_point_band_values_file(
    "is2_train.gpkg", "train", "comp_ndvi_ndwi.tif",
    img_band=[1, 2, 3], min_thres=-100, max_thres=10000, out_no_data_val=-9999, out_field=ind_vars,
)
rsgispy.vector.selection.drop_rows_by_multi_attributes(
    vec_file="is2_train.gpkg", vec_lyr="train",
    drop_atts={v: -9999 for v in ind_vars}, out_vec_file="is2_train_vld.gpkg", out_vec_lyr="train_vld",
    out_format="GPKG", del_exist_vec=True,
)

# 3. Fit Random Forest on composite and mask ocean-only predictions
train_gdf = geopandas.read_file("is2_train_vld.gpkg", layer="train_vld")
rf_mdl = RandomForestRegressor(n_jobs=-1, random_state=42).fit(train_gdf[ind_vars], train_gdf["Depth"].values)

rsgispy.imageutils.rasterise.rasterise_vec_lyr(
    "bermuda_land_area.geojson", "bermuda_land_area", "comp_ndvi_ndwi.tif",
    output_img="land.tif", burn_val=1, datatype=rsgispy.TYPE_8UINT,
)
rsgispy.imagecalc.maths.image_math("land.tif", "water.tif", "b1==1?0:1", datatype=rsgispy.TYPE_8UINT)
rsgispy.regression.regsklearn.apply_sklearn_regressor(
    None, rf_mdl, "water.tif", 1, "bathy_depth.tif",
    img_band_info=[ImageBandInfo("comp_ndvi_ndwi.tif", name="ls", bands=[1, 2, 3], band_names=ind_vars)],
    target_cols="Depth", out_no_data_val=0.0, calc_stats=True,
)

# 4. Multi-scene ensemble: per-scene RF predictions -> median, stddev & standard error rasters
scene_depths, scene_masks = [], []
for ls_img in input_imgs:
    base = rsgispy.tools.files.get_file_basename(ls_img)
    pts = rsgispy.zonalstats.point.ext_point_band_values(
        train_gdf[["Depth", "geometry"]].copy(), ls_img, img_band=[1, 2, 3],
        min_thres=-100, max_thres=10000, out_no_data_val=-9999, out_field=ind_vars,
    )
    vld_pts = rsgispy.vector.selection.drop_rows_by_multi_attributes(pts, None, drop_atts={v: -9999 for v in ind_vars})
    mdl = RandomForestRegressor(n_jobs=-1, random_state=42).fit(vld_pts[ind_vars], vld_pts["Depth"].values)
    vmsk, wmsk, depth_out = f"{base}_vmsk.tif", f"{base}_wmsk.tif", f"{base}_depth.tif"
    rsgispy.imageutils.masking.gen_valid_mask(ls_img, vmsk, no_data_val=-9999)
    rsgispy.imagecalc.maths.band_maths(
        wmsk, "(vld==1)&&(water==1)?1:0",
        [BandDefn("vld", vmsk, 1), BandDefn("water", "water.tif", 1)], datatype=rsgispy.TYPE_8UINT,
    )
    rsgispy.regression.regsklearn.apply_sklearn_regressor(
        None, mdl, wmsk, 1, depth_out,
        img_band_info=[ImageBandInfo(ls_img, name="ls", bands=[1, 2, 3], band_names=ind_vars)],
        target_cols="Depth", out_no_data_val=0.0, calc_stats=True,
    )
    scene_depths.append(depth_out)
    scene_masks.append(wmsk)

rsgispy.imagecalc.stats.calc_multi_img_band_stats(scene_depths, "bathy_median.tif", rsgispy.SUMTYPE_MEDIAN, use_no_data=True, datatype=rsgispy.TYPE_32FLOAT, no_data_val=0.0)
rsgispy.imagecalc.stats.calc_multi_img_band_stats(scene_depths, "bathy_std.tif", rsgispy.SUMTYPE_STDDEV, use_no_data=True, datatype=rsgispy.TYPE_32FLOAT, no_data_val=0.0)
rsgispy.imagecalc.stats.calc_multi_img_band_stats(scene_masks, "bathy_count.tif", rsgispy.SUMTYPE_SUM, use_no_data=False, datatype=rsgispy.TYPE_8UINT)
rsgispy.imagecalc.maths.band_maths(
    "bathy_stderr.tif", "n>0 ? std/sqrt(n) : 0",
    [BandDefn("std", "bathy_std.tif", 1), BandDefn("n", "bathy_count.tif", 1)],
    datatype=rsgispy.TYPE_32FLOAT, no_data_val=0,
)
```

---

## `11_case_study_species_distribution` — Data Prep, Spatial Block CV, MaxEnt/LR Ensembles, XAI & Scenarios

From `11_case_study_species_distribution/01`–`05`:

```python
import geopandas
import numpy
import pandas
import rsgispy
import rsgispy.imagecalc.distance
import rsgispy.imagecalc.maths
import rsgispy.imageutils.rasterise
import rsgispy.modelling.species_distribution as sdm
import rsgispy.vector.geoms
import rsgispy.vector.stats
from rsgispy.ml.cv import SpatialBlockKFold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

elevation_img = "Elevation.tif"
temp_img = "Mean_Winter_Temp.tif"

# 1. Thin sightings to 1 point per raster pixel & build habitat-distance + finite-mask rasters
raw_gdf = geopandas.read_file("sightings_osgb.gpkg")
pres_gdf = rsgispy.vector.geoms.thin_pts_by_raster_grid(
    raw_gdf[raw_gdf["Coordinate uncertainty (m)"] <= 1000], None, elevation_img,
    prefer_col="Year", prefer_max=True, rnd_seed=42,
)
pres_gdf.to_file("presences.gpkg", layer="presences", driver="GPKG")

rsgispy.imageutils.rasterise.rasterise_vec_lyr(
    "Study_Area.geojson", "Study_Area", elevation_img, "study.tif", burn_val=1, thematic=True, datatype=rsgispy.TYPE_8UINT, no_data_val=0,
)
rsgispy.imageutils.rasterise.rasterise_vec_lyr(
    "Phase1_Veg.geojson", "Phase1_Veg", elevation_img, "phase1.tif", att_column="Class", thematic=True, datatype=rsgispy.TYPE_8UINT, no_data_val=0,
)
rsgispy.imagecalc.distance.calc_dist_to_img_vals(
    "phase1.tif", "ledges_dist.tif", pxl_vals=[14], img_band=1, unit_geo=True, out_no_data_val=-9999,
)

env_vars = {
    name: sdm.EnvVarInfo(name=name, file=path, band=1, data_type=rsgispy.VAR_TYPE_CONTINUOUS)
    for name, path in {"elevation": elevation_img, "winter_temp": temp_img, "ledges_dist": "ledges_dist.tif"}.items()
}
sdm.create_finite_mask("study.tif", 1, env_vars, list(env_vars), "valid_mask.tif")

# 2. Generate pseudo-absences, extract env values, check spatial autocorrelation & VIF
sdm.gen_pseudo_absences_smpls(
    in_msk_img="valid_mask.tif", img_msk_val=1, out_vec_file="pseudo_abs.gpkg", out_vec_lyr="pseudo_abs",
    n_smpls=10000, xtra_n_smpls=5000, presence_smpls_vec_file="presences.gpkg", presence_smpls_vec_lyr="presences",
    presence_smpls_dist_thres=40, out_format="GPKG", rnd_seed=42,
)
p_gdf = sdm.extract_env_var_data(env_vars, "presences.gpkg", "presences", out_no_data_val=-9999)
a_gdf = sdm.extract_env_var_data(env_vars, "pseudo_abs.gpkg", "pseudo_abs", out_no_data_val=-9999)
analysis_vars = sdm.combine_presence_absence_data(
    p_gdf, None, a_gdf, None, env_vars, out_vec_file="samples.gpkg", out_vec_lyr="samples", out_format="GPKG", cls_col="clsid",
)

rsgispy.vector.stats.calc_correlogram("samples.gpkg", "samples", "winter_temp", dist_classes=[0, 500, 1000, 2000, 4000], n_perms=99, rnd_seed=42)
vif = sdm.calc_vif_multicollinearity(env_vars, "samples.gpkg", "samples")
analysis_vars = [v for v in analysis_vars if v != "elevation"]  # drop collinear elevation

# 3. Train/test split, z-score standardisation (for LogisticRegression) & SpatialBlockKFold tuning
sdm.create_train_test_sets("samples.gpkg", "samples", "train.gpkg", "train", "test.gpkg", "test", split_prop=0.7, cls_col="clsid", out_format="GPKG", rnd_seed=42)
sdm.pop_normalise_coeffs({k: env_vars[k] for k in analysis_vars}, "train.gpkg", "train")
sdm.apply_normalise_coeffs({k: env_vars[k] for k in analysis_vars}, "train.gpkg", "train", "train_std.gpkg", "train", out_format="GPKG")
sdm.apply_normalise_coeffs({k: env_vars[k] for k in analysis_vars}, "test.gpkg", "test", "test_std.gpkg", "test", out_format="GPKG")

train_std = geopandas.read_file("train_std.gpkg", layer="train")
test_std = geopandas.read_file("test_std.gpkg", layer="test")
blk_cv = SpatialBlockKFold(n_splits=5, block_size=1000.0, stratify=True, rnd_seed=42)

# Tune MaxEnt using built-in AICc (or spatial block GridSearchCV)
train_raw = geopandas.read_file("train.gpkg", layer="train")
aicc_df, best_mx = sdm.tune_maxent_beta(
    train_raw, None, analysis_vars, beta_multipliers=(0.5, 1.0, 2.0, 3.0), feature_types=("l", "lq", "lqh"), metric="aicc",
)
mx_mdl, *_ = sdm.fit_sklearn_mdl(
    sdm.MaxentClassifier(**best_mx), train_raw, None, "test.gpkg", "test", analysis_vars, cls_col="clsid", return_model=True,
)

# 4. Spatial CV ensemble, evaluation (Boyce, null model, residual Moran's I), XAI & warming projection
mx_mdls, mx_scores_df = sdm.fit_kfold_sklearn_mdls(
    sdm.MaxentClassifier(**best_mx), train_raw, None, "test.gpkg", "test", analysis_vars,
    cv=blk_cv, rnd_seed=42, return_scores=True,
)
test_raw = geopandas.read_file("test.gpkg", layer="test")
ens_probs = numpy.median([sdm.get_positive_class_probs(m, test_raw[analysis_vars]) for m in mx_mdls], axis=0)
eval_metrics = sdm.calc_sdm_eval_metrics(test_raw["clsid"].to_numpy(), ens_probs, bg_scores="absences")
null_res = sdm.calc_null_model_auc(
    sdm.MaxentClassifier(**best_mx), train_raw, None, test_raw, None, analysis_vars,
    n_pres=int(train_raw["clsid"].sum()), n_reps=99, observed_auc=eval_metrics["auc"], rnd_seed=42,
)
resid_corr = sdm.calc_residual_autocorrelation(mx_mdl, train_raw, None, analysis_vars, dist_classes=[0, 500, 1000, 2000, 4000], n_perms=99)

sdm.sklearn_mdl_variable_response_curves(mx_mdl, train_raw, None, analysis_vars, output_file="mx_resp.csv", n_samples=200)
sdm.sklearn_jackknife_var_importance(sdm.MaxentClassifier(**best_mx), train_raw, None, test_raw, None, analysis_vars, out_var_importance_file="mx_jk.csv")
sdm.shap_sklearn_mdl_explainer(mx_mdl, train_raw.sample(300, random_state=42), None, analysis_vars, shap_summary_plot="mx_shap.png")
st, s1, s2 = sdm.salib_sklearn_mdl_sensitivity(mx_mdl, train_raw, None, analysis_vars, n_samples=1024, rnd_seed=42)

# Ensemble prediction with uncertainty bands, Boyce map check, MESS/ExDet novelty & range change
sdm.pred_ensemble_sklearn_mdls_prob(
    mx_mdls, "valid_mask.tif", 1, env_vars, analysis_vars, "mx_prob.tif",
    calc_stats=True, uncertainty=["std", "iqr"],
)
map_boyce = sdm.calc_boyce_index_from_raster("mx_prob.tif", "presences.gpkg", "presences")
thres = sdm.calc_binary_threshold(test_raw["clsid"].to_numpy(), ens_probs, method="max_tss")
rsgispy.imagecalc.maths.band_maths(
    "mx_bin.tif", f"prob < 0 ? 255 : (prob >= {thres} ? 1 : 0)",
    [rsgispy.imagecalc.maths.BandDefn("prob", "mx_prob.tif", 1)], datatype=rsgispy.TYPE_8UINT, no_data_val=255,
)
sdm.calc_mess(train_raw, None, "valid_mask.tif", 1, env_vars, analysis_vars, "mess.tif", out_mod_var_img="mess_mod.tif")
sdm.calc_exdet(train_raw, None, "valid_mask.tif", 1, env_vars, analysis_vars, "exdet.tif")

warm_vars = sdm.copy_env_vars_for_scenario(env_vars, {"winter_temp": "Mean_Winter_Temp_plus1_0.tif"})
sdm.pred_ensemble_sklearn_mdls_prob(mx_mdls, "valid_mask.tif", 1, warm_vars, analysis_vars, "mx_prob_warm.tif")
rsgispy.imagecalc.maths.band_maths(
    "mx_bin_warm.tif", f"prob < 0 ? 255 : (prob >= {thres} ? 1 : 0)",
    [rsgispy.imagecalc.maths.BandDefn("prob", "mx_prob_warm.tif", 1)], datatype=rsgispy.TYPE_8UINT, no_data_val=255,
)
range_summary = sdm.calc_range_change("mx_bin.tif", "mx_bin_warm.tif", "range_change.tif", in_msk_img="valid_mask.tif")
```

---

## `13_case_study_wetland_mapping` — TropWet Unmixing, MESMA, Endmember Extraction & Sensitivity

From `13_case_study_wetland_mapping/01`–`06`:

```python
import numpy as np
import pandas as pd
import rsgispy
import rsgispy.classification.classaccuracymetrics as acc_metrics
import rsgispy.imagespectral.endmember_extract as em_ext
import rsgispy.imagespectral.endmembers as spec_em
import rsgispy.imagespectral.mesma as mesma
import rsgispy.imagespectral.unmixing as unmix
from rsgispy.imagecalc.calcindices import calc_indices
from rsgispy.imagecalc.maths import BandDefn, band_maths
from rsgispy.imagecalc.stats import count_pxls_of_val
from rsgispy.imageprocess import MemorySink, RasterSource, TileGraph
from rsgispy.imagespectral.transforms import calc_mnf
from rsgispy.imageutils.bands import select_img_bands
from rsgispy.imageutils.colourtable import set_thematic_classes
from rsgispy.imageutils.composite import create_percentile_composite
from rsgispy.imageutils.rasterise import rasterise_vec_lyr
from rsgispy.imageutils.sampling import extract_img_pxl_vals_in_msk
from rsgispy.imageutils.subsetting import subset_bbox
from rsgispy.tools.plotting import plot_2d_img_histogram

comp_img = "sref_composite.tif"  # 6-band Blue, Green, Red, NIR, SWIR1, SWIR2 scaled x1000
band_names = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]

# 1. Build composite, compute NDVI/MNDWI, extract pure-pixel endmember spectra & plot
create_percentile_composite(["sref_1997.tif", "sref_2018.tif"], comp_img, [50], no_data_val=0, datatype=rsgispy.TYPE_16UINT)
calc_indices(comp_img, "comp_idx.tif", band_names={1: "blue", 2: "green", 3: "red", 4: "nir", 5: "swir1", 6: "swir2"}, indices=["NDVI", "MNDWI"], in_gain=1000.0, no_data_val=0)
fig, ax = plot_2d_img_histogram("comp_idx.tif", x_band=1, y_band=2, bins=200, x_range=(-1, 1), y_range=(-1, 1), x_label="NDVI", y_label="MNDWI")

band_maths(
    "pure_msk.tif",
    "ndvi < -1 ? 0 : (mndwi > 0.5 ? 1 : (ndvi > 0.7 ? 2 : ((ndvi > 0.16 && ndvi < 0.17 && mndwi > -0.28 && mndwi < 0.26) ? 3 : 0)))",
    [BandDefn("ndvi", "comp_idx.tif", 1), BandDefn("mndwi", "comp_idx.tif", 2)],
    datatype=rsgispy.TYPE_8UINT,
)
em_df = pd.DataFrame(
    {
        name: extract_img_pxl_vals_in_msk(comp_img, list(range(1, 7)), "pure_msk.tif", val, no_data_val=0).mean(axis=0)
        for val, name in [(1, "Water"), (2, "Vegetation"), (3, "Sand")]
    },
    index=pd.Index(band_names, name="band"),
)
spec_em.write_endmembers_df(em_df, "endmembers_tropwet.csv")
spec_em.plot_endmembers(em_df, gain=1000.0, wavelengths=[482, 561, 655, 865, 1609, 2201])

# 2. FCLS unmixing + reconstruction RMSE + point accuracy check
unmix.spec_unmix_fcls(comp_img, "fcls_fracs.tif", em_df)
unmix.calc_unmixing_rmse_residual_err(comp_img, "fcls_fracs.tif", "fcls_err.tif", em_df)
acc_stats = acc_metrics.calc_acc_stats_ptonly("acc_points.gpkg", None, "ref", "tropwet", out_json_file="acc.json")

# 3. Automatic endmember dimensionality & extraction (HySime, HFC, VCA, N-FINDR, ATGP, MNF + PPI)
n_hysime, _ = em_ext.estimate_n_endmembers_hysime(comp_img, rnd_seed=42)
n_hfc, _ = em_ext.estimate_n_endmembers_hfc(comp_img, false_alarm=1e-3, rnd_seed=42)
vca_df, vca_coords = em_ext.extract_endmembers_vca(comp_img, 3, return_coords=True, rnd_seed=42)
calc_mnf(comp_img, "mnf.tif", n_components=3)
spec_em.calc_ppi("mnf.tif", "ppi.tif", n_skewers=5000, rnd_seed=42)
ppi_df = em_ext.select_ppi_endmembers(comp_img, "ppi.tif", 3, min_ppi=5, out_vec_file="ppi_pts.gpkg", out_vec_lyr="ppi", rnd_seed=42)

# 4. Spectral library pruning (EAR / MASA / COB / IES), multi-level MESMA & AutoMCU uncertainty
library = spec_em.make_spectral_library(multi_spectrum_df, lib_class_labels)
scores = mesma.calc_library_ear_masa_cob(library, gain=1000.0)
ear_lib = mesma.prune_library(library, method="ear", n_per_class=4, gain=1000.0)
ies_lib, ies_hist = mesma.select_library_ies(library, gain=1000.0)

models_df = mesma.mesma(
    comp_img, "mesma_ear.tif", ear_lib, levels=(2, 3), min_rmse_gain=0.002, gain=1000.0,
    out_models_file="mesma_models.csv",
)
mesma.automcu(comp_img, "automcu.tif", ear_lib, n_iter=30, rnd_seed=42, gain=1000.0)

# 5. Fast in-memory TileGraph unmixing inside bootstrap / Sobol sensitivity loops
fracs = TileGraph(
    MemorySink(unmix.spec_unmix_fcls_node(RasterSource(comp_img), em_df), name="fracs")
).run(use_pbar=False)["fracs"]
```
