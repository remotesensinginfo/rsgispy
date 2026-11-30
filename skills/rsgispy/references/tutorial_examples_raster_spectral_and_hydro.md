# Tutorial Code Examples: Raster, Mapping, Vector, Spectral, Change, Hydrology, TileGraph & Data Access

Self-contained, runnable examples distilled from sections `01`–`03`, `06`–`09`, and `12` of the official [rsgispy-tutorials](https://github.com/remotesensinginfo/rsgispy-tutorials) notebooks (matching `rsgispy` v0.5.1).

---

## `01_getting_started` — Image Basics, Band Maths, NDVI & Thematic Maps

From `01_getting_started/01_image_basics_and_ndvi.ipynb`:

```python
import matplotlib.pyplot as plt
import rsgispy
import rsgispy.imagecalc.calcindices
import rsgispy.imagecalc.maths
import rsgispy.imageutils.colourtable
import rsgispy.imageutils.envopts
import rsgispy.imageutils.metadata
import rsgispy.imageutils.stats
import rsgispy.mapping.layout as map_layout
import rsgispy.mapping.raster

input_img = "sen2_20210527_aber.tif"

# Inspect metadata & default creation options
x_size, y_size = rsgispy.imageutils.metadata.get_img_size(input_img)
x_res, y_res = rsgispy.imageutils.metadata.get_img_res(input_img)
n_bands = rsgispy.imageutils.metadata.get_img_band_count(input_img)
band_names = rsgispy.imageutils.metadata.get_band_names(input_img)
epsg_code = rsgispy.imageutils.metadata.get_epsg_proj_from_img(input_img)
img_bbox = rsgispy.imageutils.metadata.get_img_bbox(input_img)
crt_opts = rsgispy.imageutils.envopts.get_gdal_img_creation_opts("GTIFF")

# NDVI via calc_indices (auto-calculates stats with calc_stats=True)
ndvi_img = "sen2_ndvi.tif"
rsgispy.imagecalc.calcindices.calc_indices(
    input_img,
    ndvi_img,
    band_names={3: "red", 8: "nir"},
    indices=["NDVI"],
    calc_stats=True,
    gdalformat="GTIFF",
)

# Equivalent NDVI via named BandDefn + band_maths, or single-image image_band_math
band_defns = [
    rsgispy.imagecalc.maths.BandDefn("red", input_img, 3),
    rsgispy.imagecalc.maths.BandDefn("nir", input_img, 8),
]
rsgispy.imagecalc.maths.band_maths(
    "sen2_ndvi_bm.tif",
    "(nir - red) / (nir + red)",
    band_defns,
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_32FLOAT,
)
rsgispy.imagecalc.maths.image_band_math(
    input_img,
    "sen2_ndvi_ibm.tif",
    "(b8 - b3) / (b8 + b3)",
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_32FLOAT,
)
rsgispy.imageutils.stats.pop_img_stats(
    "sen2_ndvi_ibm.tif", no_data_val=None, calc_pyramids=True
)

# Threshold NDVI into a uint8 thematic map and attach class names + RGB colours
ndvi_cls_img = "sen2_ndvi_cls.tif"
rsgispy.imagecalc.maths.band_maths(
    ndvi_cls_img,
    "ndvi <= 0.65 ? 2 : (ndvi > 0.85 ? 3 : 1)",
    [rsgispy.imagecalc.maths.BandDefn("ndvi", ndvi_img, 1)],
    gdalformat="GTIFF",
    datatype=rsgispy.TYPE_8UINT,
)
rsgispy.imageutils.colourtable.set_thematic_classes(
    ndvi_cls_img,
    {
        1: ("Vegetation", (22, 140, 34)),
        2: ("Non-vegetation", (163, 163, 163)),
        3: ("Highly productive vegetation", (115, 242, 36)),
    },
)

# Side-by-side RGB + thematic panel with shared legend
fig, axs = map_layout.create_map_panels(
    [
        {"panel_type": "rgb", "input_img": input_img, "bands": [8, 9, 3], "title": "Input Image"},
        {"panel_type": "thematic", "input_img": ndvi_cls_img, "title": "NDVI Classification"},
    ],
    legend_title="NDVI classes",
)
```

---

## `02_making_maps` — Cartographic Figures, Stretches, Basemaps & Vector Overlays

From `02_making_maps/01_intro_matplotlib.ipynb` through `04_combining_data_sources.ipynb`:

```python
import contextily
import geopandas
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import rsgispy
import rsgispy.mapping.basemaps
import rsgispy.mapping.elements
import rsgispy.mapping.layout as map_layout
import rsgispy.mapping.raster
import rsgispy.mapping.vector
import rsgispy.tools.plotting as rplot

# 1. House plot style context manager (does not mutate global rcParams)
with rplot.rsgispy_plot_style():
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter([1, 2, 3, 4], [10, 20, 30, 40], label="Dataset 1")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    rplot.save_plot(fig, "plot_house_style.png")

# 2. Compare raster stretches in a 2x2 MapPanel grid
user_stch = [{"min": 10, "max": 800}, {"min": 22, "max": 400}, {"min": 1, "max": 200}]
fig, axs = map_layout.create_map_panels(
    [
        map_layout.MapPanel(
            "rgb", "sen2.tif", bands=[8, 9, 3],
            img_stch=rsgispy.IMG_STRETCH_CUMULATIVE, title="Cumulative",
        ),
        map_layout.MapPanel(
            "rgb", "sen2.tif", bands=[8, 9, 3],
            img_stch=rsgispy.IMG_STRETCH_STDEV, map_kw={"stch_n_stdevs": 1.5}, title="Std Dev (1.5)",
        ),
        map_layout.MapPanel(
            "rgb", "sen2.tif", bands=[8, 9, 3],
            img_stch=rsgispy.IMG_STRETCH_LINEAR, title="Linear",
        ),
        map_layout.MapPanel(
            "rgb", "sen2.tif", bands=[8, 9, 3],
            img_stch=rsgispy.IMG_STRETCH_USER, map_kw={"stch_min_max_vals": user_stch}, title="User",
        ),
    ],
    ncols=2,
)

# 3. Calculate proportional figure height for a bounding box [xmin, xmax, ymin, ymax]
bbox = [257500, 260200, 281000, 282500]
fig_y_size = map_layout.calc_y_fig_size(bbox, fig_x_size=5)
fig, ax = plt.subplots(figsize=(5, fig_y_size))
_ = rsgispy.mapping.raster.create_raster_img_map(
    ax, "sen2.tif", img_bands=[8, 9, 3], img_stch=rsgispy.IMG_STRETCH_CUMULATIVE, bbox=bbox
)
_ = rsgispy.mapping.elements.add_north_arrow(
    ax, loc="upper left", style=rsgispy.mapping.elements.NORTH_ARROW_STYLE_COMPASS, size=30
)

# 4. Semi-transparent vector layer over a Contextily basemap
gmw_2020 = geopandas.read_file("gmw.gpkg", layer="mng_mjr_2020")
wgs_bbox = [-62.46, -62.25, 9.86, 10.05]
fig, ax = plt.subplots(figsize=(5, 5))
_ = rsgispy.mapping.vector.create_vec_lyr_map(
    ax, gmw_2020, wgs_bbox, vec_fill_clrs="#5CC460", vec_line_widths=0, vec_fill_alphas=0.5
)
_ = rsgispy.mapping.basemaps.add_contextily_basemap(
    ax, epsg_crs=4326, cx_src=contextily.providers.Esri.WorldGrayCanvas, cx_attribution=False
)
_ = rsgispy.mapping.elements.add_axis_label(ax, lbl_text="a)")

# 5. Choropleth points + raster background + inset bounding boxes
alerts_gdf = geopandas.read_file("alerts_utm.geojson")
norm = matplotlib.colors.Normalize(vmin=alerts_gdf["year"].min(), vmax=alerts_gdf["year"].max())
fig, ax = plt.subplots(figsize=(5, 5))
_ = rsgispy.mapping.raster.create_raster_img_map(
    ax, "landsat.tif", img_bands=[5, 6, 4], img_stch=rsgispy.IMG_STRETCH_CUMULATIVE, bbox=utm_bbox
)
_ = rsgispy.mapping.vector.create_choropleth_vec_lyr_map(
    ax, gp_vec=alerts_gdf, vec_col="year", bbox=utm_bbox,
    vec_fill_cmap=matplotlib.colormaps["jet"], vec_var_norm=norm,
    vec_markersize=5, vec_line_width=0, show_map_axis=False,
)
_ = rsgispy.mapping.elements.draw_bboxes_to_axis(
    ax, bboxes=[[459893, 461217, 1247476, 1248253]], bbox_labels=["a"],
    rect_clr="yellow", line_width=2, lbl_font_size=20, lbl_font_weight="bold",
)
```

---

## `03_vector_data_and_zonal_stats` — Point Sampling, Zonal Stats & Semi-Variograms

From `03_vector_data_and_zonal_stats/01_zonal_statistics.ipynb` & `02_semivariograms.ipynb`:

```python
import geopandas
import rsgispy.tools.stats
import rsgispy.vector.attrs
import rsgispy.vector.create
import rsgispy.vector.io
import rsgispy.vector.stats
import rsgispy.zonalstats.point
import rsgispy.zonalstats.polygon

# 1. Point extraction & polygon zonal stats (in-memory GeoDataFrame or file)
pts_gdf = geopandas.read_file("sample_locations_utm.gpkg")
pts_gdf = rsgispy.zonalstats.point.ext_point_band_values(
    pts_gdf, "s1_monthly.tif", img_band=2,
    min_thres=1, max_thres=10000, out_no_data_val=0, out_field="February",
)

fields_gdf = geopandas.read_file("fields.gpkg")
for band, col_name in enumerate(["jan_mean", "feb_mean", "mar_mean"], start=1):
    fields_gdf = rsgispy.zonalstats.polygon.calc_zonal_band_stats_test_poly_pts(
        fields_gdf, "s1_monthly.tif", img_band=band,
        min_thres=1, max_thres=10000, out_no_data_val=0,
        mean_field=col_name, use_pbar=False,
    )

# 2. Random points in a radius + DEM sampling + directional empirical semi-variogram
rsgispy.vector.create.create_random_pts_in_radius(
    centre_x=266500, centre_y=278100, radius=10000, n_pts=5000, epsg_code=27700,
    out_vec_file="ran_pts.gpkg", out_vec_lyr="ran_pts", out_format="GPKG",
    rnd_seed=42, n_pts_multi_bbox=3,
)
rsgispy.zonalstats.point.ext_point_band_values_file(
    "ran_pts.gpkg", "ran_pts", "dem_10m_osgb.tif",
    img_band=1, min_thres=0, max_thres=2000, out_no_data_val=9999,
    out_field="elev", vec_def_epsg=27700,
)
rsgispy.vector.attrs.create_orthogonal_angle_sets(
    "ran_pts.gpkg", "ran_pts", angle_col="angle", start_angle=0, angle_half_width=30,
    out_vec_file="ran_pts_sets.gpkg", out_vec_lyr="ran_pts_sets", out_angle_set_col="angle_set",
)
semivario_df = rsgispy.vector.stats.calc_empirical_semivariogram(
    "ran_pts_sets.gpkg", "ran_pts_sets", vals_col="elev",
    pts_sel_col="angle_set", pts_sel_val=1,  # None/None for isotropic
    out_data_file="semivario.csv", max_lag="median", n_lags=25, normalise_vals=False,
)
fig, axs = rsgispy.tools.stats.plot_semivariogram(
    semivario_df, title="Directional Semi-Variogram", dist_label="Lag distance (m)",
    out_plot_file="semivario.png",
)
```

---

## `06_change_detection` — Map-to-Map, Image Diff/Ratio, Outliers & CVA / IR-SFA / IR-MAD

From `06_change_detection/02_map_to_map_change.ipynb` through `05_multivariate_change_detection.ipynb`:

```python
import rsgispy
import rsgispy.changedetect.imgchngmthds as icm
import rsgispy.changedetect.pxloutlierchng as poc
from rsgispy.imagecalc.maths import BandDefn, band_maths
from rsgispy.imagecalc.stats import count_pxls_of_val
from rsgispy.imageutils.colourtable import set_thematic_classes
from rsgispy.imageutils.masking import ImageBandInfo, create_valid_mask
from rsgispy.mapping.layout import MapPanel, create_map_panels

# 1. Joint valid mask across two dates (only pixels valid in both images = 1)
create_valid_mask(
    [
        ImageBandInfo("ls_1997.tif", "ls97", [1, 2, 3, 4, 5, 6]),
        ImageBandInfo("ls_2018.tif", "ls18", [2, 3, 4, 5, 6, 7]),
    ],
    "joint_vld_msk.tif",
    use_pbar=False,
)

# 2. Map-to-image class outlier change (e.g., 2018 NDVI within 1997 mangrove class == 1)
mng_thres = poc.find_class_kurt_skew_outliers(
    "ls_2018_ndvi.tif", "cls_1997.tif", "mng_outliers.tif",
    vld_min=-1, vld_max=1, tail_prop=0.35, lower_tail=True,
    kurt_skew_thres=10.0, plot_hist=False, valid_msk_val=1, img_band=1, use_pbar=False,
)

# 3. Multivariate change detection: CVA, IR-SFA & IR-MAD
cva_out = icm.change_vector_analysis(
    "ls_1997.tif", "ls_2018.tif", "cva_bin.tif", "cva_dist.tif",
    valid_msk_img="anlys_msk.tif", apply_std=True,
    img_base_bands=[1, 2, 3, 4, 5, 6], img_chng_bands=[2, 3, 4, 5, 6, 7],
    use_kmeans=True, use_pbar=False,
)
sfa_out = icm.slow_feature_analysis(
    "ls_1997.tif", "ls_2018.tif", "sfa_bin.tif", "sfa_dist.tif",
    valid_msk_img="anlys_msk.tif",
    img_base_bands=[1, 2, 3, 4, 5, 6], img_chng_bands=[2, 3, 4, 5, 6, 7],
    sfa_max_iter=50, use_kmeans=False, use_pbar=False,
)
mad_out = icm.multivariate_alteration_detection(
    "ls_1997.tif", "ls_2018.tif", "mad_bin.tif", "mad_dist.tif", "mad_vars.tif",
    valid_msk_img="anlys_msk.tif",
    img_base_bands=[1, 2, 3, 4, 5, 6], img_chng_bands=[2, 3, 4, 5, 6, 7],
    mad_max_iter=50, mad_regularisation=0.01, use_kmeans=True, use_pbar=False,
)
# cva_out/sfa_out/mad_out contain {"threshold", "threshold_method", "n_valid", "n_change", ...}

# 4. Binary agreement map (1..8) and panel overlay on 2018 RGB
band_maths(
    "agree.tif", "(msk==1)?(1 + cva + 2*sfa + 4*mad):0",
    [BandDefn("msk", "anlys_msk.tif", 1), BandDefn("cva", "cva_bin.tif", 1),
     BandDefn("sfa", "sfa_bin.tif", 1), BandDefn("mad", "mad_bin.tif", 1)],
    datatype=rsgispy.TYPE_8UINT, use_pbar=False,
)
set_thematic_classes("agree.tif", {1: ("None", "#DCDCDC"), 8: ("All three", "#E31A1C")})
counts = count_pxls_of_val("agree.tif", [1, 8], img_band=1, use_pbar=False)
fig, axs = create_map_panels(
    [
        MapPanel("rgb", "ls_1997.tif", bands=[4, 5, 3], title="1997 RGB"),
        MapPanel("thematic", "mad_bin.tif", base_img="ls_2018.tif", base_bands=[5, 6, 4],
                 in_legend=False, title="IR-MAD change over 2018"),
    ],
    bbox=sub_bbox,
)
```

---

## `07_spectral_analysis` — Spectra, Smoothing, Continuum Removal, PCA/MNF & Unmixing

From `07_spectral_analysis/01_spectral_analysis_intro.ipynb` through `03_spectral_unmixing.ipynb`:

```python
import numpy as np
import pandas as pd
import rsgispy
import rsgispy.imagespectral.endmembers as spec_em
import rsgispy.imagespectral.preprocessing as spec_prep
import rsgispy.imagespectral.spectra as spectra
import rsgispy.imagespectral.transforms as spec_trans
import rsgispy.imagespectral.unmixing as unmix
import rsgispy.imageutils.arrays
import rsgispy.imageutils.bands
import rsgispy.imageutils.masking
import rsgispy.imageutils.metadata
import rsgispy.tools.plotting

# 1. Plot spectra table & continuum removal on 1D spectrum or image subset
spec_df = pd.read_csv("PROSAIL_Spectra.txt", sep="\t")
wvls = spec_df["WL"].tolist()
fig, ax = spectra.plot_spectra(spec_df, wavelengths="WL", cmap_name="viridis", y_label="Reflectance (%)")
cr_info = spectra.calc_continuum_removal(spec_df["Chl 5"] / 100.0, wvls, start_wvl=530, stop_wvl=750)
fig, axs = spectra.plot_continuum_removal(cr_info, title="Chl 5")

# 2. Hyperspectral smoothing, PCA/MNF, PPI & endmember extraction
rsgispy.imageutils.masking.gen_valid_mask("hymap.tif", "vld.tif", no_data_val=0.0, calc_stats=False)
spec_prep.spectral_smoothing(
    "hymap.tif", "hymap_smooth.tif", valid_msk_img="vld.tif", valid_msk_val=1,
    win_len=5, polyorder=3, datatype=rsgispy.TYPE_16INT, calc_stats=True,
)
spec_trans.calc_mnf("hymap_smooth.tif", "hymap_mnf.tif", n_components=5, datatype=rsgispy.TYPE_32FLOAT, no_data_val=0)
spec_em.calc_ppi("hymap_mnf.tif", "ppi.tif", n_skewers=1000, lower_thres=1, upper_thres=2, rnd_seed=42)

# Extract pixel column & map 2D feature space
px_col = rsgispy.imageutils.arrays.get_img_pxl_column("hymap_smooth.tif", x_pxl_coord=50, y_pxl_coord=100)
fig, ax = rsgispy.tools.plotting.plot_2d_img_histogram(
    "hymap.tif", x_band=42, y_band=13, bins=100, x_range=(1, 6000), y_range=(1, 6000),
    val_scale=100, x_label="NIR Refl. (%)", y_label="Red Refl. (%)",
)

# 3. Extract polygon-averaged endmembers & run FCLS / NNLS / UCLS unmixing + RMSE
em_df = spec_em.extract_avg_endmembers(
    "hymap_smooth.tif", "endmember_polys.gpkg",
    out_file="endmembers.csv", endmember_names=["Photosynthetic", "Bare_Soil", "Shadow"],
)
unmix.spec_unmix_fcls(
    "hymap_smooth.tif", "unmix_fcls.tif", em_df,
    valid_msk_img="vld.tif", valid_msk_val=1, gain=10000, calc_stats=True,
)
unmix.predict_refl_linear_unmixing("unmix_fcls.tif", "pred_refl.tif", em_df, calc_stats=True)
unmix.calc_unmixing_rmse_residual_err("hymap_smooth.tif", "unmix_fcls.tif", "unmix_rmse.tif", em_df)
```

---

## `08_hydrology` — DEM Conditioning, Flow, Streams, Catchments, HAND & TWI

From `08_hydrology/01_hydrological_analysis.ipynb`:

```python
import matplotlib.pyplot as plt
import rsgispy
import rsgispy.elevation.hydrology as hydro
import rsgispy.elevation.terrain as terrain
import rsgispy.imagecalc.maths as maths
import rsgispy.imageutils.metadata as meta
import rsgispy.mapping.raster as rmap
from rsgispy.imagecalc.maths import BandDefn

x_res, _ = meta.get_img_res("dem.tif", abs_vals=True)

# 1. Condition DEM (breach + fill) and compute D8 & MFD flow direction / accumulation
hydro.condition_dem("dem.tif", "dem_cond.tif", method="breach_and_fill", max_breach_depth=5.0, max_breach_length=30)
hydro.flow_direction("dem_cond.tif", "fdir_d8.tif", method="d8")
hydro.flow_direction("dem_cond.tif", "fdir_mfd.tif", method="mfd", mfd_exponent=1.1)
hydro.flow_accumulation("fdir_d8.tif", "facc_d8.tif", out_units="area")
hydro.flow_accumulation("fdir_mfd.tif", "facc_mfd.tif", out_units="area")

# 2. Extract, link, order & vectorise streams
hydro.extract_streams("facc_d8.tif", "streams.tif", threshold=1e6, threshold_units="area")
hydro.stream_link("streams.tif", "fdir_d8.tif", "links.tif")
hydro.stream_order("streams.tif", "fdir_d8.tif", "order.tif", method="strahler")
hydro.vectorise_streams(
    "streams.tif", "fdir_d8.tif", "streams.gpkg",
    dem_img="dem_cond.tif", flow_acc_img="facc_d8.tif", order_method="strahler",
)

# 3. Snap pour points, delineate watersheds & subcatchments, trace flow paths
hydro.snap_pour_points("pour_pts.gpkg", "facc_d8.tif", "pour_snap.gpkg", snap_dist=100, streams_img="streams.tif")
hydro.delineate_watersheds("fdir_d8.tif", "pour_snap.gpkg", "wsheds.tif", id_field="pt_id")
hydro.polygonise_watersheds("wsheds.tif", "wsheds.gpkg", dem_img="dem_cond.tif", simplify_tol=10)
hydro.delineate_subcatchments("fdir_d8.tif", "links.tif", "subcatch.tif")
hydro.trace_flow_path("fdir_d8.tif", "start_pt.gpkg", "down_path.gpkg", direction="downstream")

# 4. HAND flood depth + SCA -> TWI / SPI / LS factor
hydro.calc_hand("dem_cond.tif", "fdir_d8.tif", "streams.tif", "hand.tif")
hydro.flood_inundation_from_hand("hand.tif", "flood_3m.tif", water_depth=3)

terrain.slope("dem_cond.tif", "slope.tif", unit="degrees")
acc_nd = meta.get_img_no_data_value("facc_mfd.tif")
maths.band_maths(
    "sca.tif", f"acc == {acc_nd} ? {acc_nd} : acc / {x_res}",
    [BandDefn("acc", "facc_mfd.tif", 1)], datatype=rsgispy.TYPE_32FLOAT, no_data_val=acc_nd,
)
hydro.calc_twi("sca.tif", "slope.tif", "twi.tif", slope_units="degrees", min_slope=0.001)
hydro.calc_spi("sca.tif", "slope.tif", "spi.tif", slope_units="degrees")
hydro.calc_ls_factor("sca.tif", "slope.tif", "ls.tif", slope_units="degrees", m=0.4, n=1.3)

# 5. Shaded relief map computed directly from DEM
fig, ax = plt.subplots(figsize=(9, 9))
_ = rmap.create_shaded_cmap_img_map(
    ax, "dem.tif", dem_img="dem.tif", cmap_name="terrain",
    vmin=-200, vmax=750, hshade_alpha=0.35, cbar_label="Elevation (m)",
)
```

---

## `09_tile_graph_workflows` — Lazy Chained `TileGraph` Pipeline

From `09_tile_graph_workflows/01_indices_classification_filtering.ipynb`:

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from rsgispy.classification.classdata import split_class_samples
from rsgispy.classification.classpostprocess import majority_filter_node
from rsgispy.imagecalc.calcindices import calc_indices_node
from rsgispy.imagefilter.stats import stddev_filter_node
from rsgispy.imageprocess import (
    DiskSink, RasterSource, SampleSink, SelectBands, SetBandNames,
    StackBands, StatsSink, TileGraph, ZonalStatsSink, infer_node_meta,
)
from rsgispy.imageutils.rasterise import rasterise_vec_lyr
from rsgispy.ml.predict import predict_raster_node

# 1. Define lazy feature graph: S2 + spectral indices + 5x5 stddev of NDVI
s2 = RasterSource("sen2.tif", name="s2")
s2_bands = {1: "blue", 2: "green", 3: "red", 4: "red_edge", 7: "nir", 9: "swir1", 10: "swir2"}
idx_names = ["NDVI", "NDWI", "MNDWI", "NDBI", "NBR", "NDRE"]
indices = calc_indices_node(s2, s2_bands, idx_names, name="indices")
ndvi_sd = SetBandNames(stddev_filter_node(SelectBands(indices, 1), 5), ["NDVI_sd5"])
features = StackBands([s2, indices, ndvi_sd], name="features", no_data_val=-999)
feat_names = list(infer_node_meta(features).band_names)

# 2. Sample training polygons in memory without writing intermediate feature rasters
rasterise_vec_lyr("train.gpkg", "train", "sen2.tif", "train_lbls.tif", att_column="cls_id")
smpls_df = TileGraph(
    SampleSink(
        features, RasterSource("train_lbls.tif"),
        max_per_class=1000, class_names=cls_names, rnd_seed=42, name="samples",
    )
).run(use_pbar=False)["samples"]

train_df, test_df, valid_df = split_class_samples(smpls_df, n_train=350, n_valid=50, n_test=50, rnd_seed=42)
rf_clf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42).fit(
    train_df[feat_names].to_numpy(), train_df["out_cls_id"].to_numpy()
)

# 3. Predict + majority filter + save outputs + compute histograms & zonal stats in one pass
cls_raw = predict_raster_node(features, rf_clf, thematic=True, mask=RasterSource("vmsk.tif"))
cls_maj = majority_filter_node(cls_raw, 5, dtype=np.uint8)
cls_bins = np.arange(0.5, len(cls_info) + 1, 1.0)

results = TileGraph(
    [
        DiskSink(cls_maj, "cls_maj.tif", thematic=True, classes=cls_info),
        DiskSink(cls_raw, "cls_raw.tif", thematic=True, classes=cls_info),
        DiskSink(indices, "indices.tif", calc_stats=True),
        StatsSink(cls_raw, bins=cls_bins, name="raw_counts"),
        ZonalStatsSink(cls_maj, indices, name="cls_indices"),
    ]
).run(n_jobs=-1)
```

---

## `12_downloading_data` — Copernicus OData, NASA CMR, USGS M2M & Planet APIs

From `12_downloading_data/01`–`08`:

```python
import datetime
import rsgispy.tools.credentials
import rsgispy.tools.http
from rsgispy.dataaccess import copernicus_odata, nasa_cmr, planet_data_api, usgs_m2m

# 1. Copernicus Data Space (Sentinel-2 L2A / Sentinel-1 GRD)
user, pw = rsgispy.tools.credentials.get_username_password(input_file="cdse_creds.txt")
token = copernicus_odata.get_access_token(username=user, password=pw)
scns = copernicus_odata.query_scn_lst(
    sensor=copernicus_odata.RSGIS_ODATA_SEN2,
    bbox=(-4.1, -4.0, 52.4, 52.5),
    start_date=datetime.datetime(2024, 1, 1),
    end_date=datetime.datetime(2024, 6, 30),
    cloud_cover=30,
    product_type=copernicus_odata.RSGIS_ODATA_PROD_TYPE_S2_MSI_2A,
    max_n_rslts=10,
)
copernicus_odata.download_scns(access_token=token, scns_info=scns, out_path="s2_dwnlds", no_except=True)

# 2. NASA CMR (ATL08 / GEDI02_B / MOD13Q1)
max_ver = nasa_cmr.get_max_prod_version(prod_short_name="ATL08")
granules = nasa_cmr.find_granules(
    prod_short_name="ATL08", version=max_ver, only_dnwld=True,
    bbox=[39.1, 39.5, -8.0, -7.6],
    start_date=datetime.datetime(2020, 4, 1), end_date=datetime.datetime(2020, 5, 30),
)
nasa_cmr.create_cmr_dwnld_db(
    db_json="atl08_db.json", granule_lst=granules, dwnld_file_mime_type="application/x-hdf5"
)
nasa_cmr.download_granules_use_dwnld_db(
    db_json="atl08_db.json", out_path="atl08_dwnlds", user_pass_file="earthdata_creds.txt"
)

# 3. USGS M2M (Landsat Collection 2 L2)
user, pw = rsgispy.tools.credentials.get_username_password(input_file="usgs_creds.txt")
api_key = usgs_m2m.usgs_login(username=user, password=pw)
lon, lat = usgs_m2m.get_wrs_pt(api_key=api_key, row=24, path=204, grid_version=2)
scn_lst, _ = usgs_m2m.usgs_search(
    dataset="landsat_ot_c2_l2", api_key=api_key,
    start_date=datetime.datetime(2020, 4, 1), end_date=datetime.datetime(2020, 6, 30),
    cloud_min=0, cloud_max=20, pt=[lat, lon], max_n_rslts=10,
)
_, ent_ids = usgs_m2m.get_download_ids(scn_lst)
usgs_m2m.create_scene_list(api_key=api_key, dataset="landsat_ot_c2_l2", scn_ent_ids=ent_ids, lst_name="ls_lst")
dwlds = usgs_m2m.check_dwnld_opts(api_key=api_key, lst_name="ls_lst", dataset="landsat_ot_c2_l2", dwnld_filetype="bundle", rm_lst=True)
urls, _ = usgs_m2m.request_downloads(api_key=api_key, dwlds_lst=dwlds, dwnld_label="ls_dwnld")
usgs_m2m.usgs_logout(api_key)

# 4. Planet Orders API (PSScene 8-band SR + UDM2)
p_user, p_pw = rsgispy.tools.credentials.get_username_password(input_file="planet_creds.txt")
p_auth = planet_data_api.planet_auth(username=p_user, password=p_pw)
items = planet_data_api.run_search_planet_items(
    p_auth, item_type=planet_data_api.RSGIS_PLANET_ITEM_PSScene,
    bbox=(-4.1, -4.0, 52.4, 52.5),
    start_date=datetime.datetime(2024, 5, 1), end_date=datetime.datetime(2024, 6, 30),
    cloud_cover=10, max_n_rslts=2,
)
order = planet_data_api.run_create_planet_order(
    p_auth, order_name="psscene_order", items=items,
    item_type=planet_data_api.RSGIS_PLANET_ITEM_PSScene,
    bundle_type=planet_data_api.RSGIS_PLANET_BUNDLE_analytic_8b_sr_udm2,
)
planet_data_api.run_download_planet_order(p_auth, order_id=order["id"], out_file_path="planet_dwnlds")
```
