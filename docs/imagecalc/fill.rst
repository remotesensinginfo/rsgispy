rsgispy.imagecalc.fill
======================

In-Memory Tile-Graph Example (Mangrove AGB)
-------------------------------------------

:func:`calc_fill_regions_external_knn_node` chains directly inside a
:class:`~rsgispy.imageprocess.TileGraph` alongside
:class:`~rsgispy.imageprocess.BandMathOp` (the in-memory equivalent of
:func:`~rsgispy.imagecalc.maths.band_maths`) so gap-filling, masking to a
target extent, and range clipping execute tile-by-tile in memory without
writing intermediate rasters.

.. code-block:: python

   import numpy as np
   import rsgispy
   import rsgispy.imagecalc.fill as ic_fill
   from rsgispy.imageprocess import (
       BandMathOp,
       DiskSink,
       RasterSource,
       TileGraph,
   )

   agb_img = "mangrove_agb_gapped.tif"       # 1-band AGB raster (nodata = -9999.0)
   landsat_img = "landsat_sr.tif"            # 6-band Landsat SR (Blue..SWIR2)
   mangrove_msk_img = "mangrove_extent.tif"  # 1-band mask (1 = mangrove, 0 = outside)
   out_agb_img = "mangrove_agb_filled_clipped.tif"

   landsat_cols = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]

   # 1. Build a histogram-stratified reference DataFrame from valid mangrove AGB
   #    pixels paired with Landsat reflectance (or load an existing CSV/Parquet).
   ref_df = ic_fill.sample_knn_external_pixels(
       in_fill_img=agb_img,
       in_values_img=landsat_img,
       fill_bands=[1],
       dist_bands=[1, 2, 3, 4, 5, 6],
       fill_cols=["AGB"],
       dist_cols=landsat_cols,
       sample_method="histogram",
       n_samples=10000,
       n_bins=25,
       hist_weighting="equal",
       in_msk_img=mangrove_msk_img,
       img_msk_val=1,
       fill_no_data=-9999.0,
       rnd_seed=42,
   )

   # 2. Define lazy tiled sources (all rasters must share the same grid/CRS)
   agb_src = RasterSource(agb_img, bands=1, dtype=np.float32, nodata=-9999.0)
   landsat_src = RasterSource(landsat_img, bands=[1, 2, 3, 4, 5, 6], dtype=np.float32)
   mangrove_msk = RasterSource(mangrove_msk_img, bands=1, dtype=np.uint8)

   # 3. Restrict KNN lookup to nodata gaps inside the mangrove extent
   fill_targets = BandMathOp(
       {"agb": agb_src, "msk": mangrove_msk},
       "(msk == 1 && agb == -9999.0) ? 1 : 0",
       name="mangrove_gap_mask",
   )

   # 4. In-memory feature-space KNN fill using Landsat predictors
   filled_agb = ic_fill.calc_fill_regions_external_knn_node(
       source=agb_src,
       values_source=landsat_src,
       ref_df=ref_df,
       fill_cols=["AGB"],
       dist_cols=landsat_cols,
       fill_regions_source=fill_targets,
       fill_region_val=1,
       k=5,
       summary=rsgispy.SUMTYPE_MEAN,
       distance_weighted=True,
       normalise_dist=True,
       out_dtype=np.float32,
       no_data_val=-9999.0,
   )

   # 5. In-memory band maths: mask to mangrove extent and clip AGB to [0, 400] Mg/ha
   agb_masked_clipped = BandMathOp(
       {"agb": filled_agb, "msk": mangrove_msk},
       "(msk == 1) ? min(max(agb, 0.0), 400.0) : -9999.0",
       nodata=-9999.0,
       name="mask_and_clip_agb",
   )

   # 6. Execute across tiles and write the final raster (or use MemorySink)
   sink_disk = DiskSink(
       agb_masked_clipped,
       out_agb_img,
       datatype=rsgispy.TYPE_32FLOAT,
       nodata=-9999.0,
       band_names=["AGB"],
       calc_stats=True,
       creation_opts={"TILED": "YES", "COMPRESS": "DEFLATE"},
   )
   TileGraph(sink_disk).run(n_jobs=-1)

API Reference
-------------

.. automodule:: rsgispy.imagecalc.fill
   :members:
   :undoc-members:
   :show-inheritance:
