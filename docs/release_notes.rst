Release notes
=============

0.8.0
-----

This release adds :mod:`rsgispy.modelling.prioritisation`, for systematic
conservation prioritisation: choosing the planning units that meet
conservation targets at least cost, as Marxan and prioritizr do. The input is
one vector layer whose attribute table holds the costs, feature amounts and
locks. A new guide (:doc:`guides/prioritisation`) works through a complete
analysis.

Added
~~~~~

* **Conservation prioritisation** (:mod:`rsgispy.modelling.prioritisation`).

  * :func:`~rsgispy.modelling.prioritisation.create_problem` defines a problem
    from a layer or GeoDataFrame and a dictionary of targets, with units locked
    in or out, boundary, linear and connectivity penalties, limits, and
    optional management zones. Besides the least cost of meeting every target
    there are four objectives for a fixed budget.
    :func:`~rsgispy.modelling.prioritisation.run_prioritisation` does the
    whole analysis in one call, and
    :func:`~rsgispy.modelling.prioritisation.diagnose_infeasibility` explains
    why a problem has no solution.
  * :func:`~rsgispy.modelling.prioritisation.solve_problem` solves it exactly
    with SciPy's mixed integer solver, and reports how far the solution can be
    from the best one.
    :func:`~rsgispy.modelling.prioritisation.solve_problem_annealing` follows
    Marxan's simulated annealing (compiled with ``numba`` if installed, with
    the same results without it), and
    :func:`~rsgispy.modelling.prioritisation.gen_solution_portfolio` finds
    several different exact solutions.
  * Calibration of the boundary length modifier
    (:func:`~rsgispy.modelling.prioritisation.calibrate_blm`,
    :func:`~rsgispy.modelling.prioritisation.calibrate_blm_cohon`,
    :func:`~rsgispy.modelling.prioritisation.calibrate_cost_increase`), species
    penalty factors
    (:func:`~rsgispy.modelling.prioritisation.calibrate_spf`), annealing
    iterations and runs, targets, penalties and zone compatibility, and a test
    for bias at the edge of the study area
    (:func:`~rsgispy.modelling.prioritisation.check_selection_bias`).
  * Evaluation of solutions and of existing protected areas
    (:func:`~rsgispy.modelling.prioritisation.calc_target_coverage`), the
    importance of each unit (selection frequency, replacement cost, priority
    rank, rarity-weighted richness and irreplaceability), comparison of
    solutions, and sensitivity to errors in the data
    (:func:`~rsgispy.modelling.prioritisation.run_sensitivity`).
  * Maps and plots, and reading and writing of Marxan's input files
    (:func:`~rsgispy.modelling.prioritisation.read_marxan_inputs`,
    :func:`~rsgispy.modelling.prioritisation.write_marxan_inputs`).

Changed
~~~~~~~

* The ``modelling`` extra needs ``scipy`` 1.9 or later (was 1.7), for the
  mixed integer solver.

0.7.2
-----

This release adds geomorphons landform classification, and lets corrections to
chip labels be limited to a mask. One parameter of the download functions has
been renamed, which can affect existing scripts (see *Changed*).

Added
~~~~~

* **Geomorphons** (:mod:`rsgispy.elevation.geomorphons`), which classify a DEM
  into ten landforms: flat, peak, ridge, shoulder, spur, slope, hollow,
  footslope, valley and pit (Jasiewicz & Stepinski, 2013).

  * :func:`~rsgispy.elevation.geomorphons.geomorphons` processes a DEM of any
    size in blocks, on several cores with ``n_jobs``, and stores the class
    names and colours in the output. It can also write the ternary pattern
    codes. :func:`~rsgispy.elevation.geomorphons.geomorphons_array` classifies
    an array. Both are much faster with ``numba`` installed, but do not need
    it. The DEM must have a projected coordinate system.
  * :func:`~rsgispy.elevation.geomorphons.geomorphons_node` and
    :func:`~rsgispy.elevation.geomorphons.geomorphons_ternary_node` combine
    geomorphons with other operations in a tile graph, without intermediate
    files.
  * A worked example with maps: :doc:`elevation/geomorphons`.

* :func:`~rsgispy.ml.chips.apply_label_edits` has a new ``edit_masks``
  parameter, which limits edits of a given value to the pixels where a band of
  an input chip has one of the listed values. For example, loss drivers can be
  kept to the pixels mapped as loss, however loosely the polygons are drawn.

Changed
~~~~~~~

* The ``db_json`` parameter of the functions that use a download database is
  now ``db_file``, because the database is an SQLite file. The old name is no
  longer accepted, so scripts that pass ``db_json=`` must be updated. This
  affects:

  * ``create_cmr_dwnld_db`` and ``download_granules_use_dwnld_db`` in
    :mod:`rsgispy.dataaccess.nasa_cmr`;
  * ``create_file_listings_db``, ``filter_file_listings_db`` and
    ``download_files_use_lst_db`` in :mod:`rsgispy.tools.ftp`;
  * ``create_file_listings_db`` and ``download_http_files_use_lst_db`` in
    :mod:`rsgispy.tools.http`.

Fixed
~~~~~

* ``MaxentClassifier`` works with scikit-learn 1.10, which removed the
  ``penalty`` argument of ``LogisticRegression``. It raised a ``KeyError``.

0.7.1
-----

Added
~~~~~

* :func:`~rsgispy.imageprocess.crs_horizontal_equal` tests whether two
  coordinate systems have the same horizontal part, ignoring any vertical part.

Fixed
~~~~~

* Images on the same pixel grid can be used together when only the vertical
  part of their coordinate systems differs, such as EPSG:4326 with the 3D
  EPSG:4979, or with EPSG:4326+3855 (heights above EGM2008). They were treated
  as having different coordinate systems. Heights are not converted between
  vertical datums.

0.7.0
-----

This release adds :mod:`rsgispy.ml.chips`, for building, reviewing and sharing
datasets of image chips for training convolutional neural networks (semantic
segmentation, pixel regression, and chip classification and regression): from
labels extracted automatically from existing products, through review and
correction in QGIS, to training packs that PyTorch reads. Each label records
the period it is valid for and whether it has been checked, and each chip is
stored in its own projected CRS (by default the UTM zone it falls in). The
chip dataset and training pack formats are specified in a new **Format
Specifications** part of the documentation, and a new command-line tool
(``rsgischips``) and guide (:doc:`guides/cnn_training_chips`) cover the
workflow. Two new extras support it: ``chips`` (``pyarrow``, ``pystac``,
``webdataset`` and ``zarr``; part of ``all``) and ``torch``.

Added
~~~~~

* **CNN training-chip datasets** (:mod:`rsgispy.ml.chips`). A chip dataset is
  a folder holding a description file (``dataset.json``), a chip index
  (``chips.gpkg``) and, optionally, chip rasters. The index records each
  chip's box in its native CRS, the input imagery for the chip, the reference
  label of each target with the period the label is valid for, and whether
  each label has been checked. One format supports semantic segmentation,
  pixel regression, chip classification (single and multi-label) and chip
  regression, and datasets can span many UTM zones and the antimeridian.

  * The format is specified in a new **Format Specifications** part of the
    documentation (:doc:`formats/index`, :doc:`formats/chip_dataset`), with a
    JSON Schema for ``dataset.json`` and the SQL of the chip index, both
    generated from the code (:func:`rsgispy.ml.chips.dataset_json_schema`,
    :func:`rsgispy.ml.chips.write_format_files`) and checked by tests.
  * :func:`~rsgispy.ml.chips.create_chip_dataset`,
    :func:`~rsgispy.ml.chips.open_chip_dataset`,
    :func:`~rsgispy.ml.chips.add_input`, :func:`~rsgispy.ml.chips.add_target`
    and :func:`~rsgispy.ml.chips.target_spec_from_class_img` create and
    extend datasets; the spec classes
    (:class:`~rsgispy.ml.chips.DatasetSpec` and others) read, validate and
    write ``dataset.json`` and keep fields they do not know.
  * :func:`~rsgispy.ml.chips.add_chips`,
    :func:`~rsgispy.ml.chips.chips_from_aoi`,
    :func:`~rsgispy.ml.chips.chips_from_points` and
    :func:`~rsgispy.ml.chips.chips_from_polygons` add chips on the dataset
    grid, each in its own UTM zone by default, with deterministic chip ids
    (``<epsg>_<ix>_<iy>``). Footprints that cross the antimeridian are split
    into two-part MultiPolygons.
  * The chip index is a GeoPackage that can be reviewed and edited in QGIS.
    SQLite triggers stored in it log every change of a label's status or
    validity period in ``review_log`` (once per change, including QGIS
    saves) and reject unknown statuses, malformed or reversed periods and
    overlapping periods.
  * :func:`~rsgispy.ml.chips.validate_chip_dataset` checks a dataset against
    the specification and :func:`~rsgispy.ml.chips.repair_chip_index`
    re-creates indexes and triggers dropped by tools that rewrite layers.
    It flags labels with imagery but none in their validity period
    (``temporal_mismatch``), and can write that flag into the labels.
  * :func:`~rsgispy.ml.chips.assign_input_sources` attaches mosaics, scenes
    (matched by footprint) or per-chip sources to chips, each acquisition as
    a dated *variant*; :func:`~rsgispy.ml.chips.extract_input_chips` reads
    each chip's box, warping sources that are not on the chip's grid, and
    records ``valid_frac``, ``cloud_frac`` (from a quality band) and a content
    hash. Chips can stay virtual or be written as chip GeoTIFFs; both read
    back to the same arrays. Inputs can have their own pixel size (e.g. 10 m
    and 20 m bands).
  * :func:`~rsgispy.ml.chips.extract_auto_labels` extracts labels from
    existing products (with class mapping, colour tables and label
    statistics; the validity period comes from the product),
    :func:`~rsgispy.ml.chips.import_labels` adds labels made elsewhere and
    :func:`~rsgispy.ml.chips.derive_chip_targets` computes chip-level targets
    (majority, presence, class fractions, mean, median) from pixel targets.
    :func:`~rsgispy.ml.chips.chips_from_class_sample` places chips on a
    stratified random sample of a class image, recording strata and
    inclusion probabilities.
  * Per-chip work runs in parallel (``n_jobs``) or as HPC batch jobs:
    ``write_index=False`` returns index records that
    :func:`~rsgispy.ml.chips.write_chip_records` saves and
    :func:`~rsgispy.ml.chips.collect_chip_records` writes in one transaction,
    giving the same index as a serial run.
  * :func:`~rsgispy.ml.chips.select_chips`,
    :func:`~rsgispy.ml.chips.select_labels` and
    :func:`~rsgispy.ml.chips.select_samples` select places, labels and
    training samples; samples pair each label with acquisitions inside its
    validity period (widened by ``max_time_gap``), choosing variants with the
    ``all``, ``random`` or ``nearest`` policy
    (:mod:`rsgispy.ml.chips.pairing`). :func:`~rsgispy.ml.chips.read_chip`
    and :func:`~rsgispy.ml.chips.read_sample` read them as arrays with valid
    masks and metadata.
  * Review: :func:`~rsgispy.ml.chips.set_review_status` and
    :func:`~rsgispy.ml.chips.set_label_validity` record reviews with the
    content hash of what was reviewed, so
    :func:`~rsgispy.ml.chips.reset_stale_reviews` finds labels that changed
    afterwards; :func:`~rsgispy.ml.chips.sync_reviews` records the hash of
    reviews made in QGIS. :func:`~rsgispy.ml.chips.apply_label_edits` burns
    correction polygons (scoped to a label, a period or every label of a
    chip) into the automated labels, and
    :func:`~rsgispy.ml.chips.calc_label_agreement` measures how far labels
    moved from them.
  * :func:`~rsgispy.ml.chips.select_review_sample` draws a (stratified)
    random sample to review and
    :func:`~rsgispy.ml.chips.estimate_auto_label_accuracy` estimates the
    accuracy of the automated labels from it, weighted by the chips'
    inclusion probabilities, with confidence intervals;
    :func:`~rsgispy.ml.chips.review_summary` counts labels by status.
  * :func:`~rsgispy.ml.chips.build_review_vrts` mosaics label and input
    chips for viewing (one VRT per CRS, optionally for labels valid on a
    date) and :func:`~rsgispy.ml.chips.write_qgis_styles` stores QGIS styles
    in the index: labels coloured by status, a status drop-down, date
    pickers, temporal properties on the validity period and the reviewer
    filled in from the QGIS user name.
  * :func:`~rsgispy.ml.chips.assign_splits` assigns chips to the training,
    validation and test splits (and cross-validation folds) in groups, so the
    same place never appears in two splits: overlapping, touching and nearby
    chips share a group, and so do the chips in the same equal-area spatial
    block. The assignment can be stratified by a target's classes or values,
    and keeps existing splits when chips are added.
    :func:`~rsgispy.ml.chips.check_split_leakage` (and a new
    ``split_leakage`` check of :func:`~rsgispy.ml.chips.validate_chip_dataset`)
    finds chips in different splits that overlap, touch, lie within a buffer
    or share a group.
  * :func:`~rsgispy.ml.chips.calc_norm_stats` computes per-band
    normalisation statistics of an input over the training samples (mean,
    standard deviation, range, percentiles, median and MAD) and writes them
    into the dataset, tied to its version and the selection used;
    :func:`~rsgispy.ml.chips.norm_stats_to_scaler` turns them into a fitted
    :class:`~rsgispy.ml.scaling.FeatureScaler` for inference. The statistics
    file format is part of the chip dataset specification.
  * :func:`~rsgispy.ml.chips.iter_samples` reads samples one by one, and
    :class:`~rsgispy.ml.chips.TorchChipDataset` is a PyTorch dataset of them
    (normalised with the statistics, with a new label variant drawn at each
    read for temporal augmentation). ``torch`` is optional: install it with
    the new ``torch`` extra (``pip install "rsgispy[torch]"``); it is imported
    only when the dataset class is used.
  * :func:`~rsgispy.ml.chips.export_training_pack` writes a **training
    pack**: a frozen, shuffled copy of a selection of samples for fast
    training, which is read without the dataset. There are two encodings:
    WebDataset tar shards (``fmt="webdataset"``, the default; streamed) and
    a Zarr v3 store (``fmt="zarr"``; random access, and readable by xarray).
    rsgispy writes and reads them with the ``webdataset`` library and
    zarr-python when these are installed (the ``chips`` extra), and
    otherwise with its own implementation, which needs only the standard
    library and numpy. Either implementation reads the packs the other
    writes, and ``RSGISPY_DISABLE_WEBDATASET=1`` or
    ``RSGISPY_DISABLE_ZARR=1`` selects rsgispy's own although the library is
    installed. A pack's ``manifest.json`` records the selection, the dataset
    version, the band scales, the normalisation statistics and the size and
    SHA-256 hash of every file. :func:`~rsgispy.ml.chips.open_training_pack`,
    :func:`~rsgispy.ml.chips.iter_training_pack` and
    :func:`~rsgispy.ml.chips.validate_training_pack` read and check packs,
    and :class:`~rsgispy.ml.chips.TorchPackDataset` reads them in PyTorch:
    over WebDataset shards it streams the shards in a new order each epoch
    through a shuffle buffer and gives each sample exactly once per epoch
    across ``DataLoader`` workers and distributed ranks; over Zarr it has
    random access. The pack format is specified in
    :doc:`formats/training_pack`.
  * :func:`~rsgispy.ml.chips.export_geoparquet` writes the chips, or the
    labels of a target with their chips, as GeoParquet (optionally with STAC
    column names), and :func:`~rsgispy.ml.chips.export_stac` writes a static
    STAC 1.1 catalogue with a collection per target and an item per label,
    using the label, ml-aoi and projection extensions (validity periods
    become ``start_datetime`` and ``end_datetime``).
  * A new command-line tool, ``rsgischips``, creates datasets, adds chips,
    extracts inputs and labels, sets review statuses and validity periods,
    applies label edits, validates and summarises datasets, and exports
    training packs, GeoParquet and STAC.
  * A new guide, :doc:`guides/cnn_training_chips`, goes from automated
    labels to a trained CNN, with code from an example script that the test
    suite runs.
  * A new ``chips`` extra (``pyarrow``, ``pystac``, ``webdataset``,
    ``zarr``) for the GeoParquet export, STAC validation, and training packs
    written and read with the ``webdataset`` library and zarr-python; it is
    part of ``all``. ``rsgispyinfo`` reports the ``chips`` and ``torch``
    extras.

0.6.0
-----

This release removes optional dependencies that are no longer maintained
(``pysondb``, ``alphashape``, ``pyexiftool``, ``mpl-scatter-density`` and
``seaborn``), replacing them with the standard library, ``shapely`` and
``matplotlib``, and raises the minimum Python version to 3.12.

Changed
~~~~~~~

* **Python 3.12 or later is required** (it was 3.10). The core dependencies
  (``numpy``, ``scipy``, ``rasterio``, ``pyproj``) need 3.12 for their
  current releases, and Python 3.10 reached its end of life in October 2026.
* **HTTP, FTP and NASA CMR download databases are SQLite files.**
  ``rsgispy.tools.http.create_file_listings_db``,
  ``rsgispy.tools.ftp.create_file_listings_db``,
  ``filter_file_listings_db``, ``download_files_use_lst_db``,
  ``download_http_files_use_lst_db``,
  ``rsgispy.dataaccess.nasa_cmr.create_cmr_dwnld_db`` and
  ``download_granules_use_dwnld_db`` use the standard library
  :mod:`sqlite3` instead of ``pysondb``, so they no longer need an optional
  package. A database written by an earlier version (a ``pysondb`` JSON file)
  is not read: these functions raise an error and the database must be
  created again. Each download is recorded as soon as it completes, so an
  interrupted run resumes where it stopped. In the NASA CMR database, the CMR
  granule ID is stored as ``granule_id``.
* ``rsgispy.vector.geoms.create_alpha_shape`` calculates the hull with
  :func:`shapely.concave_hull` instead of the ``alphashape`` package. The
  ``alpha_val``, ``alpha_vals`` and ``max_iter`` arguments are replaced by
  ``ratio`` (``0`` most concave to ``1`` the convex hull; default ``0.3``)
  and ``allow_holes``, the hull is calculated in the layer's own coordinates,
  and the second element of the returned tuple is the ``ratio``.
* ``rsgispy.mapping.vector.create_vec_pt_density_map`` bins the points with
  matplotlib's ``hexbin``, so it draws on an ordinary axis (no
  ``projection='scatter_density'``). ``density_dpi`` is replaced by
  ``gridsize``, and the returned artist is a
  :class:`matplotlib.collections.PolyCollection`.
* The EXIF functions in :mod:`rsgispy.tools.imaging` and
  :mod:`rsgispy.droneutils` call the ExifTool program through an internal
  helper instead of the ``pyexiftool`` package. ExifTool must still be
  installed and on ``PATH`` (or set ``RSGISPY_EXIFTOOL`` to its path); the
  functions raise an error saying so if it is not found. The
  ``HAVE_EXIFTOOL`` flags are removed.
* The class distribution plots of the classification, regression and SDM
  feature tools are drawn with matplotlib only (``seaborn`` is no longer
  used if installed).

Dependencies
~~~~~~~~~~~~

* Removed: ``pysondb`` (``dataaccess``), ``alphashape`` (``vector``),
  ``mpl-scatter-density`` (``mapping``), ``pyexiftool`` (``imaging``).
* Added: ``affine`` (core; it was installed with ``rasterio``),
  ``joblib`` and ``tabulate`` (``classification``), ``joblib``
  (``regression``), and a new ``changedetect`` extra with ``pyod``
  (included in ``all``).

0.5.1
-----

This release reworks spectral unmixing. The ``pysptools``, ``cvxopt`` and
``pyMCR`` wrappers and the exhaustive unmixer are removed, and the unmixing
and endmember functions share one set of argument names and rules. New
functions estimate the number of endmembers and extract them from an image
(HySime, HFC, ATGP, VCA, N-FINDR, PPI selection), and a new
:mod:`rsgispy.imagespectral.mesma` module adds spectral libraries and
multi-endmember and variable-endmember unmixing (MESMA, library pruning,
AutoMCU, SUnSAL, ELMM). Several argument names and defaults change; see the
lists below if you upgrade from 0.5.0.

Removed
~~~~~~~

* The ``pysptools``, ``cvxopt`` and ``pyMCR`` unmixing wrappers
  (``spec_unmix_spts_ucls``, ``spec_unmix_spts_nnls``,
  ``spec_unmix_spts_fcls``, ``spec_unmix_pymcr_nnls``,
  ``spec_unmix_pymcr_fcls``) and those packages from the ``unmixing`` extra,
  which now installs ``scipy`` only. Use ``spec_unmix_ucls``,
  ``spec_unmix_nnls`` and ``spec_unmix_fcls``. The pyMCR wrappers re-fitted
  the endmembers they were given, so they were not fixed-endmember unmixing.
* ``exhcon_linear_spec_unmix`` (exhaustive grid search over abundances); use
  ``spec_unmix_fcls``.
* ``summarise_multi_endmember_linear_unmixing`` and ``ImageEndmemberInfo``.
  To choose per pixel between endmember sets, put their spectra in one
  spectral library (a class per material) and run ``mesma``: it fits every
  model of the library and keeps the lowest-RMSE model that passes its
  constraints (``levels`` sets the number of classes per model).

Added
~~~~~

* :mod:`rsgispy.imagespectral.endmember_extract`: estimating the number of
  endmembers (``estimate_n_endmembers_hysime``, HySime;
  ``estimate_n_endmembers_hfc``, HFC virtual dimensionality), extracting
  them (``extract_endmembers_atgp``, ``extract_endmembers_vca``,
  ``extract_endmembers_nfindr``) and selecting endmembers from PPI counts
  (``select_ppi_endmembers``). They stream the image and work on a seeded
  sample of valid pixels that does not depend on the block size.
* Spectral libraries (spectra grouped into classes):
  ``make_spectral_library``, ``coerce_spectral_library``,
  ``library_classes``, ``read_spectral_library`` and
  ``write_spectral_library`` in :mod:`rsgispy.imagespectral.endmembers`, and
  ``extract_avg_endmembers(per='polygon' | 'pixel')`` to build one from
  training polygons.
* :mod:`rsgispy.imagespectral.mesma`: MESMA (``mesma``, ``mesma_node``,
  ``mesma_models``), library pruning (``calc_library_ear_masa_cob``,
  ``prune_library``, ``select_library_ies``), AutoMCU (``automcu``), sparse
  unmixing (``sunsal``) and the extended linear mixing model (``elmm``),
  each with a tile-graph node.

Changed
~~~~~~~

* **Unmixing arguments.** In ``spec_unmix_ucls``, ``spec_unmix_nnls``,
  ``spec_unmix_fcls`` and their nodes, only the input, output and endmembers
  are positional; the rest are keyword-only. The nodes' mask argument is
  ``valid_msk_img`` (it was ``vld_msk``). The file functions take
  ``no_data_val``, ``datatype`` and ``creation_opts``, and the nodes
  ``out_dtype``. ``out_no_data_val=None`` gives the default for the output
  type (-9999 for float).
* **gain** must be positive and divides the image and endmember spectra
  whenever it is not ``1``; it was ignored below ``1`` in the unmixing
  functions and the endmember readers (``read_endmembers_df``,
  ``convert_mtxt_to_df``, ``coerce_endmembers_df``, ``plot_endmembers``).
  ``weight`` must be positive and finite.
* ``predict_refl_linear_unmixing`` and ``calc_unmixing_rmse_residual_err``
  name the abundance image ``unmix_img`` (it was ``in_unmix_coefs_img`` /
  ``input_unmix_img``).
* ``calc_unmixing_rmse_residual_err`` skips pixels with any band ``<= 0``,
  as the unmixing functions do (it only skipped all-zero pixels), and always
  sets the band names. New nodes: ``rescale_unmixing_results_node`` and
  ``calc_unmixing_rmse_residual_err_node``.
* ``calc_ppi``: ``niters``, ``lthres``, ``uthres`` and ``img_gain`` are
  ``n_skewers``, ``lower_thres``, ``upper_thres`` and ``gain``, all
  keyword-only; ``no_data_val``, ``valid_msk_img`` and ``creation_opts``
  were added. The skewers are isotropic random unit vectors (they were
  uniform in a cube, which favours its diagonals), so counts differ.
* ``extract_avg_endmembers`` takes ``no_data_val`` and ``gain``.
* ``spectral_angle_mapper``, ``spectral_correlation_mapper`` and their
  nodes: ``img_gain`` and ``endmembers_gain`` were removed (the angles and
  correlations do not change when the image or the endmembers are scaled, so
  they had no effect), the nodes' mask is ``valid_msk_img`` (it was
  ``vld_msk``), and only the input, output and endmembers are positional.
* ``pca_projection_node``, ``mnf_projection_node`` and
  ``calc_tasseled_cap_node`` take ``valid_msk_img`` (it was ``vld_msk``); the
  Tasseled Cap functions take their options as keywords only, and ``gain``
  must be positive.
* ``calc_continuum_removal_img``: the input no-data value is ``no_data_val``
  (it was ``in_no_data_val``) and the output one ``out_no_data_val`` (it was
  ``no_data_val``; default -9999).
* Change detection (``image_difference``, ``image_ratio``,
  ``change_vector_analysis``, ``slow_feature_analysis``,
  ``multivariate_alteration_detection`` and the nodes): the valid mask is
  ``valid_msk_img`` / ``valid_msk_val`` (it was ``vld_msk_img`` /
  ``vld_msk_val``, and ``vld_msk`` for the nodes), the input no-data values
  ``base_no_data_val`` / ``chng_no_data_val`` (they were ``base_img_no_data``
  / ``chng_img_no_data``) and the output one ``out_no_data_val`` (it was
  ``no_data_val``). ``image_difference`` and ``image_ratio`` (and their
  nodes) write invalid pixels as -9999 by default and set it as the no-data
  value; they wrote ``0`` with no no-data value, which looked like "no
  change". The ``find_class_*_outliers`` functions take ``valid_msk_img`` /
  ``valid_msk_val`` (they were ``in_msk_img`` / ``img_mask_val``).

0.5.0
-----

This release fixes the bugs found in a full review of the package and makes
the API more consistent. Several fixes change results; check the sections
below if you upgrade from 0.4.x.

Integer outputs, clamping and no data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Integer outputs are rounded and clamped.** Every function that writes an
  integer raster now rounds to the nearest integer and clamps to the data
  type's range (previously values were truncated and could wrap around, e.g.
  ``400`` written as ``uint8`` became ``144``). Where a valid value would land
  on the no-data value it is moved one step away. The ``clamp_int``
  argument was removed. Outputs that previously truncated (e.g. slope or
  filters written as integers) can differ by 1.
* **One default output no-data value.** ``-9999`` for floating-point outputs,
  the type's minimum (signed) or maximum (unsigned) for integer outputs, and
  ``0`` for thematic class maps (:func:`rsgispy.imageprocess.default_out_nodata`).
  The optical and SAR indices previously used ``-999``. ``calc_img_rescale``
  (and its node) now take the current no-data value from the input header
  and default the new one to this value (both were ``0``), and
  ``get_linear_model_band_maths_exp`` writes ``-9999`` outside the valid
  mask (it wrote ``0``).
* ``Cast`` and ``DiskSink`` remap a no-data value that the output type cannot
  hold (e.g. ``-9999`` to ``uint8``) to the type's default and record it.
* Per-pixel statistics (``calc_multi_img_band_stats``,
  ``image_pixel_column_summary``, ``get_img_sum_stats_in_pxl``) write and set
  the no-data value where no input is valid (previously ``0``).
* ``calc_area_under_curve`` masks no data and now uses the trapezoid rule
  between the band centres (``method='rectangle'`` keeps the old sum).
* ``resample_img_to_match`` and ``reproject_image`` take the source no-data
  value from the input header; without one, no pixels are masked.
* Change detection (CVA, SFA, IR-MAD, difference, ratio) compares a pixel only
  when every band is valid on both dates.
* Thematic statistics are exact for integer ranges wider than 65536 values.
* The per-pixel standard deviation (``image_pixel_column_summary``,
  ``calc_multi_img_band_stats``, ``get_img_sum_stats_in_pxl``) is the
  population one by default, as for ``calc_basic_img_band_stats``; pass
  ``ddof=1`` for the sample one (the previous behaviour).
* ``image_pixel_column_summary`` takes the no-data value from the input header
  by default; it used ``0``, which dropped real zeros.

Grids, CRSs and vectors
~~~~~~~~~~~~~~~~~~~~~~~

* Inputs whose pixel grids are offset by a fraction of a pixel now raise
  (resample them first) instead of being combined with a silent shift.
* Slope, aspect, hillshade, the incidence/exitance angles and ``shadow_mask``
  raise for a DEM in a geographic CRS (use the ``*_pxl_res_img`` variants).
* Vector spatial predicates, spatial joins, point counts and near distances
  reproject the second layer to the first one's CRS.
* ``vec_def_epsg`` is only used when the vector layer has no CRS.
* In-place ``*_file`` updates write back to the layer that was read.
* Empty vector results are written as empty layers (with a warning); empty
  zonal statistics inputs give empty results.
* ``calc_zonal_band_pxl_counts`` counts only valid pixels in its total and
  writes the number of no-data pixels to ``nodata_field``
  (``'nodata_count'``).
* The polygon zonal statistics take ``reproj_vec``.
* Zonal statistics and point extraction write column names as given; they
  were lowercased (``mean_field="B1_Mean"`` gave ``b1_mean``).
* ``merge_utm_vecs_wgs84`` splits features at WGS84 zone boundaries and keeps
  point and line layers.
* UTM helpers handle longitude 180, the Norway and Svalbard exceptions and
  bounding boxes crossing the antimeridian; ``utm_from_epsg`` validates its
  input.

Machine learning
~~~~~~~~~~~~~~~~

* An integer ``cv`` gives shuffled (and, for classification, stratified)
  folds; fold assignments differ from earlier versions.
* The Optuna ``direction`` defaults to the direction of the metric
  (``rmse``/``mae`` are minimised); a conflicting direction raises.
* Prediction no data never collides with an output class.
* Area-weighted commission/omission are percentages; the old proportions are
  ``commission_area_prop`` / ``omission_area_prop``.
* ``lassolars_feature_selection`` standardises predictors and fits each target.
* New: PDP options for classification ``calc_feature_response_curves``,
  ``method`` for the SDM ``correlation_matrix``, repeated k-fold and jackknife
  fitting for classifiers, and per-pixel ensemble uncertainty
  (``out_uncert_img``) for regressors.

API changes
~~~~~~~~~~~

* ``calc_band_percentile`` and ``perform_dos_calc(dark_obj_percentile=...)``
  take percentiles in ``[0, 100]`` (they took 0-1).
* ``polygonise_raster_to_vec_lyr`` uses the argument order of
  ``polygonise_raster_tiled`` (``input_img`` first, ``out_format``
  keyword-only) and takes ``no_data_val``. The old RSGISLib order is no
  longer accepted.
* ``kernel`` filters are true convolutions; ``apply_kernel_correlation_filter``
  gives the old correlation. Window filters, GLCM and morphology take
  ``border_mode``.
* ``DpRVI_VV``, ``DpRVI_HH`` and ``RVI4S1`` compute the published DpRVI
  (Mandal et al. 2020) instead of the simple dual-pol RVI.
* The ``rsgispy.zonalstats.METHOD_*`` constants were removed, and
  ``extract_avg_endmembers(pxl_in_poly_method=...)`` is replaced by
  ``all_touched`` and ``small_poly_fallback``.
* Otsu, Yen, ISODATA and the histogram cross-entropy use 256 histogram bins
  by default (``bins='fd'`` gives the previous Freedman-Diaconis rule), so
  thresholds can shift slightly.
* ``find_files_ext`` and ``find_files_mpaths_ext`` return a sorted list of
  paths (previously a dictionary keyed by file name, which lost same-named
  files in different folders).
* ``is_summer_winter`` treats the hemispheres as mirror images (April to
  September is the southern winter; it was May to October).
* New: ``extract_segment_stats(seg_no_data_val=...)``, a COG guard in
  ``set_img_pxl_values``, ``rsgispy.tools.files.safe_join``.

Other fixes
~~~~~~~~~~~

* Remote file names can no longer write outside the download folder (FTP,
  NASA CMR); FTP downloads use ``.incomplete`` files.
* Copernicus downloads refresh their token and continue after network errors.
* Tiled segmentation gives connected segments; strict local minima are found
  on the image border; ``eliminate_small_segments`` masks reference no data.
* File locks are atomic; ``delete_file_with_basename`` matches only the base
  name; date helpers reject non-positive intervals.
