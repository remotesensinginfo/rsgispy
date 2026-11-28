rsgispy.imagespectral
=====================

The :mod:`rsgispy.imagespectral` subpackage provides spectral image processing,
classification, linear spectral unmixing, endmember table management, spectral
feature transformations, and pre-processing using ``rasterio``, ``numpy``, and
``pandas``.

.. seealso::

   Guide: :doc:`guides/spectral_unmixing`

   Tutorials: :tutorial:`spectral analysis intro <07_spectral_analysis/01_spectral_analysis_intro.ipynb>`, :tutorial:`hyperspectral image analysis <07_spectral_analysis/02_hyperspectral_image_analysis.ipynb>`, :tutorial:`spectral unmixing <07_spectral_analysis/03_spectral_unmixing.ipynb>` (:doc:`tutorials`)

Spectral unmixing workflow
--------------------------

Unmixing estimates, for every pixel, the fractions of a few pure materials
(endmembers) whose mixture gives the pixel's spectrum. The usual steps are:

1. **Estimate the number of endmembers** with
   :func:`~rsgispy.imagespectral.endmember_extract.estimate_n_endmembers_hysime`
   or
   :func:`~rsgispy.imagespectral.endmember_extract.estimate_n_endmembers_hfc`.
2. **Find the endmember spectra**: from known pure areas
   (:func:`~rsgispy.imagespectral.endmembers.extract_avg_endmembers`), or from
   the image itself with
   :func:`~rsgispy.imagespectral.endmember_extract.extract_endmembers_vca`,
   :func:`~rsgispy.imagespectral.endmember_extract.extract_endmembers_nfindr`
   or :func:`~rsgispy.imagespectral.endmember_extract.extract_endmembers_atgp`,
   or with the Pixel Purity Index
   (:func:`~rsgispy.imagespectral.transforms.calc_mnf` ->
   :func:`~rsgispy.imagespectral.endmembers.calc_ppi` ->
   :func:`~rsgispy.imagespectral.endmember_extract.select_ppi_endmembers`).
3. **For multiple endmember methods, build and prune a spectral library**:
   several spectra per material class
   (:func:`~rsgispy.imagespectral.endmembers.make_spectral_library`,
   ``extract_avg_endmembers(per='polygon')``), reduced to the most
   representative ones with :func:`~rsgispy.imagespectral.mesma.prune_library`
   (EAR, MASA, CoB) or
   :func:`~rsgispy.imagespectral.mesma.select_library_ies`.
4. **Unmix** (see the table below).
5. **Check the errors**:
   :func:`~rsgispy.imagespectral.unmixing.calc_unmixing_rmse_residual_err`
   (RMSE, RMSPE, residual), and
   :func:`~rsgispy.imagespectral.unmixing.predict_refl_linear_unmixing` to
   compare the modelled and observed reflectance; MESMA, AutoMCU and ELMM
   also write the RMSE.

.. list-table:: Which unmixing method when
   :header-rows: 1
   :widths: 24 76

   * - Method
     - Use it when
   * - :func:`~rsgispy.imagespectral.unmixing.spec_unmix_fcls`
     - One endmember per material describes the scene well; the default
       choice (fractions non-negative and summing to one).
   * - :func:`~rsgispy.imagespectral.unmixing.spec_unmix_nnls` /
       :func:`~rsgispy.imagespectral.unmixing.spec_unmix_ucls`
     - The fractions need not sum to one (e.g. shade or brightness
       differences) or, for UCLS, should not be constrained at all (to check
       how well the endmembers fit).
   * - :func:`~rsgispy.imagespectral.mesma.mesma`
     - Materials vary (several spectra per class) and each pixel holds only a
       few of the classes; MESMA picks the best model per pixel and leaves
       unmodelled pixels as no data.
   * - :func:`~rsgispy.imagespectral.mesma.automcu`
     - All classes may be present and their spectra vary; gives the mean
       fractions and their uncertainty (standard deviation) over the
       endmember bundles.
   * - :func:`~rsgispy.imagespectral.mesma.sunsal`
     - A large library (tens to hundreds of spectra) with no way of choosing
       a few per pixel; the sparsity picks the spectra present.
   * - :func:`~rsgispy.imagespectral.mesma.elmm`
     - The endmembers are right but their brightness varies from pixel to
       pixel (illumination, topography, grain size); the scaling factors
       absorb it.

Chaining
--------

The pixel-wise spectral functions can be used as nodes of an in-memory
:class:`~rsgispy.imageprocess.TileGraph` (the file-based functions are
wrappers around these builders and give the same result):

* :mod:`~rsgispy.imagespectral.transforms`: ``calc_tasseled_cap_node``, and
  ``pca_projection_node`` / ``mnf_projection_node`` to apply a transformation
  fitted by :func:`~rsgispy.imagespectral.transforms.calc_pca` or
  :func:`~rsgispy.imagespectral.transforms.calc_mnf` (fitting needs
  whole-image statistics; applying it is pixel-wise);
* :mod:`~rsgispy.imagespectral.classification`:
  ``spectral_angle_mapper_node``, ``spectral_correlation_mapper_node``
  (``output='scores'``, ``'best'``, ``'class'`` or ``'all'``);
* :mod:`~rsgispy.imagespectral.unmixing`: ``spec_unmix_ucls_node``,
  ``spec_unmix_nnls_node``, ``spec_unmix_fcls_node`` (given endmembers),
  ``predict_refl_linear_unmixing_node``, ``rescale_unmixing_results_node``
  and ``calc_unmixing_rmse_residual_err_node``;
* :mod:`~rsgispy.imagespectral.mesma`: ``mesma_node``, ``automcu_node``,
  ``sunsal_node`` and ``elmm_node``.

.. code-block:: python

   from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph
   from rsgispy.imagespectral.unmixing import (
       predict_refl_linear_unmixing_node,
       spec_unmix_fcls_node,
   )

   fracs = spec_unmix_fcls_node(RasterSource("refl.tif"), "endmembers.csv")
   pred = predict_refl_linear_unmixing_node(fracs, "endmembers.csv")
   TileGraph([DiskSink(fracs, "fracs.tif"), DiskSink(pred, "pred_refl.tif")]).run()

See :ref:`tilegraph-chainable` for the list of chainable operations.

Submodules
----------

* :doc:`imagespectral/classification` — Spectral Angle Mapper (SAM) and Spectral Correlation Mapper (SCM) similarity mapping and classification.
* :doc:`imagespectral/endmember_extract` — Estimating the number of endmembers (HySime, HFC) and extracting endmembers (ATGP, VCA, N-FINDR, PPI pixel selection).
* :doc:`imagespectral/endmembers` — Endmember ``pandas.DataFrame`` and spectral library I/O, legacy ``.mtxt`` conversion, polygon extraction, plotting, equality checks, and Pixel Purity Index (PPI).
* :doc:`imagespectral/indices` — Spectral curve and index summary utilities, including area under the curve.
* :doc:`imagespectral/mesma` — Multi-endmember unmixing (MESMA, AutoMCU), library pruning (EAR, MASA, CoB, IES), sparse unmixing (SUnSAL) and the extended linear mixing model (ELMM).
* :doc:`imagespectral/preprocessing` — Savitzky-Golay spectral smoothing, outlier masking, and polynomial NaN gap-filling.
* :doc:`imagespectral/spectra` — Continuum removal (convex hull quotient) and absorption feature parameters of a spectrum or an image, and plots of spectra and of a continuum removal.
* :doc:`imagespectral/transforms` — ZCA noise whitening, windowed/incremental PCA, Minimum Noise Fraction (MNF), Tasseled Cap transformations, and streaming histogram matching.
* :doc:`imagespectral/unmixing` — Unconstrained, non-negative and fully constrained linear spectral unmixing, abundance rescaling, reflectance prediction and RMSE/RMSPE evaluation.

.. toctree::
   :maxdepth: 1

   imagespectral/classification
   imagespectral/endmember_extract
   imagespectral/endmembers
   imagespectral/indices
   imagespectral/mesma
   imagespectral/preprocessing
   imagespectral/spectra
   imagespectral/transforms
   imagespectral/unmixing
