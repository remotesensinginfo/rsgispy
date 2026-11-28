rsgispy.imagespectral.mesma
===========================

Multi-endmember and variable-endmember unmixing with spectral libraries:
spectra grouped into classes (bundles), built with
:func:`~rsgispy.imagespectral.endmembers.make_spectral_library` or
:func:`~rsgispy.imagespectral.endmembers.extract_avg_endmembers`
(``per='polygon'``) and stored with
:func:`~rsgispy.imagespectral.endmembers.write_spectral_library`.

.. code-block:: python

   import rsgispy.imagespectral.endmembers as em
   import rsgispy.imagespectral.mesma as ms

   lib = em.extract_avg_endmembers(
       "refl.tif", "training.gpkg", "polys", class_col="cover", per="polygon"
   )
   lib = ms.prune_library(lib, method="ear", n_per_class=5)
   ms.mesma("refl.tif", "mesma.tif", lib, levels=(1, 2), shade="zero",
            out_models_file="mesma_models.csv")

.. automodule:: rsgispy.imagespectral.mesma
   :members:
   :undoc-members:
   :show-inheritance:
