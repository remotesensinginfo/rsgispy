rsgispy.imagespectral.endmember_extract
=======================================

Estimate how many endmembers an image has, then extract their spectra. A
typical workflow:

.. code-block:: python

   import rsgispy.imagespectral.endmember_extract as ee
   import rsgispy.imagespectral.unmixing as su

   n_em, diag = ee.estimate_n_endmembers_hysime("refl.tif", rnd_seed=42)
   ems = ee.extract_endmembers_nfindr("refl.tif", n_em, rnd_seed=42)
   su.spec_unmix_fcls("refl.tif", "fractions.tif", ems)

The functions return endmember tables in the layout of
:mod:`rsgispy.imagespectral.endmembers` (bands as rows, endmembers as
columns).

.. automodule:: rsgispy.imagespectral.endmember_extract
   :members:
   :undoc-members:
   :show-inheritance:
