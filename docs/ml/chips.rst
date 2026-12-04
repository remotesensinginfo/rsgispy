rsgispy.ml.chips
================

.. seealso::

   :doc:`/formats/chip_dataset` — the specification of the chip dataset
   format (``dataset.json``, ``chips.gpkg`` and the chip rasters).

.. automodule:: rsgispy.ml.chips
   :no-members:

Format
------

.. autodata:: rsgispy.ml.chips.SCHEMA_VERSION
   :no-value:

.. autofunction:: rsgispy.ml.chips.dataset_json_schema

.. autofunction:: rsgispy.ml.chips.write_format_files

Dataset description
-------------------

.. autoclass:: rsgispy.ml.chips.DatasetSpec
   :members:

.. autoclass:: rsgispy.ml.chips.GridSpec
   :members:

.. autoclass:: rsgispy.ml.chips.InputSpec
   :members:

.. autoclass:: rsgispy.ml.chips.BandInfo
   :members:

.. autoclass:: rsgispy.ml.chips.TargetSpec
   :members:

.. autoclass:: rsgispy.ml.chips.ClassDef
   :members:

.. autoclass:: rsgispy.ml.chips.AutoSource
   :members:

.. autoclass:: rsgispy.ml.chips.DerivedRule
   :members:

.. autoclass:: rsgispy.ml.chips.SplitSpec
   :members:

.. autoclass:: rsgispy.ml.chips.SamplingSpec
   :members:

.. autofunction:: rsgispy.ml.chips.read_dataset_spec

.. autofunction:: rsgispy.ml.chips.write_dataset_spec

Datasets
--------

.. autoclass:: rsgispy.ml.chips.ChipDataset
   :members:

.. autofunction:: rsgispy.ml.chips.create_chip_dataset

.. autofunction:: rsgispy.ml.chips.open_chip_dataset

.. autofunction:: rsgispy.ml.chips.add_input

.. autofunction:: rsgispy.ml.chips.add_target

.. autofunction:: rsgispy.ml.chips.target_spec_from_class_img

Chips
-----

.. autofunction:: rsgispy.ml.chips.add_chips

.. autofunction:: rsgispy.ml.chips.chips_from_aoi

.. autofunction:: rsgispy.ml.chips.chips_from_points

.. autofunction:: rsgispy.ml.chips.chips_from_polygons

Checks
------

.. autofunction:: rsgispy.ml.chips.validate_chip_dataset

.. autofunction:: rsgispy.ml.chips.repair_chip_index

Grid helpers
------------

.. automodule:: rsgispy.ml.chips.grid
   :members:
