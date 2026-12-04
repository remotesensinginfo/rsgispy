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

.. autofunction:: rsgispy.ml.chips.chips_from_class_sample

Inputs
------

.. autofunction:: rsgispy.ml.chips.assign_input_sources

.. autofunction:: rsgispy.ml.chips.extract_input_chips

Labels
------

.. autofunction:: rsgispy.ml.chips.extract_auto_labels

.. autofunction:: rsgispy.ml.chips.import_labels

.. autofunction:: rsgispy.ml.chips.derive_chip_targets

Parallel and HPC runs
---------------------

Functions that work chip by chip take ``chip_ids``, ``n_jobs`` and
``write_index``. With ``n_jobs`` > 1, worker processes read and write the chip
files and the calling process writes the index, so the result does not depend
on ``n_jobs``. On a cluster, split the chips into batches (e.g. 500 chips per
job) and run each job with ``write_index=False``: it writes its chip files and
returns the index records, which the job saves with
:func:`~rsgispy.ml.chips.write_chip_records`. A final job writes them all into
the index in one transaction with
:func:`~rsgispy.ml.chips.collect_chip_records`.

.. code:: python

    from rsgispy.ml.chips import (collect_chip_records, extract_input_chips,
                                  select_chips, write_chip_records)

    ids = list(select_chips("my_chips")["chip_id"])
    batch = ids[job_id * 500:(job_id + 1) * 500]
    recs = extract_input_chips("my_chips", "s2", chip_ids=batch, write_index=False)
    write_chip_records(recs, f"records/s2_{job_id:04d}.json")

    # the final job
    collect_chip_records("my_chips", "records/*.json")

.. autofunction:: rsgispy.ml.chips.write_chip_records

.. autofunction:: rsgispy.ml.chips.collect_chip_records

Selecting and reading
---------------------

.. autofunction:: rsgispy.ml.chips.select_chips

.. autofunction:: rsgispy.ml.chips.select_labels

.. autofunction:: rsgispy.ml.chips.select_samples

.. autofunction:: rsgispy.ml.chips.read_chip

.. autofunction:: rsgispy.ml.chips.read_sample

Pairing acquisitions with labels
--------------------------------

.. automodule:: rsgispy.ml.chips.pairing
   :members:

Review
------

Labels are reviewed in QGIS or with these functions; the statuses, stale
reviews and label edits are specified in :doc:`/formats/chip_dataset`. A
typical session: estimate the accuracy of the automated labels from a random
sample, review in QGIS, then apply the edits and record the QGIS reviews.

.. code:: python

    from rsgispy.ml.chips import (apply_label_edits, build_review_vrts,
                                  estimate_auto_label_accuracy, review_summary,
                                  select_review_sample, sync_reviews,
                                  write_qgis_styles)

    write_qgis_styles("my_chips")
    smpl = select_review_sample("my_chips", "mangrove", 200, rnd_seed=42, priority=1)
    build_review_vrts("my_chips", "my_chips/review", target="mangrove",
                      input_name="s2", valid_on="2020-07-01")
    # ... review the sampled labels in QGIS (sort by priority) ...
    sync_reviews("my_chips", "mangrove")
    print(estimate_auto_label_accuracy("my_chips", "mangrove", label_ids=smpl))
    # ... review the rest, drawing label_edits where labels are wrong ...
    apply_label_edits("my_chips", "mangrove")
    sync_reviews("my_chips", "mangrove")
    print(review_summary("my_chips", "mangrove"))

.. autofunction:: rsgispy.ml.chips.set_review_status

.. autofunction:: rsgispy.ml.chips.set_label_validity

.. autofunction:: rsgispy.ml.chips.sync_reviews

.. autofunction:: rsgispy.ml.chips.apply_label_edits

.. autofunction:: rsgispy.ml.chips.calc_label_agreement

.. autofunction:: rsgispy.ml.chips.reset_stale_reviews

.. autofunction:: rsgispy.ml.chips.review_summary

.. autofunction:: rsgispy.ml.chips.select_review_sample

.. autofunction:: rsgispy.ml.chips.estimate_auto_label_accuracy

.. autofunction:: rsgispy.ml.chips.build_review_vrts

.. autofunction:: rsgispy.ml.chips.write_qgis_styles

Content hashes
--------------

.. autofunction:: rsgispy.ml.chips.array_sha256

.. autofunction:: rsgispy.ml.chips.value_sha256

.. autofunction:: rsgispy.ml.chips.file_sha256

Checks
------

.. autofunction:: rsgispy.ml.chips.validate_chip_dataset

.. autofunction:: rsgispy.ml.chips.repair_chip_index

Grid helpers
------------

.. automodule:: rsgispy.ml.chips.grid
   :members:
