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

.. autofunction:: rsgispy.ml.chips.iter_samples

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

Splits
------

Chips are assigned to splits in groups, so the same place never appears in
two splits: overlapping, touching and nearby chips share a group, and with
spatial blocks so do the chips in the same equal-area block. The rules are
specified in :doc:`/formats/chip_dataset`.

.. code:: python

    from rsgispy.ml.chips import assign_splits, check_split_leakage

    print(assign_splits("my_chips", block_size=50000, stratify_target="mangrove",
                        n_folds=5, rnd_seed=42))
    assert check_split_leakage("my_chips", buffer=1000).empty

.. autofunction:: rsgispy.ml.chips.assign_splits

.. autofunction:: rsgispy.ml.chips.check_split_leakage

Normalisation statistics
------------------------

Statistics of an input over the training samples are written to
``stats/<name>.json`` in the dataset, where they record the dataset version
and the selection they describe. The same statistics normalise the inputs in
training (:class:`~rsgispy.ml.chips.TorchChipDataset`) and, as a
:class:`~rsgispy.ml.scaling.FeatureScaler`, in inference.

.. code:: python

    from rsgispy.ml.chips import calc_norm_stats, norm_stats_to_scaler

    calc_norm_stats("my_chips", "s2", target="mangrove", max_pxls=2_000_000, rnd_seed=42,
                    out_file="my_chips/stats/s2_train.json")
    scaler = norm_stats_to_scaler("my_chips/stats/s2_train.json", method="zscore")

.. autofunction:: rsgispy.ml.chips.calc_norm_stats

.. autofunction:: rsgispy.ml.chips.read_norm_stats

.. autofunction:: rsgispy.ml.chips.norm_stats_to_scaler

Training with PyTorch
---------------------

:class:`~rsgispy.ml.chips.TorchChipDataset` reads training samples straight
from a chip dataset (it needs ``torch``: ``pip install "rsgispy[torch]"``).
With the default ``variants="random"``, each read of a label draws one of its
matching acquisitions, which gives temporal augmentation.

.. code:: python

    import torch
    from rsgispy.ml.chips import TorchChipDataset

    train = TorchChipDataset("my_chips", "mangrove", inputs=["s2"], stats="s2_train",
                             rnd_seed=42)
    valid = TorchChipDataset("my_chips", "mangrove", inputs=["s2"], splits=("validate",),
                             variants="nearest", stats="s2_train")
    loader = torch.utils.data.DataLoader(train, batch_size=16, shuffle=True, num_workers=4)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    for batch in loader:
        x, y = batch["inputs"]["s2"], batch["label"]

.. autoclass:: rsgispy.ml.chips.TorchChipDataset

Training packs
--------------

A training pack is a frozen, shuffled copy of a selection of samples, written
for fast reading in training: WebDataset tar shards (the default; streamed)
or a Zarr v3 store (random access). rsgispy writes and reads them with the
``webdataset`` library and zarr-python when these are installed (the
``chips`` extra), and otherwise with its own implementation, so neither
encoding needs an extra package. A pack is read without the dataset it came
from, by rsgispy or by other tools (the ``webdataset`` library, zarr-python,
xarray). Its format is specified in :doc:`/formats/training_pack`.

.. code:: python

    import torch
    from rsgispy.ml.chips import TorchPackDataset, export_training_pack

    pack_dir = export_training_pack("my_chips", "my_chips/exports/mangrove_s2", target="mangrove",
                                    inputs=["s2"], splits=["train", "validate"], stats="s2_train",
                                    rnd_seed=42, n_jobs=8)
    train = TorchPackDataset(pack_dir, "train", stats="pack", rnd_seed=42)
    loader = torch.utils.data.DataLoader(train, batch_size=16, num_workers=4)
    for epoch in range(10):
        train.set_epoch(epoch)
        for batch in loader:
            x, y = batch["inputs"]["s2"], batch["label"]

Over WebDataset shards, :class:`~rsgispy.ml.chips.TorchPackDataset` is an
iterable dataset: each epoch it reads the shards in a new order (set with
``set_epoch``) through a shuffle buffer, and gives each sample exactly once
across the DataLoader workers and distributed ranks, so the DataLoader must
not shuffle. Over a Zarr pack it is a map-style dataset, which the DataLoader
can shuffle and sample.

.. autofunction:: rsgispy.ml.chips.export_training_pack

.. autofunction:: rsgispy.ml.chips.open_training_pack

.. autoclass:: rsgispy.ml.chips.TrainingPack
   :members:

.. autofunction:: rsgispy.ml.chips.iter_training_pack

.. autofunction:: rsgispy.ml.chips.validate_training_pack

.. autoclass:: rsgispy.ml.chips.TorchPackDataset
   :members: set_epoch

Other exports
-------------

The chip index can be exported as GeoParquet (a flat table, also with STAC
column names) and the labels as a static STAC catalogue with the label,
ml-aoi and projection extensions. The mappings are specified in
:doc:`/formats/chip_dataset`. Both are also available on the command line
(``rsgischips export --fmt geoparquet|stac``).

.. autofunction:: rsgispy.ml.chips.export_geoparquet

.. autofunction:: rsgispy.ml.chips.export_stac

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
