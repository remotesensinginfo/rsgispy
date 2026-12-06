Training chips for CNNs
=======================

This guide builds a dataset of image chips for training a convolutional
neural network (CNN) with :mod:`rsgispy.ml.chips`, from labels extracted
automatically from an existing map to training packs that PyTorch reads.

A *chip* is a small, fixed-size box on a pixel grid (e.g. 256 x 256 pixels
at 10 m). For each chip, a *chip dataset* records:

* its box, in the chip's own projected CRS (the UTM zone it falls in, so
  chips anywhere on Earth have square pixels);
* the imagery to read for it (its *inputs*), with the date of each
  acquisition;
* the reference label of each *target* (the variable to predict), the
  period the label is valid for, how it was made (extracted automatically
  from an existing product, drawn by hand, …) and whether it has been
  checked.

The labels are reviewed and corrected in QGIS, with no plugin, and every
step can be repeated as the dataset grows. When the dataset is ready, a
selection of samples is written as a *training pack*: a frozen, shuffled
copy that trains fast and that can be shared and read without the dataset.

The same dataset supports semantic segmentation (used in this guide), pixel
regression, and chip classification and regression. The formats are
specified in :doc:`../formats/chip_dataset` and
:doc:`../formats/training_pack`.

.. contents:: Contents
   :local:
   :depth: 1

Installation
------------

Chip datasets, training packs in both encodings and the STAC export need
only rsgispy's core dependencies. The ``chips`` extra adds ``pyarrow`` for
the GeoParquet export, ``pystac`` to check STAC exports, and the
``webdataset`` library and zarr-python, which rsgispy then uses to write and
read training packs (without them it uses its own implementation of both
encodings). Training with PyTorch needs ``torch``:

.. code-block:: bash

   pip install "rsgispy[chips,torch]"

PyTorch builds differ by GPU, so you may prefer to install ``torch`` as the
PyTorch documentation describes. Opening a Zarr pack with xarray needs
``xarray``.

Overview
--------

.. code-block:: text

   AOI polygons, annual Sentinel-2 composites, an existing mangrove map
            │
            ▼
   1. Describe the dataset ─────► dataset.json: grid, inputs, targets
            │
            ▼
   2. Create it and add chips ──► chips.gpkg: one row per chip
            │
            ▼
   3. Attach imagery ───────────► the acquisitions of each chip (variants)
            │
            ▼
   4. Automated labels ─────────► a label per chip, valid 2018–2020
            │
            ▼
   5. Review (QGIS) ────────────► statuses, corrections, accuracy estimate
            │
            ▼
   6. Splits ───────────────────► train / validate / test, by spatial blocks
            │
            ▼
   7. Normalisation statistics ─► stats/s2_train.json
            │
            ▼
   8. Training packs ───────────► WebDataset tar shards, Zarr store
            │
            ├─► 9. Train a CNN (PyTorch)
            └─► 10. GeoParquet and STAC exports

The code comes from the example script ``docs/examples/cnn_training_chips.py``
(included below step by step). The scenario is mangrove mapping: annual
Sentinel-2 median composites for 2018, 2019 and 2020 (blue, green, red and
NIR, reflectance x 10000) and an existing mangrove map of 2020 whose classes
are taken to hold for the whole of 2018–2020. The test suite runs the script
on small synthetic data, so the code on this page is always tested.

Step 1 — Describe the dataset
-----------------------------

Everything that is the same for every chip goes in the dataset description
(``dataset.json``): the pixel grid and chip size, the inputs with their bands
(and the ``scale`` that turns stored values into reflectance), and the
targets. The ``mangrove`` target is a segmentation target with two classes.
Its *auto source* is the existing map: ``class_map`` maps the map's values to
the target's classes, and ``valid_start`` and ``valid_end`` give the period
its labels are valid for. Here the 2020 map is assumed to hold from 2018 to
2020, so each label will pair with all three annual composites.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-1-describe]
   :end-before: # [end-step-1-describe]
   :dedent: 4

The description can also be written as a JSON file. Every field is listed in
:doc:`../formats/chip_dataset`, which also has a complete example.

Step 2 — Create the dataset and add chips
-----------------------------------------

:func:`~rsgispy.ml.chips.create_chip_dataset` creates the folder, writes
``dataset.json`` and creates the chip index (``chips.gpkg``), a GeoPackage
that QGIS opens directly. :func:`~rsgispy.ml.chips.chips_from_aoi` tiles the
areas of interest with chips on the grid, each in the UTM zone of its centre.
Chips can also be centred on points (:func:`~rsgispy.ml.chips.chips_from_points`),
placed on polygons (:func:`~rsgispy.ml.chips.chips_from_polygons`) or drawn
as a stratified sample of an existing classification
(:func:`~rsgispy.ml.chips.chips_from_class_sample`).

Chips that touch or overlap always go to the same split (step 6), so that
no place is in two splits. Tiling an AOI edge to edge would put every chip in
one group, so here a ``stride`` of 1.5 chips leaves gaps between them.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-2-create]
   :end-before: # [end-step-2-create]
   :dedent: 4

Step 3 — Attach imagery
-----------------------

:func:`~rsgispy.ml.chips.assign_input_sources` attaches imagery to the
chips. Each image becomes a *variant* of the input for the chips it covers,
numbered in order of date, with its acquisition period (here the year of the
composite). Images can be scenes, mosaics or composites in any CRS; they are
read for each chip's box (and warped onto the chip's grid when needed).

At this point the chips are *virtual*: their data are read from the
composites when they are needed. :func:`~rsgispy.ml.chips.extract_input_chips`
reads each chip, records its valid fraction and a content hash, and writes it
to its own file (``inputs/s2/<chip_id>_s0_v<variant>.tif``), which is faster
to read and lets the dataset be moved without the composites. With
``materialise=False`` the chips stay virtual and only the fraction and the
hash are recorded.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-3-inputs]
   :end-before: # [end-step-3-inputs]
   :dedent: 4

On a cluster, the extraction can run as many jobs, each writing its chips and
returning its index records (see :doc:`../ml/chips`).

Step 4 — Automated labels
-------------------------

:func:`~rsgispy.ml.chips.extract_auto_labels` reads the existing map for each
chip, maps its classes and writes a label raster
(``labels/mangrove/auto/<label_id>.tif``, with a colour table). Each label is
recorded with its validity period (from the auto source), the method
``automated`` and the status ``unchecked``.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-4-labels]
   :end-before: # [end-step-4-labels]
   :dedent: 4

A chip can have several labels for a target over time, each with its own
period (for example one valid 2007–2010 and another from 2011, after a
change). Labels drawn by hand, or produced elsewhere, are added with
:func:`~rsgispy.ml.chips.import_labels`.

Step 5 — Review the labels
--------------------------

Automated labels have errors, so they are checked. The status of each label
is one of ``unchecked``, ``confirmed``, ``corrected``, ``rejected`` and
``uncertain``, and training uses the *accepted* statuses (``confirmed`` and
``corrected`` by default).

Review in QGIS: open ``chips.gpkg`` and the label and input chips (or the
VRT mosaics of :func:`~rsgispy.ml.chips.build_review_vrts`).
:func:`~rsgispy.ml.chips.write_qgis_styles` stores styles and forms in the
GeoPackage, so the target layer shows each chip's outline coloured by status,
with a drop-down for the status and date pickers for the validity period.
Wrong areas are corrected by drawing polygons with the right class in the
``label_edits`` layer; :func:`~rsgispy.ml.chips.apply_label_edits` then burns
them into corrected copies of the labels, which keep the automated labels
unchanged. Every change of status or period is logged, and a review becomes
*stale* when the label changes after it.

To decide whether the automated labels can be used as they are, review a
random sample of them (:func:`~rsgispy.ml.chips.select_review_sample`) and
estimate their accuracy with
:func:`~rsgispy.ml.chips.estimate_auto_label_accuracy`. Here the reviewer's
decisions are recorded in code:

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-5-review]
   :end-before: # [end-step-5-review]
   :dedent: 4

If a label holds for a longer or shorter period than its source said (for
example, the imagery shows the mangroves were cleared in 2019),
:func:`~rsgispy.ml.chips.set_label_validity` changes its period.

Step 6 — Splits
---------------

:func:`~rsgispy.ml.chips.assign_splits` assigns the chips to the ``train``,
``validate`` and ``test`` splits in spatial blocks (``block_size`` metres in
an equal-area CRS), so that nearby chips, which are alike, do not end up in
different splits and inflate the accuracy.
:func:`~rsgispy.ml.chips.check_split_leakage` checks that no chips in
different splits overlap, touch or share a group.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-6-splits]
   :end-before: # [end-step-6-splits]
   :dedent: 4

Step 7 — Normalisation statistics
---------------------------------

:func:`~rsgispy.ml.chips.calc_norm_stats` computes per-band statistics of an
input over the training samples (mean, standard deviation, percentiles, …)
and writes them to ``stats/s2_train.json``. The same statistics normalise the
inputs in training and when the model is applied. Here training uses every
label except rejected ones: the review showed the automated labels are
accurate.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-7-stats]
   :end-before: # [end-step-7-stats]
   :dedent: 4

Step 8 — Training packs
-----------------------

A training pack is a frozen, shuffled copy of a selection of samples. Each
sample is a label paired with an acquisition of each input: with
``variants="all"`` (the default), a label valid 2018–2020 gives three samples,
one per composite, which is a form of temporal augmentation. The arrays are
stored as they are read (``apply_scale=False``), with the scales and the
statistics recorded in the pack's ``manifest.json``, with the size and
SHA-256 hash of every file.

There are two encodings:

* **WebDataset** (``fmt="webdataset"``, the default): tar shards of
  ``shard_size`` samples, read sequentially. This is the fastest way to
  stream samples from local disks or object storage, and it scales to any
  size. Chips of different sizes can be mixed.
* **Zarr** (``fmt="zarr"``): a Zarr v3 store with one array per input, with
  random access to any sample, which suits map-style datasets and analysis
  with xarray. All chips must have the same size.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-8-packs]
   :end-before: # [end-step-8-packs]
   :dedent: 4

:func:`~rsgispy.ml.chips.validate_training_pack` checks every file against
the manifest. A pack does not need rsgispy to be read: the shards are
ordinary tar files that the `webdataset <https://github.com/webdataset/webdataset>`__
library reads (the shard names are in the manifest), and the Zarr store
opens with zarr-python and xarray (see :doc:`../formats/training_pack`):

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-8-webdataset]
   :end-before: # [end-step-8-webdataset]
   :dedent: 4

Step 9 — Train a CNN
--------------------

:class:`~rsgispy.ml.chips.TorchPackDataset` reads a pack in PyTorch. Each
item is a dict with the input tensors (scaled and normalised with the
statistics recorded in the pack, ``stats="pack"``), the valid-pixel masks and
the label, in which nodata pixels are set to the target's ``ignore_value``,
so the loss skips them.

Over WebDataset shards it is an iterable dataset that reads the shards in a
new order each epoch (``set_epoch``) through a shuffle buffer, and gives each
sample exactly once per epoch across DataLoader workers and distributed
ranks. Over a Zarr pack it is a map-style dataset with random access, used
here for validation. The network is a toy; any segmentation model takes the
same batches.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-9-train]
   :end-before: # [end-step-9-train]
   :dedent: 4

While labels are still being reviewed,
:class:`~rsgispy.ml.chips.TorchChipDataset` reads samples straight from the
dataset, with a new acquisition drawn for each label on every read.

Step 10 — Other exports
-----------------------

:func:`~rsgispy.ml.chips.export_geoparquet` writes the chips, or the labels
of a target with their chips, as a GeoParquet table (optionally with STAC
column names), for analysis in pandas, DuckDB or GIS software.
:func:`~rsgispy.ml.chips.export_stac` writes a static STAC catalogue with a
collection per target and an item per label, using the label, ml-aoi and
projection extensions, for catalogues and other tools. Validity periods
become ``start_datetime`` and ``end_datetime``.

.. literalinclude:: ../examples/cnn_training_chips.py
   :language: python
   :start-after: # [step-10-exports]
   :end-before: # [end-step-10-exports]
   :dedent: 4

The same steps on the command line
----------------------------------

The ``rsgischips`` command runs the common steps. The dataset description is
a JSON file (``--spec``); attaching imagery, assigning splits and calculating
statistics are done in Python, as in steps 3, 6 and 7:

.. code-block:: bash

   rsgischips create -d mangrove_chips --spec dataset.json
   rsgischips add-chips -d mangrove_chips --aoi aoi.gpkg --stride 384
   # attach the composites in Python (assign_input_sources), then:
   rsgischips extract -d mangrove_chips --input s2 -j 8
   rsgischips extract -d mangrove_chips --target mangrove --source gmw2020 -j 8
   rsgischips summary -d mangrove_chips -t mangrove
   # confirmed.txt lists the IDs of the labels found correct, one per line
   rsgischips status -d mangrove_chips -t mangrove --labels @confirmed.txt --status confirmed
   rsgischips validate -d mangrove_chips
   # assign the splits and calculate the statistics in Python, then:
   rsgischips export -d mangrove_chips -o mangrove_chips/exports/mangrove_webdataset \
       -t mangrove --statuses confirmed corrected unchecked --stats s2_train --seed 42 -j 8
   rsgischips export -d mangrove_chips -o mangrove_chips/exports/stac --fmt stac

Any argument can be read from a file with ``@file`` (one value per line).
``validate`` exits with status 1 when the dataset has errors, so it can guard
scripts and CI jobs.

Next steps
----------

* :doc:`../ml/chips` — every function of :mod:`rsgispy.ml.chips`.
* :doc:`../formats/chip_dataset` and :doc:`../formats/training_pack` — the
  format specifications.
