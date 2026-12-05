.. _training-pack-format:

rsgispy training pack format
============================

:Format version: 1.0.0
:Status: Stable
:Date: 2026-12-04
:Read and written by: rsgispy 0.7.0 and later (:mod:`rsgispy.ml.chips`)

This page specifies the rsgispy training pack format: a frozen copy of a
selection of samples from a chip dataset (:doc:`chip_dataset`), written for
fast, repeatable reading during training. The conventions shared by all
rsgispy formats (names, dates, boxes, paths, content hashes and versioning)
are in :doc:`index`.

.. contents:: On this page
   :local:
   :depth: 2

What a training pack is
-----------------------

A chip dataset is the working copy of the data: chips are added, labels are
reviewed and corrected, and sources may be virtual (read from large scenes on
demand). A training pack is a snapshot of one selection of samples from it,
for one target:

* **Frozen.** The arrays are read once, when the pack is written, and stored
  as they were read. Later changes to the dataset do not change the pack.
* **Self-describing.** ``manifest.json`` records where the samples came from
  (the dataset, its version and the selection), what the arrays hold (bands,
  data types, scale and offset, nodata, classes) and every file with its size
  and SHA-256. A pack can be read, and checked, without the dataset it came
  from.
* **Fast to read.** Samples are stored in a fixed, shuffled order, either as
  tar shards (WebDataset) for streaming or as a Zarr v3 store for random
  access.

A pack is written with :func:`~rsgispy.ml.chips.export_training_pack`, read
with :func:`~rsgispy.ml.chips.open_training_pack`,
:func:`~rsgispy.ml.chips.iter_training_pack` or
:class:`~rsgispy.ml.chips.TorchPackDataset`, and checked with
:func:`~rsgispy.ml.chips.validate_training_pack`. rsgispy does this with the
``webdataset`` library and zarr-python when they are installed, and
otherwise with its own implementation (:ref:`training-pack-implementations`).
A pack can also be read with other tools: the ``webdataset`` library,
zarr-python and xarray.

A *sample* is a label of the target paired with an acquisition of each input,
as :func:`~rsgispy.ml.chips.select_samples` pairs them: its arrays are what
:func:`~rsgispy.ml.chips.read_sample` returns for that label and those
acquisitions.

Layout
------

.. code-block:: text

   <pack>/
     manifest.json                      # the description of the pack
     samples/<split>.jsonl              # one record per sample, in stored order
     shards/<split>-000000.tar          # WebDataset encoding
     shards/<split>-000001.tar
     pack.zarr/                         # Zarr encoding
       zarr.json
       <split>/...

A pack has one encoding: ``shards/`` (``encoding`` ``webdataset``) or
``pack.zarr/`` (``encoding`` ``zarr``). It holds a sample table and the
samples of each split that has samples: ``train``, ``validate`` and ``test``,
and ``unassigned`` for samples of chips with no split. Splits are listed in
that order.

What both encodings share
-------------------------

``manifest.json``
~~~~~~~~~~~~~~~~~

``manifest.json`` is a JSON object, written with two-space indents. Its JSON
Schema (draft 2020-12) is
:download:`manifest.schema.json <training_pack/manifest.schema.json>`. In the
tables below, a field that is not required may be absent or ``null``.

.. list-table:: ``manifest (top level)``
   :name: training-pack-fields-manifest
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``type``
     - string
     - yes
     -
     - Always ``"rsgispy_training_pack"``.
   * - ``pack_version``
     - string
     - yes
     -
     - Version of the training pack format (semver).
   * - ``encoding``
     - string
     - yes
     -
     - ``webdataset`` (tar shards) or ``zarr`` (a Zarr v3 group).
   * - ``created``
     - string
     - yes
     -
     - When the pack was written (ISO 8601, UTC).
   * - ``rsgispy_version``
     - string
     - yes
     -
     - Version of rsgispy that wrote the pack.
   * - ``dataset``
     - object
     - yes
     -
     - The chip dataset the samples come from.
   * - ``target``
     - object
     - yes
     -
     - The target of the labels.
   * - ``inputs``
     - object
     - yes
     -
     - Input name to its description, for each input in the pack.
   * - ``apply_scale``
     - boolean
     - yes
     -
     - Whether the ``scale`` and ``offset`` of the input bands, and of a regression target, were applied before writing.
   * - ``selection``
     - object
     - yes
     -
     - How the samples were selected.
   * - ``stats``
     - object
     - yes
     -
     - Input name to the normalisation statistics recorded with the pack, as ``calc_norm_stats`` writes them. They are not applied to the arrays.
   * - ``splits``
     - object
     - yes
     -
     - Split name to its description, for each split with samples.
   * - ``files``
     - array
     - yes
     -
     - Every file of the pack except ``manifest.json``, sorted by path.

.. list-table:: ``dataset``
   :name: training-pack-fields-dataset
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``id``
     - string
     - yes
     -
     - Dataset id.
   * - ``version``
     - string
     - yes
     -
     - Dataset version.
   * - ``schema_version``
     - string
     - yes
     -
     - Version of the chip dataset format.
   * - ``title``
     - string
     - no
     -
     - Dataset title.
   * - ``license``
     - string
     - no
     -
     - SPDX licence id of the dataset.

.. list-table:: ``target``
   :name: training-pack-fields-target
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``name``
     - string
     - yes
     -
     - Target name.
   * - ``spec``
     - object
     - yes
     -
     - The target as described in the dataset's ``dataset.json`` (task, classes, ignore value, nodata, unit, scale and offset).
   * - ``dtype``
     - string
     - yes
     -
     - Data type of the label arrays: those of pixel tasks, and in a Zarr pack the ``label`` array of chip tasks (``int64`` classes, ``uint8`` multi-hot, ``float64`` values).
   * - ``shape``
     - array
     - no
     -
     - Shape of one sample's label when it is the same for every sample: ``[h, w]`` or ``[n_outputs, h, w]``; ``[]``, ``[n_classes]`` or ``[n_outputs]`` for chip tasks. None when the sizes differ.
   * - ``res``
     - number
     - yes
     -
     - Pixel size of the labels (the ``transform`` of a sample).
   * - ``scaled``
     - boolean
     - yes
     -
     - Whether the target's ``scale`` and ``offset`` were applied to the labels.

.. list-table:: ``input``
   :name: training-pack-fields-input
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``bands``
     - array
     - yes
     -
     - Data band names, in array order (quality bands are not written).
   * - ``dtype``
     - string
     - yes
     -
     - Data type of the arrays (``float32`` when scaled).
   * - ``scaled``
     - boolean
     - yes
     -
     - Whether the bands' ``scale`` and ``offset`` were applied. Scaled arrays hold NaN where pixels are not valid.
   * - ``scale``
     - array
     - yes
     -
     - Each band's ``scale`` (none: 1).
   * - ``offset``
     - array
     - yes
     -
     - Each band's ``offset`` (none: 0).
   * - ``nodata``
     - number
     - no
     -
     - The input's nodata value in the dataset.
   * - ``steps``
     - integer
     - yes
     -
     - Number of time steps; more than one adds a leading step axis.
   * - ``res``
     - number
     - yes
     -
     - Pixel size.
   * - ``shape``
     - array
     - no
     -
     - Shape of one sample's array when it is the same for every sample: ``[bands, h, w]``, or ``[steps, bands, h, w]``. None when the sizes differ.

.. list-table:: ``selection``
   :name: training-pack-fields-selection
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``inputs``
     - array
     - yes
     -
     - The inputs, in order; the first chooses the variants and the sample keys.
   * - ``variants``
     - string
     - yes
     -
     - Variant policy.
   * - ``splits``
     - array
     - no
     -
     - Splits selected (none: every chip).
   * - ``statuses``
     - array
     - no
     -
     - Statuses selected (none: every status).
   * - ``filters``
     - object
     - yes
     -
     - Other selection options: ``valid_on``, ``valid_between``, ``active_only``, ``min_valid_frac`` and ``exclude_qa_flags``.
   * - ``shuffle``
     - boolean
     - yes
     -
     - Whether the samples were shuffled before writing.
   * - ``rnd_seed``
     - integer
     - no
     -
     - Seed of the variant draws and of the shuffle.

.. list-table:: ``split``
   :name: training-pack-fields-split
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``n_samples``
     - integer
     - yes
     -
     - Number of samples.
   * - ``sample_table``
     - string
     - yes
     -
     - Path of the sample table, e.g. ``samples/train.jsonl``.
   * - ``sample_table_sha256``
     - string
     - yes
     -
     - SHA-256 of the sample table.
   * - ``shards``
     - array
     - no
     -
     - WebDataset: the tar shards, in order.
   * - ``shard_pattern``
     - string
     - no
     -
     - WebDataset: the shards as a brace pattern for the ``webdataset`` library, e.g. ``shards/train-{000000..000041}.tar``.
   * - ``group``
     - string
     - no
     -
     - Zarr: path of the split's group, e.g. ``pack.zarr/train``.

.. list-table:: ``file``
   :name: training-pack-fields-file
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``path``
     - string
     - yes
     -
     - Path relative to the pack folder, with ``/`` separators.
   * - ``size``
     - integer
     - yes
     -
     - Size in bytes.
   * - ``sha256``
     - string
     - yes
     -
     - SHA-256 of the file.

``target.spec`` is the target's object from ``dataset.json``
(:ref:`chip-dataset-fields-target`), so a pack keeps the class names,
colours, nodata and ignore values without the dataset. ``stats`` is ``{}``
when no statistics were recorded.

``files`` lists every file of the pack except ``manifest.json`` itself:
the sample tables, and the tar shards or every file of ``pack.zarr/``. The
hashes are of the bytes of each file.

.. literalinclude:: training_pack/manifest.schema.json
   :language: json
   :caption: manifest.schema.json

Sample tables
~~~~~~~~~~~~~

``samples/<split>.jsonl`` is a `JSON Lines <https://jsonlines.org>`__ file:
one JSON object per line, one line per sample, in stored order. Line ``i``
(from 0) describes the sample at ``index`` ``i``: the ``i``-th sample in the
shards, and row ``i`` of every array in a Zarr pack. Its JSON Schema
is :download:`sample.schema.json <training_pack/sample.schema.json>`.

.. list-table:: ``sample (one line)``
   :name: training-pack-sample-fields-sample
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``sample_key``
     - string
     - yes
     -
     - ``<label_id>_v<variant>``, with the variant of the first input.
   * - ``index``
     - integer
     - yes
     -
     - Position in the split, from 0: the line of the sample table and, in a Zarr pack, the row of every array.
   * - ``chip_id``
     - string
     - yes
     -
     - The chip.
   * - ``label_id``
     - string
     - yes
     -
     - The label.
   * - ``valid_start``
     - string
     - yes
     -
     - First date on which the label is valid.
   * - ``valid_end``
     - string
     - yes
     -
     - Last date on which the label is valid.
   * - ``split``
     - string
     - no
     -
     - The chip's split (none: not assigned).
   * - ``fold``
     - integer
     - no
     -
     - The chip's cross-validation fold.
   * - ``status``
     - string
     - yes
     -
     - The label's review status.
   * - ``weight``
     - number
     - no
     -
     - The label's sample weight.
   * - ``proj_code``
     - string
     - yes
     -
     - Native CRS of the chip, e.g. ``EPSG:32750``.
   * - ``bbox``
     - array
     - yes
     -
     - The chip's box in its native CRS: ``[xmin, ymin, xmax, ymax]``.
   * - ``inputs``
     - object
     - yes
     -
     - Input name to the acquisition used.
   * - ``shard``
     - string
     - no
     -
     - WebDataset: the tar shard holding the sample.
   * - ``members``
     - array
     - no
     -
     - WebDataset: the sample's tar members, in order.

.. list-table:: ``sample input``
   :name: training-pack-sample-fields-sample-input
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``variant``
     - integer
     - yes
     -
     - Variant (acquisition) of the input.
   * - ``acq_start``
     - string
     - yes
     -
     - First acquisition date.
   * - ``acq_end``
     - string
     - yes
     -
     - Last acquisition date.

The sample key, ``<label_id>_v<variant>``, is unique within a pack. It is
made of ids and a number, so it never contains a dot.

.. literalinclude:: training_pack/sample.schema.json
   :language: json
   :caption: sample.schema.json

Arrays, data types and scaling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each sample has, for each input, an image array and a valid-pixel mask, and
a label:

* **Image**: ``(bands, h, w)``, or ``(steps, bands, h, w)`` for an input with
  more than one time step. Only the data bands are stored (a quality band
  used to mask pixels is not). ``inputs.<name>.bands`` gives the band names in
  order.
* **Valid mask**: ``(h, w)``, or ``(steps, h, w)``; 1 where the pixel is
  valid, 0 where it is nodata or masked.
* **Label**: for ``segmentation`` a ``(h, w)`` array of class values, which
  may hold the target's ``ignore_value`` and ``nodata``; for
  ``pixel_regression`` ``(h, w)``, or ``(n_outputs, h, w)``; for chip tasks a
  class (``chip_classification``), a sorted list of classes
  (``chip_multilabel``), or a value or list of ``n_outputs`` values
  (``chip_regression``).

When the pack is written with ``apply_scale=False`` (the default), the arrays
keep the data type they were read with, and ``inputs.<name>.scale`` and
``offset`` give each band's ``scale`` and ``offset`` (``null`` when the band
has none). A reader that wants physical values applies them where the valid
mask is 1: ``value = raw * scale + offset``. With ``apply_scale=True`` they
were applied before writing: the image of an input with any scale or offset
is ``float32``, with NaN where the pixel is not valid, and ``scaled`` is
``true``. The same holds for the labels of a regression target with a scale
or offset (``target.scaled``). :class:`~rsgispy.ml.chips.TrainingPack` and
:class:`~rsgispy.ml.chips.TorchPackDataset` apply the scales of an unscaled
pack when asked (``apply_scale=True``), exactly as
:func:`~rsgispy.ml.chips.read_sample` does.

Normalisation statistics given to the exporter are recorded in ``stats`` (in
the form :func:`~rsgispy.ml.chips.calc_norm_stats` writes them) but are not
applied to the arrays, so one pack serves any normalisation.

Order and shuffling
~~~~~~~~~~~~~~~~~~~

Unless ``selection.shuffle`` is ``false``, the samples of each split are
shuffled once, with ``selection.rnd_seed``, before they are written. Then:

* consecutive samples in a shard come from different parts of the dataset,
  so reading the shards in a random order and mixing them in a small shuffle
  buffer gives well-mixed batches;
* the same selection, seed and dataset give the same pack (and the same
  hashes for the Zarr encoding, whose files hold no time stamps).

With ``shuffle=false`` the samples keep the order in which
:func:`~rsgispy.ml.chips.select_samples` returns them. Either way, the stored
order is the order of the sample table.

The WebDataset encoding
-----------------------

Shards
~~~~~~

The samples of a split are written to tar files
``shards/<split>-NNNNNN.tar``, numbered from ``000000``. A shard holds
``shard_size`` samples (default 1000), and may hold fewer when the writer was
given ``shard_max_bytes``. The last shard of a split holds the rest.
``splits.<split>.shard_pattern`` gives the shards as a brace pattern that the
``webdataset`` library expands, e.g. ``shards/train-{000000..000041}.tar``.

The tar files use the POSIX (pax) format. Every member is a regular file
with mode ``0444``, the time of writing as its modification time, and no
owner or group names. The members of a sample are consecutive, in this order:

.. list-table:: Members of a sample
   :header-rows: 1
   :widths: 34 66

   * - Member
     - Content
   * - ``<key>.<input>.npy``
     - The image of each input, in the order of ``selection.inputs``, as a
       NumPy ``.npy`` file.
   * - ``<key>.<input>.valid.npy``
     - Its valid mask, ``uint8``, after the image.
   * - ``<key>.label.npy``
     - The label of a pixel target, ``.npy``.
   * - ``<key>.label.json``
     - The label of a chip target: ``{"value": v}`` for a class or a single
       value, ``{"values": [...]}`` for a list of classes or values.
   * - ``<key>.json``
     - The sample's record, as in the sample table (last).

``<key>`` is the sample key. WebDataset groups members into samples by the
part of the name before the first dot, and gives each member the rest of the
name as its key: ``palsar.npy``, ``palsar.valid.npy``, ``label.npy`` and
``json``. Input names are lower case and contain no dots, and the name
``label`` is not allowed for an input in a WebDataset pack.

Chips of different sizes may be mixed in a WebDataset pack: each sample's
arrays have their own shapes, and ``inputs.<name>.shape`` and
``target.shape`` are then ``null``.

Reading the shards
~~~~~~~~~~~~~~~~~~

With rsgispy (the arrays come back as :func:`~rsgispy.ml.chips.read_sample`
returns them):

.. code-block:: python

    from rsgispy.ml.chips import TorchPackDataset, iter_training_pack

    for smpl in iter_training_pack("packs/mangrove", "train"):
        image, label = smpl["inputs"]["palsar"], smpl["label"]

    # in PyTorch: each sample is read once per epoch across DataLoader workers;
    # stats="pack" normalises with the statistics recorded in the manifest
    train = TorchPackDataset("packs/mangrove", "train", stats="pack")

With the `webdataset <https://github.com/webdataset/webdataset>`__ library:

.. code-block:: python

    import json

    import webdataset as wds

    with open("packs/mangrove/manifest.json") as fp:
        manifest = json.load(fp)
    urls = "packs/mangrove/" + manifest["splits"]["train"]["shard_pattern"]
    dataset = (
        wds.WebDataset(urls, shardshuffle=100)
        .shuffle(1000)
        .decode()
        .to_tuple("palsar.npy", "palsar.valid.npy", "label.npy", "json")
    )
    for image, valid, label, record in dataset:
        ...

On Windows, give ``webdataset`` a relative path with ``/`` separators, as
here, or a ``file:`` URL such as
``"file:" + pathlib.Path(pack_dir).absolute().as_posix()``
(``file:C:/data/packs/mangrove``). It reads a drive letter such as ``C:`` as
a URL scheme, and a backslash as an escape character.

The tar files are ordinary tar archives, so ``tar -tf`` lists them and any
tar reader can extract them.

The Zarr encoding
-----------------

Layout
~~~~~~

``pack.zarr`` is a `Zarr v3 <https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html>`__
store with a group for each split:

.. code-block:: text

   pack.zarr/                    # group: type, pack_version, target, inputs
     <split>/                    # group: split, n_samples
       inputs/<input>            # (n, [steps,] bands, h, w)  the images
       valid/<input>             # (n, [steps,] h, w)         uint8 valid masks
       label                     # the labels (see below)
       weight                    # (n,) float32               the sample weights

``n`` is the number of samples in the split, and row ``i`` of every array is
the sample at ``index`` ``i``. Every chip in a Zarr pack must have the same
size (the exporter refuses a selection with mixed sizes); the shapes are given
by ``inputs.<name>.shape`` and ``target.shape``.

The shape and data type of ``label`` depend on the task:

.. list-table:: The ``label`` array
   :header-rows: 1
   :widths: 24 28 18 30

   * - Task
     - Shape
     - Data type
     - Dimension names
   * - ``segmentation``
     - ``(n, h, w)``
     - ``target.dtype``
     - ``sample``, ``y``, ``x``
   * - ``pixel_regression``
     - ``(n, h, w)`` or ``(n, n_outputs, h, w)``
     - ``target.dtype``
     - ``sample``, [``output``,] ``y``, ``x``
   * - ``chip_classification``
     - ``(n,)``
     - ``int64``
     - ``sample``
   * - ``chip_multilabel``
     - ``(n, n_classes)``: 1 where the chip has the class, in the order of
       the target's classes
     - ``uint8``
     - ``sample``, ``class``
   * - ``chip_regression``
     - ``(n,)`` or ``(n, n_outputs)``
     - ``float64``
     - ``sample``, [``output``]

``weight`` holds each sample's weight, NaN where the label has none.

Chunks, shards and codecs
~~~~~~~~~~~~~~~~~~~~~~~~~

* The image, valid and pixel label arrays are **sharded**
  (``sharding_indexed``): each sample is one inner chunk, and each shard (one
  file) holds ``shard_size`` samples. Reading one sample reads one inner
  chunk.
* ``weight`` and the label of a chip target have plain chunks of
  ``shard_size`` samples.
* Chunks use the ``bytes`` codec (little-endian; the byte order may be left
  out for one-byte data types) then ``gzip`` (level 5). A shard's index is
  at its end and uses the ``bytes`` codec only.
* Chunk keys use the default encoding with ``/``: ``c/0/0/0/0``.
* The fill value of an image is the input's nodata; it is NaN for scaled
  images and for floating-point images with no nodata, and 0 for integer
  images with no nodata. It is 0 for the valid masks, the target's nodata
  (or 0) for integer labels, and NaN for floating-point labels and the
  weights. Every sample is written, so the fill value is never needed to read
  a pack.

Attributes and dimension names
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The root group's attributes are ``type`` (``"rsgispy_training_pack"``),
``pack_version``, ``target`` and ``inputs``; a split group's are ``split`` and
``n_samples``. An image array's attributes are ``input``, ``bands``,
``scale``, ``offset``, ``nodata`` and ``scaled``, as in the manifest; the
label's are ``target``, ``task``, ``classes``, ``nodata``, ``ignore_value``,
``unit`` and ``scaled``.

Every array has dimension names. Those of an input are prefixed with its
name (``sample``, ``<input>_step``, ``<input>_band``, ``<input>_y``,
``<input>_x``), so inputs of different sizes or resolutions can be opened
together, e.g. as one xarray dataset.

Reading the store
~~~~~~~~~~~~~~~~~

With rsgispy, :class:`~rsgispy.ml.chips.TrainingPack` reads the store (with
zarr-python if it is installed), and
:class:`~rsgispy.ml.chips.TorchPackDataset` gives map-style (random) access:

.. code-block:: python

    from rsgispy.ml.chips import open_training_pack

    pack = open_training_pack("packs/mangrove_zarr")
    smpl = pack.read_sample("train", 42)

With `zarr-python <https://zarr.readthedocs.io>`__ (version 3 or later):

.. code-block:: python

    import zarr

    train = zarr.open_group("packs/mangrove_zarr/pack.zarr", mode="r")["train"]
    image = train["inputs/palsar"][42]   # (bands, h, w)
    valid = train["valid/palsar"][42]
    label = train["label"][42]

With `xarray <https://xarray.dev>`__, open a group as a dataset. Pass
``mask_and_scale=False`` to keep the stored values (otherwise xarray turns the
fill value into NaN) and ``consolidated=False`` (the store has no consolidated
metadata):

.. code-block:: python

    import xarray as xr

    images = xr.open_zarr("packs/mangrove_zarr/pack.zarr", group="train/inputs",
                          consolidated=False, mask_and_scale=False)
    labels = xr.open_zarr("packs/mangrove_zarr/pack.zarr", group="train",
                          consolidated=False, mask_and_scale=False)
    print(images["palsar"].dims)   # ('sample', 'palsar_band', 'palsar_y', 'palsar_x')

.. _training-pack-implementations:

Implementations in rsgispy
--------------------------

rsgispy has two implementations of each encoding. It uses the library when
it is installed (``pip install "rsgispy[chips]"`` installs both), and
otherwise its own implementation, which needs only the standard library and
numpy:

.. list-table:: Implementations of the encodings
   :header-rows: 1
   :widths: 16 30 30 24

   * - Encoding
     - Library (when installed)
     - rsgispy's own
     - To use rsgispy's own
   * - WebDataset
     - ``webdataset`` 1.0.2 or later
     - the standard library's :mod:`tarfile`
     - ``RSGISPY_DISABLE_WEBDATASET=1``
   * - Zarr
     - zarr-python 3.4 or later
     - rsgispy's Zarr v3 code (numpy and :mod:`gzip`)
     - ``RSGISPY_DISABLE_ZARR=1``

Both implementations follow this specification, so each reads the packs the
other writes, and the manifest does not record which one wrote a pack. The
environment variables take a true value (``1``, ``true``, ``yes`` or ``on``)
and are read each time a pack is written or opened.
:func:`~rsgispy.ml.chips.export_training_pack` chooses once, at the start, so
one implementation writes the whole pack.

* **WebDataset.** The ``webdataset`` library's ``TarWriter`` writes the same
  bytes as :mod:`tarfile`, and its tar iterator streams the shards
  (:func:`~rsgispy.ml.chips.iter_training_pack` and
  :class:`~rsgispy.ml.chips.TorchPackDataset`). Reading one sample by its
  position (:meth:`~rsgispy.ml.chips.TrainingPack.read_sample`) and
  :func:`~rsgispy.ml.chips.validate_training_pack` always use :mod:`tarfile`,
  as the library reads a shard only from its start.
* **Zarr.** zarr-python writes the same arrays, chunks, codecs, fill
  values, attributes and dimension names, but not the same bytes: its gzip
  codec records the time of writing in each chunk, it leaves out the byte
  order of one-byte data types, and it lays out ``zarr.json`` differently
  (with an empty ``storage_transformers``). Two exports of the same samples
  by zarr-python hold the same data, but their chunk files have different
  SHA-256 hashes; with rsgispy's own writer the hashes are the same.
  zarr-python writes a shard in one piece, so it holds the samples of a
  shard in memory, for each array, until the shard is complete: lower
  ``shard_size`` to use less memory. rsgispy's own writer writes each sample
  as it comes.

Checking a pack
---------------

:func:`~rsgispy.ml.chips.validate_training_pack` checks a pack against its
manifest. Each problem is one row of the table it returns (an empty table
means the pack is intact). The checks are:

.. list-table:: Checks of ``validate_training_pack``
   :name: training-pack-checks
   :header-rows: 1
   :widths: 20 12 68

   * - Check
     - Level
     - Problem
   * - ``manifest``
     - error
     - manifest.json is missing or unreadable, or is not a training pack manifest this rsgispy reads.
   * - ``file_missing``
     - error
     - A file listed in the manifest does not exist.
   * - ``file_size``
     - error
     - A file's size differs from the manifest.
   * - ``file_hash``
     - error
     - With check_hashes: a file's SHA-256 differs from the manifest.
   * - ``file_unlisted``
     - warning
     - A file in the pack folder is not listed in the manifest.
   * - ``sample_table``
     - error
     - A sample table is missing or malformed, or disagrees with the manifest (number of samples, positions, keys or SHA-256).
   * - ``storage``
     - error
     - The stored samples disagree with the sample table: tar members missing or in another shard, or Zarr arrays with the wrong number of rows.

Versioning
----------

This is version |pack_version| of the format. The versioning rules are those
of :doc:`index`: a reader of version 1 reads any 1.x pack and ignores fields
it does not know. ``pack_version`` is independent of the chip dataset's
``schema_version``.

Change log
----------

* **1.0.0** (rsgispy 0.7.0): first version.

.. |pack_version| replace:: 1.0.0
