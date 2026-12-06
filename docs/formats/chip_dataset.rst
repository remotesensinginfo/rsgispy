.. _chip-dataset-format:

rsgispy chip dataset format
===========================

:Format version: 1.0.0
:Status: Stable
:Date: 2026-12-04
:Read and written by: rsgispy 0.7.0 and later (:mod:`rsgispy.ml.chips`)

This page specifies the rsgispy chip dataset format: a dataset of image chips
for training convolutional neural networks (CNNs), with the reference labels
of each chip and the state of their review. The conventions shared by all
rsgispy formats (names, dates, boxes, paths, content hashes and versioning)
are in :doc:`index`.

.. contents:: On this page
   :local:
   :depth: 2

Overview
--------

A chip is an axis-aligned box of ``width × height`` pixels in a projected
coordinate reference system (its *native* CRS), snapped to the dataset's pixel
grid. A dataset is a folder that holds:

* ``dataset.json``: everything that is the same for every chip (the grid, the
  inputs, the targets and their classes, the sources of automated labels);
* ``chips.gpkg``: the chip index, a GeoPackage with one row per chip, per
  acquisition of each input, and per label of each target;
* optionally, chip rasters: extracted input chips and label chips.

One format supports these tasks:

* **semantic segmentation**: a class for each pixel;
* **pixel regression**: one or more values for each pixel (e.g. canopy height);
* **chip classification**: one class for each chip, or a set of classes
  (multi-label);
* **chip regression**: one or more values for each chip (e.g. a mangrove
  fraction).

The main ideas are:

* **Every raster reference is read the same way.** A reader reads the chip's
  box from the referenced raster, which can be a chip-sized file
  (*materialised*) or a larger scene, mosaic or classification (*virtual*).
  Chips can be defined first and extracted later, or never extracted.
* **A chip can have several labels for a target over time.** Each label has a
  validity period, and the periods of a chip's labels for a target must not
  overlap.
* **An input can have several acquisitions (variants) for a chip.** Each is
  paired with the labels whose validity period it falls in, and each pairing
  is a training *sample*.
* **Automated labels are never overwritten.** Checking a label sets its
  status; correcting it writes a new label raster next to the automated one.
  Every change of status or validity period is logged.
* **The index can be reviewed and edited in QGIS** with no plugin: the
  checking and logging rules are SQLite triggers stored in the GeoPackage.

Folder layout
-------------

.. code-block:: text

   <dataset>/
     dataset.json
     chips.gpkg
     inputs/<input>/<chip_id>_s<step>_v<variant>.tif   # extracted input chips (optional)
     labels/<target>/auto/<label_id>.tif               # automated labels; never edited
     labels/<target>/final/<label_id>.tif              # only where a label was corrected
     stats/<name>.json                                 # normalisation statistics
     exports/<name>/                                   # training packs, STAC, GeoParquet

* ``dataset.json`` and ``chips.gpkg`` must be present. The index file name is
  given by ``index`` in ``dataset.json``; it should be ``chips.gpkg``.
* The other folders are written by rsgispy as shown, but a dataset may refer to
  rasters anywhere: every raster is referenced by a path in the index.
* Paths in the index are relative to the dataset folder, with ``/``
  separators, unless they are absolute or URIs (:doc:`index`).

Chip rasters
~~~~~~~~~~~~

Chip rasters written by rsgispy are GeoTIFFs. They:

* are on the chip's native grid: the chip's box at the resolution of the input
  or target;
* should be compressed with DEFLATE or ZSTD with a predictor;
* have band descriptions set to the band names of the input (or the target
  name);
* carry these dataset-level tags, so that a file can be identified without
  the index:

  .. list-table::
     :header-rows: 1
     :widths: 30 70

     * - Tag
       - Value
     * - ``RSGISPY_DATASET_ID``
       - The dataset id.
     * - ``RSGISPY_CHIP_ID``
       - The chip id.
     * - ``RSGISPY_INPUT``, ``RSGISPY_STEP``, ``RSGISPY_VARIANT``
       - Input chips: the input name, the time step and the variant.
     * - ``RSGISPY_TARGET``, ``RSGISPY_LABEL_ID``
       - Label chips: the target name and the label id.

Validity periods are not written into files, because reviewers change them;
the index holds them. Categorical label rasters have a colour table and the
class names (the ``RSGISPY_CLASS_NAMES`` band tag written by
:func:`rsgispy.imageutils.colourtable.set_thematic_classes`), so they display
correctly in QGIS.

``dataset.json``
----------------

``dataset.json`` is a UTF-8 JSON object that describes everything that is the
same for every chip. It is meant to be edited by hand and kept in version
control. A writer must keep fields it does not know. Its JSON Schema
(draft 2020-12) is :download:`dataset.schema.json <chip_dataset/dataset.schema.json>`.

In the tables below, a field that is not required may be absent or
``null``; a default applies when it is absent.

Top level
~~~~~~~~~

.. list-table:: ``dataset``
   :name: chip-dataset-fields-dataset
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
     - Always ``"rsgispy_chip_dataset"``.
   * - ``schema_version``
     - string
     - yes
     -
     - Version of this format (semver).
   * - ``id``
     - string
     - yes
     -
     - Dataset id.
   * - ``title``
     - string
     - no
     -
     - Short title.
   * - ``description``
     - string
     - no
     -
     - Description.
   * - ``version``
     - string
     - yes
     -
     - Dataset version (semver).
   * - ``created``
     - string
     - yes
     -
     - When the dataset was created (ISO 8601, UTC).
   * - ``updated``
     - string
     - yes
     -
     - When ``dataset.json`` was last written (ISO 8601, UTC).
   * - ``license``
     - string
     - no
     -
     - SPDX licence id of the dataset.
   * - ``citation``
     - string or object
     - no
     -
     - How to cite the dataset.
   * - ``providers``
     - array
     - no
     -
     - Providers, as STAC provider objects.
   * - ``keywords``
     - array
     - no
     -
     - Keywords.
   * - ``index``
     - string
     - yes
     - ``"chips.gpkg"``
     - File name of the chip index.
   * - ``index_crs``
     - string
     - yes
     - ``"EPSG:4326"``
     - CRS of the index geometries.
   * - ``grid``
     - object
     - yes
     -
     - The pixel grid.
   * - ``inputs``
     - object
     - yes
     -
     - Input name to input spec.
   * - ``targets``
     - object
     - yes
     -
     - Target name to target spec.
   * - ``split``
     - object
     - no
     -
     - How the splits were assigned.
   * - ``sampling``
     - object
     - no
     -
     - The sampling design.
   * - ``accepted_statuses``
     - array
     - yes
     - ``["confirmed", "corrected"]``
     - Statuses used for training by default.
   * - ``stats``
     - object
     - no
     -
     - Name to path of a normalisation statistics file.
   * - ``history``
     - array
     - no
     -
     - Change log.
   * - ``provenance``
     - object
     - yes
     -
     - rsgispy version and the parameters used to create the dataset.
   * - ``user``
     - object
     - no
     -
     - Free-form user fields.

Input and target names must match ``[a-z][a-z0-9_]{0,30}``, because they are
used in layer and file names.

``grid``
~~~~~~~~

.. list-table:: ``grid``
   :name: chip-dataset-fields-grid
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``res``
     - number
     - yes
     -
     - Pixel size in native CRS units (metres).
   * - ``origin``
     - array
     - no
     - ``[0.0, 0.0]``
     - ``[x, y]`` grid origin.
   * - ``snap``
     - number
     - no
     -
     - Chip corners are multiples of this distance from the origin (a whole multiple of ``res``). Default ``res``.
   * - ``chip_width``
     - integer
     - yes
     -
     - Default chip width in pixels.
   * - ``chip_height``
     - integer
     - yes
     -
     - Default chip height in pixels.
   * - ``halo``
     - integer
     - no
     - ``0``
     - Reserved: context pixels around inputs.

* All native CRSs of a dataset must be projected, with metre units and an EPSG
  code.
* Chip corners must be a whole number of ``snap`` from ``origin`` in each
  chip's native CRS, so chips of one CRS are pixel-aligned. Use ``snap = 60``
  with a 10 m grid to align with the Sentinel-2 10, 20 and 60 m pixel grids.

Inputs
~~~~~~

``inputs`` maps each input name to an input object. An input is a named
imagery source (e.g. ``s2``, ``palsar``) with a fixed band list.

.. list-table:: ``input``
   :name: chip-dataset-fields-input
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``description``
     - string
     - no
     -
     - Description.
   * - ``collection``
     - string
     - no
     -
     - Source collection, e.g. a STAC collection id.
   * - ``license``
     - string
     - no
     -
     - SPDX licence id of the input data.
   * - ``res``
     - number
     - no
     -
     - Pixel size of this input. Default ``grid.res``.
   * - ``resampling``
     - string
     - no
     - ``"nearest"``
     - Resampling used when a source is warped.
   * - ``dtype``
     - string
     - no
     -
     - Stored data type.
   * - ``nodata``
     - number
     - no
     -
     - Stored nodata value.
   * - ``bands``
     - array
     - yes
     -
     - The bands, in the order of the source rasters.
   * - ``mask``
     - object
     - no
     -
     - Optional quality band.
   * - ``steps``
     - integer or array
     - no
     - ``1``
     - Number of time steps, or a list of step names.
   * - ``required``
     - boolean
     - no
     - ``true``
     - Whether a chip is invalid without this input.

* The chip extent must be a whole number of pixels at the input's ``res``.
* For an input with several time steps, each step is a separate raster of the
  same bands.
* The acquisitions (variants) of an input are data, not part of the
  description: they are rows of ``chip_inputs``.

Each entry of ``bands`` (a band object, or just its name):

.. list-table:: ``band``
   :name: chip-dataset-fields-band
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
     - Band name.
   * - ``common_name``
     - string
     - no
     -
     - STAC common name, e.g. ``red``.
   * - ``description``
     - string
     - no
     -
     - Description.
   * - ``center_wavelength``
     - number
     - no
     -
     - Centre wavelength (micrometres).
   * - ``full_width_half_max``
     - number
     - no
     -
     - Full width at half maximum (micrometres).
   * - ``unit``
     - string
     - no
     -
     - Unit of the (scaled) values.
   * - ``scale``
     - number
     - no
     -
     - Scale applied to stored values: ``value * scale + offset``.
   * - ``offset``
     - number
     - no
     -
     - Offset applied after the scale.
   * - ``nodata``
     - number
     - no
     -
     - Band nodata value (overrides the input's).

The optional quality band (``mask``):

.. list-table:: ``mask``
   :name: chip-dataset-fields-mask
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``band``
     - string
     - yes
     -
     - Name of the quality band (one of the input's ``bands``).
   * - ``invalid_values``
     - array
     - no
     - ``[]``
     - Quality-band values that mark a pixel invalid.
   * - ``cloud_values``
     - array
     - no
     -
     - Quality-band values counted in ``cloud_frac``.

The mask band is read with the other bands and used to build the valid mask,
``valid_frac`` and ``cloud_frac``. It is not part of the input array that
readers return or that training packs store.

Targets
~~~~~~~

``targets`` maps each target name to a target object. A target is a named
thing to predict, with a task.

.. list-table:: ``target``
   :name: chip-dataset-fields-target
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``task``
     - string (``segmentation``, ``pixel_regression``, ``chip_classification``, ``chip_multilabel``, ``chip_regression``)
     - yes
     -
     - The task.
   * - ``description``
     - string
     - no
     -
     - Description.
   * - ``classes``
     - array
     - no
     -
     - Classes of a categorical task.
   * - ``ignore_value``
     - number
     - no
     -
     - Label value meaning: not labelled, ignore in the loss.
   * - ``dtype``
     - string
     - no
     -
     - Stored data type of label rasters.
   * - ``nodata``
     - number
     - no
     -
     - Nodata value of label rasters.
   * - ``unit``
     - string
     - no
     -
     - Unit of regression values.
   * - ``valid_range``
     - array
     - no
     -
     - ``[min, max]`` of valid values.
   * - ``scale``
     - number
     - no
     -
     - Scale of stored values.
   * - ``offset``
     - number
     - no
     -
     - Offset of stored values.
   * - ``res``
     - number
     - no
     -
     - Label resolution. Default ``grid.res``.
   * - ``resampling``
     - string
     - no
     - ``"nearest"``
     - Resampling used when a source is warped.
   * - ``n_outputs``
     - integer
     - no
     - ``1``
     - Number of bands (pixel regression) or values (chip regression).
   * - ``max_time_gap``
     - integer
     - no
     - ``0``
     - Days an acquisition may fall outside a label's period.
   * - ``auto_sources``
     - object
     - no
     -
     - Name to auto source.
   * - ``derived_from``
     - object
     - no
     -
     - How a chip-level label is computed from a pixel target.
   * - ``agreement_tolerance``
     - number
     - no
     -
     - Continuous targets: the difference still counted as agreement.

How each task is stored:

.. list-table::
   :header-rows: 1
   :widths: 22 14 40 24

   * - ``task``
     - Label level
     - Label stored as
     - Typical data type
   * - ``segmentation``
     - pixel
     - single-band raster
     - ``uint8`` or ``uint16`` class values
   * - ``pixel_regression``
     - pixel
     - raster with ``n_outputs`` bands
     - ``float32`` (or ``int16`` with a scale)
   * - ``chip_classification``
     - chip
     - ``value`` column
     - class value
   * - ``chip_multilabel``
     - chip
     - ``values`` column (JSON list of class values)
     -
   * - ``chip_regression``
     - chip
     - ``value`` (one output) or ``values`` (JSON list)
     - float
   * - ``detection`` (reserved)
     - object
     - a future ``objects_<target>`` layer
     -

``detection`` is reserved: format 1.0 readers must refuse it.

Each class of a categorical target (``classes``):

.. list-table:: ``class``
   :name: chip-dataset-fields-class
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``value``
     - integer
     - yes
     -
     - Class value.
   * - ``name``
     - string
     - yes
     -
     - Class name.
   * - ``colour``
     - string
     - no
     -
     - Colour, ``#rrggbb`` or ``#rrggbbaa``.
   * - ``description``
     - string
     - no
     -
     - Description.

Each automated label source (``auto_sources``):

.. list-table:: ``auto_source``
   :name: chip-dataset-fields-auto-source
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``uri``
     - string
     - yes
     -
     - The source raster (path, URI or GDAL virtual file system path).
   * - ``title``
     - string
     - no
     -
     - Title.
   * - ``version``
     - string
     - no
     -
     - Product version.
   * - ``valid_start``
     - string
     - no
     -
     - Default validity period of labels from this source: start.
   * - ``valid_end``
     - string
     - no
     -
     - Default validity period: end.
   * - ``license``
     - string
     - no
     -
     - SPDX licence id of the source.
   * - ``band``
     - integer
     - no
     - ``1``
     - Band of the source raster to read.
   * - ``class_map``
     - object
     - no
     -
     - Source value (as a string) to target value; ``"*"`` maps unlisted values.

* ``valid_start`` and ``valid_end`` are the default validity period of the
  labels extracted from the source (e.g. 2020-01-01 to 2020-12-31 for the GMW
  v4.0 2020 product).
* ``class_map`` maps source values to target values. Keys are the source
  values written as strings; ``"*"`` maps every value not listed; a ``null``
  value maps to the target's nodata. Without a ``class_map`` values are
  copied unchanged.
* A ``class_map`` is applied to the raw source values, including the
  source's nodata value, which is also the value of pixels outside the source
  (0 if the source has no nodata value). So ``{"1": 1, "*": 0}`` turns a
  mangrove map whose non-mangrove pixels are nodata into a two-class label.
  Without a ``class_map``, the source's nodata pixels and the pixels outside
  the source become the target's nodata.
* A chip-level target with an auto source gets the majority class (chip
  classification), the classes present (multi-label) or the mean (regression)
  of the valid pixels of the mapped source.

A chip-level target computed from a pixel target (``derived_from``):

.. list-table:: ``derived_from``
   :name: chip-dataset-fields-derived-from
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``target``
     - string
     - yes
     -
     - The pixel target the label is computed from.
   * - ``method``
     - string (``majority``, ``presence``, ``class_fraction``, ``class_fractions``, ``mean``, ``median``)
     - yes
     -
     - How the label is computed.
   * - ``class``
     - integer
     - no
     -
     - The class for ``class_fraction``.
   * - ``threshold``
     - number
     - no
     -
     - Minimum class fraction for ``presence``.

.. list-table:: Derived methods
   :header-rows: 1
   :widths: 20 20 20 40

   * - ``method``
     - Parent task
     - Target task
     - Value
   * - ``majority``
     - segmentation
     - chip_classification
     - The most frequent class of the valid pixels.
   * - ``presence``
     - segmentation
     - chip_multilabel
     - The classes whose share of the valid pixels is greater than
       ``threshold`` (default: any pixel).
   * - ``class_fraction``
     - segmentation
     - chip_regression
     - The share of the valid pixels that are of ``class``.
   * - ``class_fractions``
     - segmentation
     - chip_regression
     - The share of the valid pixels of each class, in the order of the
       parent's ``classes`` (``n_outputs`` values).
   * - ``mean``, ``median``
     - pixel_regression
     - chip_regression
     - The mean or median of the valid pixels of each band.

Valid pixels are those that are neither nodata nor the parent's
``ignore_value``. A derived label keeps one source of truth: it copies the
``label_id``, validity period and status of its parent label, is recomputed
when the parent changes, and is not reviewed separately.

``split`` and ``sampling``
~~~~~~~~~~~~~~~~~~~~~~~~~~

``split`` records how the splits of the chips were assigned (`Splits`_):

.. list-table:: ``split``
   :name: chip-dataset-fields-split
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``method``
     - string (``spatial_block``, ``random``, ``manual``)
     - yes
     -
     - How splits were assigned.
   * - ``block_size``
     - number
     - no
     -
     - Block size in metres in ``block_crs``.
   * - ``block_crs``
     - string
     - no
     - ``"EPSG:6933"``
     - CRS of the blocks.
   * - ``ratios``
     - object
     - no
     -
     - Split name to share of the chips.
   * - ``n_folds``
     - integer
     - no
     -
     - Number of cross-validation folds.
   * - ``stratify_target``
     - string
     - no
     -
     - Target used to stratify the split.
   * - ``buffer``
     - number
     - no
     - ``0.0``
     - Distance (metres) within which chips are grouped.
   * - ``rnd_seed``
     - integer
     - no
     -
     - Random seed.

``sampling`` records the sampling design of the chips:

.. list-table:: ``sampling``
   :name: chip-dataset-fields-sampling
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``design``
     - string (``systematic``, ``simple_random``, ``stratified_random``, ``purposive``)
     - yes
     -
     - The sampling design.
   * - ``strata_source``
     - string
     - no
     -
     - What the strata were taken from.
   * - ``description``
     - string
     - no
     -
     - Description.

With a probability design (``systematic``, ``simple_random`` or
``stratified_random``), each chip's ``incl_prob`` lets accuracy be estimated
without bias from the test chips (Olofsson et al., 2014). With a
``purposive`` design it cannot, and recording the design makes that explicit.

``history``
~~~~~~~~~~~

Each entry of ``history``:

.. list-table:: ``history_entry``
   :name: chip-dataset-fields-history-entry
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``version``
     - string
     - yes
     -
     - Dataset version.
   * - ``date``
     - string
     - yes
     -
     - Release date.
   * - ``notes``
     - string
     - no
     -
     - What changed.

Example
~~~~~~~

A dataset of Global Mangrove Watch training chips with three inputs and three
targets (:download:`example_dataset.json <chip_dataset/example_dataset.json>`):

.. literalinclude:: chip_dataset/example_dataset.json
   :language: json

JSON Schema
~~~~~~~~~~~

The JSON Schema of ``dataset.json`` is generated from rsgispy's code
(:func:`rsgispy.ml.chips.write_format_files`):

.. literalinclude:: chip_dataset/dataset.schema.json
   :language: json

``chips.gpkg``
--------------

GeoPackage requirements
~~~~~~~~~~~~~~~~~~~~~~~

The chip index is an OGC GeoPackage (version 1.2 or later):

* Every layer and table is registered in ``gpkg_contents``: layers with
  geometry as ``features``, tables without geometry as ``attributes``, so
  that QGIS lists them all.
* The geometry column of each layer is ``geom``, of type ``MULTIPOLYGON``, in
  ``index_crs`` (default EPSG:4326), with an R-tree spatial index. Every
  footprint is stored as a MultiPolygon: one part, or two when it crosses the
  antimeridian.
* Each table has an integer primary key: ``fid``, except ``label_edits``
  (``edit_id``) and ``review_log`` (``log_id``).
* Date columns have the GeoPackage type ``DATE`` and hold ``YYYY-MM-DD`` text,
  so QGIS shows a date picker for them.
* The SQL triggers of the R-tree index call the GeoPackage functions
  ``ST_IsEmpty``, ``ST_MinX``, ``ST_MaxX``, ``ST_MinY`` and ``ST_MaxY``. GDAL
  and QGIS provide them; a client that writes with plain SQLite must provide
  them too (rsgispy does).

.. list-table:: Layers and tables
   :header-rows: 1
   :widths: 20 25 55

   * - Layer or table
     - Geometry
     - Rows
   * - ``chips``
     - footprint in ``index_crs``
     - One per chip.
   * - ``chip_inputs``
     - none
     - One per chip × input × time step × acquisition (variant).
   * - ``target_<name>``
     - a copy of the chip footprint
     - One per label of the target. A chip can have several labels over time.
   * - ``label_edits``
     - correction polygons in ``index_crs``
     - Corrections, for any target.
   * - ``review_log``
     - none
     - One per change of status or validity period. Append-only.
   * - ``rsgispy_meta``
     - none
     - Key and value: ``schema_version``, ``dataset_id``, ``dataset_version``.
   * - ``objects_<name>``
     - reserved
     - For detection targets in a later version.
   * - ``layer_styles``
     - none
     - Optional: QGIS styles, as QGIS itself stores them in a GeoPackage
       (written by :func:`~rsgispy.ml.chips.write_qgis_styles`).

Each target is a separate layer because each is reviewed separately and its
columns depend on its task. In QGIS each target is a layer that can be styled
and edited directly, with no joins, and adding a target leaves the other
layers unchanged.

The split is stored on ``chips``, not on the labels, so all the labels and
samples of a chip share one split. This avoids leakage when several tasks are
trained at once, and the same place never appears in two splits at different
dates.

Columns that start with ``user_`` may be added to any layer; rsgispy keeps
them. Readers must ignore columns they do not know.

``chips``
~~~~~~~~~

.. list-table:: ``chips``
   :name: chip-dataset-columns-chips
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``chip_id``
     - TEXT
     - yes
     -
     - Chip id; unique.
   * - ``proj_code``
     - TEXT
     - yes
     -
     - Native CRS of the chip, e.g. ``EPSG:32750``.
   * - ``proj_xmin``
     - REAL
     - yes
     -
     - Native box: minimum x, snapped to the grid.
   * - ``proj_ymin``
     - REAL
     - yes
     -
     - Native box: minimum y, snapped to the grid.
   * - ``proj_xmax``
     - REAL
     - yes
     -
     - Native box: maximum x, snapped to the grid.
   * - ``proj_ymax``
     - REAL
     - yes
     -
     - Native box: maximum y, snapped to the grid.
   * - ``width``
     - INTEGER
     - yes
     -
     - Width in pixels at ``grid.res``.
   * - ``height``
     - INTEGER
     - yes
     -
     - Height in pixels at ``grid.res``.
   * - ``split``
     - TEXT
     - no
     -
     - ``train``, ``validate`` or ``test``; NULL if not assigned.
   * - ``fold``
     - INTEGER
     - no
     -
     - Cross-validation fold.
   * - ``group_id``
     - TEXT
     - no
     -
     - Spatial block or group; all chips of a group share a split.
   * - ``stratum``
     - TEXT
     - no
     -
     - Sampling stratum.
   * - ``incl_prob``
     - REAL
     - no
     -
     - Inclusion probability under the sampling design.
   * - ``region``
     - TEXT
     - no
     -
     - Reporting unit, such as a country or ecoregion.
   * - ``valid_frac``
     - REAL
     - no
     -
     - Valid fraction of the chip: the lowest, over the required inputs, of the best variant's ``valid_frac``.
   * - ``qa_flags``
     - TEXT
     - no
     -
     - Comma-separated QA flags.
   * - ``active``
     - INTEGER
     - yes
     - ``1``
     - 1 = in use; 0 excludes the chip from every target.
   * - ``exclude_reason``
     - TEXT
     - no
     -
     - Why the chip is inactive.
   * - ``created``
     - TEXT
     - yes
     -
     - When the chip was added (ISO 8601, UTC).
   * - ``notes``
     - TEXT
     - no
     -
     - Free text.

The native box, not the footprint, is what pixels are read from. The
footprint is the native box reprojected to ``index_crs`` (with densified
edges for large chips), for display and spatial queries.

``chip_inputs``
~~~~~~~~~~~~~~~

.. list-table:: ``chip_inputs``
   :name: chip-dataset-columns-chip-inputs
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``chip_id``
     - TEXT
     - yes
     -
     - The chip.
   * - ``input``
     - TEXT
     - yes
     -
     - Input name (a key of ``inputs`` in ``dataset.json``).
   * - ``step``
     - INTEGER
     - yes
     - ``0``
     - Time step, from 0.
   * - ``variant``
     - INTEGER
     - yes
     - ``0``
     - Acquisition number, from 0.
   * - ``acq_start``
     - DATE
     - yes
     -
     - First acquisition date.
   * - ``acq_end``
     - DATE
     - yes
     -
     - Last acquisition date.
   * - ``path``
     - TEXT
     - yes
     -
     - The raster the reader uses.
   * - ``source_path``
     - TEXT
     - yes
     -
     - The scene, mosaic or composite the data come from.
   * - ``source_id``
     - TEXT
     - no
     -
     - Scene or STAC item id(s).
   * - ``source_version``
     - TEXT
     - no
     -
     - Processing baseline or collection version.
   * - ``resampled``
     - INTEGER
     - no
     -
     - 1 if the data were warped onto the chip grid.
   * - ``valid_frac``
     - REAL
     - no
     -
     - Share of the chip's pixels that are valid.
   * - ``cloud_frac``
     - REAL
     - no
     -
     - Share of the chip's pixels whose quality value is a ``cloud_values`` value.
   * - ``data_sha256``
     - TEXT
     - no
     -
     - Array hash of the data bands as read (without the quality band).

* The combination (``chip_id``, ``input``, ``step``, ``variant``) is unique.
* ``path`` is the raster a reader uses: the chip file once extracted, and
  otherwise the same as ``source_path`` (a virtual chip).
* For an input with several time steps, one variant is a complete set of
  steps; the variant's acquisition range runs from the earliest step start to
  the latest step end. A variant that lacks a step is not used.

Reading a raster reference
~~~~~~~~~~~~~~~~~~~~~~~~~~

Every raster reference (``path`` in ``chip_inputs``, ``label_path`` and
``auto_label_path`` in a target layer, and an auto source's ``uri``) is read
the same way:

* The chip's box is read in the chip's native CRS at the pixel size of the
  input or target (its ``res``, default ``grid.res``). The box must be a whole
  number of those pixels.
* When the raster is on the chip's grid (the same CRS and pixel size, and
  corners a whole number of pixels apart) the box is read as a window, so the
  values are copied unchanged. Otherwise the box is warped onto the chip's
  grid with the input's or target's ``resampling``; ``resampled`` records
  which happened when an input chip was extracted.
* The raster's nodata pixels, and pixels outside the raster, get the nodata
  value of the input or target (its ``nodata``, else the raster's). Values
  are then converted to ``dtype``, if it is given.
* An input's source raster has exactly the input's ``bands``, in order (a
  VRT can select and order the bands of a product). An auto source is read
  from its ``band``; a pixel regression target with several outputs reads
  ``n_outputs`` bands from ``band``.

A materialised chip is written from the array read from its source, so
readers get exactly the same values from the chip file as from the source.

Valid pixels of an input chip
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A pixel of an input chip is valid when none of the data bands is nodata (the
band's ``nodata``, else the input's, else the raster's) or NaN and, if the
input has a quality band, its quality value is not one of
``invalid_values``.

* ``valid_frac`` is the share of the chip's pixels that are valid.
* ``cloud_frac`` is the share of the chip's pixels whose quality value is one
  of ``cloud_values``; it is NULL when the input has no ``cloud_values``.
* ``data_sha256`` is the array hash (:doc:`index`) of the data bands as read,
  without the quality band: shape ``(bands, height, width)``, in the stored
  data type.
* ``chips.valid_frac`` is computed from these: for each required input, the
  best complete variant (a variant with several steps counts its worst step);
  the chip's value is the lowest over the required inputs. It is NULL while a
  required input has no variant with a known ``valid_frac``.

``target_<name>``
~~~~~~~~~~~~~~~~~

Columns of every target layer:

.. list-table:: ``target_common``
   :name: chip-dataset-columns-target-common
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``label_id``
     - TEXT
     - yes
     -
     - Label id, ``<chip_id>_<k>``; unique within the layer.
   * - ``chip_id``
     - TEXT
     - yes
     -
     - The chip.
   * - ``valid_start``
     - DATE
     - yes
     -
     - First date on which the label is valid (inclusive).
   * - ``valid_end``
     - DATE
     - yes
     -
     - Last date on which the label is valid (inclusive).
   * - ``method``
     - TEXT
     - yes
     -
     - ``automated``, ``manual``, ``automated_edited`` or ``derived``.
   * - ``auto_source``
     - TEXT
     - no
     -
     - Key in the target's ``auto_sources``.
   * - ``status``
     - TEXT
     - yes
     - ``unchecked``
     - Review status.
   * - ``reviewer``
     - TEXT
     - no
     -
     - Who reviewed the label.
   * - ``reviewed_at``
     - TEXT
     - no
     -
     - When the label was last reviewed (ISO 8601, UTC).
   * - ``review_notes``
     - TEXT
     - no
     -
     - Reviewer's notes.
   * - ``reviewed_sha256``
     - TEXT
     - no
     -
     - Content hash of the label at review time.
   * - ``edit_ids``
     - TEXT
     - no
     -
     - JSON list of the ``label_edits`` applied.
   * - ``qa_flags``
     - TEXT
     - no
     -
     - Comma-separated QA flags, e.g. ``temporal_mismatch``.
   * - ``priority``
     - REAL
     - no
     -
     - Review order; higher goes first.
   * - ``weight``
     - REAL
     - no
     - ``1.0``
     - Sample weight.

Extra columns of pixel tasks (``segmentation`` and ``pixel_regression``).
``class_counts`` is present for segmentation only, and ``value_stats`` for
pixel regression only.

.. list-table:: ``target_pixel``
   :name: chip-dataset-columns-target-pixel
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``label_path``
     - TEXT
     - yes
     -
     - The label raster used for training.
   * - ``auto_label_path``
     - TEXT
     - no
     -
     - The automated label raster; never changed.
   * - ``weight_path``
     - TEXT
     - no
     -
     - Reserved: a per-pixel weight or uncertainty raster.
   * - ``label_valid_frac``
     - REAL
     - no
     -
     - Share of pixels that are neither nodata nor ``ignore_value``.
   * - ``agreement``
     - REAL
     - no
     -
     - Agreement with the automated label: the share of the pixels valid in
       either that are valid in both and equal (within
       ``agreement_tolerance`` for continuous targets).
   * - ``class_counts``
     - TEXT
     - no
     -
     - JSON object: pixel count of each class value.
   * - ``value_stats``
     - TEXT
     - no
     -
     - JSON list: min, max, mean and std of each band.

``class_counts`` is a JSON object from class value (as a string) to pixel
count, e.g. ``{"0": 51234, "1": 14302}``. ``value_stats`` is a JSON list with
one object per band: ``{"min": …, "max": …, "mean": …, "std": …}``.

Extra columns of chip tasks (``chip_classification``, ``chip_multilabel`` and
``chip_regression``):

.. list-table:: ``target_chip``
   :name: chip-dataset-columns-target-chip
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``value``
     - REAL
     - no
     -
     - Class value, or a single regression value.
   * - ``auto_value``
     - REAL
     - no
     -
     - The automated ``value``; never changed.
   * - ``values``
     - TEXT
     - no
     -
     - JSON list: the classes (multi-label) or the outputs.
   * - ``auto_values``
     - TEXT
     - no
     -
     - The automated ``values``; never changed.

A single class or a single regression output is stored in ``value``; a
multi-label class list or several regression outputs in ``values``.
``values`` is a JSON list, e.g. ``[1, 4]``.

``label_edits``
~~~~~~~~~~~~~~~

.. list-table:: ``label_edits``
   :name: chip-dataset-columns-label-edits
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``target``
     - TEXT
     - yes
     -
     - Target name.
   * - ``value``
     - REAL
     - yes
     -
     - The new label value (``ignore_value`` blanks the area out).
   * - ``label_id``
     - TEXT
     - no
     -
     - Apply the edit to this label only.
   * - ``valid_start``
     - DATE
     - no
     -
     - Apply the edit only to labels whose period overlaps this one.
   * - ``valid_end``
     - DATE
     - no
     -
     - End of that period.
   * - ``editor``
     - TEXT
     - no
     -
     - Who drew the edit.
   * - ``created``
     - TEXT
     - no
     -
     - When the edit was drawn (ISO 8601, UTC); edits apply in this order.
   * - ``notes``
     - TEXT
     - no
     -
     - Free text.

``review_log``
~~~~~~~~~~~~~~

.. list-table:: ``review_log``
   :name: chip-dataset-columns-review-log
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``target``
     - TEXT
     - yes
     -
     - Target name.
   * - ``label_id``
     - TEXT
     - yes
     -
     - The label.
   * - ``chip_id``
     - TEXT
     - yes
     -
     - The chip.
   * - ``old_status``
     - TEXT
     - no
     -
     - Status before the change.
   * - ``new_status``
     - TEXT
     - no
     -
     - Status after the change.
   * - ``valid_start``
     - DATE
     - no
     -
     - Validity period after the change: start.
   * - ``valid_end``
     - DATE
     - no
     -
     - Validity period after the change: end.
   * - ``reviewer``
     - TEXT
     - no
     -
     - The reviewer recorded on the label.
   * - ``logged_at``
     - TEXT
     - yes
     -
     - When the change was made (ISO 8601, UTC).
   * - ``reviewed_sha256``
     - TEXT
     - no
     -
     - Content hash recorded on the label.
   * - ``notes``
     - TEXT
     - no
     -
     - The review notes recorded on the label.

``rsgispy_meta``
~~~~~~~~~~~~~~~~

.. list-table:: ``rsgispy_meta``
   :name: chip-dataset-columns-rsgispy-meta
   :header-rows: 1
   :widths: 20 10 8 12 50

   * - Column
     - Type
     - Required
     - Default
     - Meaning
   * - ``key``
     - TEXT
     - yes
     -
     - Key: ``schema_version``, ``dataset_id`` or ``dataset_version``.
   * - ``value``
     - TEXT
     - yes
     -
     - Value.

Indexes and triggers
~~~~~~~~~~~~~~~~~~~~

* **Indexes.** Unique indexes on ``chips(chip_id)``,
  ``chip_inputs(chip_id, input, step, variant)``,
  ``target_<name>(label_id)`` and ``rsgispy_meta(key)``; plain indexes on
  ``target_<name>(chip_id)``, ``target_<name>(status)``,
  ``label_edits(target)`` and ``review_log(target, label_id)``.
* **Logging trigger.** Each ``target_<name>`` layer has an ``AFTER UPDATE OF
  status, valid_start, valid_end`` trigger. It acts only when one of these
  values really changes (``OLD.x IS NOT NEW.x``), because QGIS rewrites every
  column when it saves a feature. It inserts a ``review_log`` row, copying the
  reviewer, notes, period and hash from the new row. All logging goes through
  this trigger, so changes made by rsgispy and by QGIS are each logged exactly
  once.

  An update that does not set ``reviewed_at`` comes from a tool that does not
  record review hashes (e.g. QGIS). The trigger then sets ``reviewed_at`` to
  the current time and, if the status changed, clears ``reviewed_sha256`` in
  the label and in the log row: the old hash belongs to an earlier review.
  :func:`~rsgispy.ml.chips.sync_reviews` fills it in later. rsgispy sets
  ``reviewed_at`` and ``reviewed_sha256`` together in the same update.
* **Checking triggers.** ``BEFORE INSERT`` and ``BEFORE UPDATE`` triggers on
  each ``target_<name>`` layer reject, with ``RAISE(ABORT, …)``:

  * a missing or unknown status;
  * a missing ``valid_start`` or ``valid_end``;
  * a date that is not a valid ``YYYY-MM-DD`` date;
  * a period that ends before it starts;
  * a period that overlaps another label of the same chip.

* **Append-only log.** ``review_log`` has triggers that reject ``UPDATE`` and
  ``DELETE``.
* **Portability.** The triggers use core SQLite only, so they also run when
  the index is edited in QGIS or any other GeoPackage client.
* **Repair.** Tools that rewrite a layer (e.g. QGIS "Save as") drop its
  triggers. :func:`~rsgispy.ml.chips.validate_chip_dataset` reports this and
  :func:`~rsgispy.ml.chips.repair_chip_index` re-creates them.

Writers must change attributes in place, inside transactions, and must not
rewrite whole layers (which drops the triggers, QGIS styles and feature ids).
Only one process should write to the index at a time: SQLite locking is not
reliable on network and parallel file systems (NFS, Lustre).

The SQL of the tables, indexes and triggers, generated from rsgispy's code,
for the targets of the example (a segmentation and a chip-regression target)
(:download:`chips_gpkg.sql <chip_dataset/chips_gpkg.sql>`):

.. literalinclude:: chip_dataset/chips_gpkg.sql
   :language: sql

Chip and label ids
------------------

**Chip ids.** The default chip id is ``<epsg>_<ix>_<iy>``, where

.. code-block:: text

   ix = (proj_xmin − origin_x) / res
   iy = (proj_ymax − origin_y) / res

are the integer pixel indices of the chip's top-left corner on the dataset
grid, and ``<epsg>`` is the EPSG code of the native CRS. When the chip's size
differs from the grid default, the suffix ``_<width>x<height>`` is added. For
example, ``32750_40256_901248`` is the default-size chip in EPSG:32750 whose
top-left corner is at (402560, 9012480) on a 10 m grid.

* The same box always gives the same id, so re-creating chips or merging
  datasets keeps the ids, and duplicates are caught when they are added.
* Other ids are allowed if they are unique and match ``[A-Za-z0-9_-]+``.
* An id must never be reused for a different box.

**Label ids.** A label id is ``<chip_id>_<k>``, where ``k`` = 1, 2, … counts
the chip's labels for the target in the order they were created (e.g.
``32750_40256_901248_1``). It is a name only: the validity period is in its own
columns, so the id does not change when the period is edited. A label id is
unique within its target layer and is never reused.

Labels
------

* Pixel labels are rasters on the chip's box at the target's ``res`` (default
  ``grid.res``), with the target's ``dtype`` and ``nodata``. Segmentation
  labels have one band; pixel regression labels have ``n_outputs`` bands.
* ``ignore_value`` marks pixels that are not labelled and must be ignored in
  the loss (e.g. ambiguous areas blanked out by a reviewer). It must not be a
  class value.
* ``label_path`` is the label used for training. For an automated label it is
  the same as ``auto_label_path``; for a corrected label it is the corrected
  raster, and ``auto_label_path`` still points to the unchanged automated
  label.
* Chip labels are values in the target layer: ``value`` (a class or a single
  output) or ``values`` (a JSON list). ``auto_value`` and ``auto_values`` keep
  the automated values.
* ``method`` records how a label was made: ``automated`` (extracted from an
  auto source), ``manual`` (imported or drawn), ``automated_edited`` (an
  automated label with edits applied) or ``derived`` (computed from a pixel
  target).

Validity periods and pairing
----------------------------

The validity period
~~~~~~~~~~~~~~~~~~~

Each label has ``valid_start`` and ``valid_end``: the first and last dates on
which the label is known to be correct. Both are required and both are
inclusive.

* **A single date**: ``valid_start`` equals ``valid_end``, e.g. a LiDAR survey
  flown on 2021-03-14.
* **A range**: e.g. 2007-01-01 to 2010-05-30, when the imagery shows no change
  over that time.
* **Always closed**: "valid until now" is not allowed, because its meaning
  would change as time passes. If a label is still correct in the latest
  imagery checked, ``valid_end`` is the date of that imagery.

The period of an automated label starts as its auto source's default period.
A reviewer can narrow or extend it; every change is logged in ``review_log``.
A derived label copies its parent's period.

Several labels for a chip over time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A chip can have more than one label for the same target, as long as their
periods do not overlap: for example, mangrove until 2010-05-30 and cleared
from 2010-05-31. Each label is its own row, with its own ``label_id``, file,
status and review. The checking triggers reject overlapping periods.

Acquisitions (variants)
~~~~~~~~~~~~~~~~~~~~~~~

Each acquisition of an input for a chip has an acquisition range,
``acq_start`` to ``acq_end``: the same date for a single scene, or the date
range of a composite. A chip can hold several acquisitions of an input as
variants (``variant`` = 0, 1, …), for example the annual ALOS PALSAR mosaics
of 2007 to 2010.

Pairing acquisitions with labels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An acquisition matches a label when its range lies inside the label's
period, widened by the target's ``max_time_gap`` days at each end:

.. code-block:: text

   valid_start − max_time_gap  ≤  acq_start    and    acq_end  ≤  valid_end + max_time_gap

A **sample** is one label plus one matching variant of each input used. The
inputs used are chosen when samples are selected; by default they are the
dataset's required inputs. A label with no matching acquisition of an input
used gives no sample, and a label with no matching acquisition of a required
input is flagged ``temporal_mismatch``.

Readers choose variants with one of these policies:

* ``all``: one sample for each matching variant of the first input;
* ``random``: one matching variant per label, drawn again each time the label
  is read (seeded), for temporal augmentation;
* ``nearest``: the matching variant whose middle is closest to the middle of
  the label's period.

The other inputs always use their matching variant whose middle is closest in
time to the first input's. Ties go to the lower variant number. Only complete
variants are used.

A sample is identified by its **sample key**, ``<label_id>_v<variant>``, where
``variant`` is the first input's variant (e.g. ``32750_40256_901248_1_v2``).

Example
~~~~~~~

``target_mangrove`` for one chip (columns abridged):

.. list-table::
   :header-rows: 1

   * - ``label_id``
     - ``auto_source``
     - ``valid_start``
     - ``valid_end``
     - ``status``
   * - ``32750_40256_901248_1``
     - ``gmw_v3_2010``
     - 2007-01-01
     - 2010-05-30
     - ``confirmed``
   * - ``32750_40256_901248_2``
     - ``gmw_v4_2020``
     - 2010-05-31
     - 2020-12-31
     - ``corrected``

Both labels started with their source's default period. The reviewer checked
the 2007–2009 imagery, saw no change, and extended label 1 back to
2007-01-01. Clearing was visible from 2010-05-31, so the reviewer ended
label 1 on 2010-05-30 and extended label 2 (corrected with edits) back to
2010-05-31.

``chip_inputs`` for the same chip, input ``palsar``:

.. list-table::
   :header-rows: 1

   * - ``step``
     - ``variant``
     - ``acq_start``
     - ``acq_end``
     - Matches
   * - 0
     - 0
     - 2007-06-01
     - 2007-10-31
     - label 1
   * - 0
     - 1
     - 2008-06-01
     - 2008-10-31
     - label 1
   * - 0
     - 2
     - 2009-06-01
     - 2009-10-31
     - label 1
   * - 0
     - 3
     - 2010-06-01
     - 2010-10-31
     - label 2

With the input ``palsar`` and the policy ``all``, label 1 gives three samples
(2007, 2008 and 2009) and label 2 gives one (2010). With the default inputs
(the required ``s2`` input), label 1 has no matching acquisition, because
there is no Sentinel-2 imagery before 2015: it is flagged
``temporal_mismatch`` and gives no samples.

Review
------

Statuses
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 65 20

   * - ``status``
     - Meaning
     - Used for training by default
   * - ``unchecked``
     - Automated or imported, not yet looked at.
     - no
   * - ``confirmed``
     - Checked: the label is correct as it is.
     - yes
   * - ``corrected``
     - Checked: the label was edited. ``label_path`` is the corrected file
       and ``auto_label_path`` is unchanged.
     - yes
   * - ``uncertain``
     - Checked, but the reviewer could not decide; needs a second look.
     - no
   * - ``rejected``
     - Checked: the label is unusable for this target. The chip may still be
       fine for other targets.
     - no

The statuses used for training by default are ``accepted_statuses`` in
``dataset.json``. ``chips.active = 0`` excludes a chip from every target (bad
imagery, duplicates); ``rejected`` applies to one label only.

Rules
~~~~~

* A ``confirmed`` label's content should equal the automated label's content
  (unless the method is ``manual``).
* A ``corrected`` pixel label's ``label_path`` must differ from its
  ``auto_label_path``.
* **Stale reviews.** ``reviewed_sha256`` is the content hash (:doc:`index`)
  of the label when it was reviewed: the array hash of all the bands of the
  ``label_path`` raster as stored (pixel labels), or the value hash of
  ``values``, else ``value`` (chip labels). If the label's content changes
  afterwards, the review is stale and should be set back to ``unchecked``.
  Re-compressing or moving a file does not make a review stale, and neither
  does changing only the validity period; changing pixels does.
* A derived label copies the status and period of its parent label and is
  not reviewed on its own.

Every change of ``status``, ``valid_start`` or ``valid_end`` is logged in
``review_log`` by the logging trigger, whoever makes it.

Reviews made in other tools
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A tool that changes a status without setting ``reviewed_at`` and
``reviewed_sha256`` (e.g. QGIS) cannot record what it reviewed. The logging
trigger then clears ``reviewed_sha256``, so the review shows as not yet
synchronised (check ``review_unsynced``) instead of keeping the hash of an
earlier review. :func:`~rsgispy.ml.chips.sync_reviews` records the hash of
the content at the time it runs, so run it after each review session.
Writers that know the content they reviewed set ``reviewed_at`` and
``reviewed_sha256`` in the same update as the status.

A typical review session:

#. Extract the automated labels; they start as ``unchecked`` with the
   validity period of their source.
#. Optionally, review a random sample first
   (:func:`~rsgispy.ml.chips.select_review_sample`), and estimate the
   accuracy of the automated labels from it
   (:func:`~rsgispy.ml.chips.estimate_auto_label_accuracy`): it tells you
   whether every label needs checking.
#. In QGIS, open the target layer (styled by
   :func:`~rsgispy.ml.chips.write_qgis_styles`) over the imagery or the
   mosaics from :func:`~rsgispy.ml.chips.build_review_vrts`. For each label
   set the status, adjust the validity period if the imagery shows that the
   label holds for longer or shorter, and draw ``label_edits`` polygons where
   the label is wrong.
#. Apply the edits (:func:`~rsgispy.ml.chips.apply_label_edits`) and record
   the content of the QGIS reviews
   (:func:`~rsgispy.ml.chips.sync_reviews`).
#. Report progress with :func:`~rsgispy.ml.chips.review_summary`.

Label edits
-----------

Corrections are drawn as polygons in ``label_edits``, each with the target and
the new label ``value`` (``ignore_value`` blanks out an ambiguous area). Edits
apply to pixel targets; a chip-level label is corrected by changing its
``value`` or ``values``.

* **Scope.** An edit with a ``label_id`` applies to that label only. An edit
  with a period (``valid_start`` and/or ``valid_end``; a missing end is open)
  applies to the labels of its target whose period overlaps it. An edit with
  neither applies to every label of its target whose chip it overlaps.
* **Pixels.** An edit sets the pixels whose centre is inside it, in every band
  of the label. An edit is applied to a label only if it sets at least one of
  its pixels.
* **Values.** A segmentation edit's value must be a class value,
  ``ignore_value`` or ``nodata``; a pixel regression edit's value must be
  finite, inside ``valid_range`` (unless it is ``ignore_value`` or
  ``nodata``) and fit the label data type.
* **Order.** Edits are applied in ``created`` order (then ``edit_id``; edits
  without ``created`` first), so a later edit wins where edits overlap.
* **Result.** Applying the edits to an automated label writes
  ``labels/<target>/final/<label_id>.tif``: the automated label with the
  edits burnt in. The label's ``label_path`` becomes that file, its
  ``method`` ``automated_edited``, its status ``corrected``, and
  ``edit_ids`` lists the edits applied, in order. ``reviewed_sha256`` is the
  hash of the result and ``agreement`` its agreement with the automated
  label.
* **Applying again.** Edits are applied to the automated label, never to an
  earlier result, so applying them again gives the same file. A label whose
  edits were all removed goes back to its automated label and to
  ``unchecked``.
* **Labels left alone.** ``rejected`` labels, labels with no automated label,
  and labels corrected by hand (``label_path`` is not the automated label
  and ``edit_ids`` is empty) are not changed.

Because edits are vectors, they can be applied again after the chip size, the
grid or the version of the automated labels changes, and every correction can
be traced to the polygons that made it. Label rasters may also be edited
directly: copy the automated label to ``labels/<target>/final/<label_id>.tif``,
edit the copy, set ``label_path`` to it and set the status to ``corrected``. A
label raster that changes after its review makes the review stale.

Splits
------

Each chip is in at most one split, ``train``, ``validate`` or ``test`` (the
``split`` column of ``chips``; NULL means not assigned), and all the labels
and samples of a chip are in its split. So that the same place never appears
in two splits:

* chips that overlap or touch (their native boxes are less than 1 mm apart)
  must be in the same split;
* all the chips with the same ``group_id`` must be in the same split.

:func:`~rsgispy.ml.chips.validate_chip_dataset` warns about active chips that
break these rules (``split_leakage``), and
:func:`~rsgispy.ml.chips.check_split_leakage` lists them, optionally with a
buffer. ``fold`` numbers cross-validation folds from 0; chips in ``test`` have
no fold. ``split`` in ``dataset.json`` records how the splits were made
(:ref:`chip-dataset-fields-split`).

:func:`~rsgispy.ml.chips.assign_splits` assigns the active chips as follows:

1. **Groups.** Chips that overlap, touch or lie within ``buffer`` metres of
   each other join one group. With ``method="spatial_block"``, so do the
   chips whose centres fall in the same block: a square of ``block_size``
   metres in ``block_crs`` (by default EPSG:6933, an equal-area CRS, so the
   blocks have the same area everywhere), counted from the CRS origin. A group
   made of blocks is named after its first block (``<column>_<row>``); with
   ``method="random"`` a group is named after its first chip.
2. **Strata.** With ``stratify_target``, each group gets a stratum from that
   target's labels (all but the rejected ones): for a categorical target the
   rarest class present in the group (the class present in the fewest
   groups), and for a continuous target the quartile of the group's mean
   value; a group without labels is in the stratum ``none``.
3. **Assignment.** Within each stratum, the groups are taken in a random order
   (``rnd_seed``), and each goes to the split that is furthest below its share
   of the stratum's chips (``ratios``). The shares of chips therefore come
   close to the ratios, within about the size of one group.
4. **Folds.** With ``n_folds``, the groups not in ``test`` are assigned to the
   folds in the same way, with equal shares.

Chips that already have a split keep it unless ``overwrite`` is set, and a
new chip that joins their group gets their split. With ``method="manual"``
the splits are left as they are (for example, set by hand in QGIS); only
``group_id`` and the method are recorded.

Normalisation statistics
------------------------

A normalisation statistics file, ``stats/<name>.json``, holds per-band
statistics of one input over a recorded selection of chip images. It is
written by :func:`~rsgispy.ml.chips.calc_norm_stats`, listed by name in
``stats`` in ``dataset.json``, and normalises the inputs in training
(:class:`~rsgispy.ml.chips.TorchChipDataset`) and in inference, as a
:class:`~rsgispy.ml.scaling.FeatureScaler` built by
:func:`~rsgispy.ml.chips.norm_stats_to_scaler`.

* The statistics are of the valid pixels (`Valid pixels of an input chip`_)
  of each data band (not the quality band), with an input's time steps pooled.
  With ``apply_scale``, each band's ``scale`` and ``offset`` were applied
  first.
* ``count``, ``min``, ``max``, ``mean`` and ``std`` use every valid pixel.
  ``percentile_values``, ``median`` and ``mad`` use ``n_sampled`` pixels:
  all of them, or ``max_pxls`` drawn uniformly at random. Percentiles use
  linear interpolation (NumPy's default).
* An *image* is one variant of the input for one chip (with all its time
  steps). Each image is counted once, however many samples use it.
  ``images_sha256`` is the SHA-256 of the image keys
  (``<chip_id>_v<variant>``), sorted by chip id and then variant number and
  joined with newlines (UTF-8, no final newline), so two files can be checked
  for the same images.
* The statistics belong to ``dataset_version`` and to the ``selection``: a new
  version of the dataset, or another selection, needs new statistics.

.. list-table:: Normalisation statistics file
   :name: chip-stats-fields-norm-stats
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
     - Always ``"rsgispy_chip_norm_stats"``.
   * - ``schema_version``
     - string
     - yes
     -
     - Version of the chip dataset format.
   * - ``dataset_id``
     - string
     - yes
     -
     - Id of the dataset.
   * - ``dataset_version``
     - string
     - yes
     -
     - Version of the dataset.
   * - ``created``
     - string
     - yes
     -
     - When the statistics were computed (ISO 8601, UTC).
   * - ``input``
     - string
     - yes
     -
     - The input.
   * - ``apply_scale``
     - boolean
     - yes
     -
     - Whether the bands' ``scale`` and ``offset`` were applied before the statistics were computed.
   * - ``selection``
     - object
     - yes
     -
     - How the chip images were selected.
   * - ``n_chips``
     - integer
     - yes
     -
     - Number of chips read.
   * - ``n_images``
     - integer
     - yes
     -
     - Number of chip images read: one per chip and variant.
   * - ``images_sha256``
     - string
     - yes
     -
     - SHA-256 of the image keys (``<chip_id>_v<variant>``), sorted, one per line.
   * - ``percentiles``
     - array
     - yes
     -
     - The percentiles computed.
   * - ``bands``
     - array
     - yes
     -
     - Statistics of each data band, in the input's band order.
   * - ``provenance``
     - object
     - yes
     -
     - rsgispy version and the function that wrote the file.

.. list-table:: ``selection``
   :name: chip-stats-fields-selection
   :header-rows: 1
   :widths: 18 14 8 12 48

   * - Field
     - Type
     - Required
     - Default
     - Meaning
   * - ``target``
     - string
     - no
     -
     - Target whose labels chose the images (none: every complete variant of the chips).
   * - ``splits``
     - array
     - no
     -
     - Splits of the chips (none: every chip).
   * - ``statuses``
     - array
     - no
     -
     - Statuses of the labels (none: every status).
   * - ``variants``
     - string (``all``, ``random``, ``nearest``)
     - yes
     -
     - Variant policy.
   * - ``max_chips``
     - integer
     - no
     -
     - Most chips read.
   * - ``max_pxls``
     - integer
     - no
     -
     - Most pixels kept for the percentiles, median and MAD.
   * - ``rnd_seed``
     - integer
     - no
     -
     - Random seed.

.. list-table:: ``bands`` items
   :name: chip-stats-fields-band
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
     - Band name.
   * - ``count``
     - integer
     - yes
     -
     - Number of valid pixels (over every time step).
   * - ``min``
     - number
     - yes
     -
     - Minimum.
   * - ``max``
     - number
     - yes
     -
     - Maximum.
   * - ``mean``
     - number
     - yes
     -
     - Mean.
   * - ``std``
     - number
     - yes
     -
     - Standard deviation (of the population: ``ddof`` = 0).
   * - ``n_sampled``
     - integer
     - yes
     -
     - Number of pixels used for ``percentile_values``, ``median`` and ``mad``.
   * - ``percentile_values``
     - array
     - yes
     -
     - Value at each of ``percentiles``.
   * - ``median``
     - number
     - yes
     -
     - Median.
   * - ``mad``
     - number
     - yes
     -
     - Median absolute deviation from the median (not scaled).

The JSON Schema of a statistics file is also generated from rsgispy's code:

.. literalinclude:: chip_dataset/norm_stats.schema.json
   :language: json

Exports
-------

A dataset can be exported to community formats. Exports are copies: the
dataset stays the working copy, and rsgispy never reads an export back into
it. They are normally written to ``exports/<name>/`` in the dataset folder.

Training packs
~~~~~~~~~~~~~~

:func:`~rsgispy.ml.chips.export_training_pack` writes a frozen, shuffled
selection of samples for training, as WebDataset tar shards or a Zarr v3
store. That format is specified in :doc:`training_pack`.

GeoParquet
~~~~~~~~~~

:func:`~rsgispy.ml.chips.export_geoparquet` writes the ``chips`` layer, or the
labels of one target joined with their chips, as one
`GeoParquet <https://geoparquet.org>`__ 1.0 table. Every chip and label is
written, whatever its status, split or ``active`` flag.

* The columns keep their names and types: ``TEXT`` as strings, ``INTEGER``
  as 64-bit integers, ``REAL`` as doubles and ``DATE`` as dates. Columns that
  users added keep their names, with the type pandas reads them as.
* A table of labels has the columns of the target layer, then those of the
  chip. A chip column whose name the target layer also uses (``qa_flags``)
  is renamed ``chip_<column>``.
* The geometry (``geometry``, WKB) is the footprint in the index CRS.
* The Parquet metadata key ``rsgispy_provenance`` holds a JSON object with
  the rsgispy version, the time of writing, ``dataset_id``,
  ``dataset_version``, ``schema_version``, ``target`` and ``stac``.

With ``stac=True`` the columns are named as in STAC and
`stac-geoparquet <https://github.com/stac-utils/stac-geoparquet>`__ (see the
mapping below): the other columns are named ``rsgispy:<column>``, the dates of
the period are timestamps in UTC, and the geometry is in longitude and
latitude (``OGC:CRS84``), split at the antimeridian.

STAC
~~~~

:func:`~rsgispy.ml.chips.export_stac` writes a static, self-contained
`STAC <https://stacspec.org>`__ 1.1.0 catalogue of the labels:

.. code-block:: text

   <out>/
     catalog.json                           # the dataset
     <target>/collection.json               # a collection for each target
     <target>/<label_id>/<label_id>.json    # an item for each label
     <target>/<label_id>/labels.geojson     # chip targets: the label

* The **catalogue** has the dataset's ``id``, ``title`` and ``description``,
  and ``rsgispy:dataset_version`` and ``rsgispy:schema_version``.
* A **collection** has the id ``<dataset id>-<target>``, the target's
  description, the dataset's licence (``other`` when it is not an SPDX id),
  keywords and providers, the extent of its items, and summaries of
  ``label:type``, ``label:tasks``, ``label:methods``, ``label:classes``,
  ``ml-aoi:split`` and ``proj:code``. The target's description is kept as
  ``rsgispy:target``, ``rsgispy:task``, ``rsgispy:classes`` (value, name,
  colour and description of each class), and ``rsgispy:unit``,
  ``rsgispy:nodata``, ``rsgispy:ignore_value``, ``rsgispy:scale``,
  ``rsgispy:offset`` and ``rsgispy:n_outputs`` where they are set.
* An **item** uses the
  `label <https://github.com/stac-extensions/label>`__ (v1.0.1),
  `ml-aoi <https://github.com/stac-extensions/ml-aoi>`__ (v0.2.0) and
  `projection <https://github.com/stac-extensions/projection>`__ (v2.0.0)
  extensions. Its ``labels`` asset (roles ``labels``, ``ml-aoi:role``
  ``label``) is the label raster of a pixel target (``label:type``
  ``raster``, ``label:properties`` null), or for a chip target a
  ``labels.geojson`` file with one feature, the chip's footprint, whose
  property named after the target holds the label (``label:type``
  ``vector``, ``label:properties`` ``[<target>]``). Each acquisition of each
  input is an asset (roles ``data``, ``ml-aoi:role`` ``feature``).
* Links, and the hrefs of local rasters, are relative, so the catalogue and
  the dataset folder can be moved together.

The fields map to STAC as follows:

.. list-table:: Mapping to STAC
   :header-rows: 1
   :widths: 24 46 30

   * - Index
     - STAC item
     - GeoParquet with ``stac=True``
   * - ``label_id`` (``chip_id`` in a table of chips)
     - ``id``
     - ``id``
   * - ``valid_start``, ``valid_end``
     - ``start_datetime`` is the start of the first day
       (``YYYY-MM-DDT00:00:00Z``) and ``end_datetime`` the end of the last day
       (``YYYY-MM-DDT23:59:59Z``). ``datetime`` is the start when the period
       is a single day, and ``null`` otherwise.
     - ``datetime``, ``start_datetime``, ``end_datetime`` (timestamps, UTC)
   * - ``proj_code``
     - ``proj:code``
     - ``proj:code``
   * - ``proj_xmin``, ``proj_ymin``, ``proj_xmax``, ``proj_ymax``
     - ``proj:bbox``: ``[xmin, ymin, xmax, ymax]`` in the native CRS
     - ``proj:bbox``
   * - ``height``, ``width``
     - ``proj:shape``: ``[height, width]``
     - ``proj:shape``
   * - ``split``
     - ``ml-aoi:split`` (left out when the chip has no split)
     - ``ml-aoi:split``
   * - The footprint
     - ``geometry`` and ``bbox`` in longitude and latitude. A footprint that
       crosses the antimeridian is a MultiPolygon split at ±180°, and its
       ``bbox`` has ``west > east``.
     - ``geometry``
   * - ``method``
     - ``label:methods``: ``automated`` and ``derived`` give
       ``["automated"]``, ``manual`` gives ``["manual"]``, and
       ``automated_edited`` gives ``["automated", "manual"]``. The value is
       also kept as ``rsgispy:method``.
     - ``rsgispy:method``
   * - The target's ``task``
     - ``label:tasks``: ``["segmentation"]`` for ``segmentation``,
       ``["classification"]`` for chip classification (single and
       multi-label), and ``["regression"]`` for pixel and chip regression.
     -
   * - The target's ``classes``
     - ``label:classes``: ``[{"name": null, "classes": [<values>]}]`` for a
       raster label, or with ``"name": "<target>"`` for a vector label.
     -
   * - ``label_path``
     - The ``labels`` asset of a pixel target, with its ``bands``
       (``data_type``, ``nodata`` and ``unit``).
     - ``rsgispy:label_path``
   * - ``value``, ``values``
     - The label in ``labels.geojson``: a class, a sorted list of classes, a
       value or a list of values, as in a training pack.
     - ``rsgispy:value``, ``rsgispy:values``
   * - ``class_counts``, ``value_stats``
     - ``label:overviews``: the counts of each class value, or the ``min``,
       ``max``, ``mean`` and ``std`` of each band (``<stat>_<band>`` when
       there are several bands).
     - ``rsgispy:class_counts``, ``rsgispy:value_stats``
   * - ``chip_inputs`` rows of the chip
     - An asset ``<input>_s<step>_v<variant>`` for each, whose href is
       ``path``, with ``start_datetime`` and ``end_datetime`` from
       ``acq_start`` and ``acq_end`` and the input's ``bands`` (``name``,
       ``description``, ``nodata``, ``data_type`` and ``unit``).
     -
   * - Other columns of the label and its chip
     - ``rsgispy:<column>``, left out when null. ``auto_label_path`` and
       ``weight_path`` are not exported.
     - ``rsgispy:<column>``

What makes a dataset valid
--------------------------

:func:`~rsgispy.ml.chips.validate_chip_dataset` makes these checks. A dataset
is valid when there are no errors; warnings point to likely problems.

.. list-table:: Checks of ``validate_chip_dataset``
   :name: chip-dataset-checks
   :header-rows: 1
   :widths: 20 12 68

   * - Check
     - Level
     - Problem
   * - ``meta``
     - error
     - rsgispy_meta disagrees with dataset.json (id or format version).
   * - ``layer_missing``
     - error
     - A required layer or table is missing.
   * - ``layer_unknown``
     - warning
     - A target_<name> layer has no target in dataset.json.
   * - ``column_missing``
     - error
     - A required column is missing.
   * - ``column_type``
     - warning
     - A column has a different type from the specification.
   * - ``index_missing``
     - error
     - An rsgispy index is missing (run repair_chip_index).
   * - ``trigger_missing``
     - error
     - An rsgispy trigger is missing (run repair_chip_index).
   * - ``required_value``
     - error
     - A required column is empty.
   * - ``chip_id``
     - error
     - A chip id is malformed or not unique.
   * - ``chip_id_box``
     - error
     - A default-form chip id does not match its box.
   * - ``crs``
     - error
     - A native CRS is not a projected EPSG CRS in metres.
   * - ``grid``
     - error
     - A chip box is not on the grid, or its size disagrees with its box.
   * - ``input_res``
     - error
     - A chip extent is not a whole number of pixels of an input or target.
   * - ``split``
     - error
     - A split value is not train, validate or test.
   * - ``split_leakage``
     - warning
     - Active chips in different splits overlap, touch or share a group_id (see check_split_leakage).
   * - ``active``
     - error
     - active is not 0 or 1.
   * - ``input_ref``
     - error
     - A chip_inputs row refers to an unknown chip, input or step.
   * - ``acq_period``
     - error
     - An acquisition period is not valid (bad date, or end before start).
   * - ``variant_steps``
     - warning
     - A variant of an input with several steps lacks some steps.
   * - ``label_ref``
     - error
     - A label refers to an unknown chip.
   * - ``label_id``
     - error
     - A label id is not <chip_id>_<k> or not unique.
   * - ``label_period``
     - error
     - A validity period is missing, reversed, malformed or overlapping.
   * - ``status``
     - error
     - A status is not one of the allowed values.
   * - ``method``
     - error
     - A method is not one of the allowed values.
   * - ``auto_source``
     - error
     - An auto source is not defined for the target.
   * - ``edit_ref``
     - error
     - A label edit refers to an unknown target or label, or has no value.
   * - ``corrected_path``
     - error
     - A corrected pixel label uses its automated label file as its label_path.
   * - ``review_unsynced``
     - warning
     - A reviewed label has no reviewed_sha256 (run sync_reviews).
   * - ``stale_review``
     - warning
     - With check_content: a reviewed label's content changed after the review (run reset_stale_reviews).
   * - ``confirmed_differs``
     - warning
     - With check_content: a confirmed label differs from its automated label.
   * - ``derived_sync``
     - warning
     - A derived label has no parent label, or a different status or period (run derive_chip_targets).
   * - ``file_missing``
     - error
     - A referenced file does not exist.
   * - ``temporal_mismatch``
     - warning
     - A label of an active chip has acquisitions of a required input, but none in its validity period.

Versioning and compatibility
----------------------------

This is version |chips_schema_version| of the format. The versioning rules are
in :doc:`index`: a reader of format 1.x reads any 1.x dataset, ignoring what
it does not know, and rsgispy opens a dataset of a newer minor version
read-only. When a new major version is published, rsgispy will provide
``upgrade_chip_dataset`` to upgrade datasets of version 1.

Change log
----------

* **1.0.0** (2026-12-04): first version.

References
----------

* Olofsson, P., Foody, G.M., Herold, M., Stehman, S.V., Woodcock, C.E. and
  Wulder, M.A. (2014). Good practices for estimating area and assessing
  accuracy of land change. *Remote Sensing of Environment*, 148, 42–57.
* `STAC label, ml-aoi and projection extensions
  <https://github.com/stac-extensions>`_.
* `OGC GeoPackage encoding standard <https://www.geopackage.org/spec/>`_.

.. |chips_schema_version| replace:: 1.0.0
