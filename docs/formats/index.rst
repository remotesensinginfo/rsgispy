Format specifications
=====================

rsgispy writes some data in formats of its own, where no community format
covers what is needed. This part of the documentation specifies those
formats. Each specification is **normative**: it is the reference that
rsgispy, users and other tools rely on, and rsgispy's code is tested
against it. Where a guide or a docstring disagrees with a specification, the
specification is right and the other text is a bug.

Formats
-------

* :doc:`chip_dataset` — a dataset of image chips for training CNNs:
  ``dataset.json``, the chip index ``chips.gpkg`` and the chip rasters.
* :doc:`training_pack` — a frozen, self-describing selection of samples from
  a chip dataset, for training: ``manifest.json``, sample tables and the
  samples as WebDataset tar shards or a Zarr v3 store.

Conventions shared by all formats
---------------------------------

Requirement words
~~~~~~~~~~~~~~~~~

The words **must**, **must not**, **should**, **should not** and **may** are
used as in `RFC 2119 <https://www.rfc-editor.org/rfc/rfc2119>`_: *must* is an
absolute requirement, *should* a recommendation that may be ignored for a good
reason, and *may* something that is allowed.

Names
~~~~~

* Names that become part of layer, column or file names (input and target
  names, auto source names) must match ``[a-z][a-z0-9_]{0,30}``.
* Ids that become part of file names or sample keys (chip ids) must match
  ``[A-Za-z0-9_-]+``. They must not contain dots: WebDataset treats everything
  after the first dot of a member name as its extension.
* Column and field names are ``snake_case``. Names that start with ``user_``
  are reserved for users: rsgispy never defines them, and keeps them.

Dates and times
~~~~~~~~~~~~~~~

* Dates are ISO 8601 calendar dates, ``YYYY-MM-DD`` (e.g. ``2010-05-30``), in
  UTC. Because they have a fixed width, they sort and compare correctly as
  text.
* Date ranges (validity periods, acquisition periods) are **inclusive** at
  both ends and **closed**: both dates are given. A single date is a range
  whose start and end are the same.
* Times are ISO 8601 date-times in UTC with a ``Z`` suffix, to the second or
  with fractional seconds (``2026-12-04T10:00:00Z``,
  ``2026-12-04T10:00:00.123Z``).

Coordinate reference systems and boxes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* A CRS is written as ``AUTHORITY:CODE``, e.g. ``EPSG:32750``.
* Where a box is stored as separate columns, each column is named
  (``proj_xmin``, ``proj_ymin``, ``proj_xmax``, ``proj_ymax``), so there is no
  ambiguity about the order.
* Where a box is stored as a list, the order is ``[xmin, ymin, xmax, ymax]``,
  as in GeoJSON and STAC. (rsgispy's :class:`~rsgispy.BBox` uses ``(xmin,
  xmax, ymin, ymax)``; it is never written into these formats.)

Paths and URIs
~~~~~~~~~~~~~~

* A path written in a format file is relative to the folder of the dataset
  (or pack) and uses ``/`` as the separator, on every operating system.
* A path may also be absolute, or a URI (``s3://…``, ``https://…``) or a GDAL
  virtual file system path (``/vsicurl/…``, ``/vsis3/…``).
* Credentials must never be written into a format file. Supply them through
  the environment, as GDAL expects.

Content hashes
~~~~~~~~~~~~~~

A content hash identifies data, not a file, so re-compressing or moving a
file does not change it. All content hashes are SHA-256, written as 64
lower-case hexadecimal characters.

* **Array hash.** The SHA-256 of the ASCII header ``<dtype>;<shape>;``
  followed by the array values in C (row-major) order, little-endian.
  ``<dtype>`` is the NumPy data type name (``uint8``, ``int16``, ``float32``,
  …) and ``<shape>`` the dimensions separated by commas (``256,256`` or
  ``2,256,256``). For example, the header of a single-band 256 × 256 ``uint8``
  label is ``uint8;256,256;``.
* **Value hash.** The SHA-256 of the UTF-8 encoding of a canonical JSON
  object: ``{"value":v}`` for one value, or ``{"values":[…]}`` for a list,
  with no spaces. Class values are written as JSON integers; other values as
  JSON numbers, in the shortest form that reads back to the same 64-bit float
  (Python's :func:`repr`). A multi-label class list is sorted.
* **File hash.** Where a format records the hash of a file (a training pack
  manifest), it is the SHA-256 of the file's bytes.

Versioning
----------

Each format carries its own version, ``MAJOR.MINOR.PATCH`` (``schema_version``
in a chip dataset):

* **PATCH**: clarifications of the specification only. Files do not change.
* **MINOR**: additions only, such as new optional fields, columns, layers or
  allowed values. Readers must ignore what they do not know, so a 1.0 reader
  can read a 1.1 dataset. Writers must keep fields they do not know when they
  rewrite a file.
* **MAJOR**: anything else, such as a field that is renamed, removed or
  changes meaning. rsgispy then provides an upgrade from the previous major
  version.

rsgispy reads data of its own major version, and warns when the minor
version is newer than it knows. It never writes to data whose version is newer
than it supports: such data are opened read-only.
