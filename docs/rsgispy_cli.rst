rsgispy.cli
===========

The :mod:`rsgispy.cli` subpackage provides 13 pure-Python command-line tools,
most ported from RSGISLib, with standardised option names, multi-file/glob input
handling, JSON output modes where applicable, and zero ``osgeo`` or external
shell dependencies.

Each tool is installed as a console script under its extensionless command name
(e.g., ``rsgisimginfo``, ``rsgispyinfo``).

Standardised Option Conventions
-------------------------------

* ``-i`` / ``--input`` — Input file(s) or glob pattern(s) (handles both
  shell-expanded lists and quoted globs).
* ``-o`` / ``--output`` — Output file or directory path.
* ``-l`` / ``--layer`` — Vector layer name (defaults to the first layer).
* ``-f`` / ``--format`` — Output file or CRS format.
* ``-j`` / ``--n-cores`` — Worker process count for parallel operations.
* ``--no-pbar`` — Suppress progress bars.
* ``--json`` — Emit machine-readable JSON output.
* ``-V`` / ``--version`` — Print tool and ``rsgispy`` version.

Available Command-Line Tools
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Command
     - Description
   * - ``rsgisbatchconvert2cog``
     - Convert raster images to Cloud-Optimised GeoTIFFs (COGs) with optional
       multi-core processing and existing-file validation.
   * - ``rsgisbuildimglut``
     - Build a vector bounding-box spatial look-up table (LUT) from raster
       images.
   * - ``rsgiscalcimgstats``
     - Populate continuous or thematic image statistics, histograms, and
       pyramids.
   * - ``rsgischips``
     - Create and manage chip datasets for training CNNs
       (:mod:`rsgispy.ml.chips`) with the subcommands ``create``,
       ``add-chips``, ``extract``, ``status``, ``validity``, ``apply-edits``,
       ``validate`` (exit status 1 on errors), ``summary`` and ``export``
       (``--fmt webdataset|zarr|geoparquet|stac``). Uses ``-d`` /
       ``--dataset`` for the dataset folder; lists of ids can be read from a
       file with ``@file``.
   * - ``rsgischkgdalfile``
     - Validate GDAL raster or vector datasets and optionally delete corrupt
       files.
   * - ``rsgiscopybandnames``
     - Copy band names (descriptions) from a reference image to one or more
       target images.
   * - ``rsgisfilehash``
     - Compute MD5, SHA, SHA3, or BLAKE2 cryptographic file hashes.
   * - ``rsgisimginfo``
     - Display complete, compact raster metadata (format, grid, pixel size,
       extent, CRS, overviews, and per-band summary table) in a single open;
       accepts positional paths/globs or ``-i`` / ``--input``.
   * - ``rsgisproj``
     - Convert or inspect CRS definitions from rasters, vectors, EPSG, WKT,
       PROJ4, ESRI ``.prj``, or UTM zones.
   * - ``rsgispyinfo``
     - Display installed ``rsgispy`` version, Python runtime, GDAL/PROJ/GEOS
       versions, Numba status, core/optional dependencies, and drivers.
   * - ``rsgisuserpassfile``
     - Create a base64-encoded username/password credentials file.
   * - ``rsgisvectools``
     - Inspect vector datasets (OGR formats and GeoParquet): compact summary,
       layers, columns, feature count, CRS, bbox, geometry type, and unique
       attribute values.
   * - ``rsgiswgs84imgres``
     - Calculate approximate pixel resolution in metres at the centre latitude
       of geographic (WGS84) raster images.

Module Reference
----------------

.. automodule:: rsgispy.cli.batchconvert2cog
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.buildimglut
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.calcimgstats
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.chips
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.chkgdalfile
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.copybandnames
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.filehash
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.imginfo
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.proj
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.pyinfo
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.userpassfile
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.vectools
   :members:
   :undoc-members:

.. automodule:: rsgispy.cli.wgs84imgres
   :members:
   :undoc-members:
