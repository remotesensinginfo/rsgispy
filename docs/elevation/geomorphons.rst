rsgispy.elevation.geomorphons
=============================

Geomorphons (Jasiewicz & Stepinski, 2013) classify every cell of a DEM into
one of ten landform elements (flat, peak, ridge, shoulder, spur, slope,
hollow, footslope, valley and pit) from the pattern of the terrain around
it, looking along eight lines of sight up to a search radius. Because the
lines of sight adapt to the terrain, one search radius picks out landforms
of many sizes, from small spurs to whole valleys.

:func:`~rsgispy.elevation.geomorphons.geomorphons` processes the DEM in
blocks with a halo equal to the search radius, so it works on large DEMs and
gives the same result whatever the block size. With ``n_jobs`` the blocks
are processed on several cores, and with ``numba`` installed a compiled
kernel is used.

Worked example
--------------

This example classifies the 10 m DEM of the Aberystwyth area, west Wales,
from the rsgispy tutorials (:tutorial-data:`dem_10m_osgb.tif`, British
National Grid). The code is from ``docs/examples/geomorphons_example.py``;
the figures were made with:

.. code-block:: bash

   python docs/examples/geomorphons_example.py \
       --dem rsgispy-tutorials/data/dem_10m_osgb.tif --out-dir geomorphons_out \
       --sea-level 0 \
       --zoom "Dyfi estuary" 259500 268500 290000 299000 \
       --zoom Aberystwyth 256000 262000 278500 284500 \
       --zoom "Devil's Bridge" 270000 278000 273000 281000

The sea has an elevation of 0 m in this DEM. Set it to no data first, or it
would be classified as one large flat:

.. literalinclude:: ../examples/geomorphons_example.py
   :language: python
   :start-after: # [step-1-mask-sea]
   :end-before: # [end-step-1-mask-sea]
   :dedent: 4

Run the classification. The search radius ``search`` sets the largest
landform that is recognised: 30 cells (300 m) suits the valleys and spurs of
these hills; a larger radius gives broader forms (whole valley sides become
slopes), a smaller one picks out more small features. ``skip`` ignores the
nearest cells along each line of sight, which reduces the effect of small
bumps and DEM noise, and ``flat_thres`` is the angle (in degrees) below
which the terrain counts as level. The output is a ``uint8`` image with the
class names and colours stored in it (0 is no data); the DEM must be in a
projected CRS, as the distances are in map units. On the 3,726 x 3,757
pixel DEM this takes a few seconds on all cores with ``numba``.

.. literalinclude:: ../examples/geomorphons_example.py
   :language: python
   :start-after: # [step-2-geomorphons]
   :end-before: # [end-step-2-geomorphons]
   :dedent: 4

Summarise the area of each class:

.. literalinclude:: ../examples/geomorphons_example.py
   :language: python
   :start-after: # [step-3-class-areas]
   :end-before: # [end-step-3-class-areas]
   :dedent: 4

.. code-block:: text

    1 flat          35.31 km2 ( 2.7%)
    2 peak          13.65 km2 ( 1.1%)
    3 ridge        114.86 km2 ( 8.9%)
    4 shoulder      11.91 km2 ( 0.9%)
    5 spur         222.96 km2 (17.3%)
    6 slope        578.80 km2 (44.9%)
    7 hollow       149.80 km2 (11.6%)
    8 footslope     29.97 km2 ( 2.3%)
    9 valley       122.97 km2 ( 9.5%)
   10 pit            8.36 km2 ( 0.6%)

Slopes cover almost half of this dissected upland. Spurs and hollows, the
convex and concave forms running down the hillsides, cover most of the
rest, with ridges on the interfluves and valleys along the streams. Flats
are mostly on the valley floors and estuaries near the coast.

Map the classes with
:func:`~rsgispy.mapping.raster.create_thematic_raster_map`, which uses the
colour table and class names stored in the image, and draw a hillshade over
them with :func:`~rsgispy.mapping.raster.add_hillshade` to show the relief.
The DEM is drawn next to them with
:func:`~rsgispy.mapping.raster.create_shaded_cmap_img_map`. Its own colour
bar is turned off (``show_colour_bar=False``) and one is added under the
map instead, as the class legend is under the geomorphons, so nothing sits
between the two maps. The function maps the whole DEM, or the area in
``bbox``, and outlines and labels the areas in ``boxes``:

.. literalinclude:: ../examples/geomorphons_example.py
   :language: python
   :start-after: # [step-4-map-function]
   :end-before: # [end-step-4-map-function]
   :dedent: 4

Map the whole DEM with the zoom areas outlined, then each zoom area
(``zoom_areas`` maps their names to their ``(MinX, MaxX, MinY, MaxY)``
bounding boxes):

.. literalinclude:: ../examples/geomorphons_example.py
   :language: python
   :start-after: # [step-5-maps]
   :end-before: # [end-step-5-maps]
   :dedent: 4

.. figure:: images/geomorphons_overview.png
   :alt: The DEM of the Aberystwyth area and its geomorphons classes, with
         boxes around the Dyfi estuary, Aberystwyth and Devil's Bridge.
   :width: 100%

   The DEM (left) and the geomorphons classes (right, ``search=30``,
   ``skip=2``). At this scale the network of valleys (blue) and ridges
   (red) shows the drainage pattern of the uplands. The boxes are the areas
   of the zoomed-in maps below; the sea, set to no data, is white.

.. figure:: images/geomorphons_zoom_dyfi_estuary.png
   :alt: The DEM and the geomorphons classes of the Dyfi estuary and Cors
         Fochno.
   :width: 100%

   The Dyfi estuary (white: at or below sea level) and the low ground south
   of it. The raised bog of Cors Fochno and the reclaimed land around it
   are flat; the drains, roads and embankments that cross it show as thin
   lines of valley and ridge. The hills north of the estuary and to the
   south-east are slopes cut by valleys, with ridges and spurs between them.

.. figure:: images/geomorphons_zoom_aberystwyth.png
   :alt: The DEM and the geomorphons classes of Aberystwyth.
   :width: 100%

   Aberystwyth, at the mouths of the Rheidol (centre) and the Ystwyth
   (south). The floor of the Rheidol valley is flat, with valley along the
   river channel; the hills north of the town and Pen Dinas, between the two
   rivers, are ridges and spurs with peaks on their tops, and footslopes
   mark where their sides meet the valley floors.

.. figure:: images/geomorphons_zoom_devils_bridge.png
   :alt: The DEM and the geomorphons classes of the Rheidol valley near
         Devil's Bridge.
   :width: 100%

   The Rheidol valley around Devil's Bridge. Valleys (blue) follow the
   river and its tributary streams, ridges (red) and spurs run along the
   hills between them, and the hillsides between the two are slopes, with
   hollows in the concave parts.

To regenerate the figures, run the command above and copy the PNGs from
``geomorphons_out`` to ``docs/elevation/images/``. They are kept in full
colour: reducing them to 256 colours merges the similar class colours
(e.g. spur and slope) and bands the colour bar.

Chaining in a tile graph
------------------------

:func:`~rsgispy.elevation.geomorphons.geomorphons_node` (the classes) and
:func:`~rsgispy.elevation.geomorphons.geomorphons_ternary_node` (the
ternary codes) are the tile-graph nodes of
:func:`~rsgispy.elevation.geomorphons.geomorphons`, which is built on
them, so they chain it with other operations in one pass, without
intermediate files (see :doc:`../guides/tile_graph`). They take a
single-band DEM node; ``no_data_val`` defaults to the no-data value of that
node (e.g. the DEM file's), and the pixel size is that of the DEM's
geotransform. The nodes have a halo radius of ``search`` and treat cells
outside the image as no data. The classes are ``uint8`` with no data 0;
pass ``classes=GEOMORPHON_CLASSES`` to the
:class:`~rsgispy.imageprocess.DiskSink` to store the class names and
colours, as :func:`~rsgispy.elevation.geomorphons.geomorphons` does.

For example, to smooth a noisy DEM before classifying it, and keep only the
ridges and valleys:

.. code-block:: python

   import rsgispy
   from rsgispy.elevation.geomorphons import GEOMORPHON_CLASSES, geomorphons_node
   from rsgispy.imagefilter.smooth import gaussian_smooth_filter_node
   from rsgispy.imageprocess import BandMathOp, DiskSink, RasterSource, TileGraph

   dem = RasterSource("dem.tif", bands=1)
   smooth = gaussian_smooth_filter_node(dem, 5, no_data_val=-9999)
   forms = geomorphons_node(smooth, search=30, skip=2, no_data_val=-9999)
   ridges_valleys = BandMathOp({"g": forms}, "(g == 3) || (g == 9) ? g : 0")
   TileGraph(
       [
           DiskSink(forms, "geomorphons.kea", gdalformat="KEA",
                    classes=GEOMORPHON_CLASSES),
           DiskSink(ridges_valleys, "ridges_valleys.kea", gdalformat="KEA",
                    datatype=rsgispy.TYPE_8UINT, nodata=0),
       ]
   ).run(n_jobs=4)

API
---

.. automodule:: rsgispy.elevation.geomorphons
   :members:
   :undoc-members:
   :show-inheritance:
