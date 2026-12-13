"""
The elevation subpackage provides modules for terrain and digital elevation
model (DEM) analysis using ``rasterio`` and ``numpy``:

* :mod:`rsgispy.elevation.terrain` — slope, aspect, and aspect classification
* :mod:`rsgispy.elevation.illumination` — hillshade, shadows, and ray angles
* :mod:`rsgispy.elevation.filtering` — DTM filtering, pit filling, and detrending
* :mod:`rsgispy.elevation.fusion` — FFT-based DEM data fusion
* :mod:`rsgispy.elevation.roughness` — surface roughness metrics
* :mod:`rsgispy.elevation.hydrology` — hydrological conditioning, flow routing,
  stream networks, watersheds, HAND, and terrain indices
* :mod:`rsgispy.elevation.geomorphons` — geomorphons landform classification
"""

from rsgispy.elevation import hydrology
from rsgispy.elevation.geomorphons import geomorphons, geomorphons_array

__all__ = [
    "geomorphons",
    "geomorphons_array",
    "hydrology",
]
