"""
Shared boundaries and adjacency of planning units.
"""

from dataclasses import dataclass
from typing import Any, Optional
import warnings

import numpy as np
import pandas as pd
import shapely

import rsgispy
from rsgispy.vectorprocess import VectorInput, read_vec_gdf


@dataclass(frozen=True)
class BoundaryData:
    """
    Boundary lengths of the planning units, in the units of the CRS.

    :param perimeter: Total perimeter of each unit.
    :param exposed: Length of each unit's perimeter not shared with another
                    unit.
    :param id1: Position of the first unit of each neighbouring pair.
    :param id2: Position of the second unit (always above ``id1``).
    :param length: Length of the edge each pair shares.
    """

    perimeter: np.ndarray
    exposed: np.ndarray
    id1: np.ndarray
    id2: np.ndarray
    length: np.ndarray


def calc_boundary_data(gdf: Any) -> BoundaryData:
    """
    Calculate the perimeter, exposed edge and shared edges of polygons.

    :param gdf: GeoDataFrame of planning units in a projected CRS.
    :return: :class:`BoundaryData`.
    """
    if gdf.crs is not None and gdf.crs.is_geographic:
        raise rsgispy.RSGISPyException(
            "Boundary lengths need a projected CRS, but the planning units are in "
            f"a geographic CRS ({gdf.crs.to_string()}). Reproject the layer with "
            "rsgispy.vector.io.reproj_vec_lyr."
        )
    geoms = np.asarray(gdf.geometry.array)
    if np.any(shapely.is_missing(geoms) | shapely.is_empty(geoms)):
        raise rsgispy.RSGISPyException(
            "Some planning units have no geometry, so boundaries cannot be calculated."
        )
    if not np.all(np.isin(shapely.get_type_id(geoms), (3, 6))):
        raise rsgispy.RSGISPyException(
            "Boundary lengths need polygon planning units."
        )
    n_units = geoms.shape[0]
    perimeter = shapely.length(geoms)

    # Neighbouring edges rarely match to the last digit (e.g. hexagon grids),
    # so the edges are compared on a very fine grid relative to the unit size.
    grid_size = 1e-6 * float(np.sqrt(np.median(shapely.area(geoms))))
    left, right = shapely.STRtree(geoms).query(
        geoms, predicate="dwithin", distance=grid_size
    )
    keep = left < right
    left, right = left[keep], right[keep]
    bounds = shapely.boundary(geoms)
    length = shapely.length(
        shapely.intersection(bounds[left], bounds[right], grid_size=grid_size)
    )
    keep = length > 10 * grid_size
    left, right, length = left[keep], right[keep], length[keep]
    order = np.lexsort((right, left))
    left, right, length = left[order], right[order], length[order]

    shared = np.bincount(left, weights=length, minlength=n_units) + np.bincount(
        right, weights=length, minlength=n_units
    )
    exposed = perimeter - shared
    if np.any(exposed < -1e-3 * perimeter):
        warnings.warn(
            f"{int(np.sum(exposed < -1e-3 * perimeter))} planning units share more "
            "edge than their perimeter, so some units overlap or are duplicated. "
            "Boundary lengths will be wrong.",
            UserWarning,
            stacklevel=2,
        )
    exposed = np.where(exposed < 1e-5 * perimeter, 0.0, exposed)
    return BoundaryData(
        perimeter=perimeter,
        exposed=exposed,
        id1=left.astype(np.int64),
        id2=right.astype(np.int64),
        length=length,
    )


def calc_shared_boundaries(
    vec_file: VectorInput,
    vec_lyr: Optional[str] = None,
    *,
    pu_id_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Calculate the length of the edge shared by each pair of neighbouring
    polygons. Polygons that only touch at a point are not neighbours.

    Each pair is listed once. A row with ``id1`` equal to ``id2`` gives the
    length of that polygon's edge with no neighbour (its exposed edge).

    :param vec_file: Input vector file path or :class:`geopandas.GeoDataFrame`
                     of polygons, in a projected CRS.
    :param vec_lyr: Optional layer name.
    :param pu_id_col: Optional column of identifiers (Default = row position).
    :return: DataFrame with the columns ``id1``, ``id2`` and ``boundary``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        bound_df = prioritisation.calc_shared_boundaries("pus.gpkg", "pus")
    """
    gdf = read_vec_gdf(vec_file, vec_lyr)
    bound = calc_boundary_data(gdf)
    if pu_id_col is None:
        ids = np.arange(len(gdf))
    else:
        if pu_id_col not in gdf.columns:
            raise rsgispy.RSGISPyException(f"There is no column '{pu_id_col}'.")
        ids = gdf[pu_id_col].to_numpy()
    edge = np.nonzero(bound.exposed > 0)[0]
    return pd.DataFrame(
        {
            "id1": np.concatenate([ids[bound.id1], ids[edge]]),
            "id2": np.concatenate([ids[bound.id2], ids[edge]]),
            "boundary": np.concatenate([bound.length, bound.exposed[edge]]),
        }
    )
