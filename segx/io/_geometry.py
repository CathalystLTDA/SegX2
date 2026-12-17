"""Small geometry helpers shared across IO and population builders (P2).

The one thing here is :func:`representative_points`: turn an arbitrary
(polygon or point) :class:`~geopandas.GeoSeries` into one representative
**point** per feature. It is used in two places that must agree:

* :mod:`segx.population.origins` — the polygon-centroid origin branch;
* :mod:`segx.io.od_pairs` — resolving an ID-reference OD endpoint
  (``hGEOID``/``wGEOID``) to the point of its census-block geometry.

Policy: use the **centroid** when it falls
inside its own geometry; otherwise fall back to the guaranteed-inside
``representative_point`` (Shapely's point-on-surface). Point inputs return
themselves. Keeping both call sites on this one function guarantees an OD origin
placed by ID lands on exactly the same coordinate as the centroid origin built
from the same polygon.
"""

from __future__ import annotations

import geopandas as gpd


def representative_points(geoms: gpd.GeoSeries) -> gpd.GeoSeries:
    """One representative interior point per geometry (centroid, else
    point-on-surface). Index and CRS are preserved."""
    centroids = geoms.centroid
    inside = centroids.within(geoms)
    on_surface = geoms.representative_point()
    chosen = [c if bool(ok) else r for c, r, ok in zip(centroids, on_surface, inside, strict=True)]
    return gpd.GeoSeries(chosen, index=geoms.index, crs=geoms.crs)


def valid_polygonal(geom):
    """*geom* made valid, keeping only its polygonal parts (a Polygon/MultiPolygon).

    Boundaries drawn by hand or exported between CRSs often carry a tiny
    self-intersection. GEOS operations mostly tolerate it, but a query that
    validates its polygon (OSMnx ``features_from_polygon``) refuses it, and a
    reprojection can bring back an invalidity a union had removed. Repairing
    with :func:`shapely.make_valid` keeps the area (a self-touching ring splits
    into its lobes); the lines and points a repair can leave are dropped.
    """
    import shapely
    from shapely.geometry import MultiPolygon, Polygon

    if geom is None or geom.is_empty or geom.is_valid:
        return geom
    fixed = shapely.make_valid(geom)
    if isinstance(fixed, (Polygon, MultiPolygon)):
        return fixed
    parts = [p for p in shapely.get_parts(fixed) if isinstance(p, (Polygon, MultiPolygon))]
    return shapely.union_all(parts) if parts else fixed


__all__ = ["representative_points", "valid_polygonal"]
