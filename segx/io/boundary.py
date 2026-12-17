"""Load the study-area boundary polygon (GeoJSON / GPKG / shapefile).

Dissolves the input features into one (multi)polygon, resolves the working CRS
(UTM zone of the boundary centroid unless ``crs.working_crs`` overrides), reprojects, and reports the WGS84 bounding
box (needed for OSM fetches and the cache key — ``network/cache.py``).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from segx.errors import EmptyInputError, InputFileNotFoundError, NetworkExtentError
from segx.io._crs import resolve_working_crs
from segx.io._geometry import valid_polygonal

log = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import Settings


@dataclass(frozen=True, slots=True)
class LoadedBoundary:
    """Resolved study-area boundary.

    ``geometry`` is one (multi)polygon in :attr:`crs` (the working CRS for the
    run). ``bbox_wgs84`` is kept because OSMnx/QuackOSM and the cache key both
    need a WGS84 bounding box.
    """

    geometry: BaseGeometry
    crs: str  # working CRS, e.g. "EPSG:32722"
    bbox_wgs84: tuple[float, float, float, float]  # (minx, miny, maxx, maxy)
    # Network area (Task E). ``None`` = same as the study area (mode "boundary");
    # read them through :attr:`network_geometry` / :attr:`network_bbox_wgs84`.
    extent_geometry: BaseGeometry | None = None
    extent_bbox_wgs84: tuple[float, float, float, float] | None = None
    extent_mode: str = "boundary"
    extent_buffer_m: float | None = None
    extent_polygon_digest: str | None = None

    @property
    def network_geometry(self) -> BaseGeometry:
        """Where the network is built and trips are routed (working CRS)."""
        return self.geometry if self.extent_geometry is None else self.extent_geometry

    @property
    def network_bbox_wgs84(self) -> tuple[float, float, float, float]:
        """WGS84 bbox of :attr:`network_geometry`: the OSM / POI / transit fetch box and cache key."""
        return self.bbox_wgs84 if self.extent_bbox_wgs84 is None else self.extent_bbox_wgs84

    @property
    def extended(self) -> bool:
        """``True`` when the network reaches beyond the study boundary."""
        return self.extent_geometry is not None

    def extent_info(self) -> dict[str, object]:
        """Provenance of the network area (invariant #7)."""
        return {
            "mode": self.extent_mode,
            "buffer_m": self.extent_buffer_m,
            "polygon_digest": self.extent_polygon_digest,
            "bbox_wgs84": [round(c, 6) for c in self.network_bbox_wgs84],
            "study_bbox_wgs84": [round(c, 6) for c in self.bbox_wgs84],
        }


def load_boundary(path: str | Path, settings: Settings) -> LoadedBoundary:
    """Read a boundary file, dissolve, and reproject to the working CRS."""
    path = Path(path)
    if not path.exists():
        raise InputFileNotFoundError(f"boundary file not found: {path}", details={"path": str(path)})

    raw = gpd.read_file(path)
    if raw.empty:
        raise EmptyInputError(f"boundary file contains no features: {path}", details={"path": str(path)})
    if raw.crs is None:
        # explicit assumption rather than silent guess — see _crs.reproject_to
        raw = raw.set_crs(settings.crs.geographic_crs)
    raw = _repaired(raw, path)

    wgs = raw.to_crs(settings.crs.geographic_crs)
    centroid = wgs.union_all().centroid
    working_crs = resolve_working_crs((centroid.x, centroid.y), settings)

    projected = raw.to_crs(working_crs)
    geometry = valid_polygonal(projected.union_all())
    minx, miny, maxx, maxy = wgs.total_bounds
    study = LoadedBoundary(
        geometry=geometry,
        crs=working_crs,
        bbox_wgs84=(float(minx), float(miny), float(maxx), float(maxy)),
    )
    return with_network_extent(study, settings)


def _repaired(raw: gpd.GeoDataFrame, path: Path) -> gpd.GeoDataFrame:
    """*raw* with invalid polygons repaired (see :func:`valid_polygonal`), saying so in the log."""
    invalid = ~raw.geometry.is_valid
    if not invalid.any():
        return raw
    log.warning(
        "%s: %d invalid polygon(s) (e.g. a self-intersection) repaired before use",
        path.name,
        int(invalid.sum()),
    )
    out = raw.copy()
    out.loc[invalid, out.geometry.name] = out.geometry[invalid].map(valid_polygonal)
    return out


def _bbox_wgs84_of(geometry: BaseGeometry, crs: str, settings: Settings) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = gpd.GeoSeries([geometry], crs=crs).to_crs(settings.crs.geographic_crs).total_bounds
    return (float(minx), float(miny), float(maxx), float(maxy))


#: Slack, in metres, when checking that an extent polygon contains the study
#: area: a metropolitan limit drawn from the same municipal map shares the
#: city's edge, and the two digitisations rarely match to the centimetre.
CONTAINMENT_TOLERANCE_M = 50.0


def with_network_extent(boundary: LoadedBoundary, settings: Settings) -> LoadedBoundary:
    """Attach the network area that ``settings.network.extent`` asks for to *boundary*."""
    extent = settings.network.extent
    if extent.mode == "boundary":
        return boundary
    if extent.mode == "buffer":
        grown = boundary.geometry.buffer(extent.buffer_m)
        return LoadedBoundary(
            geometry=boundary.geometry,
            crs=boundary.crs,
            bbox_wgs84=boundary.bbox_wgs84,
            extent_geometry=grown,
            extent_bbox_wgs84=_bbox_wgs84_of(grown, boundary.crs, settings),
            extent_mode="buffer",
            extent_buffer_m=float(extent.buffer_m),
        )
    # polygon
    if not extent.polygon_path:
        raise NetworkExtentError(
            "network.extent.mode is 'polygon' but network.extent.polygon_path is empty.",
            details={"mode": "polygon"},
        )
    path = Path(extent.polygon_path)
    if not path.exists():
        raise NetworkExtentError(f"network extent polygon not found: {path}", details={"path": str(path)})
    raw = gpd.read_file(path)
    if raw.empty:
        raise NetworkExtentError(f"network extent polygon has no features: {path}", details={"path": str(path)})
    if raw.crs is None:
        raw = raw.set_crs(settings.crs.geographic_crs)
    raw = _repaired(raw, path)
    polygon = valid_polygonal(raw.to_crs(boundary.crs).union_all())
    if polygon.is_empty or polygon.area <= 0:
        raise NetworkExtentError(f"network extent polygon has no area: {path}", details={"path": str(path)})
    outside = boundary.geometry.difference(polygon.buffer(CONTAINMENT_TOLERANCE_M))
    if not outside.is_empty and outside.area > 0:
        share = outside.area / boundary.geometry.area if boundary.geometry.area else 1.0
        raise NetworkExtentError(
            f"the network extent polygon {path.name} leaves {share:.1%} of the study area outside; "
            "it must contain the whole study boundary.",
            details={"path": str(path), "outside_share": round(float(share), 4)},
        )
    # The network area always includes the study area itself (the polygon may
    # stop a few metres short of the city edge, within the tolerance above).
    network = polygon.union(boundary.geometry)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return LoadedBoundary(
        geometry=boundary.geometry,
        crs=boundary.crs,
        bbox_wgs84=boundary.bbox_wgs84,
        extent_geometry=network,
        extent_bbox_wgs84=_bbox_wgs84_of(network, boundary.crs, settings),
        extent_mode="polygon",
        extent_polygon_digest=digest,
    )


__all__ = ["CONTAINMENT_TOLERANCE_M", "LoadedBoundary", "load_boundary", "with_network_extent"]
