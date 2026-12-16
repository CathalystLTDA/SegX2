"""Task E1: the network area (``network.extent``) separate from the study area."""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import Point, box

from segx.config import Settings
from segx.errors import NetworkExtentError
from segx.io.boundary import LoadedBoundary, load_boundary, with_network_extent
from segx.io.gtfs import clip_patterns_to_boundary
from segx.network import builder
from segx.network.cache import cache_key

# A 2 km x 2 km square in Porto Alegre (UTM 22S).
STUDY = box(478_000, 6_668_000, 480_000, 6_670_000)
CRS = "EPSG:32722"


def _write(tmp_path, geom, name: str, crs: str = CRS):
    path = tmp_path / name
    gpd.GeoDataFrame(geometry=[geom], crs=crs).to_file(path, driver="GPKG")
    return path


def _settings(**extent) -> Settings:
    return Settings.model_validate({"network": {"extent": extent}}) if extent else Settings()


def test_boundary_mode_is_unchanged(tmp_path) -> None:
    b = load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings())
    assert not b.extended
    assert b.network_geometry is b.geometry
    assert b.network_bbox_wgs84 == b.bbox_wgs84
    assert b.extent_info()["mode"] == "boundary"


def test_buffer_grows_the_network_area_not_the_study_area(tmp_path) -> None:
    b = load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings(mode="buffer", buffer_m=5_000))
    assert b.extended
    assert b.geometry.equals(STUDY)
    assert b.network_geometry.contains(STUDY)
    # 5 km each side: about 12 km across instead of 2 km
    minx, miny, maxx, maxy = b.network_geometry.bounds
    assert maxx - minx == pytest.approx(12_000, rel=1e-3)
    sminx, sminy, smaxx, smaxy = b.bbox_wgs84
    nminx, nminy, nmaxx, nmaxy = b.network_bbox_wgs84
    assert nminx < sminx and nminy < sminy and nmaxx > smaxx and nmaxy > smaxy
    # ~5 km of latitude is ~0.045 degrees
    assert sminy - nminy == pytest.approx(0.045, abs=0.003)
    info = b.extent_info()
    assert info["mode"] == "buffer" and info["buffer_m"] == 5_000


def test_buffer_must_be_positive() -> None:
    with pytest.raises(ValueError):
        _settings(mode="buffer", buffer_m=0)


def test_polygon_containing_the_study_area(tmp_path) -> None:
    region = box(470_000, 6_660_000, 490_000, 6_680_000)
    poly = _write(tmp_path, region, "rmpa.gpkg")
    b = load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings(mode="polygon", polygon_path=str(poly)))
    assert b.extended
    assert b.network_geometry.contains(STUDY)
    assert b.extent_mode == "polygon"
    assert b.extent_polygon_digest and len(b.extent_polygon_digest) == 16


def test_polygon_in_another_crs_is_reprojected(tmp_path) -> None:
    region_wgs = gpd.GeoSeries([box(470_000, 6_660_000, 490_000, 6_680_000)], crs=CRS).to_crs("EPSG:4326").iloc[0]
    poly = _write(tmp_path, region_wgs, "rmpa.gpkg", crs="EPSG:4326")
    b = load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings(mode="polygon", polygon_path=str(poly)))
    assert b.network_geometry.contains(STUDY.buffer(-1))


def test_polygon_sharing_the_city_edge_within_tolerance_is_accepted(tmp_path) -> None:
    # stops 10 m short of the study area's east edge
    region = box(470_000, 6_660_000, 479_990, 6_680_000)
    poly = _write(tmp_path, region, "rmpa.gpkg")
    b = load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings(mode="polygon", polygon_path=str(poly)))
    assert b.network_geometry.covers(STUDY)


def test_polygon_not_containing_the_study_area_errors(tmp_path) -> None:
    region = box(479_000, 6_660_000, 490_000, 6_680_000)  # misses the west half
    poly = _write(tmp_path, region, "half.gpkg")
    with pytest.raises(NetworkExtentError) as exc:
        load_boundary(_write(tmp_path, STUDY, "b.gpkg"), _settings(mode="polygon", polygon_path=str(poly)))
    assert exc.value.code == "input.network_extent"
    assert exc.value.details["outside_share"] == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("path", [None, "does-not-exist.gpkg"])
def test_polygon_mode_without_a_file_errors(tmp_path, path) -> None:
    study = LoadedBoundary(geometry=STUDY, crs=CRS, bbox_wgs84=(-51.3, -30.1, -51.2, -30.0))
    settings = _settings(mode="polygon", polygon_path=None if path is None else str(tmp_path / path))
    with pytest.raises(NetworkExtentError):
        with_network_extent(study, settings)


def test_graph_fetch_and_cache_key_use_the_network_bbox(tmp_path, monkeypatch) -> None:
    seen: list[tuple[float, float, float, float]] = []

    def fake_fetch(bbox, mode, settings, cancel=None):
        seen.append(bbox)
        g = nx.MultiDiGraph(crs="EPSG:4326")
        g.add_node(1, x=-51.2, y=-30.0)
        g.add_node(2, x=-51.199, y=-30.0)
        g.add_edge(1, 2, length=96.0, highway="residential")
        g.add_edge(2, 1, length=96.0, highway="residential")
        return g

    monkeypatch.setattr(builder, "fetch_raw_graph", fake_fetch)
    boundary_file = _write(tmp_path, STUDY, "b.gpkg")
    plain = load_boundary(boundary_file, _settings())
    grown = load_boundary(boundary_file, _settings(mode="buffer", buffer_m=5_000))
    settings = Settings.model_validate({"network": {"osm_snapshot_date": "2026-01-01"}})
    builder.load_or_fetch_graph(plain, "walk", settings, tmp_path / "cache")
    builder.load_or_fetch_graph(grown, "walk", settings, tmp_path / "cache")
    assert seen == [plain.bbox_wgs84, grown.network_bbox_wgs84]
    # boundary mode keys exactly as before Task E; the buffer gets its own entry
    assert cache_key(plain.network_bbox_wgs84, "2026-01-01", "walk") == cache_key(
        plain.bbox_wgs84, "2026-01-01", "walk"
    )
    assert cache_key(grown.network_bbox_wgs84, "2026-01-01", "walk") != cache_key(
        plain.bbox_wgs84, "2026-01-01", "walk"
    )


def test_gtfs_clip_keeps_stops_in_the_network_area() -> None:
    stops = gpd.GeoDataFrame(
        {"stop_id": ["in", "ring", "far"], "stop_name": ["a", "b", "c"]},
        geometry=[Point(479_000, 6_669_000), Point(483_000, 6_669_000), Point(499_000, 6_669_000)],
        crs=CRS,
    )
    patterns = pd.DataFrame(
        {
            "pattern_id": ["p"],
            "route_id": ["r"],
            "direction_id": [0],
            "route_type": [3],
            "route_name": ["R"],
            "headway_min": [10.0],
            "n_trips": [6.0],
        }
    )
    pattern_stops = pd.DataFrame(
        {"pattern_id": ["p"] * 3, "seq": [0, 1, 2], "stop_id": ["in", "ring", "far"], "travel_time_min": [0, 4, 20]}
    )
    _, _, study_ps = clip_patterns_to_boundary(stops, patterns, pattern_stops, STUDY)
    _, _, net_ps = clip_patterns_to_boundary(stops, patterns, pattern_stops, STUDY.buffer(5_000))
    assert len(study_ps) == 0  # one stop inside the city carries no ride
    assert set(net_ps["stop_id"]) == {"in", "ring"}
