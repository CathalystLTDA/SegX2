"""Task E3: a wider network reports only the study area (or the rest separately)."""

from __future__ import annotations

import math

import geopandas as gpd
import networkx as nx
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import LineString, Point

from segx.config import FiguresConfig, NetworkConfig, NetworkExtentConfig, RoutingConfig
from segx.io.boundary import load_boundary
from segx.io.pois import pois_cache_key, pois_cache_path
from segx.io.writers import build_provenance
from segx.network.cache import cache_entry, cache_key, write_graph
from segx.orchestrator import run_pipeline
from tests.unit.test_orchestrator import _settings, _write_boundary, _write_demographics

# The test boundary spans lon -51.25..-51.15 (Porto Alegre). A street runs east
# from inside the city across its edge (-51.15) to a node 5 km out:
#   1 (-51.20) — 2 (-51.17) — 3 (-51.13, outside) — 4 (-51.10, outside)
NODES = {1: -51.20, 2: -51.17, 3: -51.13, 4: -51.10}
LAT = -30.00


def _graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph(crs="EPSG:4326")
    for node, lon in NODES.items():
        g.add_node(node, x=lon, y=LAT)
    for a, b in ((1, 2), (2, 3), (3, 4)):
        length = abs(NODES[a] - NODES[b]) * 96_500
        g.add_edge(a, b, length=length, geometry=LineString([(NODES[a], LAT), (NODES[b], LAT)]))
        g.add_edge(b, a, length=length, geometry=LineString([(NODES[b], LAT), (NODES[a], LAT)]))
    return g


def _run(tmp_path, report_outside: str | None, *, modes: tuple[str, ...] | None = None):
    """One OD flow from node 4 (outside) to node 1 (inside); ``None`` = boundary-only network."""
    extent = (
        NetworkExtentConfig()
        if report_outside is None
        else NetworkExtentConfig(mode="buffer", buffer_m=10_000, report_outside=report_outside)
    )
    base = _settings(tmp_path)
    settings = base.model_copy(
        update={
            "network": NetworkConfig(modes=["walk", "drive"], extent=extent, osm_snapshot_date="2026-01-01"),
            "routing": RoutingConfig(engine="networkx"),
            "figures": FiguresConfig(enabled=False),
        }
    )
    boundary_path, demo, od = tmp_path / "b.gpkg", tmp_path / "demo.gpkg", tmp_path / "od.csv"
    _write_boundary(boundary_path)
    _write_demographics(demo)
    flows = pd.DataFrame(
        {
            "origin_id": ["s1"],  # joins the demographics polygon: race a=40, b=60
            "dest_id": ["d"],
            "origin_lon": [NODES[4]],
            "origin_lat": [LAT],
            "dest_lon": [NODES[1]],
            "dest_lat": [LAT],
        }
    )
    if modes is not None:  # the same flow once per mode, those modes also reported apart
        flows = pd.concat([flows.assign(mode=mode) for mode in modes])
        settings = settings._with_overrides({"metrics.separate_modes": list(modes)})
    flows.to_csv(od, index=False)

    bbox = load_boundary(boundary_path, settings).network_bbox_wgs84
    for mode in ("walk", "drive"):
        entry = cache_entry(settings.cache_dir, cache_key(bbox, "2026-01-01", mode))
        write_graph(_graph(), entry, bbox=bbox, snapshot_date="2026-01-01", network_type=mode)
    poi_key = pois_cache_key(bbox, "2026-01-01", settings.poi.categories_for("nearest"))
    poi_path = pois_cache_path(settings.cache_dir, poi_key)
    poi_path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {"category": ["parks"], "osm_id": ["p1"], "geom_source": ["point"], "tags": ["{}"]},
        geometry=[Point(NODES[1], LAT)],
        crs="EPSG:4326",
    ).to_crs("EPSG:32722").to_parquet(poi_path)

    run = run_pipeline(
        settings, boundary_path=boundary_path, demographics_path=demo, od_pairs_path=od, output_dir=tmp_path / "out"
    )
    return settings, run


def _od_edges(table: pd.DataFrame) -> set[tuple[int, int]]:
    od = table[table["binding"] == "od"]
    return {(int(u), int(v)) for u, v in od[["u", "v"]].drop_duplicates().itertuples(index=False)}


def test_boundary_network_reports_every_routed_segment(tmp_path) -> None:
    settings, run = _run(tmp_path, None)
    assert run.aggregation.stats["study_area"] is None
    assert run.aggregation.region is None
    # without a wider network the flow from outside still routes on the edges it has
    assert (3, 4) in _od_edges(run.aggregation.edge_table)
    layer = pyogrio.list_layers(tmp_path / "out" / "segments.gpkg")[0][0]
    assert "in_study_area" not in pyogrio.read_dataframe(tmp_path / "out" / "segments.gpkg", layer=layer).columns


def test_drop_reports_only_segments_touching_the_study_area(tmp_path) -> None:
    settings, run = _run(tmp_path, "drop")
    agg = run.aggregation
    # 1–2 inside, 2–3 crosses the city limit (kept whole), 3–4 entirely outside
    assert _od_edges(agg.edge_table) == {(1, 2), (2, 3)}
    assert agg.region is None
    report = agg.stats["study_area"]
    assert report["report_outside"] == "drop"
    assert report["n_segments_outside"] >= 1 and report["mass_outside"] > 0
    # the ledger still covers the whole network area
    led = agg.ledger
    assert math.isclose(led.emitted, led.deposited + led.unreachable, rel_tol=1e-9)
    assert math.isclose(report["mass_inside"] + report["mass_outside"], agg.stats["edge_mass_total"], rel_tol=1e-9)
    # metrics are about the city only
    dv = agg.metrics["volume_weighted_social_diversity"]
    assert not ((dv["u"] == 3) & (dv["v"] == 4)).any()
    assert not (tmp_path / "out" / "segments_region.gpkg").exists()
    assert run.routing.stats["snapping"]["od_endpoints_over_tolerance"] == {"inside_study": 0, "outside_study": 0}
    prov = build_provenance(settings, crs=None, graphs=None, stats=agg.stats)
    assert prov["study_area"]["report_outside"] == "drop"
    assert prov["network_extent"]["mode"] == "buffer"
    assert prov["od_scope"]["scope"] == "touches_study"


def test_separate_writes_the_rest_to_segments_region(tmp_path) -> None:
    _, run = _run(tmp_path, "separate")
    agg = run.aggregation
    assert agg.region is not None
    assert _od_edges(agg.region.edge_table) == {(3, 4)}
    assert set(agg.region.metrics) == set(agg.metrics)
    # inside + region = everything that was deposited
    total = agg.edge_table["mass"].sum() + agg.region.edge_table["mass"].sum()
    assert total == pytest.approx(agg.stats["edge_mass_total"])

    out = tmp_path / "out"
    assert run.outputs.region_segments_path == out / "segments_region.gpkg"
    kinds = [a["kind"] for a in run.outputs.artifacts()]
    assert "segments_region" in kinds
    inside = pyogrio.read_dataframe(out / "segments.gpkg", layer=run.outputs.layers[0])
    region = pyogrio.read_dataframe(out / "segments_region.gpkg", layer=run.outputs.region_layers[0])
    assert inside["in_study_area"].all()
    assert not region["in_study_area"].any()


def test_pooled_and_separate_modes_are_cut_at_the_same_place(tmp_path) -> None:
    _, run = _run(tmp_path, "separate", modes=("walk", "drive"))
    agg = run.aggregation
    for mode in ("all", "walk", "drive"):
        inside, outside = (t[t["mode"] == mode] for t in (agg.edge_table, agg.region.edge_table))
        assert _od_edges(inside) == {(1, 2), (2, 3)}, mode
        assert _od_edges(outside) == {(3, 4)}, mode
    assert {"all_street", "walk_street", "drive_street"} == set(run.outputs.region_layers)
    # the audit counts each street once, however many versions of it are written
    report = agg.stats["study_area"]
    assert report["n_segments_outside"] == 1
    assert report["mass_inside"] + report["mass_outside"] == pytest.approx(agg.stats["edge_mass_total"])
