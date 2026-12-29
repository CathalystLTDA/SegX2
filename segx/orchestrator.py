"""Pipeline orchestration: ingest → network → choose origin source → route
(three strategies) → aggregate → metrics → export.

P1 wires the **ingest** stages end-to-end: the boundary loader resolves the
working CRS, demographics and OD pairs reproject into it, per-mode street
graphs are built (live OSMnx + GeoParquet cache), POIs are extracted (cached
GeoParquet), and origins / POIs / OD endpoints are snapped to their mode
graph with an audit trail. P2–P7 add origins, routing, aggregation and the
metric plugins; P8 adds the ``write_outputs`` stage (:func:`write`), so
:func:`run_pipeline` now runs end to end and returns a :class:`RunResult`.

The orchestrator deliberately keeps the per-stage functions importable on
their own so the integration tests can stitch a custom subset together
(e.g. unit-level "ingest with cached OSM only"). The CLI's ``segx run``
calls :func:`run_pipeline`.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd

from segx.aggregation.edge_accumulator import EdgeAccumulator
from segx.aggregation.mode_audit import cross_mode_stats, warn_on_empty_joins
from segx.aggregation.mode_pool import (
    POOLED_MODE,
    common_segments,
    modes_by_partition,
    pool_modes,
    pool_path_modes,
    separate_mode_rows,
)
from segx.aggregation.path_accumulator import PathAccumulator
from segx.data.mode_shares import ResolvedModeShare, resolve_mode_share
from segx.errors import ModeNotAvailableError, SegXError
from segx.io.boundary import LoadedBoundary, load_boundary
from segx.io.demographics import LoadedDemographics, class_columns_for, load_demographics
from segx.io.od_pairs import LoadedODPairs, load_od_pairs, od_has_mode_column
from segx.io.pois import LoadedPOIs, load_pois
from segx.io.writers import WrittenOutputs, write_outputs
from segx.metrics.registry import available_metrics, get_metric
from segx.network.builder import load_or_fetch_graph
from segx.network.registry import GraphRegistry, with_anchor_graphs
from segx.network.snapping import snap_points
from segx.network.transit import street_nodes
from segx.population.attributes import attach_attributes
from segx.population.origins import build_origins
from segx.progress import report
from segx.routing.inputs import RoutableODPair, RoutableOrigin, RoutablePOI
from segx.routing.nearest_poi import nearest_poi_trajectories
from segx.routing.od_router import od_pair_trajectories
from segx.routing.poi_catchment import catchment_trajectories
from segx.validation.invariants import check_weight_conservation

if TYPE_CHECKING:  # pragma: no cover
    from segx.aggregation.edge_accumulator import DemoVector
    from segx.config import Settings
    from segx.figures import RenderedFigures
    from segx.progress import CancelCheck, ProgressCallback
    from segx.routing.engine import RoutingEngine
    from segx.routing.trajectories import Trajectory
    from segx.validation.invariants import WeightLedger

# Importing the metrics package registers every metric plugin (invariant #5):
# the per-segment measures, the per-group ones and the P7.3
# ``path_fragmentation``. The orchestrator resolves them by name from the
# registry — never hardcoding a formula.
import segx.metrics  # noqa: E402,F401  (import for registration side-effect)

#: OD ``mode`` values normalise to the network's per-mode graph keys.
_OD_MODE_ALIAS: dict[str, str] = {
    "car": "drive",
    "driving": "drive",
    "auto": "drive",
    "foot": "walk",
    "walking": "walk",
    # P7: an OD file whose `mode` column says `bus` routes on the merged transit
    # graph with no code change — the alias table already existed for `car`.
    "bus": "transit",
    "metro": "transit",
    "subway": "transit",
    "rail": "transit",
    "train": "transit",
    "tram": "transit",
    "pt": "transit",
    "public_transport": "transit",
    "transporte_publico": "transit",
    "onibus": "transit",
}

#: Ordered pipeline stages, for documentation and progress reporting.
PIPELINE_STAGES: tuple[str, ...] = (
    "load_boundary",  # io.boundary            (P1)
    "load_demographics",  # io.demographics    (P1)
    "build_networks",  # network.builder + network.cache  (P1)
    "load_pois",  # io.pois                    (P1, item 2.3)
    "load_od_pairs",  # io.od_pairs (optional) (P1)
    "analyse_od_spread",  # analysis.od_spread: destinations per class, pre-routing  (P7.5)
    "build_origins",  # population.origins: OD origins, else polygon centroids  (P2)
    "attach_attributes",  # population.attributes  (P2)
    "snap_to_network",  # network.snapping     (P1 module; consumed in P3)
    "route_nearest",  # routing.nearest_poi    (P3, binding A)
    "route_catchment",  # routing.poi_catchment  (P3, binding B)
    "route_od_pairs",  # routing.od_router      (P3, binding C; skipped if no OD pairs)
    "expand_transit_rides",  # network.transit: splice surface rides onto streets, drop access edges (P7)
    "resolve_street_space",  # network.street_space: one corridor id shared across modes (P7.2)
    "aggregate_edges",  # aggregation.edge_accumulator  (P4)
    "compute_metrics",  # metrics.registry: entropy (P4) + segregation metrics (P5)
    "check_invariants",  # validation.invariants  (P4)
    "write_outputs",  # io.writers: segments.gpkg + metrics.xlsx  (P8)
    "render_figures",  # figures: maps/, segments/, charts/, tables/  (skipped if figures.enabled is off)
)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Everything the P1 ingest phase produces.

    Carries the resolved working CRS (via ``boundary.crs``) and the loaded
    artifacts; downstream phases (origins, routing) consume this object as
    their starting point.
    """

    boundary: LoadedBoundary
    demographics: LoadedDemographics
    graphs: GraphRegistry
    pois: LoadedPOIs
    od_pairs: LoadedODPairs | None
    #: graphs loaded only to anchor the street axis (``collapse_to_axis`` in a run
    #: without ``drive``) — never routed, never a ``network_modes`` entry
    anchor_graphs: GraphRegistry | None = None

    @property
    def geometry_graphs(self) -> GraphRegistry:
        """The routed graphs plus any anchor-only graph — where segment geometry lives.

        A pedestrian segment collapsed onto the street axis is keyed by a ``drive``
        edge, so its line must be looked up there even when ``drive`` was not routed.
        """
        return with_anchor_graphs(self.graphs, self.anchor_graphs)


def _geometry_graphs(state) -> GraphRegistry:
    """:attr:`IngestResult.geometry_graphs`, tolerating a bare stand-in state."""
    return with_anchor_graphs(state.graphs, getattr(state, "anchor_graphs", None))


def _needs_axis_anchor(settings: Settings) -> bool:
    """``collapse_to_axis`` asked for, a street mode routed, and no roadway graph to anchor it."""
    cfg = settings.network.street_space
    modes = settings.network.modes
    street_mode = any(m in modes for m in ("walk", "transit"))
    return cfg.enabled and cfg.collapse_to_axis and "drive" not in modes and street_mode


def _resolve_od_mode_share(
    od_pairs_path: str | Path,
    settings: Settings,
    boundary: LoadedBoundary,
    demographics: LoadedDemographics,
) -> ResolvedModeShare | None:
    """The default mode split an OD file without a mode column will use, or ``None``.

    ``None`` when the split is off or the file has its own mode column. Resolved
    against the study area: ``auto`` needs the boundary's centroid (WGS84), a
    Brazilian band the population — the config's, else the demographics layer's
    total when that layer carries one (``attribute_source == "demographics"``).
    Raises :class:`~segx.errors.ModeNotAvailableError` when a mode with a
    non-zero share has no graph in ``network.modes``.
    """
    cfg = settings.od_columns.default_mode_split
    if not cfg.enabled or od_has_mode_column(od_pairs_path, settings.od_columns):
        return None
    centroid = gpd.GeoSeries([boundary.geometry.centroid], crs=boundary.crs).to_crs(settings.crs.geographic_crs).iloc[0]
    population = None
    if settings.demographics.attribute_source == "demographics":
        population = float(demographics.gdf["pop"].sum())
    resolved = resolve_mode_share(cfg, centroid_wgs84=(centroid.x, centroid.y), population=population)
    needed = sorted(m for m, s in resolved.shares.items() if s > 0)
    missing = [m for m in needed if m not in settings.network.modes]
    if missing:
        raise ModeNotAvailableError(
            f"the default mode split ({resolved.od_mode_source}) sends flows on {needed}, but network.modes "
            f"is {list(settings.network.modes)}. Add {missing} to network.modes"
            + (" and set transit.enabled=true" if "transit" in missing else "")
            + ", or give explicit shares without them.",
            details={"needed": needed, "missing": missing, "network_modes": list(settings.network.modes)},
        )
    return resolved


def ingest(
    settings: Settings,
    *,
    boundary_path: str | Path,
    demographics_path: str | Path,
    od_pairs_path: str | Path | None = None,
    cache_dir: Path | None = None,
    poi_fetcher: str = "auto",
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> IngestResult:
    """Run the five P1 ingest stages and return the consolidated state.

    Stages are run in the documented order so that the working CRS is fixed
    by the boundary load *before* anything else touches geometry. ``progress``
    and ``cancel`` are optional (see :mod:`segx.progress`): each stage announces
    itself and honours a cancellation request before starting work, so the
    embedding app can show progress and stop mid-run.
    """
    # Stages actually run by P1 ingest, in order (a subset of PIPELINE_STAGES).
    stages = ["load_boundary", "load_demographics", "build_networks", "load_pois"]
    if od_pairs_path is not None:
        stages.append("load_od_pairs")
    total = len(stages)

    def _stage(name: str, message: str = "") -> None:
        report(progress, cancel, stage=name, index=stages.index(name), total=total, message=message)

    _stage("load_boundary", str(boundary_path))
    boundary = load_boundary(boundary_path, settings)

    _stage("load_demographics", str(demographics_path))
    demographics = load_demographics(demographics_path, settings, working_crs=boundary.crs)

    # Resolved before any graph is fetched: a split that needs a graph the run
    # does not build must fail now, not after minutes of OSM download.
    mode_share = (
        _resolve_od_mode_share(od_pairs_path, settings, boundary, demographics) if od_pairs_path is not None else None
    )

    _stage("build_networks", f"modes={settings.network.modes}")
    graphs = GraphRegistry()
    for mode in settings.network.modes:
        graphs.register(mode, load_or_fetch_graph(boundary, mode, settings, cache_dir, cancel=cancel))
    anchor_graphs: GraphRegistry | None = None
    if _needs_axis_anchor(settings):
        # The street axis is the roadway centreline, so a walk-only run still needs
        # the drive graph — as geometry only. A failure here downgrades the run to
        # per-sidewalk segments with a warning; it must not fail the run.
        try:
            anchor = load_or_fetch_graph(boundary, "drive", settings, cache_dir, cancel=cancel)
        except SegXError as exc:
            warnings.warn(
                f"collapse_to_axis: could not load the drive graph that anchors the street axis ({exc}); "
                "the pedestrian network is measured per sidewalk in this run.",
                UserWarning,
                stacklevel=2,
            )
        else:
            anchor_graphs = GraphRegistry()
            anchor_graphs.register("drive", anchor)

    _stage("load_pois", f"fetcher={poi_fetcher}")
    pois = load_pois(boundary, settings, cache_dir=cache_dir, fetcher=poi_fetcher, cancel=cancel)

    od_pairs: LoadedODPairs | None = None
    if od_pairs_path is not None:
        _stage("load_od_pairs", str(od_pairs_path))
        od_pairs = load_od_pairs(
            od_pairs_path,
            settings,
            working_crs=boundary.crs,
            demographics=demographics,
            mode_share=mode_share,
            boundary=boundary,
        )

    return IngestResult(
        boundary=boundary,
        demographics=demographics,
        graphs=graphs,
        pois=pois,
        od_pairs=od_pairs,
        anchor_graphs=anchor_graphs,
    )


def analyse_od(
    state: IngestResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
):
    """Run the P7.5 OD destination-spread analysis, or return ``None``.

    Returns ``None`` — never raises — when the run has no OD pairs, when the
    analysis is switched off, or when the OD file carries no per-class columns
    (the usual case: the class vector lives on the demographics file, where every
    flow out of an origin would carry the same composition and the measure would
    be a tautology). A *diagnostic of the input table* must not be able to fail an
    otherwise valid pipeline run; the reason is reported through ``progress``
    instead, and :func:`segx.analysis.od_spread.analyse_od_spread` raises for the
    caller who asked for the analysis by name (``segx od-report``).
    """
    from segx.analysis.od_spread import ODSpreadResult, analyse_od_spread, od_spread_unavailable_reason

    reason = od_spread_unavailable_reason(state.od_pairs, settings)
    report(progress, cancel, stage="analyse_od_spread", index=0, total=1, message=reason or "od destination spread")
    if reason is not None:
        return None
    assert state.od_pairs is not None  # od_spread_unavailable_reason already checked
    result: ODSpreadResult = analyse_od_spread(state.od_pairs, settings)
    return result


@dataclass(frozen=True, slots=True)
class PopulationResult:
    """The P2 output: the attributed origin set ready for routing.

    ``origins`` columns: ``origin_id`` (str), ``geometry`` (working CRS),
    ``weight`` (float), ``demo_vector`` (per-class mass), ``demo_resolved``
    (bool) and ``demo_reason`` (str | None). See :mod:`segx.population`.
    """

    origins: gpd.GeoDataFrame


def build_population(
    state: IngestResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> PopulationResult:
    """Run the two P2 stages: choose the origin source, then attach attributes."""
    stages = ["build_origins", "attach_attributes"]
    total = len(stages)

    def _stage(name: str, message: str = "") -> None:
        report(progress, cancel, stage=name, index=stages.index(name), total=total, message=message)

    _stage("build_origins", "od_origins" if state.od_pairs is not None else f"{state.demographics.kind}_centroids")
    origins = build_origins(state.demographics, state.od_pairs, settings)

    _stage("attach_attributes", f"source={settings.demographics.attribute_source}")
    origins = attach_attributes(origins, state.demographics, state.od_pairs, settings)

    return PopulationResult(origins=origins)


def _make_engine(graphs: GraphRegistry, settings: Settings) -> RoutingEngine:
    """Construct the configured routing engine over the registered mode graphs.

    Engines are imported lazily so a ``networkx``-only run need not import
    pandana (and vice versa). Default is pandana (``settings.routing.engine``).
    """
    graphs_by_mode = {mode: graphs.get(mode) for mode in settings.network.modes}
    if settings.routing.engine == "networkx":
        from segx.routing.networkx_engine import NetworkXEngine

        return NetworkXEngine(graphs_by_mode, settings)
    from segx.routing.pandana_engine import PandanaEngine

    return PandanaEngine(graphs_by_mode, settings)


def _routable_origins(
    origins: gpd.GeoDataFrame, graph, settings: Settings, *, working_crs: str
) -> tuple[list[RoutableOrigin], int]:
    """Snap origins to *graph* and return the node-level records + over-tolerance count."""
    snapped = snap_points(
        origins[["origin_id", "weight", "geometry"]],
        graph,
        settings,
        working_crs=working_crs,
        node_subset=street_nodes(graph),
    )
    out = [
        RoutableOrigin(str(row.origin_id), int(row.node_id), float(row.weight))
        for row in snapped.gdf.itertuples(index=False)
    ]
    return out, snapped.n_over_tolerance


def _routable_pois(
    pois: gpd.GeoDataFrame, graph, settings: Settings, *, working_crs: str
) -> tuple[dict[str, list[RoutablePOI]], int]:
    """Snap POIs to *graph* and group them by category."""
    snapped = snap_points(
        pois[["category", "osm_id", "geometry"]],
        graph,
        settings,
        working_crs=working_crs,
        node_subset=street_nodes(graph),
    )
    by_category: dict[str, list[RoutablePOI]] = {}
    for idx, row in snapped.gdf.iterrows():
        category = str(row["category"])
        poi_id = row["osm_id"] if row.get("osm_id") is not None else f"{category}_{idx}"
        by_category.setdefault(category, []).append(RoutablePOI(str(poi_id), int(row["node_id"])))
    return by_category, snapped.n_over_tolerance


def _routable_od_pairs(
    od_pairs: gpd.GeoDataFrame,
    graphs: GraphRegistry,
    settings: Settings,
    *,
    working_crs: str,
    audit: dict[str, int] | None = None,
) -> list[RoutableODPair]:
    """Snap each OD endpoint to *its pair's* mode graph; one record per pair.

    OD ``mode`` values are normalised to the network's graph keys (e.g. ``car`` →
    ``drive``) via :data:`_OD_MODE_ALIAS`; an unknown/unregistered mode raises a
    typed :class:`~segx.errors.ModeNotRegisteredError` via ``GraphRegistry.get``.

    *audit*, when given, is filled with the endpoints snapped farther than
    ``snap_tolerance_m``, split by whether the endpoint is in the study area
    (Task E2; rows without ``*_in_study`` flags count as inside).
    """
    out: list[RoutableODPair] = []
    if audit is not None:
        audit.update({"inside_study": 0, "outside_study": 0})
    od = od_pairs.copy()
    od["_graph_mode"] = od["mode"].astype(str).map(lambda m: _OD_MODE_ALIAS.get(m, m))
    for graph_mode, sub in od.groupby("_graph_mode"):
        graph = graphs.get(str(graph_mode))
        origins_gdf = sub.set_geometry("geometry")[["geometry"]]
        dests_gdf = gpd.GeoDataFrame(geometry=sub["dest_geom"].to_numpy(), crs=working_crs)
        subset = street_nodes(graph)
        o = snap_points(origins_gdf, graph, settings, working_crs=working_crs, node_subset=subset)
        d = snap_points(dests_gdf, graph, settings, working_crs=working_crs, node_subset=subset)
        o_nodes, d_nodes = o.gdf["node_id"].to_numpy(), d.gdf["node_id"].to_numpy()
        if audit is not None:
            for flag_col, snapped in (("origin_in_study", o), ("dest_in_study", d)):
                over = snapped.gdf["over_tolerance"].to_numpy(dtype=bool)
                inside = (
                    sub[flag_col].to_numpy(dtype=bool) if flag_col in sub.columns else np.ones(len(sub), dtype=bool)
                )
                audit["inside_study"] += int((over & inside).sum())
                audit["outside_study"] += int((over & ~inside).sum())
        for (idx, row), onode, dnode in zip(sub.iterrows(), o_nodes, d_nodes, strict=True):
            out.append(
                RoutableODPair(
                    origin_id=str(row["origin_id"]),
                    origin_node=int(onode),
                    dest_id=f"od{idx}",
                    dest_node=int(dnode),
                    mode=str(graph_mode),
                    category=str(row["category"]),
                    weight=float(row["weight"]),
                )
            )
    return out


@dataclass(frozen=True, slots=True)
class RoutingResult:
    """The P3 output: the unified trajectory stream plus reachability stats.

    ``trajectories`` is the chained nearest + catchment + OD stream (each tagged
    ``(mode, category, binding)``). ``stats`` summarises per-binding reachability
    (counts of reachable vs. unreachable trajectories, by reason) so the
    embedding app / invariants can report it without rescanning the stream.
    """

    trajectories: list[Trajectory]
    stats: dict


def _summarise(trajectories: list[Trajectory]) -> dict:
    """Per-binding reachability counts."""
    stats: dict[str, dict] = {}
    for traj in trajectories:
        b = stats.setdefault(traj.binding, {"total": 0, "reachable": 0, "unreachable": 0, "reasons": {}})
        b["total"] += 1
        if traj.reachable:
            b["reachable"] += 1
        else:
            b["unreachable"] += 1
            reason = traj.reason or "unreachable"
            b["reasons"][reason] = b["reasons"].get(reason, 0) + 1
    return stats


def route(
    state: IngestResult,
    population: PopulationResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> RoutingResult:
    """Run the three P3 routing strategies into one unified ``Trajectory`` stream.

    Origins and POIs are snapped to the access-mode graph (``settings.routing.
    access_mode``); OD endpoints are snapped to each pair's own mode graph.
    Over-tolerance snaps are *flagged* in ``stats``, not dropped. Bindings:
    A = nearest POI, B = catchment, C = OD pairs (only when OD pairs were supplied).
    """
    stages = ["snap_to_network", "route_nearest", "route_catchment"]
    if state.od_pairs is not None:
        stages.append("route_od_pairs")
    total = len(stages)

    def _stage(name: str, message: str = "") -> None:
        report(progress, cancel, stage=name, index=stages.index(name), total=total, message=message)

    working_crs = state.boundary.crs
    access_mode = settings.routing.access_mode
    access_graph = state.graphs.get(access_mode)

    _stage("snap_to_network", f"access_mode={access_mode}, engine={settings.routing.engine}")
    routable_origins, origins_over_tol = _routable_origins(
        population.origins, access_graph, settings, working_crs=working_crs
    )
    pois_by_category, pois_over_tol = _routable_pois(state.pois.gdf, access_graph, settings, working_crs=working_crs)
    od_over_tol: dict[str, int] = {}
    routable_pairs = (
        _routable_od_pairs(state.od_pairs.gdf, state.graphs, settings, working_crs=working_crs, audit=od_over_tol)
        if state.od_pairs is not None
        else []
    )

    engine = _make_engine(state.graphs, settings)
    trajectories: list[Trajectory] = []

    _stage("route_nearest")
    trajectories.extend(
        nearest_poi_trajectories(routable_origins, pois_by_category, engine, settings, mode=access_mode)
    )

    _stage("route_catchment")
    trajectories.extend(catchment_trajectories(routable_origins, pois_by_category, engine, settings, mode=access_mode))

    if state.od_pairs is not None:
        _stage("route_od_pairs", f"{len(routable_pairs)} pairs")
        # The route-set (P4.5, k>1) needs the mode graphs directly (NetworkX
        # link-penalty / simple-path enumeration); k==1 uses the fast engine.
        od_graphs = {mode: state.graphs.get(mode) for mode in settings.network.modes}
        trajectories.extend(od_pair_trajectories(routable_pairs, engine, settings, graphs=od_graphs))

    stats = _summarise(trajectories)
    stats["snapping"] = {
        "origins_over_tolerance": origins_over_tol,
        "pois_over_tolerance": pois_over_tol,
        "od_endpoints_over_tolerance": od_over_tol or None,
        "tolerance_m": settings.network.snap_tolerance_m,
    }
    return RoutingResult(trajectories=trajectories, stats=stats)


@dataclass(frozen=True, slots=True)
class AggregationResult:
    """The P4 output: the per-edge demographic table + per-segment metrics.

    ``edge_table`` is the tidy long frame (one row per ``(mode, category, binding,
    u, v, key, attribute, class)`` with ``mass`` + ``n_paths``) the metrics read:
    travel modes pooled as ``mode = "all"``, plus one set of rows per mode in
    ``metrics.separate_modes``. ``mode_table`` is the same mass with every mode
    apart, on the segments the modes share — what the cross-mode audit reads
    (:mod:`segx.aggregation.mode_pool`). ``metrics`` maps a
    metric name to its per-segment frame and ``summaries`` to its network-wide
    indicator;
    ``ledger`` is the weight-conservation bookkeeping; ``stats`` summarises counts,
    including ``stats["cross_mode"]`` — the coverage audit that says whether
    the travel modes actually met on any street (P7.1) — and
    ``stats["fragmentation"]``, the equivalent for ``path_fragmentation``: how many
    paths were measurable, how many were too small to carry a fractal dimension,
    and under which method and scale ladder (P7.3).

    ``path_table`` (P7.3) is the second streamed aggregate: per-``(mode, category,
    binding, attribute, class)`` weighted sums of path shape, from
    :class:`~segx.aggregation.path_accumulator.PathAccumulator`. It is kept
    alongside ``edge_table`` rather than folded into it because its rows are
    *paths*, not segments — the two cannot share a grain.
    """

    edge_table: pd.DataFrame
    metrics: dict[str, pd.DataFrame]
    summaries: dict[str, pd.DataFrame]
    ledger: WeightLedger
    stats: dict
    #: extra workbook tables a metric offers (``Metric.tables``), by sheet name
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    path_table: pd.DataFrame | None = None
    mode_table: pd.DataFrame | None = None
    #: Task E3, ``network.extent.report_outside = "separate"``: the segments
    #: outside the study area, with their own per-segment metrics/summaries.
    #: ``None`` otherwise (boundary-only network, or ``"drop"``).
    region: RegionAggregation | None = None


def _reported_table(mode_table: pd.DataFrame, separate_rows: pd.DataFrame) -> pd.DataFrame:
    """The table the metrics read: the modes pooled, then the ones asked for apart."""
    pooled = pool_modes(mode_table)
    if separate_rows.empty:
        return pooled
    return pd.concat([pooled, separate_rows], ignore_index=True)


@dataclass(frozen=True, slots=True)
class RegionAggregation:
    """The part of a wider network outside the study area (Task E3, ``"separate"``)."""

    edge_table: pd.DataFrame
    metrics: dict[str, pd.DataFrame]
    summaries: dict[str, pd.DataFrame]


def split_by_study_area(
    edge_table: pd.DataFrame, boundary: LoadedBoundary, geometry_graphs: GraphRegistry
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``(inside, outside, report)``: the edge-table rows whose segment touches the study area.

    A segment counts as inside when its line *intersects* the study boundary, so
    an edge crossing the city limit is reported whole, with its full mass (not
    cut: mass is per traversal, not per metre). A segment whose line no graph
    knows is kept inside and counted — dropping it would hide mass
    (invariant #2). The answer is per segment, never per mode: a street is not
    inside the city for drivers and outside it for pedestrians.
    """
    import shapely

    from segx.io.writers import resolve_geometries

    keys = ["u", "v", "key"]
    unique = edge_table.drop_duplicates(keys)[keys].reset_index(drop=True)
    geoms, _ = resolve_geometries(unique.assign(mode=POOLED_MODE), geometry_graphs)
    known = np.array([g is not None for g in geoms], dtype=bool)
    inside = np.ones(len(unique), dtype=bool)
    if known.any():
        study = boundary.geometry
        shapely.prepare(study)
        inside[known] = shapely.intersects(np.array([g for g in geoms if g is not None], dtype=object), study)
    unique["_inside"] = inside
    flags = edge_table[keys].merge(unique, on=keys, how="left")["_inside"].to_numpy(dtype=bool)
    inside_table = edge_table.loc[flags].reset_index(drop=True)
    outside_table = edge_table.loc[~flags].reset_index(drop=True)
    report = {
        "n_segments_inside": int(inside.sum()),
        "n_segments_outside": int((~inside).sum()),
        "n_segments_unknown_geometry": int((~known).sum()),
        "mass_inside": float(inside_table["mass"].sum()) if "mass" in inside_table else 0.0,
        "mass_outside": float(outside_table["mass"].sum()) if "mass" in outside_table else 0.0,
    }
    return inside_table, outside_table, report


def _mode_pool_stats(partitions: dict[tuple[str, str], list[str]], separate: list[str]) -> dict:
    """Which modes each pooled partition holds, and which modes were also reported apart.

    A mode asked for in ``metrics.separate_modes`` that no multi-mode partition has
    is named in ``separate_modes_absent`` rather than silently missing.
    """
    multi = [modes for modes in partitions.values() if len(modes) > 1]
    present = {mode for modes in multi for mode in modes}
    return {
        "modes_pooled": {f"{binding}/{category}": modes for (category, binding), modes in partitions.items()},
        "separate_modes": [mode for mode in separate if mode in present],
        "separate_modes_absent": [mode for mode in separate if mode not in present],
    }


def _origin_vectors(population: PopulationResult) -> dict[str, DemoVector]:
    """``origin_id -> demo_vector`` from the attributed origin set."""
    cols = population.origins[["origin_id", "demo_vector"]]
    return {str(row.origin_id): row.demo_vector for row in cols.itertuples(index=False)}


def _od_flow_vectors(state: IngestResult, settings: Settings) -> dict[str, DemoVector] | None:
    """Per-flow ``dest_id -> demo_vector`` when class counts live on the OD file.

    In ``attribute_source == 'od'`` mode each commute flow carries its own per-class
    worker counts (LODES ``SE01/02/03``); the OD trajectory's ``destination_id`` is
    ``"od<idx>"`` for row ``idx`` of the OD frame, so we key by that. Returns
    ``None`` when the OD file has no class columns (the caller then falls back to
    the origin's vector), keeping a home block's workers from being multiplied
    across its destinations.
    """
    if state.od_pairs is None or settings.demographics.attribute_source != "od":
        return None
    df = state.od_pairs.gdf
    cols_by_attr = {a.name: class_columns_for(a) for a in settings.demographics.attributes}
    if any(c not in df.columns for cols in cols_by_attr.values() for c in cols):
        return None
    # Column-wise, not `iterrows`: one Series per row is most of the cost on a
    # city-scale OD file, and the values are the same floats either way.
    per_attr = [
        (
            attr.name,
            list(attr.class_labels),
            [df[col].astype(float).tolist() for col in cols_by_attr[attr.name]],
        )
        for attr in settings.demographics.attributes
    ]
    out: dict[str, DemoVector] = {}
    for row, idx in enumerate(df.index):
        out[f"od{idx}"] = {
            name: {label: values[row] for label, values in zip(labels, columns, strict=True)}
            for name, labels, columns in per_attr
        }
    return out


def _scale_vector(vector: DemoVector, w: float) -> DemoVector:
    """A copy of *vector* with every class mass multiplied by *w* (route-set split).

    ``NaN`` masses (unresolved origin) stay ``NaN`` (``NaN*w == NaN``), so the
    trajectory is still flagged unresolved, never zeroed (invariant #2).
    """
    return {attr: {cls: m * w for cls, m in classes.items()} for attr, classes in vector.items()}


def _od_mode_shares(state: IngestResult) -> dict[str, float] | None:
    """``"od<idx>" -> mode_share`` for OD rows a default ``split`` divided, else ``None``.

    Keyed like :func:`_od_flow_vectors` (the OD trajectory's ``destination_id``).
    Only rows with a share below 1 are listed, so a run without a split pays
    nothing.
    """
    if state.od_pairs is None or "mode_share" not in state.od_pairs.gdf.columns:
        return None
    shares = state.od_pairs.gdf["mode_share"].astype(float)
    split = shares[shares != 1.0]
    if split.empty:
        return None
    return {f"od{idx}": float(s) for idx, s in split.items()}


def _demo_vector_for(
    trajectory: Trajectory,
    origin_vectors: dict[str, DemoVector],
    od_flow_vectors: dict[str, DemoVector] | None,
    od_mode_shares: dict[str, float] | None = None,
) -> DemoVector:
    """The per-class vector to deposit for *trajectory* (per-flow for OD, else
    origin), scaled by the route-set choice weight ``route_weight`` so a flow's
    mass splits across its *k* routes with ``Σ wᵢ = 1`` (P4.5).

    A flow a default mode ``split`` divided (M2) deposits its share of the mass on
    each mode's row. A per-flow vector already carries that share (the loader
    scaled the class columns); the **origin's** vector does not, so it is scaled
    here by the row's ``mode_share`` — otherwise each mode would deposit the whole
    origin and the split would triple the mass.
    """
    weight = trajectory.route_weight
    vector = None
    if od_flow_vectors is not None and trajectory.binding == "od":
        vector = od_flow_vectors.get(str(trajectory.destination_id))
    if vector is None:
        vector = origin_vectors[str(trajectory.origin_id)]
        if od_mode_shares is not None and trajectory.binding == "od":
            weight *= od_mode_shares.get(str(trajectory.destination_id), 1.0)
    if weight != 1.0:
        return _scale_vector(vector, weight)
    return vector


def _node_coordinates(state: IngestResult) -> dict[int, tuple[float, float]]:
    """``node id -> (x, y)`` in the working CRS, pooled across every mode graph.

    What :class:`~segx.aggregation.path_accumulator.PathAccumulator` measures
    path shape on. Pooling is safe and necessary: ``expand_transit_rides`` rewrites
    a transit path onto ``drive``-graph street edges, so a single path's nodes can
    come from more than one graph, and OSM node ids are global — the same id means
    the same place in every extract. Synthetic transit nodes (negative ids) carry
    ``x``/``y`` too, so a metro ride is measurable like any other leg.

    Bounded by the node count, not the trajectory count, and built once per run.
    A node missing ``x``/``y`` is simply absent, which makes the paths through it
    unmeasurable rather than misplaced (invariant #2).
    """
    coords: dict[int, tuple[float, float]] = {}
    for mode in state.graphs.modes():
        for node, data in state.graphs.get(mode).nodes(data=True):
            x, y = data.get("x"), data.get("y")
            if x is not None and y is not None:
                coords[int(node)] = (float(x), float(y))
    return coords


def _edge_coordinates(state: IngestResult, node_xy: dict[int, tuple[float, float]]):
    """A lazy ``(u, v, key) -> vertex sequence`` resolver over every mode graph.

    Lets the fragmentation measure trace a curved street along its real geometry
    instead of the chord between its end nodes (P7.3). OSMnx sets ``geometry``
    only on edges simplified from a multi-node way, so a straight block resolves
    to ``None`` and the caller falls back to the chord. The sequence is returned
    **oriented u→v**: a stored geometry can run the other way (the reverse edge
    of a two-way street, or any edge of an ``undirected`` graph). Cached per
    traversed edge — bounded by the edge count, not the trajectory count.
    """
    graphs = [state.graphs.get(mode) for mode in state.graphs.modes()]
    cache: dict[tuple, list[tuple[float, float]] | None] = {}

    def resolve(edge):
        if edge in cache:
            return cache[edge]
        coords = None
        u, v, key = edge
        for graph in graphs:
            if not graph.has_edge(u, v, key):
                continue
            geom = graph.edges[u, v, key].get("geometry")
            if geom is None or getattr(geom, "geom_type", None) != "LineString" or geom.is_empty:
                continue
            coords = [(float(x), float(y)) for x, y, *_ in geom.coords]
            start = node_xy.get(int(u))
            if start is not None and math.dist(coords[-1], start) < math.dist(coords[0], start):
                coords.reverse()
            break
        cache[edge] = coords
        return coords

    return resolve


def _with_lengths(edge_table: pd.DataFrame, state: IngestResult) -> pd.DataFrame:
    """*edge_table* with ``length_m`` measured where no street space gave one.

    A run with a single network resolves no street space, so its segments arrive
    with length 0 and every km would be 0 as well. A segment no graph holds has an
    unknown length: ``NaN``.
    """
    if edge_table.empty:
        return edge_table
    unmeasured = edge_table["length_m"] == 0.0
    if not unmeasured.any():
        return edge_table
    graphs = _geometry_graphs(state)
    by_mode = [graphs.get(mode) for mode in graphs.modes()]

    def measure(edge) -> float:
        u, v, key = edge
        for graph in by_mode:
            # segments are undirected; a one-way edge may be stored the other way round
            data = graph.get_edge_data(u, v, key) or graph.get_edge_data(v, u, key)
            if data is None:
                continue
            if data.get("geometry") is not None:
                return float(data["geometry"].length)
            if data.get("length") is not None:
                return float(data["length"])
            a, b = graph.nodes[u], graph.nodes[v]
            if all("x" in n and "y" in n for n in (a, b)):
                return math.dist((a["x"], a["y"]), (b["x"], b["y"]))
        return math.nan

    edges = list(edge_table.loc[unmeasured, ["u", "v", "key"]].itertuples(index=False, name=None))
    lengths = {edge: measure(edge) for edge in set(edges)}
    out = edge_table.copy()
    out.loc[unmeasured, "length_m"] = [lengths[edge] for edge in edges]
    return out


def _expand_transit(
    trajectories: list[Trajectory],
    state: IngestResult,
) -> tuple[list[Trajectory], dict | None]:
    """Rewrite transit paths for aggregation and return the edge→layer map (P7).

    A no-op when no transit graph is registered — the returned list is the input
    list and the map is ``None``, so walk/drive runs are untouched. Otherwise each
    trajectory routed on the transit graph has its path passed through
    :func:`segx.network.transit.expand_transit_rides`, which splices a map-matched
    surface ride onto the street segments the vehicle drives down and drops the
    access edges (connector / board / alight / transfer) that carry no
    co-presence. This runs **before** the accumulator, so the accumulator itself
    stays untouched in the hot path.

    It also fills in ``leg_modes`` (P7.2): a public-transport trip walks to the
    stop, rides, and walks again, and before P7.2 all three legs were filed under
    ``mode="transit"`` — so "bus passenger" silently meant "bus passenger plus the
    same passenger on the sidewalk", inflating both ``transit × drive`` and
    ``transit × walk``. Ride legs are now labelled ``transit`` and walking legs
    ``walk``.

    Conservation is unaffected: rewriting a path changes *where* a trajectory's
    mass lands, never *how much* of it there is (the ledger books mass per
    trajectory, not per edge — and per trajectory it stays booked once even when
    its legs land in two partitions).
    """
    if "transit" not in state.graphs:
        return trajectories, None
    from segx.network.transit import edge_layers, expand_transit_rides

    graph = state.graphs.get("transit")
    out: list[Trajectory] = []
    for trajectory in trajectories:
        if trajectory.mode != "transit" or trajectory.path is None:
            out.append(trajectory)
            continue
        trajectory.path, trajectory.leg_modes = expand_transit_rides(trajectory.path, graph)
        out.append(trajectory)
    return out, edge_layers(graph)


def _resolve_street_space(state: IngestResult, settings: Settings):
    """Resolve the canonical corridor map for this run, or ``None`` (P7.2).

    Skipped when switched off or when there is a single graph — with one mode
    there is nothing to pool across and no roadway to collapse onto, and every
    segment would become its own corridor anyway. An anchor-only ``drive`` graph
    (``collapse_to_axis`` in a walk-only run) counts: it is what the axis is.
    """
    graphs = _geometry_graphs(state)
    if not settings.network.street_space.enabled or len(graphs.modes()) < 2:
        return None
    from segx.network.street_space import resolve_street_space

    return resolve_street_space(graphs, settings, working_crs=state.boundary.crs)


def _cross_mode_audit(edge_table: pd.DataFrame, state: IngestResult, street_space=None) -> dict:
    """Whether the travel modes met on any street, with a warning per pair that never did (P7.1).

    Three parts of one coverage story:

    * how many street pools actually carry more than one mode, **and the same
      broken out per mode pair** — the scalar alone is what let the Philadelphia
      run report 64 % while ``walk ∩ drive`` was exactly zero;
    * the corridor resolution (P7.2): how many edges matched a shared street
      space, and under which parameters. The matched corridor is an *inference*,
      so the parameters are stamped here and travel into the output metadata —
      the same discipline as ``transit_source = "osm_assumed"`` (invariant #7);
    * ``n_surface_rides_unmatched`` from the transit graph's build provenance — a
      surface ride that failed map-matching stays on ``rail_line`` and drops out
      of the street pool too.

    None of these shows up as a zero in the output; they all show up as streets
    whose modes do not mix, which reads like a finding. Hence the numbers.
    """
    audit = cross_mode_stats(edge_table)
    warn_on_empty_joins(audit)
    unmatched = None
    if "transit" in state.graphs:
        unmatched = state.graphs.get("transit").graph.get("transit", {}).get("n_surface_rides_unmatched")
    audit["n_surface_rides_unmatched"] = unmatched
    audit["street_space"] = {**street_space.stats, "params": street_space.params} if street_space is not None else None
    return audit


def aggregate(
    state: IngestResult,
    population: PopulationResult,
    routing: RoutingResult,
    settings: Settings,
    *,
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> AggregationResult:
    """Run the three P4 stages: accumulate per-edge mass, compute metrics, check
    conservation. Streams the trajectory list through :class:`EdgeAccumulator`.
    """
    stages = [
        "expand_transit_rides",
        "resolve_street_space",
        "aggregate_edges",
        "compute_metrics",
        "check_invariants",
    ]
    total = len(stages)

    def _stage(name: str, message: str = "") -> None:
        report(progress, cancel, stage=name, index=stages.index(name), total=total, message=message)

    _stage("expand_transit_rides", "transit" if "transit" in state.graphs else "no transit graph")
    trajectories, layers = _expand_transit(routing.trajectories, state)

    _stage("resolve_street_space", f"modes={state.graphs.modes()}")
    street_space = _resolve_street_space(state, settings)

    _stage("aggregate_edges", f"{len(trajectories)} trajectories")
    collapse = settings.network.street_space.collapse_to_axis and street_space is not None
    accumulator = EdgeAccumulator(
        settings,
        edge_layers=layers,
        edge_corridors=street_space.corridors if street_space is not None else None,
        axis_map=street_space.axis_map() if collapse else None,
    )
    # Resolved before the stream so a switched-off metric's supporting work is
    # skipped too, not just its `compute` call.
    metric_names = settings.metrics.active(available_metrics())
    needs_path_table = any("path_table" in get_metric(name).requires for name in metric_names)
    # P7.3: path shape is measured in the *same* pass. Two accumulators, one
    # stream — the alternative (a second pass over the trajectory list) would be
    # the only place in the pipeline that reads a trajectory twice. It runs only
    # when an active metric declares `path_table`: rasterising every path is the
    # most expensive thing in this loop.
    path_accumulator: PathAccumulator | None = None
    if needs_path_table:
        node_xy = _node_coordinates(state)
        edge_xy = _edge_coordinates(state, node_xy) if settings.metrics.fragmentation.use_edge_geometry else None
        path_accumulator = PathAccumulator(settings, node_xy, edge_xy)
    origin_vectors = _origin_vectors(population)
    od_flow_vectors = _od_flow_vectors(state, settings)
    od_mode_shares = _od_mode_shares(state)
    for trajectory in trajectories:
        demo_vector = _demo_vector_for(trajectory, origin_vectors, od_flow_vectors, od_mode_shares)
        accumulator.add(trajectory, demo_vector)
        if path_accumulator is not None:
            path_accumulator.add(trajectory, demo_vector)
    # The accumulator keeps the modes apart; what is reported pools them, plus the
    # modes asked for separately, on the segments those were routed on.
    by_mode = _with_lengths(accumulator.to_frame(), state)
    partitions = modes_by_partition(by_mode)
    separate = list(settings.metrics.separate_modes)
    mode_table = common_segments(by_mode, street_space.corridors if street_space is not None else None)
    separate_rows = separate_mode_rows(by_mode, separate, partitions)
    path_table = None
    if path_accumulator is not None:
        path_table = pool_path_modes(path_accumulator.to_frame(), separate, partitions)

    # Task E3: with a network wider than the study boundary, the reported
    # segments (and every per-segment metric and city-wide summary over them)
    # are those touching the study area. Routing and the ledger keep it all.
    boundary = getattr(state, "boundary", None)
    region_table: pd.DataFrame | None = None
    region_mode_table: pd.DataFrame | None = None
    study_area: dict | None = None
    if boundary is not None and boundary.extended:
        report_outside = settings.network.extent.report_outside
        if mode_table.empty:
            study_area = {"n_segments_inside": 0, "n_segments_outside": 0, "n_segments_unknown_geometry": 0}
            study_area |= {"mass_inside": 0.0, "mass_outside": 0.0}
        else:
            graphs = _geometry_graphs(state)
            mode_table, outside, study_area = split_by_study_area(mode_table, boundary, graphs)
            separate_rows, separate_outside, _ = split_by_study_area(separate_rows, boundary, graphs)
            if report_outside == "separate":
                region_mode_table = outside
                region_table = _reported_table(outside, separate_outside)
        study_area = {"report_outside": report_outside, **study_area}
    edge_table = _reported_table(mode_table, separate_rows)

    _stage("compute_metrics", ", ".join(metric_names))
    # Frames a metric may declare via `Metric.requires`, beyond the edge table.
    # A metric gets only what it names, so nothing can quietly grow a dependency
    # on an aggregate it never asked for.
    extra_frames: dict[str, pd.DataFrame | None] = {"path_table": path_table, "mode_table": mode_table}
    metrics: dict[str, pd.DataFrame] = {}
    summaries: dict[str, pd.DataFrame] = {}
    tables: dict[str, pd.DataFrame] = {}
    for name in metric_names:
        metric = get_metric(name)()
        extras = {key: extra_frames[key] for key in metric.requires}
        per_segment = metric.compute(edge_table, settings, **extras)
        metrics[name] = per_segment
        summaries[name] = metric.summarize(per_segment, settings)
        if not per_segment.empty:
            tables.update(metric.tables(per_segment, settings))

    region: RegionAggregation | None = None
    if region_table is not None:
        region_metrics: dict[str, pd.DataFrame] = {}
        region_summaries: dict[str, pd.DataFrame] = {}
        region_frames = {**extra_frames, "mode_table": region_mode_table}
        for name in metric_names:
            metric = get_metric(name)()
            extras = {key: region_frames[key] for key in metric.requires}
            per_segment = metric.compute(region_table, settings, **extras)
            region_metrics[name] = per_segment
            region_summaries[name] = metric.summarize(per_segment, settings)
        region = RegionAggregation(edge_table=region_table, metrics=region_metrics, summaries=region_summaries)

    _stage("check_invariants", "weight conservation")
    ledger = accumulator.ledger()
    check_weight_conservation(ledger)

    if edge_table.empty:
        n_edges = 0
    else:
        n_edges = int(edge_table[["mode", "category", "binding", "u", "v", "key"]].drop_duplicates().shape[0])
    stats = {
        "n_reachable": accumulator.n_reachable,
        "n_unreachable": accumulator.n_unreachable,
        "n_unresolved": accumulator.n_unresolved,
        "n_segments": n_edges,
        "edge_mass_total": accumulator.edge_mass_total,
        "partitions": edge_table[["mode", "category", "binding"]].drop_duplicates().to_numpy().tolist(),
        "mode_pool": _mode_pool_stats(partitions, separate),
        "cross_mode": _cross_mode_audit(mode_table, state, street_space),
        # P7.3: the same discipline as `cross_mode` — the failure mode of a
        # fragmentation run is not a zero, it is a column of NaN because every
        # path was too small for the scale ladder. These counts say which it was.
        # `None` when no active metric asked for path shape — not measured, as
        # against measured-and-empty.
        "fragmentation": path_accumulator.stats() if path_accumulator is not None else None,
        # Invariant #2: asked-for-but-not-applied (no roadway anchor) must be
        # distinguishable from off, and both from how much it actually merged.
        "axis_collapse": {
            "requested": settings.network.street_space.enabled and settings.network.street_space.collapse_to_axis,
            "applied": accumulator.n_axis_edges > 0,
            "n_edges_onto_axis": accumulator.n_axis_edges,
            "anchor_only_modes": sorted(set(_geometry_graphs(state).modes()) - set(state.graphs.modes())),
        },
        "metrics_enabled": list(metric_names),
        # Invariant #7: where each OD flow's mode came from (a column, the
        # single-mode default, or a documented regional split) — M2.
        "od_modes": dict(state.od_pairs.mode_info) if getattr(state, "od_pairs", None) is not None else None,
        # Whether trip purposes were pooled, and the flows of each.
        "od_purposes": (dict(state.od_pairs.purpose_info) or None)
        if getattr(state, "od_pairs", None) is not None
        else None,
        # Which OD flows the scope kept and dropped (Task E2).
        "od_scope": dict(state.od_pairs.scope_info) or None if getattr(state, "od_pairs", None) is not None else None,
        # Invariant #7: the network area the run routed on (Task E).
        "network_extent": state.boundary.extent_info() if getattr(state, "boundary", None) is not None else None,
        # Task E3: what of the routed mass is reported as the study area's.
        "study_area": study_area,
    }
    return AggregationResult(
        edge_table=edge_table,
        metrics=metrics,
        summaries=summaries,
        tables=tables,
        ledger=ledger,
        stats=stats,
        path_table=path_table,
        mode_table=mode_table,
        region=region,
    )


def write(
    state: IngestResult,
    routing: RoutingResult,
    aggregation: AggregationResult,
    settings: Settings,
    output_dir: str | Path,
    *,
    od_spread=None,
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> WrittenOutputs:
    """The ``write_outputs`` stage (P8): ``segments.gpkg`` + ``metrics.xlsx``.

    Thin wrapper over :func:`segx.io.writers.write_outputs` that pulls the
    working CRS, the graphs (for segment geometry) and the routing audit out of
    the stage results.
    """
    report(progress, cancel, stage="write_outputs", index=0, total=1, message=str(output_dir))
    return write_outputs(
        aggregation,
        settings,
        output_dir,
        graphs=state.graphs,
        geometry_graphs=_geometry_graphs(state),
        crs=state.boundary.crs if state.boundary is not None else None,
        routing_stats=routing.stats,
        od_spread=od_spread,
    )


@dataclass(frozen=True, slots=True)
class RunResult:
    """Everything a full :func:`run_pipeline` produced.

    ``outputs`` says what was written and where; the stage results are kept so a
    caller (the RPC shim, the demo) can summarise or render without re-running.
    """

    state: IngestResult
    population: PopulationResult
    routing: RoutingResult
    aggregation: AggregationResult
    od_spread: object | None
    outputs: WrittenOutputs
    figures: RenderedFigures | None = None  # None when figures.enabled is off

    @property
    def stats(self) -> dict:
        return self.aggregation.stats


def run_pipeline(
    settings: Settings,
    *,
    boundary_path: str | Path,
    demographics_path: str | Path,
    od_pairs_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    cache_dir: Path | None = None,
    poi_fetcher: str = "auto",
    progress: ProgressCallback | None = None,
    cancel: CancelCheck | None = None,
) -> RunResult:
    """Run the full pipeline and write the deliverables.

    ingest → OD spread → population → routing → aggregation/metrics → writers.
    ``output_dir`` defaults to ``settings.output_dir``. ``progress`` and
    ``cancel`` thread through to every stage (see :mod:`segx.progress`).
    """
    state = ingest(
        settings,
        boundary_path=boundary_path,
        demographics_path=demographics_path,
        od_pairs_path=od_pairs_path,
        cache_dir=cache_dir,
        poi_fetcher=poi_fetcher,
        progress=progress,
        cancel=cancel,
    )
    od_spread = analyse_od(state, settings, progress=progress, cancel=cancel)
    population = build_population(state, settings, progress=progress, cancel=cancel)
    routing = route(state, population, settings, progress=progress, cancel=cancel)
    aggregation = aggregate(state, population, routing, settings, progress=progress, cancel=cancel)
    outputs = write(
        state,
        routing,
        aggregation,
        settings,
        output_dir if output_dir is not None else settings.output_dir,
        od_spread=od_spread,
        progress=progress,
        cancel=cancel,
    )
    run = RunResult(
        state=state,
        population=population,
        routing=routing,
        aggregation=aggregation,
        od_spread=od_spread,
        outputs=outputs,
    )
    if not settings.figures.enabled:
        return run
    from segx.figures import render_figures

    figures = render_figures(run, settings, outputs.output_dir, cache_dir=cache_dir, progress=progress, cancel=cancel)
    return dataclasses.replace(run, figures=figures)


__all__ = [
    "PIPELINE_STAGES",
    "AggregationResult",
    "IngestResult",
    "PopulationResult",
    "RoutingResult",
    "RunResult",
    "aggregate",
    "analyse_od",
    "build_population",
    "ingest",
    "route",
    "run_pipeline",
    "write",
]
