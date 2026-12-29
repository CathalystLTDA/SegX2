"""Canonical wire-protocol shapes for the JSON-RPC sidecar (:mod:`segx.rpc`).

This module is the **single source of truth** for the message envelope the engine
and the host app exchange. The TypeScript mirror consumed by the Electron app
(`contracts/segx-rpc.ts`) is *generated* from these definitions by
`scripts/gen_rpc_types.py` — so the two sides cannot drift. Edit the types here,
regenerate, commit both.

These are the *envelope* shapes only. The `Settings` config half of the contract
is delivered live and schema-driven: `describe` returns
`Settings.model_json_schema()` under `config_schema`, so the app builds its Run
Configuration form from the engine at runtime rather than hardcoding it.

Nothing at engine runtime imports this module (`segx.rpc` emits plain dicts); it
exists as the typed contract for tooling, tests, and codegen.

NB: this module deliberately does **not** use ``from __future__ import
annotations``. Stringized annotations would stop ``TypedDict`` from computing
``__required_keys__``/``__optional_keys__`` from ``NotRequired[...]``, which the
codegen relies on to mark optional fields. Types are defined leaf-first so eager
evaluation resolves every reference. (Python is pinned to 3.11.)
"""

from typing import Any, Literal, NotRequired, TypedDict

# --------------------------------------------------------------------------- #
# Envelope                                                                     #
# --------------------------------------------------------------------------- #

#: JSON-RPC correlation id echoed on every reply/event for a request.
CorrelationId = str | int | None

#: The methods the sidecar accepts.
Method = Literal[
    "describe",
    "run_pipeline",
    "cancel",
    "inspect_layer",
    "get_layer_preview",
    "od_modes",
    "mode_share_preview",
    "ping",
    "shutdown",
]


class Request(TypedDict):
    """One request line, host → engine."""

    id: NotRequired[CorrelationId]
    method: Method
    params: NotRequired[dict[str, Any]]


class ErrorInfo(TypedDict):
    """The typed-error payload (mirrors :meth:`segx.errors.SegXError.to_dict`)."""

    code: str
    message: str
    details: dict[str, Any]


class OkReply(TypedDict):
    """Terminal success line for a request."""

    id: CorrelationId
    ok: Literal[True]
    result: Any


class ErrorReply(TypedDict):
    """Terminal failure line. ``error.code == "cancelled"`` for a user cancel."""

    id: CorrelationId
    ok: Literal[False]
    error: ErrorInfo


# --------------------------------------------------------------------------- #
# Streaming events (engine → host)                                            #
# --------------------------------------------------------------------------- #


class ReadyEvent(TypedDict):
    """Emitted once at startup so the host knows the sidecar is up."""

    event: Literal["ready"]
    engine: str
    version: str


class ProgressEventMsg(TypedDict):
    """A pipeline progress tick. ``index``/``total`` are global across the run."""

    id: CorrelationId
    event: Literal["progress"]
    stage: str
    index: int
    total: int
    fraction: float
    message: str


class LogEventMsg(TypedDict):
    """A forwarded log record (feeds the live-log terminal)."""

    id: CorrelationId
    event: Literal["log"]
    level: str
    message: str
    logger: str
    ts: float


# --------------------------------------------------------------------------- #
# describe — capabilities result                                              #
# --------------------------------------------------------------------------- #


class EngineInfo(TypedDict):
    name: str
    version: str
    python: str
    phase: str


class MetricInfo(TypedDict):
    name: str
    available: bool
    phase: str
    note: NotRequired[str]
    description: NotRequired[str]  # plain-language summary (registered metrics)
    formula: NotRequired[str]  # plain text, Unicode math, one expression per line


class TransitInfo(TypedDict):
    """How the ``transit`` mode is sourced (GTFS vs. the OSM fallback)."""

    sources: list[str]
    note: str
    service_window_note: str


class NetworkExtentOptions(TypedDict):
    """``describe.network.extent``: how far the network may reach (Task E)."""

    modes: list[str]  # "boundary" | "buffer" | "polygon"
    default_buffer_m: float
    od_scopes: list[str]  # od_columns.scope values


class NetworkInfo(TypedDict):
    modes: list[str]
    engines: list[str]
    transit: TransitInfo
    extent: NetworkExtentOptions


class TravelModesInfo(TypedDict):
    """How the travel modes can be combined: ``metrics.cross_mode`` and ``metrics.separate_modes``."""

    modes: list[str]
    default_factor: float  # metrics.cross_mode.factor; acts on `factor_metrics` only
    factor_metrics: list[str]


class ExclusiveSpacesInfo(TypedDict):
    """The cut of ``exclusive_spaces`` (``metrics.exclusive_spaces.min_intensity``): above 0.5, up to 1."""

    default_min_intensity: float


class PoiPreset(TypedDict):
    """One POI category: an OSMnx/QuackOSM-style tag filter."""

    tags: dict[str, Any]


class AttributeInfo(TypedDict):
    name: str
    kind: str
    class_labels: list[str]


class DemographicsDefault(TypedDict):
    attribute_source: str
    attributes: list[AttributeInfo]


class InputLayerInfo(TypedDict):
    required: bool
    formats: list[str]


class PresetAttribute(TypedDict):
    """One demographic attribute of a preset, with every class's source column resolved."""

    name: str
    kind: str  # "categorical" | "binned" | "numeric"
    categories: list[str] | None
    bins: list[float | None] | None  # null first/last edge = open range (JSON has no infinity)
    class_labels: list[str]
    class_columns: list[str]  # one per class, in class order


class PresetDemographics(TypedDict):
    """A full ``DemographicSchema`` as JSON — sendable back as the ``demographics`` override."""

    attribute_source: Literal["demographics", "od"]
    polygon_id_column: str
    population_column: str
    attributes: list[PresetAttribute]


class DefaultModeSplit(TypedDict):
    """``od_columns.default_mode_split``: a documented mode split for OD files with no mode column."""

    enabled: bool
    region: str  # "auto" | "brazil" | a ModeSharesInfo region / band key
    population: float  # 0 = derive from the demographics layer
    method: Literal["split", "assign"]
    shares: dict[str, float]  # explicit walk / transit / drive, sums to 1; {} = from the table
    max_match_km: float


class ModeShareEntry(TypedDict):
    """One row of the default mode-share table (a region, or a Brazilian population band)."""

    key: str
    label: str
    shares: dict[str, float]  # walk / transit / drive, sums to 1
    n: int | None  # cities behind the mean; null for a published band
    source: str  # a ModeSharesInfo.sources key
    offered: bool
    low_sample: bool
    reason: str | None  # why it is not offered
    population_min: int | None
    population_max: int | None  # exclusive; null = open


class ModeShareSource(TypedDict):
    label: str
    citation: str
    measures: str


class ModeSharesInfo(TypedDict):
    """``describe.mode_shares``: the table ``default_mode_split`` draws on."""

    modes: list[str]
    regions: list[ModeShareEntry]
    brazil_bands: list[ModeShareEntry]
    sources: dict[str, ModeShareSource]
    min_population: int
    min_sample: int
    low_sample: int
    brazil_min_population: int


class ODColumns(TypedDict):
    """``ODColumnMapping`` as JSON. A column field set to null = that column / strategy is not used."""

    origin_id: str | None
    dest_id: str | None
    origin_geom: str | None
    origin_wkt: str | None
    origin_lon: str | None
    origin_lat: str | None
    origin_id_ref: str | None
    origin_address: str | None
    dest_geom: str | None
    dest_wkt: str | None
    dest_lon: str | None
    dest_lat: str | None
    dest_id_ref: str | None
    dest_address: str | None
    category: str | None
    mode: str | None
    weight: str | None
    split_by_category: bool  # false = every trip purpose pooled into category "all"
    dest_id_precision_m: float
    default_category: str
    default_mode_by_category: dict[str, str]
    fallback_mode: str
    default_weight: float
    default_mode_split: DefaultModeSplit
    scope: Literal["auto", "all", "study", "touches_study", "network"]


class InputPreset(TypedDict):
    """A starting point for the host's column mapping (one per data family)."""

    label: str
    demographics: PresetDemographics
    od_columns: ODColumns


class DescribeResult(TypedDict):
    """Payload of a ``describe`` reply — the app renders its UI from this."""

    engine: EngineInfo
    pipeline_stages: list[str]
    metrics: list[MetricInfo]
    network: NetworkInfo
    exclusive_spaces: ExclusiveSpacesInfo
    travel_modes: TravelModesInfo
    poi_presets: dict[str, PoiPreset]
    demographics_default: DemographicsDefault
    input_presets: dict[str, InputPreset]  # "ibge", "lodes"
    mode_shares: ModeSharesInfo
    config_schema: dict[str, Any]  # Settings.model_json_schema()
    input_layers: dict[str, InputLayerInfo]
    invariants: list[str]


# --------------------------------------------------------------------------- #
# run_pipeline — result                                                       #
# --------------------------------------------------------------------------- #


class RunParams(TypedDict):
    """Params of a ``run_pipeline`` request."""

    boundary_path: str
    demographics_path: str
    od_pairs_path: NotRequired[str | None]
    config_path: NotRequired[str | None]
    overrides: NotRequired[dict[str, Any]]
    output_dir: NotRequired[str]
    cache_dir: NotRequired[str]
    poi_fetcher: NotRequired[str]


class RunCounts(TypedDict):
    demographic_rows: int
    demographic_kind: str
    pois: int
    od_pairs: int
    origins: int
    origins_unresolved: int
    trajectories: int
    segments: int
    partitions: int


class BindingReachability(TypedDict):
    """Reachable vs. unreachable trajectories of one binding, by reason."""

    total: int
    reachable: int
    unreachable: int
    reasons: dict[str, int]


class ODSnapAudit(TypedDict):
    """OD endpoints snapped beyond tolerance, by where the endpoint is (Task E2)."""

    inside_study: int
    outside_study: int


class SnappingAudit(TypedDict):
    """``reachability["snapping"]``: snaps beyond tolerance are flagged, not dropped."""

    origins_over_tolerance: int
    pois_over_tolerance: int
    od_endpoints_over_tolerance: ODSnapAudit | None  # None without OD pairs
    tolerance_m: float


class NetworkExtentStamp(TypedDict):
    """``provenance.network_extent``: the network area the run routed on (Task E)."""

    mode: str  # "boundary" | "buffer" | "polygon"
    buffer_m: float | None
    polygon_digest: str | None
    bbox_wgs84: list[float]
    study_bbox_wgs84: list[float]


class StudyAreaStamp(TypedDict):
    """``provenance.study_area``: routed mass reported as the city's vs. outside (Task E3).

    ``None`` in the provenance when the network is the study boundary itself.
    """

    report_outside: str  # "drop" | "separate"
    n_segments_inside: int
    n_segments_outside: int
    n_segments_unknown_geometry: int
    mass_inside: float
    mass_outside: float


class ODScopeStamp(TypedDict):
    """``provenance.od_scope``: which OD flows ``od_columns.scope`` kept (Task E2)."""

    scope: str  # resolved: "all" | "study" | "touches_study" | "network"
    requested: str  # as configured, may be "auto"
    n_flows_in_file: int
    n_flows_kept: int
    n_dropped_outside_network: int
    n_dropped_outside_study: int
    weight_in_file: float
    weight_kept: float
    n_kept_origin_outside_study: int
    n_kept_dest_outside_study: int
    n_kept_outside_network: int
    n_kept_not_touching_study: int
    n_kept_outside_origins_without_demographics: int


class ModePoolStamp(TypedDict):
    """``provenance.mode_pool``: which travel modes each pooled partition holds, and which are also apart."""

    modes_pooled: dict[str, list[str]]  # "od/all" -> ["drive", "walk"]
    separate_modes: list[str]  # written with rows and layers of their own
    separate_modes_absent: list[str]  # asked for, but no partition mixes them with another mode


class CrossModeWeightsStamp(TypedDict):
    """``provenance.cross_mode_weights``: how much another travel mode counted, and where."""

    applies_to: list[str]  # the metrics the factor changes
    factor: float
    overrides: dict[str, float]  # "drive|walk" -> factor, the two modes sorted
    per_street_metrics_weight: float  # always 1


class ODPurposesStamp(TypedDict):
    """``provenance.od_purposes``: whether the OD trip purposes were pooled into one category."""

    pooled: bool
    source: str  # "column:<name>" | "default:<category>"
    n_purposes: int
    n_flows_by_purpose: dict[str, int]  # kept flows, before a mode split; the 50 largest


class Conservation(TypedDict):
    emitted: float
    deposited: float
    unreachable: float
    ok: bool


class DiversityStat(TypedDict):
    n: int
    min: float
    mean: float
    max: float


class ExclusiveSpacesRow(TypedDict):
    """The network exclusive to one class, in one partition and layer."""

    mode: str  # "all" or a separate mode
    category: str
    binding: str
    attribute: str
    layer: str  # "street" | "rail_line"
    # `class` is a reserved word in Python; the label sits under `group`
    group: str
    n_exclusive: int
    n_segments: int
    km_exclusive: float | None  # None = no segment has a known length
    km: float | None
    share_km: float | None


class ExclusiveSpacesSummary(TypedDict):
    min_intensity: float
    rows: list[ExclusiveSpacesRow]


class ContactMatrix(TypedDict):
    """``intergroup_contact`` of one partition: ``matrix[i][j]`` = how much ``groups[i]`` meets ``groups[j]``."""

    mode: str
    category: str
    binding: str
    attribute: str
    groups: list[str]
    matrix: list[list[float | None]]  # rows add up to 1; None = nobody of that group travels


class Artifact(TypedDict):
    """One file the P8 writers produced, or one folder of figures."""

    # "segments" (GeoPackage) | "segments_region" (GeoPackage, Task E3) | "metrics" (XLSX) | "table" (CSV) |
    # "figures:maps" | "figures:segments" | "figures:charts" | "figures:tables" (folders)
    kind: str
    path: str
    layers: NotRequired[list[str]]  # kind == "segments": the line layers
    sheets: NotRequired[list[str]]  # kind == "metrics": the sheets, in order
    files: NotRequired[list[str]]  # kind == "figures:*": files in the folder, relative to it


class FigureFailure(TypedDict):
    file: str  # "segments/od-all/social_diversity_sex.png"
    error: str


class FiguresSummary(TypedDict):
    """How the render_figures stage went (figures are derived: failures do not fail the run)."""

    basemap: Literal["on", "off", "unavailable"]
    failed: list[FigureFailure]


class WriteStats(TypedDict):
    n_segment_rows: int
    n_segments_no_geometry: int
    rows_per_layer: dict[str, int]
    n_region_segment_rows: NotRequired[int]  # report_outside = "separate" (Task E3)
    n_region_segments_no_geometry: NotRequired[int]


class RunResult(TypedDict):
    """Payload of a successful ``run_pipeline`` reply (the full pipeline, P8)."""

    crs: str
    snapshot_date: str | None
    phase: str
    counts: RunCounts
    # one entry per binding, plus the "snapping" audit
    reachability: dict[str, BindingReachability | SnappingAudit]
    conservation: Conservation
    diversity: dict[str, DiversityStat]  # volume_weighted_social_diversity
    exclusive_spaces: ExclusiveSpacesSummary | None  # None = metric switched off
    intergroup_contact: list[ContactMatrix]  # [] = metric switched off
    od_spread: dict[str, Any] | None
    provenance: dict[str, Any]  # the stamp written into both files, minus the settings dump
    write_stats: WriteStats
    artifacts: list[Artifact]
    figures: FiguresSummary | None  # None when figures.enabled is off


# --------------------------------------------------------------------------- #
# inspect_layer / get_layer_preview — display-only layer reads                #
# --------------------------------------------------------------------------- #

#: Geometry kind of a layer; ``TABLE`` = no geometry (e.g. a plain CSV).
GeometryKind = Literal["POINT", "LINE", "POLYGON", "TABLE"]


class InspectLayerParams(TypedDict):
    path: str


class ColumnInfo(TypedDict):
    """One attribute column of an input file, typed the way the loaders read it."""

    name: str
    type: Literal["number", "text", "boolean", "datetime", "other"]
    sample: list[str | float | None]  # up to 3 values


class InspectLayerResult(TypedDict):
    """Header facts about one input file (no geometry loaded)."""

    crs: str | None  # None = the file declares no CRS
    feature_count: int
    geometry_type: GeometryKind
    bbox: list[float] | None  # WGS84 [minx, miny, maxx, maxy]; None for TABLE
    driver: str
    columns: list[ColumnInfo]
    geometry_column: str | None  # the name the loaders see ("geometry"); None for TABLE
    # OSM extracts (.osm.pbf) only: the header's snapshot date ("2026-10-20"); the
    # file is not counted (feature_count 0) and bbox is the header's coverage box.
    snapshot_date: NotRequired[str | None]


class PreviewEndpoint(TypedDict):
    """Where one OD endpoint comes from, as in the column mapping.

    ``lonlat``: ``lon`` + ``lat`` columns (WGS84); ``wkt``: a WKT ``column``;
    ``idref``: a ``column`` of ids of the demographics polygons; ``geometry``:
    the OD file's own geometry.
    """

    method: Literal["lonlat", "wkt", "idref", "geometry"]
    lon: NotRequired[str]
    lat: NotRequired[str]
    column: NotRequired[str]


class PreviewEndpoints(TypedDict):
    """The OD mapping a preview draws flows from; ``ref_*`` resolve ``idref`` endpoints."""

    origin: PreviewEndpoint
    dest: NotRequired[PreviewEndpoint | None]
    ref_path: NotRequired[str]
    ref_id_column: NotRequired[str]


class LayerPreviewParams(TypedDict):
    path: str
    max_features: NotRequired[int]
    # OD pairs only: draw a sample of flows (origin → dest lines, or origin points).
    endpoints: NotRequired[PreviewEndpoints]


class PreviewFeature(TypedDict):
    """One GeoJSON feature in WGS84, simplified, with a few scalar properties."""

    type: Literal["Feature"]
    geometry: dict[str, Any]
    properties: dict[str, str | float | None]


class LayerPreviewResult(TypedDict):
    """Display-only view of a layer: every feature, or a sample spread over the whole layer."""

    geometry_type: GeometryKind
    total_features: int
    features: list[PreviewFeature]
    # True when ``features`` is a sample (the layer has more than ``max_features``).
    sampled: bool


class ODModesParams(TypedDict):
    path: str
    mode_column: str


class ODModesResult(TypedDict):
    """How many OD flows name each mode, and the graph each label routes on."""

    counts: dict[str, int]  # label -> flows, e.g. {"car": 562, "bus": 237}
    graph_modes: dict[str, str]  # label -> graph, e.g. {"car": "drive", "bus": "transit"}
    missing: int  # rows with no mode value


class ModeSharePreviewParams(TypedDict):
    """Params of ``mode_share_preview``: a ``default_mode_split`` and what is known of the study area."""

    config: DefaultModeSplit
    centroid: NotRequired[list[float] | None]  # [lon, lat] WGS84; needed for region "auto"
    population: NotRequired[float | None]  # for the Brazilian bands when config.population is 0


class ModeSharePreviewResult(TypedDict):
    """What a ``default_mode_split`` resolves to — the split a run will use."""

    key: str  # table key, or "override"
    label: str
    shares: dict[str, float]  # walk / transit / drive actually used (share > 0 only for overrides)
    source: str  # a ModeSharesInfo.sources key, or "override"
    method: Literal["split", "assign"]
    matched_city: str | None  # the ModalShare city "auto" matched
    matched_km: float | None
    population: float | None  # the population that picked a Brazilian band
    od_mode_source: str  # the provenance stamp the run will carry
    low_sample: bool


#: Emission order for codegen (leaf types before the aggregates that use them).
EXPORTED_TYPES: tuple[type, ...] = (
    Request,
    ErrorInfo,
    OkReply,
    ErrorReply,
    ReadyEvent,
    ProgressEventMsg,
    LogEventMsg,
    EngineInfo,
    MetricInfo,
    TransitInfo,
    NetworkExtentOptions,
    NetworkInfo,
    ExclusiveSpacesInfo,
    ExclusiveSpacesRow,
    ExclusiveSpacesSummary,
    ContactMatrix,
    PoiPreset,
    AttributeInfo,
    DemographicsDefault,
    InputLayerInfo,
    PresetAttribute,
    PresetDemographics,
    DefaultModeSplit,
    ModeShareEntry,
    ModeShareSource,
    ModeSharesInfo,
    ODColumns,
    InputPreset,
    DescribeResult,
    RunParams,
    RunCounts,
    BindingReachability,
    ODSnapAudit,
    SnappingAudit,
    NetworkExtentStamp,
    StudyAreaStamp,
    TravelModesInfo,
    ModePoolStamp,
    CrossModeWeightsStamp,
    ODPurposesStamp,
    ODScopeStamp,
    Conservation,
    DiversityStat,
    Artifact,
    WriteStats,
    RunResult,
    InspectLayerParams,
    ColumnInfo,
    InspectLayerResult,
    PreviewEndpoint,
    PreviewEndpoints,
    LayerPreviewParams,
    PreviewFeature,
    LayerPreviewResult,
    ODModesParams,
    ODModesResult,
    ModeSharePreviewParams,
    ModeSharePreviewResult,
)
