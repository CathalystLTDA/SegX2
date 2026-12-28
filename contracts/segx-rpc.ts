// AUTO-GENERATED — do not edit by hand.
// Source of truth: segx/rpc_protocol.py
// Regenerate: uv run python scripts/gen_rpc_types.py
//
// JSON-RPC-over-stdio protocol for the SegX engine sidecar (segx/rpc.py).


export type CorrelationId = string | number | null;
export type Method = "describe" | "run_pipeline" | "cancel" | "inspect_layer" | "get_layer_preview" | "od_modes" | "mode_share_preview" | "ping" | "shutdown";

/** One request line, host → engine. */
export interface Request {
  id?: string | number | null;
  method: "describe" | "run_pipeline" | "cancel" | "inspect_layer" | "get_layer_preview" | "od_modes" | "mode_share_preview" | "ping" | "shutdown";
  params?: Record<string, unknown>;
}

/** The typed-error payload (mirrors :meth:`segx.errors.SegXError.to_dict`). */
export interface ErrorInfo {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

/** Terminal success line for a request. */
export interface OkReply {
  id: string | number | null;
  ok: true;
  result: unknown;
}

/** Terminal failure line. ``error.code == "cancelled"`` for a user cancel. */
export interface ErrorReply {
  id: string | number | null;
  ok: false;
  error: ErrorInfo;
}

/** Emitted once at startup so the host knows the sidecar is up. */
export interface ReadyEvent {
  event: "ready";
  engine: string;
  version: string;
}

/** A pipeline progress tick. ``index``/``total`` are global across the run. */
export interface ProgressEventMsg {
  id: string | number | null;
  event: "progress";
  stage: string;
  index: number;
  total: number;
  fraction: number;
  message: string;
}

/** A forwarded log record (feeds the live-log terminal). */
export interface LogEventMsg {
  id: string | number | null;
  event: "log";
  level: string;
  message: string;
  logger: string;
  ts: number;
}

export interface EngineInfo {
  name: string;
  version: string;
  python: string;
  phase: string;
}

export interface MetricInfo {
  name: string;
  available: boolean;
  phase: string;
  note?: string;
  description?: string;
  formula?: string;
}

/** How the ``transit`` mode is sourced (GTFS vs. the OSM fallback). */
export interface TransitInfo {
  sources: string[];
  note: string;
  service_window_note: string;
}

/** ``describe.network.extent``: how far the network may reach (Task E). */
export interface NetworkExtentOptions {
  modes: string[];
  default_buffer_m: number;
  od_scopes: string[];
}

export interface NetworkInfo {
  modes: string[];
  engines: string[];
  transit: TransitInfo;
  extent: NetworkExtentOptions;
}

/** The cut of ``exclusive_spaces`` (``metrics.exclusive_spaces.min_intensity``): above 0.5, up to 1. */
export interface ExclusiveSpacesInfo {
  default_min_intensity: number;
}

/** The network exclusive to one class, in one partition and layer. */
export interface ExclusiveSpacesRow {
  mode: string;
  category: string;
  binding: string;
  attribute: string;
  layer: string;
  group: string;
  n_exclusive: number;
  n_segments: number;
  km_exclusive: number | null;
  km: number | null;
  share_km: number | null;
}

export interface ExclusiveSpacesSummary {
  min_intensity: number;
  rows: ExclusiveSpacesRow[];
}

/** ``intergroup_contact`` of one partition: ``matrix[i][j]`` = how much ``groups[i]`` meets ``groups[j]``. */
export interface ContactMatrix {
  mode: string;
  category: string;
  binding: string;
  attribute: string;
  groups: string[];
  matrix: ((number | null)[])[];
}

/** One POI category: an OSMnx/QuackOSM-style tag filter. */
export interface PoiPreset {
  tags: Record<string, unknown>;
}

export interface AttributeInfo {
  name: string;
  kind: string;
  class_labels: string[];
}

export interface DemographicsDefault {
  attribute_source: string;
  attributes: AttributeInfo[];
}

export interface InputLayerInfo {
  required: boolean;
  formats: string[];
}

/** One demographic attribute of a preset, with every class's source column resolved. */
export interface PresetAttribute {
  name: string;
  kind: string;
  categories: string[] | null;
  bins: (number | null)[] | null;
  class_labels: string[];
  class_columns: string[];
}

/** A full ``DemographicSchema`` as JSON — sendable back as the ``demographics`` override. */
export interface PresetDemographics {
  attribute_source: "demographics" | "od";
  polygon_id_column: string;
  population_column: string;
  attributes: PresetAttribute[];
}

/** ``od_columns.default_mode_split``: a documented mode split for OD files with no mode column. */
export interface DefaultModeSplit {
  enabled: boolean;
  region: string;
  population: number;
  method: "split" | "assign";
  shares: Record<string, number>;
  max_match_km: number;
}

/** One row of the default mode-share table (a region, or a Brazilian population band). */
export interface ModeShareEntry {
  key: string;
  label: string;
  shares: Record<string, number>;
  n: number | null;
  source: string;
  offered: boolean;
  low_sample: boolean;
  reason: string | null;
  population_min: number | null;
  population_max: number | null;
}

export interface ModeShareSource {
  label: string;
  citation: string;
  measures: string;
}

/** ``describe.mode_shares``: the table ``default_mode_split`` draws on. */
export interface ModeSharesInfo {
  modes: string[];
  regions: ModeShareEntry[];
  brazil_bands: ModeShareEntry[];
  sources: Record<string, ModeShareSource>;
  min_population: number;
  min_sample: number;
  low_sample: number;
  brazil_min_population: number;
}

/** ``ODColumnMapping`` as JSON. A column field set to null = that column / strategy is not used. */
export interface ODColumns {
  origin_id: string | null;
  dest_id: string | null;
  origin_geom: string | null;
  origin_wkt: string | null;
  origin_lon: string | null;
  origin_lat: string | null;
  origin_id_ref: string | null;
  origin_address: string | null;
  dest_geom: string | null;
  dest_wkt: string | null;
  dest_lon: string | null;
  dest_lat: string | null;
  dest_id_ref: string | null;
  dest_address: string | null;
  category: string | null;
  mode: string | null;
  weight: string | null;
  split_by_category: boolean;
  dest_id_precision_m: number;
  default_category: string;
  default_mode_by_category: Record<string, string>;
  fallback_mode: string;
  default_weight: number;
  default_mode_split: DefaultModeSplit;
  scope: "auto" | "all" | "study" | "touches_study" | "network";
}

/** A starting point for the host's column mapping (one per data family). */
export interface InputPreset {
  label: string;
  demographics: PresetDemographics;
  od_columns: ODColumns;
}

/** Payload of a ``describe`` reply — the app renders its UI from this. */
export interface DescribeResult {
  engine: EngineInfo;
  pipeline_stages: string[];
  metrics: MetricInfo[];
  network: NetworkInfo;
  exclusive_spaces: ExclusiveSpacesInfo;
  travel_modes: TravelModesInfo;
  poi_presets: Record<string, PoiPreset>;
  demographics_default: DemographicsDefault;
  input_presets: Record<string, InputPreset>;
  mode_shares: ModeSharesInfo;
  config_schema: Record<string, unknown>;
  input_layers: Record<string, InputLayerInfo>;
  invariants: string[];
}

/** Params of a ``run_pipeline`` request. */
export interface RunParams {
  boundary_path: string;
  demographics_path: string;
  od_pairs_path?: string | null;
  config_path?: string | null;
  overrides?: Record<string, unknown>;
  output_dir?: string;
  cache_dir?: string;
  poi_fetcher?: string;
}

export interface RunCounts {
  demographic_rows: number;
  demographic_kind: string;
  pois: number;
  od_pairs: number;
  origins: number;
  origins_unresolved: number;
  trajectories: number;
  segments: number;
  partitions: number;
}

/** Reachable vs. unreachable trajectories of one binding, by reason. */
export interface BindingReachability {
  total: number;
  reachable: number;
  unreachable: number;
  reasons: Record<string, number>;
}

/** OD endpoints snapped beyond tolerance, by where the endpoint is (Task E2). */
export interface ODSnapAudit {
  inside_study: number;
  outside_study: number;
}

/** ``reachability["snapping"]``: snaps beyond tolerance are flagged, not dropped. */
export interface SnappingAudit {
  origins_over_tolerance: number;
  pois_over_tolerance: number;
  od_endpoints_over_tolerance: ODSnapAudit | null;
  tolerance_m: number;
}

/** ``provenance.network_extent``: the network area the run routed on (Task E). */
export interface NetworkExtentStamp {
  mode: string;
  buffer_m: number | null;
  polygon_digest: string | null;
  bbox_wgs84: number[];
  study_bbox_wgs84: number[];
}

/** ``provenance.study_area``: routed mass reported as the city's vs. outside (Task E3). */
export interface StudyAreaStamp {
  report_outside: string;
  n_segments_inside: number;
  n_segments_outside: number;
  n_segments_unknown_geometry: number;
  mass_inside: number;
  mass_outside: number;
}

/** How the travel modes can be combined: ``metrics.cross_mode`` and ``metrics.separate_modes``. */
export interface TravelModesInfo {
  modes: string[];
  default_factor: number;
  factor_metrics: string[];
}

/** ``provenance.mode_pool``: which travel modes each pooled partition holds, and which are also apart. */
export interface ModePoolStamp {
  modes_pooled: Record<string, string[]>;
  separate_modes: string[];
  separate_modes_absent: string[];
}

/** ``provenance.cross_mode_weights``: how much another travel mode counted, and where. */
export interface CrossModeWeightsStamp {
  applies_to: string[];
  factor: number;
  overrides: Record<string, number>;
  per_street_metrics_weight: number;
}

/** ``provenance.od_purposes``: whether the OD trip purposes were pooled into one category. */
export interface ODPurposesStamp {
  pooled: boolean;
  source: string;
  n_purposes: number;
  n_flows_by_purpose: Record<string, number>;
}

/** ``provenance.od_scope``: which OD flows ``od_columns.scope`` kept (Task E2). */
export interface ODScopeStamp {
  scope: string;
  requested: string;
  n_flows_in_file: number;
  n_flows_kept: number;
  n_dropped_outside_network: number;
  n_dropped_outside_study: number;
  weight_in_file: number;
  weight_kept: number;
  n_kept_origin_outside_study: number;
  n_kept_dest_outside_study: number;
  n_kept_outside_network: number;
  n_kept_not_touching_study: number;
  n_kept_outside_origins_without_demographics: number;
}

export interface Conservation {
  emitted: number;
  deposited: number;
  unreachable: number;
  ok: boolean;
}

export interface DiversityStat {
  n: number;
  min: number;
  mean: number;
  max: number;
}

/** One file the P8 writers produced, or one folder of figures. */
export interface Artifact {
  kind: string;
  path: string;
  layers?: string[];
  sheets?: string[];
  files?: string[];
}

export interface WriteStats {
  n_segment_rows: number;
  n_segments_no_geometry: number;
  rows_per_layer: Record<string, number>;
  n_region_segment_rows?: number;
  n_region_segments_no_geometry?: number;
}

/** Payload of a successful ``run_pipeline`` reply (the full pipeline, P8). */
export interface RunResult {
  crs: string;
  snapshot_date: string | null;
  phase: string;
  counts: RunCounts;
  reachability: Record<string, BindingReachability | SnappingAudit>;
  conservation: Conservation;
  diversity: Record<string, DiversityStat>;
  exclusive_spaces: ExclusiveSpacesSummary | null;
  intergroup_contact: ContactMatrix[];
  od_spread: Record<string, unknown> | null;
  provenance: Record<string, unknown>;
  write_stats: WriteStats;
  artifacts: Artifact[];
  figures: unknown | null;
}

export interface InspectLayerParams {
  path: string;
}

/** One attribute column of an input file, typed the way the loaders read it. */
export interface ColumnInfo {
  name: string;
  type: "number" | "text" | "boolean" | "datetime" | "other";
  sample: (string | number | null)[];
}

/** Header facts about one input file (no geometry loaded). */
export interface InspectLayerResult {
  crs: string | null;
  feature_count: number;
  geometry_type: "POINT" | "LINE" | "POLYGON" | "TABLE";
  bbox: number[] | null;
  driver: string;
  columns: ColumnInfo[];
  geometry_column: string | null;
  snapshot_date?: string | null;
}

/** Where one OD endpoint comes from, as in the column mapping. */
export interface PreviewEndpoint {
  method: "lonlat" | "wkt" | "idref" | "geometry";
  lon?: string;
  lat?: string;
  column?: string;
}

/** The OD mapping a preview draws flows from; ``ref_*`` resolve ``idref`` endpoints. */
export interface PreviewEndpoints {
  origin: PreviewEndpoint;
  dest?: PreviewEndpoint | null;
  ref_path?: string;
  ref_id_column?: string;
}

export interface LayerPreviewParams {
  path: string;
  max_features?: number;
  endpoints?: PreviewEndpoints;
}

/** One GeoJSON feature in WGS84, simplified, with a few scalar properties. */
export interface PreviewFeature {
  type: "Feature";
  geometry: Record<string, unknown>;
  properties: Record<string, string | number | null>;
}

/** Display-only view of a layer: every feature, or a sample spread over the whole layer. */
export interface LayerPreviewResult {
  geometry_type: "POINT" | "LINE" | "POLYGON" | "TABLE";
  total_features: number;
  features: PreviewFeature[];
  sampled: boolean;
}

export interface ODModesParams {
  path: string;
  mode_column: string;
}

/** How many OD flows name each mode, and the graph each label routes on. */
export interface ODModesResult {
  counts: Record<string, number>;
  graph_modes: Record<string, string>;
  missing: number;
}

/** Params of ``mode_share_preview``: a ``default_mode_split`` and what is known of the study area. */
export interface ModeSharePreviewParams {
  config: DefaultModeSplit;
  centroid?: number[] | null;
  population?: number | null;
}

/** What a ``default_mode_split`` resolves to — the split a run will use. */
export interface ModeSharePreviewResult {
  key: string;
  label: string;
  shares: Record<string, number>;
  source: string;
  method: "split" | "assign";
  matched_city: string | null;
  matched_km: number | null;
  population: number | null;
  od_mode_source: string;
  low_sample: boolean;
}
