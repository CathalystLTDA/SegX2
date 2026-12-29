"""JSON-RPC-over-stdio shim so a host process (the native desktop app) can embed
the engine as a frozen sidecar.

This is the **only** module that speaks the wire protocol; it adds no analysis
logic. It wraps the existing seams — ``orchestrator`` stages,
:mod:`segx.progress` (progress callback + cooperative cancel), and
:mod:`segx.errors` (typed ``SegXError`` with ``.code``/``.to_dict()``) — so the
app talks to the same pipeline the CLI does (invariant #3: the app is just
another producer of :class:`~segx.config.Settings`).

Wire format — **newline-delimited JSON**, one object per line, both directions.

Request (host → engine)::

    {"id": "<corr-id>", "method": "<name>", "params": { ... }}

Reply / events (engine → host), all tagged with the request ``id``::

    {"id": id, "event": "progress", "stage": "route_nearest",
     "index": 8, "total": 14, "fraction": 0.64, "message": "..."}
    {"id": id, "event": "log", "level": "INFO", "message": "...", "logger": "..."}
    {"id": id, "ok": true,  "result": { ... }}          # terminal success
    {"id": id, "ok": false, "error": {"code","message","details"}}  # terminal fault

Methods:

* ``describe``      — capabilities (metrics, POI presets, demographic schema,
                      input presets for column mapping (IBGE / LODES),
                      config JSON-schema, pipeline stages). Sync, no run needed.
* ``run_pipeline``  — run on a worker thread, streaming ``progress``/``log``
                      events, then a terminal ``result``/``error``. Params:
                      ``boundary_path``, ``demographics_path``, optional
                      ``od_pairs_path``, ``config_path``, ``overrides``
                      (dotted-key map), ``output_dir``, ``cache_dir``,
                      ``poi_fetcher`` (``"auto"`` default: QuackOSM when
                      ``network.osm_pbf_url`` is set, else OSMnx/Overpass).
* ``cancel``        — set the cancel flag for a running ``runId`` (the
                      ``run_pipeline`` request ``id``); the run unwinds via
                      :class:`~segx.errors.OperationCancelled` and returns a
                      terminal error with ``code == "cancelled"``.
* ``inspect_layer``  — header facts for one input file (``path``): CRS, feature
                      count, geometry kind, WGS84 bbox, driver. Sync, display-only.
* ``get_layer_preview`` — up to ``max_features`` (default 1000; a spread sample
  past that; with ``endpoints``, OD flows drawn from the column mapping) features of
                      ``path`` as simplified WGS84 GeoJSON for the Setup map.
                      Sync, display-only (see :mod:`segx.io.inspect`).
* ``od_modes``      — counts of each value of an OD file's ``mode_column`` and
                      the graph each routes on (``bus`` → ``transit``), so the
                      host can enable transit / build the right networks. Sync.
* ``mode_share_preview`` — what an ``od_columns.default_mode_split`` config
                      resolves to for the study area (region, shares, matched
                      city), so Setup shows the split a run will use. Sync.
* ``ping`` / ``shutdown`` — liveness / clean stop.

Run:  ``uv run python -m segx.rpc``  (dev)  /  the frozen binary  (prod).

``run_pipeline`` delegates to :func:`segx.orchestrator.run_pipeline` (P8) — the
same entry point the CLI uses — and turns its :class:`~segx.orchestrator.RunResult`
into the JSON reply; ``artifacts`` lists the files the writers produced.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import multiprocessing
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TextIO

# Importing entropy registers the metrics so ``describe``
# reports them as available — same registration side-effect the orchestrator uses.
import segx.metrics.entropy  # noqa: E402,F401
from segx.aggregation.mode_pool import POOLED_MODE
from segx.config import (
    DEFAULT_POI_PRESETS,
    CrossModeConfig,
    DemographicSchema,
    ExclusiveSpacesConfig,
    NetworkExtentConfig,
    ODColumnMapping,
    Settings,
)
from segx.data.mode_shares import load_table as load_mode_share_table
from segx.data.mode_shares import preview_mode_share
from segx.errors import OperationCancelled, SegXError
from segx.io.demographics import class_columns_for
from segx.io.inspect import inspect_layer, layer_preview, od_modes
from segx.io.writers import build_provenance
from segx.metrics.intergroup_contact import contact_matrix
from segx.metrics.registry import available_metrics, get_metric
from segx.network.builder import osm_snapshot_date
from segx.network.registry import KNOWN_MODES
from segx.orchestrator import PIPELINE_STAGES, RunResult, run_pipeline
from segx.progress import ProgressEvent

#: Metrics announced but not registered yet (none today); the app shows them
#: disabled with a reason instead of assuming they exist.
_PLANNED_METRICS: tuple[str, ...] = ()

#: Stages only present when OD pairs are supplied.
_OD_ONLY_STAGES = frozenset({"load_od_pairs", "analyse_od_spread", "route_od_pairs"})

_write_lock = threading.Lock()

#: The protocol channels once :func:`_claim_stdout` / :func:`_claim_stdin` reserved
#: them; ``None`` = ``sys.stdout`` / ``sys.stdin``.
_protocol_out: TextIO | None = None
_protocol_in: TextIO | None = None


# --------------------------------------------------------------------------- #
# Wire I/O                                                                     #
# --------------------------------------------------------------------------- #


def _json_default(obj: object) -> str:
    """Fallback JSON encoder for the few non-native types that reach the wire."""
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _send(obj: dict[str, Any]) -> None:
    """Write one JSON line to the protocol channel, atomically (worker threads may call this)."""
    line = json.dumps(obj, default=_json_default, ensure_ascii=False)
    out = _protocol_out or sys.stdout
    with _write_lock:
        out.write(line + "\n")
        out.flush()


def _claim_stdout() -> None:
    """Reserve the process's real stdout for the protocol; send fd 1 to stderr.

    Native libraries print straight to file descriptor 1, below ``sys.stdout``:
    pandana's C++ contraction-hierarchy build writes ``Generating contraction
    hierarchies … . 10% . 20% …`` there. On the protocol channel that text lands
    between JSON lines — or glued in front of one — and the host drops or
    misreads the message (a progress tick, or the terminal reply). So: duplicate
    fd 1 as the protocol channel, then point fd 1 and ``sys.stdout`` at stderr,
    where any stray print is harmless diagnostics.

    Skipped when ``sys.stdout`` is not the real stdout (tests swap in a buffer).
    """
    global _protocol_out
    try:
        if sys.stdout.fileno() != 1:
            return
    except (AttributeError, OSError, ValueError):  # io.StringIO and friends
        return
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    _protocol_out = os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n")
    sys.stdout = sys.stderr


def _claim_stdin() -> None:
    """Read the protocol from a duplicate of stdin; point fd 0 at the null device.

    The dispatch loop blocks reading stdin while a run executes on a worker
    thread. On Windows a synchronous pipe handle serializes every operation on
    it behind a pending read, and some native libraries query the standard
    handles while their DLL loads — scipy's Fortran runtime, pulled in lazily by
    ``import osmnx`` → sklearn → ``scipy.special``. The run thread then waits on
    that import until the host sends another message (seen as a run stuck at
    ``build_networks`` with no CPU). With fd 0 on the null device, a library
    that looks at stdin finds nothing pending; the protocol keeps its own handle.

    Skipped when ``sys.stdin`` is not the real stdin (tests swap in a buffer).
    """
    global _protocol_in
    try:
        if sys.stdin.fileno() != 0:
            return
    except (AttributeError, OSError, ValueError):  # io.StringIO and friends
        return
    protocol_fd = os.dup(0)
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    os.close(null_fd)
    _protocol_in = os.fdopen(protocol_fd, "r", encoding="utf-8", newline="\n")
    sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115 — lives for the process


def _event(run_id: Any, event: str, **fields: Any) -> None:
    _send({"id": run_id, "event": event, **fields})


def _ok(msg_id: Any, result: Any) -> None:
    _send({"id": msg_id, "ok": True, "result": result})


def _err(msg_id: Any, code: str, message: str, details: dict[str, Any] | None = None) -> None:
    _send({"id": msg_id, "ok": False, "error": {"code": code, "message": message, "details": details or {}}})


def _configure_stdio() -> None:
    """UTF-8, ``\\n``-terminated lines regardless of platform (Windows adds ``\\r``)."""
    for stream in (sys.stdout, sys.stdin):
        # non-reconfigurable stream (e.g. a pipe wrapper in tests) — leave as-is
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", newline="\n")  # type: ignore[union-attr]


# --------------------------------------------------------------------------- #
# describe — capabilities                                                      #
# --------------------------------------------------------------------------- #


def _engine_version() -> str:
    try:
        from importlib.metadata import version

        return version("segx")
    except Exception:  # pragma: no cover - not installed as a distribution
        return "0.0.0+src"


def _metric_catalog() -> list[dict[str, Any]]:
    """Registered metrics (available) + planned P5 metrics (disabled, with reason)."""
    registered = set(available_metrics())
    catalog = []
    for name in sorted(registered):
        metric = get_metric(name)
        catalog.append(
            {
                "name": name,
                "available": True,
                "phase": "P4",
                "description": metric.description,
                "formula": metric.formula,
            }
        )
    for name in _PLANNED_METRICS:
        if name not in registered:
            catalog.append(
                {
                    "name": name,
                    "available": False,
                    "phase": "P5",
                    "note": "not registered in this build",
                }
            )
    return catalog


def _schema_json(schema: DemographicSchema) -> dict[str, Any]:
    """A demographic schema as plain JSON, with every class's source column resolved.

    ``class_columns`` is filled from :func:`class_columns_for` even where the schema
    relies on the naming convention, so a host can match the user's columns by name
    without knowing the convention. Infinite bin edges become ``null`` (JSON has no
    infinity); :class:`DemographicAttribute` reads ``null`` back as an open edge.
    """
    return {
        "attribute_source": schema.attribute_source,
        "polygon_id_column": schema.polygon_id_column,
        "population_column": schema.population_column,
        "attributes": [
            {
                "name": a.name,
                "kind": a.kind,
                "categories": a.categories,
                "bins": None if a.bins is None else [b if math.isfinite(b) else None for b in a.bins],
                "class_labels": a.class_labels,
                "class_columns": class_columns_for(a),
            }
            for a in schema.attributes
        ],
    }


def _input_presets() -> dict[str, Any]:
    """Starting points for the host's column-mapping screen: one per data family."""
    return {
        "ibge": {
            "label": "IBGE census sectors (classes on the demographics file)",
            "demographics": _schema_json(DemographicSchema.ibge_default()),
            "od_columns": ODColumnMapping().model_dump(),
        },
        "lodes": {
            "label": "US LODES home→work flows (classes on the OD file)",
            "demographics": _schema_json(DemographicSchema.lodes_default()),
            "od_columns": ODColumnMapping.lodes_default().model_dump(),
        },
    }


def _describe() -> dict[str, Any]:
    """Everything the app needs to render its UI from the engine, not hardcode it."""
    default_schema = DemographicSchema.ibge_default()
    return {
        "engine": {
            "name": "segx",
            "version": _engine_version(),
            "python": sys.version.split()[0],
            "phase": "P8",  # the whole pipeline runs, writers included
        },
        "pipeline_stages": list(PIPELINE_STAGES),
        "metrics": _metric_catalog(),
        "network": {
            # 'transit' (P7) is the merged walk + public-transport graph. It is
            # offered only when the run enables it (transit.enabled), which the app
            # reads from `config_schema` like every other setting.
            "modes": ["walk", "drive", "transit"],
            "engines": ["pandana", "networkx"],
            "transit": {
                "sources": ["auto", "gtfs", "osm"],
                "note": (
                    "GTFS is exact; the OSM fallback has no timetables, so its headways are "
                    "assumed from config and the run is stamped transit_source='osm_assumed'"
                ),
                "service_window_note": (
                    "headway = window_minutes / n_trips, so a *wider* window raises the average "
                    "headway and makes transit look less competitive: 06:00-09:00 blends the empty "
                    "6 a.m. into the 8 a.m. peak. Prefer running two narrow windows and comparing "
                    "them. `end <= start` means the window crosses midnight, so ('22:00','02:00') "
                    "and the GTFS spelling ('22:00','26:00') are one window; > 4 h warns, "
                    "> 24 h is rejected."
                ),
            },
            # Task E: how far the network reaches beyond the study boundary, and
            # which OD flows a wider network keeps (od_columns.scope).
            "extent": {
                "modes": ["boundary", "buffer", "polygon"],
                "default_buffer_m": NetworkExtentConfig().buffer_m,
                "od_scopes": ["auto", "all", "study", "touches_study", "network"],
            },
        },
        "travel_modes": {
            "modes": sorted(KNOWN_MODES),
            "default_factor": CrossModeConfig().factor,
            "factor_metrics": ["group_centred_exposure"],
        },
        "exclusive_spaces": {"default_min_intensity": ExclusiveSpacesConfig().min_intensity},
        "poi_presets": {name: {"tags": tags} for name, tags in DEFAULT_POI_PRESETS.items()},
        "demographics_default": {
            "attribute_source": default_schema.attribute_source,
            "attributes": [
                {"name": a.name, "kind": a.kind, "class_labels": a.class_labels} for a in default_schema.attributes
            ],
        },
        "input_presets": _input_presets(),
        "mode_shares": load_mode_share_table().as_json(),
        "config_schema": Settings.model_json_schema(),
        "input_layers": {
            "boundary": {"required": True, "formats": ["gpkg", "shp", "geojson"]},
            "demographics": {"required": True, "formats": ["gpkg", "shp", "geojson", "csv"]},
            "od_pairs": {"required": False, "formats": ["csv", "gpkg"]},
            # A local OSM extract: when given, the app sends it as network.osm_pbf_url and
            # streets + POIs are read from it instead of Overpass.
            "osm_extract": {"required": False, "formats": ["pbf"]},
            # Task E: a polygon (e.g. a metropolitan region) the network reaches out to.
            # When given, the app sends it as network.extent.polygon_path with mode "polygon".
            "network_extent": {"required": False, "formats": ["gpkg", "shp", "geojson"]},
        },
        "invariants": [
            "one enforced working CRS (UTM of the boundary); nothing downstream touches lat/lon",
            "'unreachable' is a typed result with a reason, never a silent zero",
            "OSM extracts are cached and pinned by snapshot_date for reproducibility",
            "a transit run built from OSM instead of GTFS is stamped 'osm_assumed' — "
            "invented headways are never presented as measured ones",
        ],
    }


# --------------------------------------------------------------------------- #
# run_pipeline — streamed on a worker thread                                   #
# --------------------------------------------------------------------------- #


def _planned_stages(has_od: bool, figures: bool = True) -> list[str]:
    """The ordered stages this run will actually execute (for a global % bar)."""
    out = []
    for stage in PIPELINE_STAGES:
        if stage in _OD_ONLY_STAGES and not has_od:
            continue
        if stage == "render_figures" and not figures:
            continue
        out.append(stage)
    return out


class _RunLogHandler(logging.Handler):
    """Forwards log records as ``log`` events for the duration of one run."""

    def __init__(self, run_id: Any) -> None:
        super().__init__(level=logging.INFO)
        self._run_id = run_id

    def emit(self, record: logging.LogRecord) -> None:
        # logging must never raise into the pipeline
        with contextlib.suppress(Exception):
            _event(
                self._run_id,
                "log",
                level=record.levelname,
                message=record.getMessage(),
                logger=record.name,
                ts=time.time(),
            )


def _pooled_segments(edge_table) -> int:
    """Reported segments per partition, each counted once however many separate modes were asked for."""
    pooled = edge_table[edge_table["mode"] == POOLED_MODE]
    return int(len(pooled[["category", "binding", "u", "v", "key"]].drop_duplicates()))


def _diversity_summary(diversity) -> dict[str, Any]:
    """Per binding, over the pooled rows only: a separate mode repeats people those already hold."""
    if diversity is None or diversity.empty:
        return {}
    out: dict[str, Any] = {}
    for binding, sub in diversity[diversity["mode"] == POOLED_MODE].groupby("binding"):
        values = sub["volume_weighted_social_diversity"].dropna()
        if len(values):
            out[str(binding)] = {
                "n": int(len(values)),
                "min": float(values.min()),
                "mean": float(values.mean()),
                "max": float(values.max()),
            }
    return out


def _number(value) -> float | None:
    """A JSON number, or ``None`` for an undefined one (JSON has no NaN)."""
    return float(value) if math.isfinite(value) else None


def _exclusive_summary(settings: Settings, summary) -> dict[str, Any] | None:
    if summary is None:
        return None
    rows = [
        {
            **{key: str(row[key]) for key in ("mode", "category", "binding", "attribute", "layer")},
            "group": str(row["class"]),
            "n_exclusive": int(row["n_exclusive"]),
            "n_segments": int(row["n_segments"]),
            **{key: _number(row[key]) for key in ("km_exclusive", "km", "share_km")},
        }
        for row in summary.to_dict(orient="records")
    ]
    return {"min_intensity": settings.metrics.exclusive_spaces.min_intensity, "rows": rows}


def _contact_matrices(contact) -> list[dict[str, Any]]:
    if contact is None or contact.empty:
        return []
    out = []
    keys = ["mode", "category", "binding", "attribute"]
    for values, sub in contact.groupby(keys, sort=False):
        matrix = contact_matrix(sub)
        out.append(
            {
                **{key: str(value) for key, value in zip(keys, values, strict=True)},
                "groups": [str(label) for label in matrix.index],
                "matrix": [[_number(value) for value in row] for row in matrix.to_numpy(dtype=float)],
            }
        )
    return out


def _assemble_result(settings: Settings, run: RunResult) -> dict[str, Any]:
    """The JSON reply for a finished run: counts, audits, provenance, artifacts.

    Everything here is JSON-native. ``provenance`` is the same stamp the writers
    put in ``segments.gpkg`` / ``metrics.xlsx``, minus the full settings dump (the
    host sent those settings).
    """
    state, population, routing, aggregation, od_spread = (
        run.state,
        run.population,
        run.routing,
        run.aggregation,
        run.od_spread,
    )
    origins = population.origins
    unresolved = int((~origins["demo_resolved"]).sum())
    led = aggregation.ledger
    conservation_ok = abs(led.emitted - led.deposited - led.unreachable) < 1e-6

    return {
        "crs": state.boundary.crs,
        "snapshot_date": osm_snapshot_date(settings),
        "phase": "P8",
        "counts": {
            "demographic_rows": int(len(state.demographics.gdf)),
            "demographic_kind": state.demographics.kind,
            "pois": int(len(state.pois.gdf)),
            "od_pairs": int(len(state.od_pairs.gdf)) if state.od_pairs else 0,
            "origins": int(len(origins)),
            "origins_unresolved": unresolved,
            "trajectories": int(len(routing.trajectories)),
            "segments": _pooled_segments(aggregation.edge_table),
            "partitions": int(len(aggregation.stats["partitions"])),
        },
        "reachability": routing.stats,  # per-binding reachable/unreachable + reasons + snapping audit
        "conservation": {
            "emitted": float(led.emitted),
            "deposited": float(led.deposited),
            "unreachable": float(led.unreachable),
            "ok": conservation_ok,
        },
        "diversity": _diversity_summary(aggregation.metrics.get("volume_weighted_social_diversity")),
        "exclusive_spaces": _exclusive_summary(settings, aggregation.summaries.get("exclusive_spaces")),
        "intergroup_contact": _contact_matrices(aggregation.metrics.get("intergroup_contact")),
        # P7.5. `null` is the ordinary case, not a failure: the analysis needs
        # per-class counts on each OD flow, which most inputs do not carry.
        "od_spread": (
            {
                "stats": od_spread.stats,
                "summary": od_spread.summary.to_dict(orient="records"),
                "overlap": od_spread.overlap_summary.to_dict(orient="records"),
            }
            if od_spread is not None
            else None
        ),
        "provenance": {
            k: v
            for k, v in build_provenance(
                settings,
                crs=state.boundary.crs,
                graphs=state.graphs,
                stats=aggregation.stats,
            ).items()
            if k != "settings_json"
        },
        "write_stats": run.outputs.stats,
        "artifacts": run.outputs.artifacts() + (run.figures.artifacts() if run.figures is not None else []),
        "figures": (
            {"basemap": run.figures.basemap, "failed": run.figures.failed} if run.figures is not None else None
        ),
    }


def _execute(run_id: Any, params: dict[str, Any], cancel_event: threading.Event) -> None:
    """Run the full pipeline (writers included), streaming progress/log.

    Emits a terminal ``result`` on success, or a terminal ``error`` (code
    ``"cancelled"`` for a user cancel, the ``SegXError.code`` for a typed fault,
    ``"internal"`` otherwise).
    """
    handler = _RunLogHandler(run_id)
    root = logging.getLogger()
    root.addHandler(handler)
    prev_level = root.level
    if prev_level > logging.INFO or prev_level == logging.NOTSET:
        root.setLevel(logging.INFO)

    try:
        od_path = params.get("od_pairs_path")
        planned = _planned_stages(has_od=od_path is not None)
        total = len(planned)

        def on_progress(ev: ProgressEvent) -> None:
            try:
                gi = planned.index(ev.stage)
            except ValueError:  # a stage not in the planned list — fall back to local index
                gi = ev.index
            _event(
                run_id,
                "progress",
                stage=ev.stage,
                index=gi,
                total=total,
                fraction=(gi + 1) / total if total else 0.0,
                message=ev.message,
            )

        cancel = cancel_event.is_set

        settings = Settings.load(params.get("config_path"), params.get("overrides") or None)
        dir_updates: dict[str, Any] = {}
        if params.get("output_dir"):
            dir_updates["output_dir"] = Path(params["output_dir"])
        if params.get("cache_dir"):
            dir_updates["cache_dir"] = Path(params["cache_dir"])
        if dir_updates:
            settings = settings.model_copy(update=dir_updates)
        # Now that the settings are known: the figures stage runs only when enabled.
        planned = _planned_stages(has_od=od_path is not None, figures=settings.figures.enabled)
        total = len(planned)

        boundary_path = params["boundary_path"]
        demographics_path = params["demographics_path"]
        cache_dir = Path(params["cache_dir"]) if params.get("cache_dir") else settings.cache_dir
        poi_fetcher = params.get("poi_fetcher", "auto")

        run = run_pipeline(
            settings,
            boundary_path=boundary_path,
            demographics_path=demographics_path,
            od_pairs_path=od_path,
            output_dir=settings.output_dir,
            cache_dir=cache_dir,
            poi_fetcher=poi_fetcher,
            progress=on_progress,
            cancel=cancel,
        )

        _ok(run_id, _assemble_result(settings, run))

    except OperationCancelled as exc:
        _err(run_id, "cancelled", exc.message, {"stage": exc.stage})
    except SegXError as exc:
        _err(run_id, exc.code, exc.message, exc.details)
    except KeyError as exc:  # a missing required param (e.g. boundary_path)
        _err(run_id, "rpc.bad_params", f"missing required parameter: {exc}", {})
    except Exception as exc:  # noqa: BLE001 - the boundary must not leak a stack trace as a crash
        _err(run_id, "internal", str(exc), {"traceback": traceback.format_exc()})
    finally:
        root.removeHandler(handler)
        root.setLevel(prev_level)


# --------------------------------------------------------------------------- #
# Dispatch loop                                                                #
# --------------------------------------------------------------------------- #


def _reply_sync(msg_id: Any, fn: Callable[[], Any]) -> None:
    """Run a quick synchronous method and send its terminal reply or typed error."""
    try:
        result = fn()
    except SegXError as exc:
        _err(msg_id, exc.code, exc.message, exc.details)
    except KeyError as exc:  # a missing required param (e.g. path)
        _err(msg_id, "rpc.bad_params", f"missing required parameter: {exc}", {})
    except Exception as exc:  # noqa: BLE001 - never crash the dispatch loop
        _err(msg_id, "internal", str(exc), {"traceback": traceback.format_exc()})
    else:
        _ok(msg_id, result)


def _stdin_lines() -> Iterator[str]:
    """Request lines from the protocol input (see :func:`_claim_stdin`)."""
    yield from _protocol_in or sys.stdin


def serve() -> None:
    """Read requests from stdin until EOF or ``shutdown``; dispatch each one."""
    # QuackOSM (POIs from a local PBF) spawns worker processes; in the frozen
    # PyInstaller binary each worker re-enters here and must not start a server.
    multiprocessing.freeze_support()
    _configure_stdio()
    _claim_stdout()  # native libraries must not write into the protocol channel
    _claim_stdin()  # ...nor block on the protocol input while their DLLs load
    logging.captureWarnings(True)  # route warnings.warn(...) into the log stream
    runs: dict[Any, threading.Event] = {}

    _send({"event": "ready", "engine": "segx", "version": _engine_version()})

    for raw in _stdin_lines():
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _err(None, "rpc.parse_error", f"invalid JSON: {exc}", {})
            continue

        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "describe":
            _ok(msg_id, _describe())
        elif method == "ping":
            _ok(msg_id, "pong")
        elif method == "inspect_layer":
            _reply_sync(msg_id, lambda p=params: inspect_layer(p["path"]))
        elif method == "od_modes":
            _reply_sync(msg_id, lambda p=params: od_modes(p["path"], p["mode_column"]))
        elif method == "mode_share_preview":
            _reply_sync(
                msg_id,
                lambda p=params: preview_mode_share(
                    p["config"], centroid=p.get("centroid"), population=p.get("population")
                ),
            )
        elif method == "get_layer_preview":
            _reply_sync(
                msg_id,
                lambda p=params: layer_preview(
                    p["path"], int(p.get("max_features", 1000)), endpoints=p.get("endpoints")
                ),
            )
        elif method == "cancel":
            target = params.get("runId")
            event = runs.get(target)
            if event is not None:
                event.set()
            _ok(msg_id, {"cancelling": target, "known": event is not None})
        elif method == "run_pipeline":
            event = threading.Event()
            runs[msg_id] = event

            def _worker(rid: Any = msg_id, p: dict[str, Any] = params, ev: threading.Event = event) -> None:
                try:
                    _execute(rid, p, ev)
                finally:
                    runs.pop(rid, None)

            threading.Thread(target=_worker, name=f"segx-run-{msg_id}", daemon=True).start()
        elif method == "shutdown":
            _ok(msg_id, "bye")
            break
        else:
            _err(msg_id, "rpc.unknown_method", f"unknown method {method!r}", {"method": method})


if __name__ == "__main__":
    serve()
