"""Load user-supplied origin → destination pairs (CSV or GeoPackage).

There is **no fixed schema** — :class:`~segx.config.ODColumnMapping` declares
which columns mean what. For each endpoint (origin and destination) we try, in
order:

1. a **geometry column** (only meaningful when the file is a GeoPackage and its
   active geometry column matches the mapping);
2. a **WKT column** of point strings;
3. a **lon + lat** pair of numeric columns;
4. an **id-reference column** — values are IDs that join to the demographics
   ``polygon_id_column`` (e.g. census-block ``hGEOID``/``wGEOID``); the endpoint
   becomes the representative point of the matching geometry. Requires the
   ``demographics`` argument;
5. an **address column** — geocoded; deferred (raises ``NotImplementedError``).

If a column listed in the mapping doesn't exist in the file, we silently skip
to the next strategy — so the user can leave most defaults in place and just
supply *any one* of (geom | WKT | lon+lat | id-ref) per endpoint.

``category``, ``mode``, ``weight`` and ``origin_id`` columns are likewise
optional; missing ones fall back to the mapping's ``default_*`` values (and
``mode`` defaults to :meth:`ODColumnMapping.mode_for` of the row's category).

Trip purposes are **pooled** by default (``od_columns.split_by_category = False``):
once the purpose has picked each row's default mode, ``category`` becomes
:data:`POOLED_CATEGORY` on every row and the original value moves to
``trip_purpose``. Everything downstream partitions on ``category``, so this one
column decides it for the spread analysis, routing, aggregation and metrics.
:attr:`LoadedODPairs.purpose_info` records what was pooled.

With no mode column and ``od_columns.default_mode_split.enabled`` (task M2),
flows are distributed over walk / transit / drive with documented shares
(:mod:`segx.data.mode_shares`) instead:

* ``split`` — each flow becomes one row per mode with ``weight × shareₘ``; the
  per-class count columns (``attribute_source == "od"``) are scaled by the same
  share, so every origin's and every flow's class mass is conserved. Each row
  carries ``mode_share`` so a caller that deposits the *origin's* vector instead
  (``attribute_source == "demographics"``) can scale it too.
* ``assign`` — each flow keeps its row and gets one mode, drawn by a stable hash
  of ``(origin_id, dest_id, category)`` against the cumulative shares: no seed,
  the same file always gives the same modes.

Where the modes came from is recorded on :attr:`LoadedODPairs.mode_info`
(provenance ``od_mode_source``, invariant #7).

Task E2: given the run's :class:`~segx.io.boundary.LoadedBoundary`, flows are
kept by where their ends fall (``od_columns.scope``: study area, network area —
see :class:`~segx.config.ODColumnMapping`) *before* any split, and every row
carries ``origin_in_study`` / ``dest_in_study``. What was kept and dropped, and
how many kept origins outside the city have no demographics to draw a class
vector from, is recorded on :attr:`LoadedODPairs.scope_info`.

If OD pairs are supplied, their distinct origins become *the* origin set —
nothing is synthesised from demographics (see :mod:`segx.population.origins`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt as shp_wkt

from segx.errors import EmptyInputError, GeometryError, InputFileNotFoundError, SchemaError
from segx.io._geometry import representative_points
from segx.io.demographics import class_columns_for

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import ODColumnMapping, Settings
    from segx.data.mode_shares import ResolvedModeShare
    from segx.io.boundary import LoadedBoundary
    from segx.io.demographics import LoadedDemographics


Side = Literal["origin", "dest"]

#: ``category`` of every OD flow when trip purposes are pooled.
POOLED_CATEGORY = "all"
#: How many purposes ``purpose_info`` counts one by one (the largest). A column
#: mapped by mistake, an id for instance, must not flood the output metadata.
_MAX_PURPOSES_LISTED = 50


@dataclass(frozen=True, slots=True)
class LoadedODPairs:
    """Validated, reprojected OD pairs.

    The active geometry on :attr:`gdf` is the **origin** point; the destination
    point lives on a parallel column ``dest_geom`` (also in the working CRS).
    Other columns: ``origin_id`` (str), ``dest_id`` (str), ``category`` (str,
    :data:`POOLED_CATEGORY` unless ``split_by_category``), ``trip_purpose`` (str,
    the row's own category),
    ``mode`` (str), ``weight`` (float), ``mode_share`` (float, 1.0 unless a
    ``split`` divided the flow).

    :attr:`mode_info` says where ``mode`` came from: ``source`` (the provenance
    stamp ``od_mode_source``), and for a regional default the shares, method,
    table key and how many file rows became how many flows.

    :attr:`purpose_info` says whether trip purposes were pooled, where they came
    from, and how many kept flows (before a mode split) each one has.
    """

    gdf: gpd.GeoDataFrame
    mode_info: dict[str, Any] = field(default_factory=dict)
    scope_info: dict[str, Any] = field(default_factory=dict)
    purpose_info: dict[str, Any] = field(default_factory=dict)


def _endpoint_columns(
    mapping: ODColumnMapping, side: Side
) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
    if side == "origin":
        return (
            mapping.origin_geom,
            mapping.origin_wkt,
            mapping.origin_lon,
            mapping.origin_lat,
            mapping.origin_id_ref,
            mapping.origin_address,
        )
    return (
        mapping.dest_geom,
        mapping.dest_wkt,
        mapping.dest_lon,
        mapping.dest_lat,
        mapping.dest_id_ref,
        mapping.dest_address,
    )


def _id_geometry_lookup(demographics: LoadedDemographics) -> tuple[dict[str, object], str]:
    """Map each demographics ``id`` to its representative point (working CRS).

    Returns the mapping plus the working CRS string the points carry, so the
    id-reference branch can declare the right CRS on the resulting GeoSeries.
    """
    g = demographics.gdf
    pts = representative_points(g.geometry)
    crs = str(g.crs)
    return dict(zip(g["id"].astype(str), pts.to_numpy(), strict=True)), crs


def _resolve_endpoint(
    df: pd.DataFrame | gpd.GeoDataFrame,
    mapping: ODColumnMapping,
    side: Side,
    *,
    embedded_crs: str | None,
    fallback_crs: str,
    id_lookup: dict[str, object] | None,
    id_lookup_crs: str | None,
) -> gpd.GeoSeries:
    """Build a GeoSeries of point geometries for one endpoint side."""
    geom_col, wkt_col, lon_col, lat_col, id_ref_col, addr_col = _endpoint_columns(mapping, side)
    cols = set(df.columns)

    if isinstance(df, gpd.GeoDataFrame) and df.geometry.name == geom_col:
        crs = embedded_crs or fallback_crs
        return gpd.GeoSeries(df.geometry.to_numpy(), crs=crs)
    if wkt_col in cols:
        pts = df[wkt_col].apply(shp_wkt.loads)
        return gpd.GeoSeries(pts.to_numpy(), crs=fallback_crs)
    if lon_col in cols and lat_col in cols:
        pts = gpd.points_from_xy(df[lon_col].astype(float), df[lat_col].astype(float))
        return gpd.GeoSeries(pts, crs=fallback_crs)
    if id_ref_col in cols:
        if id_lookup is None:
            raise SchemaError(
                f"{side} given by id-reference column {id_ref_col!r}, but no demographics "
                "geometry was supplied to resolve those IDs against. Pass the loaded "
                "demographics to load_od_pairs.",
                details={"side": side, "id_ref_column": id_ref_col},
            )
        ids = df[id_ref_col].astype(str)
        resolved = ids.map(id_lookup)
        unmatched = sorted(set(ids[resolved.isna()]))
        if unmatched:
            raise SchemaError(
                f"{len(unmatched)} {side} id-reference value(s) in column {id_ref_col!r} "
                f"match no demographics geometry id (e.g. {unmatched[:5]}). Every OD "
                "endpoint id must exist in the demographics file.",
                details={"side": side, "id_ref_column": id_ref_col, "unmatched_sample": unmatched[:20]},
            )
        return gpd.GeoSeries(resolved.to_numpy(), crs=id_lookup_crs or fallback_crs)
    if addr_col in cols:
        raise NotImplementedError(
            f"{side} resolution by address ({addr_col!r}) requires geocoding; that is "
            f"deferred to a later phase. Provide {wkt_col!r} or {lon_col!r}+{lat_col!r} "
            "in the OD file for now."
        )
    # Only the strategies the mapping actually uses (None = "not used").
    tried = [c for c in (geom_col, wkt_col, lon_col, lat_col, id_ref_col, addr_col) if c is not None]
    raise SchemaError(
        f"could not resolve {side} location in the OD file: none of the mapped columns "
        f"{tried} are present. Available columns: {sorted(map(str, cols))}",
        details={"side": side, "tried": tried, "available": sorted(map(str, cols))},
    )


def _coordinate_ids(points: gpd.GeoSeries, precision_m: float) -> pd.Series:
    """Destination identity derived from the location, for files that name none.

    Two flows ending at the same place must count as **one** destination, or the
    per-origin destination count in :mod:`segx.analysis.od_spread` degenerates
    into a row count and every class trivially "reaches" as many places as it has
    rows. Absent an id column, the place itself is the identity: the coordinates
    snapped to a ``precision_m`` grid (metres — the points are already in the
    working CRS). The label keeps the snapped coordinates rather than an opaque
    counter so a destination can be found on a map from the table alone.
    """
    import numpy as np

    precision = float(precision_m) if precision_m > 0 else 1.0
    xs = np.round(points.x.to_numpy() / precision) * precision
    ys = np.round(points.y.to_numpy() / precision) * precision
    return pd.Series([f"@{x:.0f},{y:.0f}" for x, y in zip(xs, ys, strict=True)], name="dest_id")


def _validate_points(series: gpd.GeoSeries, side: Side) -> None:
    """Geometries must be non-null and Point — anything else is a load error."""
    if series.isna().any():
        raise GeometryError(f"OD pairs contain null {side} geometries", details={"side": side})
    bad = {t for t in series.geom_type if t != "Point"}
    if bad:
        raise GeometryError(
            f"OD {side} geometries must be Point; got {sorted(bad)}. "
            "Lines/polygons are not a meaningful trajectory endpoint.",
            details={"side": side, "types": sorted(bad)},
        )


def load_od_pairs(
    path: str | Path,
    settings: Settings,
    *,
    working_crs: str,
    demographics: LoadedDemographics | None = None,
    mode_share: ResolvedModeShare | None = None,
    boundary: LoadedBoundary | None = None,
) -> LoadedODPairs:
    """Read an OD-pairs file applying the configured column mapping.

    ``demographics`` is only needed when an endpoint is given by id-reference
    (``origin_id_ref`` / ``dest_id_ref``): its geometry is the id → point lookup.
    When demographic attributes are sourced from the OD file
    (``settings.demographics.attribute_source == 'od'``), the schema's per-class
    columns are carried through onto the returned frame so
    :mod:`segx.population.attributes` can sum them per origin.

    ``mode_share`` is the already-resolved default split (the orchestrator
    resolves it against the study area before building graphs). When it is
    ``None`` but a split is needed, it is resolved here without a location —
    fine for an explicit region or shares, a typed error for ``region='auto'``.

    ``boundary`` (Task E2) applies ``od_columns.scope``; without it every row is
    kept and no ``*_in_study`` flag is set (direct callers, older tests).
    """
    path = Path(path)
    if not path.exists():
        raise InputFileNotFoundError(f"OD pairs file not found: {path}", details={"path": str(path)})
    mapping = settings.od_columns
    fallback_crs = settings.crs.geographic_crs

    if path.suffix.lower() == ".csv":
        df: pd.DataFrame | gpd.GeoDataFrame = pd.read_csv(path)
        embedded_crs: str | None = None
    else:
        df = gpd.read_file(path)
        embedded_crs = str(df.crs) if df.crs is not None else None

    if len(df) == 0:
        raise EmptyInputError(f"OD pairs file is empty: {path}", details={"path": str(path)})

    id_lookup: dict[str, object] | None = None
    id_lookup_crs: str | None = None
    if demographics is not None:
        id_lookup, id_lookup_crs = _id_geometry_lookup(demographics)

    endpoint_kwargs = {
        "embedded_crs": embedded_crs,
        "fallback_crs": fallback_crs,
        "id_lookup": id_lookup,
        "id_lookup_crs": id_lookup_crs,
    }
    origin = _resolve_endpoint(df, mapping, "origin", **endpoint_kwargs)
    dest = _resolve_endpoint(df, mapping, "dest", **endpoint_kwargs)
    _validate_points(origin, "origin")
    _validate_points(dest, "dest")

    origin_proj = origin.to_crs(working_crs)
    dest_proj = dest.to_crs(working_crs)

    cols = set(df.columns)
    n = len(df)

    if mapping.origin_id in cols:
        origin_id = df[mapping.origin_id].astype(str).reset_index(drop=True)
    elif mapping.origin_id_ref in cols:
        # No explicit origin_id, but the origin is placed by id-reference — that
        # reference *is* the origin identity (e.g. LODES ``hGEOID``), so flows
        # from the same home block collapse to one distinct origin.
        origin_id = df[mapping.origin_id_ref].astype(str).reset_index(drop=True)
    else:
        origin_id = pd.Series([str(i) for i in range(n)], name="origin_id")

    if mapping.dest_id in cols:
        dest_id = df[mapping.dest_id].astype(str).reset_index(drop=True)
    elif mapping.dest_id_ref in cols:
        # Same reasoning as the origin: the reference that *placed* the endpoint
        # is its identity (LODES ``wGEOID``), so every flow into a work block is
        # one destination, however many home blocks send workers to it.
        dest_id = df[mapping.dest_id_ref].astype(str).reset_index(drop=True)
    else:
        dest_id = _coordinate_ids(dest_proj, mapping.dest_id_precision_m)

    if mapping.category in cols:
        category = df[mapping.category].astype(str).reset_index(drop=True)
    else:
        category = pd.Series([mapping.default_category] * n)

    split_cfg = mapping.default_mode_split
    regional: ResolvedModeShare | None = None
    if mapping.mode in cols:
        mode = df[mapping.mode].astype(str).reset_index(drop=True)
        mode_info: dict[str, Any] = {"source": f"column:{mapping.mode}"}
    elif split_cfg.enabled:
        if mode_share is None:
            from segx.data.mode_shares import resolve_mode_share

            mode_share = resolve_mode_share(split_cfg)
        regional = mode_share
        mode = pd.Series([""] * n)  # filled by _apply_mode_share below
        mode_info = {"source": regional.od_mode_source}
    else:
        mode = category.map(mapping.mode_for)
        mode_info = {
            "source": "single_default:" + ",".join(f"{c}={m}" for c, m in sorted(_single_modes(mapping, category)))
        }

    if mapping.weight in cols:
        weight = df[mapping.weight].astype(float).reset_index(drop=True)
    else:
        weight = pd.Series([mapping.default_weight] * n, dtype=float)

    out = gpd.GeoDataFrame(
        {
            "origin_id": origin_id,
            "dest_id": dest_id,
            "category": category,
            "mode": mode,
            "weight": weight,
            "dest_geom": dest_proj.reset_index(drop=True).to_numpy(),
        },
        geometry=origin_proj.reset_index(drop=True),
        crs=working_crs,
    )

    # Carry through the schema's per-class count columns when demographics are
    # sourced from this OD file (LODES-style). population.attributes sums them
    # per distinct origin. Missing class columns are tolerated here and surface
    # as a typed fault later, where the offending origin can be named.
    if settings.demographics.attribute_source == "od":
        for attr in settings.demographics.attributes:
            for col in class_columns_for(attr):
                if col in cols:
                    out[col] = df[col].astype(float).reset_index(drop=True)

    scope_info: dict[str, Any] = {}
    if boundary is not None:
        out, scope_info = _apply_scope(out, boundary, settings, demographics)

    purpose_info = _purpose_info(out["category"], mapping, from_column=mapping.category in cols)

    out["mode_share"] = 1.0
    if regional is not None:
        class_cols = [
            col
            for attr in settings.demographics.attributes
            for col in class_columns_for(attr)
            if settings.demographics.attribute_source == "od" and col in out.columns
        ]
        n_in_file = len(out)
        out = _apply_mode_share(out, regional, class_cols)
        mode_info.update(
            {
                "method": regional.method,
                "key": regional.key,
                "table_source": regional.source,
                "shares": dict(regional.shares),
                "matched_city": regional.matched_city,
                "matched_km": regional.matched_km,
                "population": regional.population,
                "n_flows_in_file": n_in_file,
                "n_flows_routed": len(out),
            }
        )

    # Last on purpose: the default mode and the ``assign`` draw above still read
    # the purpose, so pooling changes no flow's mode or route.
    out["trip_purpose"] = out["category"]
    if not mapping.split_by_category:
        out["category"] = POOLED_CATEGORY

    return LoadedODPairs(gdf=out, mode_info=mode_info, scope_info=scope_info, purpose_info=purpose_info)


def _purpose_info(purpose: pd.Series, mapping: ODColumnMapping, *, from_column: bool) -> dict[str, Any]:
    """The ``od_purposes`` provenance stamp: pooled or not, and the flows per purpose."""
    counts = purpose.value_counts()
    return {
        "pooled": not mapping.split_by_category,
        "source": f"column:{mapping.category}" if from_column else f"default:{mapping.default_category}",
        "n_purposes": int(len(counts)),
        "n_flows_by_purpose": {str(p): int(n) for p, n in counts.head(_MAX_PURPOSES_LISTED).items()},
    }


def resolve_scope(settings: Settings, boundary: LoadedBoundary) -> str:
    """``od_columns.scope`` with ``"auto"`` resolved against the network extent."""
    scope = settings.od_columns.scope
    if scope == "auto":
        return "touches_study" if boundary.extended else "all"
    return scope


def _apply_scope(
    out: gpd.GeoDataFrame,
    boundary: LoadedBoundary,
    settings: Settings,
    demographics: LoadedDemographics | None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Keep the rows ``od_columns.scope`` asks for; count the rest (Task E2)."""
    scope = resolve_scope(settings, boundary)
    dest = gpd.GeoSeries(out["dest_geom"].to_numpy(), crs=out.crs)
    o_study = out.geometry.covered_by(boundary.geometry).to_numpy()
    d_study = dest.covered_by(boundary.geometry).to_numpy()
    if boundary.extended:
        o_net = out.geometry.covered_by(boundary.network_geometry).to_numpy()
        d_net = dest.covered_by(boundary.network_geometry).to_numpy()
    else:
        o_net, d_net = o_study, d_study
    in_net = o_net & d_net
    touches = o_study | d_study

    if scope == "all":
        keep = np.ones(len(out), dtype=bool)
    elif scope == "study":
        keep = o_study & d_study
    elif scope == "touches_study":
        keep = touches & in_net
    else:  # network
        keep = in_net

    weight = out["weight"].to_numpy(dtype=float)
    dropped_net = ~keep & ~in_net
    dropped_study = ~keep & in_net
    info: dict[str, Any] = {
        "scope": scope,
        "requested": settings.od_columns.scope,
        "n_flows_in_file": len(out),
        "n_flows_kept": int(keep.sum()),
        "n_dropped_outside_network": int(dropped_net.sum()),
        "n_dropped_outside_study": int(dropped_study.sum()),
        "weight_in_file": float(weight.sum()),
        "weight_kept": float(weight[keep].sum()),
        "n_kept_origin_outside_study": int((keep & ~o_study).sum()),
        "n_kept_dest_outside_study": int((keep & ~d_study).sum()),
        "n_kept_outside_network": int((keep & ~in_net).sum()),
        "n_kept_not_touching_study": int((keep & ~touches).sum()),
    }

    if keep.sum() == 0:
        raise EmptyInputError(
            f"no OD flow is left with od_columns.scope = {scope!r}: of {len(out)} rows, "
            f"{info['n_dropped_outside_network']} have an end outside the network area and "
            f"{info['n_dropped_outside_study']} do not reach the study area as the scope requires.",
            details=info,
        )

    kept = out.loc[keep].copy()
    kept["origin_in_study"] = o_study[keep]
    kept["dest_in_study"] = d_study[keep]
    kept = kept.reset_index(drop=True)

    # An origin outside the city is placed by the OD file, but its class vector
    # comes from the demographics layer when attribute_source == "demographics":
    # a polygon layer of the city alone leaves those origins unresolved (NaN,
    # flagged no_demographics — invariant #2). Count them so it is visible.
    info["n_kept_outside_origins_without_demographics"] = 0
    if demographics is not None and settings.demographics.attribute_source == "demographics":
        known = set(demographics.gdf["id"].astype(str))
        outside = ~kept["origin_in_study"].to_numpy()
        missing = outside & ~kept["origin_id"].astype(str).isin(known).to_numpy()
        n_missing = int(missing.sum())
        info["n_kept_outside_origins_without_demographics"] = n_missing
        if n_missing:
            n_origins = kept.loc[missing, "origin_id"].nunique()
            warnings.warn(
                f"{n_missing} kept OD flow(s) from {n_origins} origin(s) outside the study area have no "
                "matching row in the demographics layer; their class vector is unknown and they deposit "
                "nothing (flagged no_demographics). Give a demographics layer that covers the network area, "
                "or class columns on the OD file (attribute_source = 'od').",
                UserWarning,
                stacklevel=3,
            )
    return kept, info


def _single_modes(mapping: ODColumnMapping, category: pd.Series) -> set[tuple[str, str]]:
    """``(category, mode)`` pairs the single-mode default actually used."""
    return {(str(c), mapping.mode_for(str(c))) for c in category.unique()}


def _assign_draw(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """A uniform draw in ``[0, 1)`` per flow, from a stable hash of its identity.

    ``pd.util.hash_pandas_object`` is deterministic for a fixed hash key (its
    default), so a file assigns the same modes in every run and on every
    machine — no seed to pin, and reordering the file changes nothing.
    """
    keys = gdf[["origin_id", "dest_id", "category"]].astype(str)
    hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy(dtype=np.uint64)
    return (hashed >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _apply_mode_share(gdf: gpd.GeoDataFrame, resolved: ResolvedModeShare, class_cols: list[str]) -> gpd.GeoDataFrame:
    """Give every flow its mode(s) from ``resolved`` (``split`` or ``assign``)."""
    modes = [m for m, s in resolved.shares.items() if s > 0]
    shares = np.array([resolved.shares[m] for m in modes], dtype=float)
    if resolved.method == "assign":
        cumulative = np.cumsum(shares / shares.sum())
        cumulative[-1] = 1.0  # rounding must never leave a draw unassigned
        picks = np.searchsorted(cumulative, _assign_draw(gdf), side="right")
        out = gdf.copy()
        out["mode"] = [modes[i] for i in picks]
        return out

    # split: one row per (flow, mode), flows kept in file order.
    parts = []
    for mode, share in zip(modes, shares, strict=True):
        part = gdf.copy()
        part["mode"] = mode
        part["weight"] = part["weight"] * share
        part["mode_share"] = share
        for col in class_cols:
            part[col] = part[col] * share
        part["_flow"] = np.arange(len(gdf))
        parts.append(part)
    out = pd.concat(parts, ignore_index=True).sort_values("_flow", kind="stable")
    out = out.drop(columns="_flow").reset_index(drop=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)


def od_has_mode_column(path: str | Path, mapping: ODColumnMapping) -> bool:
    """Whether the OD file has the mapped mode column (reads the header only)."""
    if mapping.mode is None:
        return False
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return mapping.mode in pd.read_csv(path, nrows=0).columns
    import pyogrio

    return mapping.mode in list(pyogrio.read_info(path)["fields"])


def origin_points(loaded: LoadedODPairs) -> gpd.GeoDataFrame:
    """Distinct origins, used by :mod:`segx.population.origins` to build the
    origin set when OD pairs are supplied (nothing is synthesised from
    demographics in that branch)."""
    g = loaded.gdf[["origin_id", "geometry"]].drop_duplicates(subset="origin_id")
    return g.reset_index(drop=True)


__all__ = ["LoadedODPairs", "load_od_pairs", "od_has_mode_column", "origin_points", "resolve_scope"]
