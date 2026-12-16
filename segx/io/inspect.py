"""Cheap, display-only layer inspection for the host app's Setup screen.

Two read-only helpers behind the ``inspect_layer`` / ``get_layer_preview`` RPC
methods, so the desktop app needs no GDAL of its own:

* :func:`inspect_layer` — header facts (CRS, feature count, geometry kind,
  WGS84 bbox, driver) from :func:`pyogrio.read_info`, plus the attribute
  columns with their value type and a few sample values, so the app can ask
  the user which column means what; no geometry is loaded.
* :func:`layer_preview` — up to ``max_features`` features as lightweight WGS84
  GeoJSON for drawing a preview map: all of them when the layer is that small,
  else a sample spread over the whole layer (seeded, so it is stable). Given
  the OD column mapping (``endpoints``), a table of OD pairs is drawn too: a
  sample of flows as origin → destination lines (or origin points).

An OSM extract (``.osm.pbf``) is answered from its header alone — its coverage
box and snapshot date — since reading its features means reading the file.

Neither feeds the pipeline: a run always re-reads its inputs through the real
loaders (``io.boundary``, ``io.demographics``, …). A layer without a CRS is
reported as ``crs = None`` and *displayed* as if it were WGS84 — the same
explicit assumption the loaders make (``crs.geographic_crs``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pyogrio
from pyogrio.errors import DataLayerError, DataSourceError
from pyproj import CRS, Transformer
from shapely.geometry import box as shapely_box

from segx.errors import InputError, InputFileNotFoundError

#: CRS a layer without one is displayed in (matches ``CRSConfig.geographic_crs``).
_DISPLAY_CRS = "EPSG:4326"

#: Non-geometry columns carried into preview properties (keeps the reply small).
_MAX_PREVIEW_PROPERTIES = 5

#: Simplification tolerance as a fraction of the layer's larger WGS84 extent.
_SIMPLIFY_FRACTION = 1 / 2000

#: Sample values reported per column, so the app can show what a column holds.
_COLUMN_SAMPLE = 3

#: Preview coordinates are snapped to this grid (degrees, ≈ 1 m): halves the reply, invisible on a map.
_PREVIEW_GRID_DEG = 1e-5

#: Seed of the preview sample — the same file always previews the same features.
_SAMPLE_SEED = 0

#: CSV rows read to infer column types (pandas infers from what it reads).
_CSV_TYPE_ROWS = 200


def _info(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise InputFileNotFoundError(f"layer file not found: {path}", details={"path": str(path)})
    try:
        return pyogrio.read_info(path, force_feature_count=True, force_total_bounds=True)
    except (DataSourceError, DataLayerError) as exc:
        raise InputError(f"cannot read layer: {path}: {exc}", details={"path": str(path)}) from exc


def _crs_label(raw: str | None) -> str | None:
    """``"EPSG:31982"`` when the CRS has an authority code, else its PROJ string."""
    if not raw:
        return None
    crs = CRS.from_user_input(raw)
    authority = crs.to_authority()
    return f"{authority[0]}:{authority[1]}" if authority else crs.to_string()


def _geometry_kind(raw: str | None) -> str:
    """Collapse an OGR geometry type name to POINT / LINE / POLYGON / TABLE."""
    if not raw:
        return "TABLE"
    name = raw.lower()
    if "point" in name:
        return "POINT"
    if "line" in name:
        return "LINE"
    if "polygon" in name:
        return "POLYGON"
    return "TABLE"


def _bbox_wgs84(info: dict[str, Any]) -> list[float] | None:
    bounds = info.get("total_bounds")
    if bounds is None or not all(math.isfinite(b) for b in bounds):
        return None
    source = info.get("crs") or _DISPLAY_CRS
    transformer = Transformer.from_crs(source, _DISPLAY_CRS, always_xy=True)
    return [float(v) for v in transformer.transform_bounds(*bounds)]


def _value_type(dtype: Any) -> str:
    """Collapse a pandas dtype to number / text / boolean / datetime / other."""
    import pandas as pd

    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(dtype):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        return "text"
    return "other"


def _columns(path: str | Path, info: dict[str, Any]) -> list[dict[str, Any]]:
    """Attribute columns with their value type and up to ``_COLUMN_SAMPLE`` sample values.

    Types are read the way the loaders will read the file: a CSV goes through
    ``pandas.read_csv`` like ``io.od_pairs`` does (GDAL's CSV driver reports every
    field as text), anything else through pyogrio like ``geopandas.read_file``.
    """
    import pandas as pd

    try:
        if str(info.get("driver")) == "CSV":
            frame = pd.read_csv(path, nrows=_CSV_TYPE_ROWS)
        else:
            frame = pyogrio.read_dataframe(path, max_features=_COLUMN_SAMPLE, read_geometry=False)
    except (DataSourceError, DataLayerError, ValueError, OSError) as exc:
        raise InputError(f"cannot read layer columns: {path}: {exc}", details={"path": str(path)}) from exc
    return [
        {
            "name": str(name),
            "type": _value_type(frame[name].dtype),
            "sample": [_scalar(v) for v in frame[name].head(_COLUMN_SAMPLE)],
        }
        for name in frame.columns
    ]


def _is_osm_extract(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".pbf"


def _inspect_osm_extract(path: str | Path) -> dict[str, Any]:
    """An ``.osm.pbf`` is read from its header only: counting its features (or
    letting pyogrio's OSM driver do it) would read the whole file."""
    from segx.network.pbf import read_header

    header = read_header(path)
    return {
        "crs": "EPSG:4326",
        "feature_count": 0,
        "geometry_type": "POLYGON",
        "bbox": list(header.bbox_wgs84) if header.bbox_wgs84 is not None else None,
        "driver": "OSM PBF",
        "columns": [],
        "geometry_column": None,
        "snapshot_date": header.timestamp,
    }


def _preview_osm_extract(path: str | Path) -> dict[str, Any]:
    """The extract's coverage box, so the map shows whether it contains the area."""
    from segx.network.pbf import read_header

    header = read_header(path)
    features = []
    if header.bbox_wgs84 is not None:
        features.append(
            {
                "type": "Feature",
                "geometry": shapely_box(*header.bbox_wgs84).__geo_interface__,
                "properties": {"name": Path(path).name, "snapshot_date": header.timestamp},
            }
        )
    return {"geometry_type": "POLYGON", "total_features": len(features), "features": features}


def inspect_layer(path: str | Path) -> dict[str, Any]:
    """Header facts about one input layer, without loading its geometry."""
    if _is_osm_extract(path):
        return _inspect_osm_extract(path)
    info = _info(path)
    kind = _geometry_kind(info.get("geometry_type"))
    return {
        "crs": _crs_label(info.get("crs")),
        "feature_count": int(info["features"]),
        "geometry_type": kind,
        "bbox": None if kind == "TABLE" else _bbox_wgs84(info),
        "driver": str(info.get("driver") or ""),
        "columns": _columns(path, info),
        # geopandas always exposes the active geometry as "geometry", whatever the
        # file calls it — that is the name an OD mapping (od_columns.origin_geom)
        # has to use.
        "geometry_column": None if kind == "TABLE" else "geometry",
    }


def od_modes(path: str | Path, mode_column: str) -> dict[str, Any]:
    """How many OD flows name each travel mode, and the graph each one routes on.

    Reads only ``mode_column`` (all rows — a 3-row sample cannot tell whether a
    file asks for transit). Labels are translated by the orchestrator's own
    alias table (``car`` → ``drive``, ``bus``/``subway`` → ``transit``), so the
    host learns which networks a run must build — and that transit has to be
    enabled — before it starts, instead of the run failing in P3.
    """
    import pandas as pd

    from segx.orchestrator import _OD_MODE_ALIAS

    path = Path(path)
    if not path.exists():
        raise InputFileNotFoundError(f"OD pairs file not found: {path}", details={"path": str(path)})
    try:
        if path.suffix.lower() == ".csv":
            values = pd.read_csv(path, usecols=[mode_column], dtype=str)[mode_column]
        else:
            values = pyogrio.read_dataframe(path, columns=[mode_column], read_geometry=False)[mode_column]
    except (ValueError, KeyError, DataSourceError, DataLayerError) as exc:
        raise InputError(
            f"cannot read column {mode_column!r} of {path}: {exc}",
            details={"path": str(path), "column": mode_column},
        ) from exc
    counts = values.dropna().astype(str).value_counts()
    return {
        "counts": {str(label): int(n) for label, n in counts.items()},
        "graph_modes": {str(label): _OD_MODE_ALIAS.get(str(label), str(label)) for label in counts.index},
        "missing": int(values.isna().sum()),
    }


def _scalar(value: Any) -> str | float | None:
    """JSON-safe scalar for a preview property or column sample (NaN/None → None).

    Integers stay integers so an id like a 15-digit census GEOID reads as itself.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):  # numpy scalar
        return _scalar(value.item())
    return str(value)


def _sample_fids(path: str | Path, total: int, n: int) -> list[int]:
    """``n`` feature ids spread over the layer (seeded), in file order."""
    import numpy as np

    fids = pyogrio.read_dataframe(path, read_geometry=False, columns=[], fid_as_index=True).index.to_numpy()
    rng = np.random.default_rng(_SAMPLE_SEED)
    return sorted(int(f) for f in rng.choice(fids, size=min(n, len(fids)), replace=False))


def _features(geoms: Any, rows: Any, columns: list[str]) -> list[dict[str, Any]]:
    import shapely

    geoms = shapely.set_precision(geoms.to_numpy(), _PREVIEW_GRID_DEG)
    out = []
    for geom, (_, row) in zip(geoms, rows.iterrows(), strict=True):
        out.append(
            {
                "type": "Feature",
                "geometry": geom.__geo_interface__,
                "properties": {str(c): _scalar(row[c]) for c in columns},
            }
        )
    return out


def layer_preview(
    path: str | Path,
    max_features: int = 1000,
    endpoints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Up to ``max_features`` features of a layer as simplified WGS84 GeoJSON.

    A layer with more features than that is *sampled* across the whole file
    (``sampled: true``) rather than cut at its first rows, which for a file
    sorted by place would show only part of the area. ``endpoints`` (the OD
    column mapping) draws a table of OD pairs — see :func:`_preview_od`.
    """
    if _is_osm_extract(path):
        return {**_preview_osm_extract(path), "sampled": False}
    if endpoints:
        return _preview_od(path, endpoints, max_features)
    info = _info(path)
    kind = _geometry_kind(info.get("geometry_type"))
    total = int(info["features"])
    result: dict[str, Any] = {
        "geometry_type": kind,
        "total_features": total,
        "features": [],
        "sampled": False,
    }
    if kind == "TABLE" or max_features <= 0:
        return result

    try:
        if total > max_features:
            gdf = pyogrio.read_dataframe(path, fids=_sample_fids(path, total, max_features))
            result["sampled"] = True
        else:
            gdf = pyogrio.read_dataframe(path)
    except (DataSourceError, DataLayerError) as exc:
        raise InputError(f"cannot read layer: {path}: {exc}", details={"path": str(path)}) from exc
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        return result
    if gdf.crs is None:
        gdf = gdf.set_crs(_DISPLAY_CRS)
    gdf = gdf.to_crs(_DISPLAY_CRS)

    geoms = gdf.geometry
    if kind != "POINT":
        minx, miny, maxx, maxy = geoms.total_bounds
        tolerance = max(maxx - minx, maxy - miny) * _SIMPLIFY_FRACTION
        if tolerance > 0:
            geoms = geoms.simplify(tolerance, preserve_topology=True)

    columns = [c for c in gdf.columns if c != gdf.geometry.name][:_MAX_PREVIEW_PROPERTIES]
    result["features"] = _features(geoms, gdf, columns)
    return result


def _endpoint_points(
    df: Any, spec: dict[str, Any], side: str, ref: dict[str, Any] | None
) -> Any:
    """WGS84 points of one OD endpoint, built the way the OD loader builds them.

    ``spec`` is ``{"method": "lonlat", "lon", "lat"}``, ``{"method": "wkt",
    "column"}``, ``{"method": "idref", "column"}`` (the id of a polygon in the
    ``ref_path`` layer, placed on its representative point) or
    ``{"method": "geometry"}`` (the file's own geometry). A value that cannot be
    placed gives a missing point; the flow is then left out of the preview.
    """
    import geopandas as gpd
    import pandas as pd
    from shapely import wkt as shp_wkt

    from segx.io._geometry import representative_points

    def need(col: Any) -> str:
        if not isinstance(col, str) or col not in df.columns:
            raise InputError(
                f"{side} column {col!r} not in the OD file",
                details={"side": side, "column": col},
            )
        return col

    method = spec.get("method")
    if method == "geometry":
        if not isinstance(df, gpd.GeoDataFrame):
            raise InputError(f"{side} given by geometry, but the OD file has none", details={"side": side})
        geoms = df.geometry if df.crs is not None else df.geometry.set_crs(_DISPLAY_CRS)
        return representative_points(geoms.to_crs(_DISPLAY_CRS))
    if method == "lonlat":
        lon = pd.to_numeric(df[need(spec.get("lon"))], errors="coerce")
        lat = pd.to_numeric(df[need(spec.get("lat"))], errors="coerce")
        return gpd.GeoSeries(gpd.points_from_xy(lon, lat), index=df.index, crs=_DISPLAY_CRS)
    if method == "wkt":
        def parse(v: Any) -> Any:
            try:
                return shp_wkt.loads(v) if isinstance(v, str) else None
            except Exception:  # noqa: BLE001 — a bad WKT is one missing flow in a preview
                return None

        return gpd.GeoSeries(df[need(spec.get("column"))].map(parse), index=df.index, crs=_DISPLAY_CRS)
    if method == "idref":
        col = need(spec.get("column"))
        if ref is None:
            raise InputError(
                f"{side} given by id reference, but no demographics layer to resolve it",
                details={"side": side},
            )
        return gpd.GeoSeries(df[col].astype(str).map(ref), index=df.index, crs=_DISPLAY_CRS)
    raise InputError(f"unknown {side} method {method!r}", details={"side": side, "method": method})


def _preview_od(path: str | Path, endpoints: dict[str, Any], max_features: int) -> dict[str, Any]:
    """A sample of OD flows: origin → destination lines, or origin points.

    ``endpoints`` = ``{"origin": spec, "dest": spec | None, "ref_path": str,
    "ref_id_column": str}`` (see :func:`_endpoint_points`); ``ref_*`` name the
    demographics layer and its id column, for id-reference endpoints.
    """
    import pandas as pd
    from shapely.geometry import LineString

    from segx.io._geometry import representative_points

    path = Path(path)
    if not path.exists():
        raise InputFileNotFoundError(f"OD pairs file not found: {path}", details={"path": str(path)})
    try:
        df: Any = pd.read_csv(path, dtype=str) if path.suffix.lower() == ".csv" else pyogrio.read_dataframe(path)
    except (ValueError, DataSourceError, DataLayerError) as exc:
        raise InputError(f"cannot read OD file: {path}: {exc}", details={"path": str(path)}) from exc
    total = len(df)
    sampled = total > max_features > 0
    if sampled:
        df = df.sample(n=max_features, random_state=_SAMPLE_SEED).sort_index()

    ref = None
    specs = [endpoints.get("origin") or {}, endpoints.get("dest") or {}]
    if any(sp.get("method") == "idref" for sp in specs) and endpoints.get("ref_path"):
        id_col = endpoints.get("ref_id_column")
        layer = pyogrio.read_dataframe(endpoints["ref_path"], columns=[id_col] if id_col else None)
        if not isinstance(id_col, str) or id_col not in layer.columns:
            raise InputError(f"id column {id_col!r} not in the demographics layer", details={"column": id_col})
        if layer.crs is None:
            layer = layer.set_crs(_DISPLAY_CRS)
        pts = representative_points(layer.geometry.to_crs(_DISPLAY_CRS))
        ref = dict(zip(layer[id_col].astype(str), pts, strict=True))

    origin = _endpoint_points(df, specs[0], "origin", ref)
    dest = _endpoint_points(df, specs[1], "dest", ref) if specs[1].get("method") else None

    def ok(p: Any) -> bool:
        return p is not None and not p.is_empty and math.isfinite(p.x) and math.isfinite(p.y)

    features = []
    for i in range(len(df)):
        o = origin.iloc[i]
        if not ok(o):
            continue
        if dest is None:
            geom = type(o)(round(o.x, 5), round(o.y, 5))
        else:
            d = dest.iloc[i]
            if not ok(d):
                continue
            geom = LineString([(round(o.x, 5), round(o.y, 5)), (round(d.x, 5), round(d.y, 5))])
        features.append({"type": "Feature", "geometry": geom.__geo_interface__, "properties": {}})
    return {
        "geometry_type": "LINE" if dest is not None else "POINT",
        "total_features": total,
        "features": features,
        "sampled": sampled,
    }

    try:
        gdf = pyogrio.read_dataframe(path, max_features=max_features)
    except (DataSourceError, DataLayerError) as exc:
        raise InputError(f"cannot read layer: {path}: {exc}", details={"path": str(path)}) from exc
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        return result
    if gdf.crs is None:
        gdf = gdf.set_crs(_DISPLAY_CRS)
    gdf = gdf.to_crs(_DISPLAY_CRS)

    geoms = gdf.geometry
    if kind != "POINT":
        minx, miny, maxx, maxy = geoms.total_bounds
        tolerance = max(maxx - minx, maxy - miny) * _SIMPLIFY_FRACTION
        if tolerance > 0:
            geoms = geoms.simplify(tolerance, preserve_topology=True)

    columns = [c for c in gdf.columns if c != gdf.geometry.name][:_MAX_PREVIEW_PROPERTIES]
    for geom, (_, row) in zip(geoms, gdf.iterrows(), strict=True):
        result["features"].append(
            {
                "type": "Feature",
                "geometry": geom.__geo_interface__,
                "properties": {str(c): _scalar(row[c]) for c in columns},
            }
        )
    return result
