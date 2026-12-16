"""Task E2: OD flows kept by where their ends fall (``od_columns.scope``)."""

from __future__ import annotations

from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest

from segx.config import NetworkConfig, NetworkExtentConfig, ODColumnMapping, Settings
from segx.errors import EmptyInputError
from segx.io.boundary import load_boundary
from segx.io.od_pairs import _apply_scope, load_od_pairs
from segx.io.writers import build_provenance
from tests.unit.test_orchestrator import _write_boundary

CRS = "EPSG:32722"
# The test boundary spans lon -51.25..-51.15, lat -30.05..-29.95 (Porto Alegre).
IN = (-51.20, -30.00)
IN2 = (-51.18, -29.98)
RING = (-51.13, -30.00)  # ~2 km east of the city edge
RING2 = (-51.27, -30.00)  # ~2 km west
FAR = (-50.90, -30.00)  # ~24 km east

#: (origin, dest) per row: in→in, ring→in, in→ring, ring→ring, far→in
ROWS = [(IN, IN2), (RING, IN), (IN, RING), (RING, RING2), (FAR, IN)]


def _od(path, rows=ROWS) -> None:
    pd.DataFrame(
        {
            "origin_id": [f"o{i}" for i in range(len(rows))],
            "dest_id": [f"d{i}" for i in range(len(rows))],
            "origin_lon": [o[0] for o, _ in rows],
            "origin_lat": [o[1] for o, _ in rows],
            "dest_lon": [d[0] for _, d in rows],
            "dest_lat": [d[1] for _, d in rows],
            "weight": [1.0, 2.0, 3.0, 4.0, 5.0][: len(rows)],
        }
    ).to_csv(path, index=False)


def _settings(scope: str = "auto", extent: str = "buffer") -> Settings:
    return Settings(
        network=NetworkConfig(modes=[], extent=NetworkExtentConfig(mode=extent, buffer_m=5_000)),
        od_columns=ODColumnMapping(scope=scope),
    )


def _load(tmp_path, settings: Settings):
    boundary_path, od_path = tmp_path / "b.gpkg", tmp_path / "od.csv"
    _write_boundary(boundary_path)
    _od(od_path)
    boundary = load_boundary(boundary_path, settings)
    return load_od_pairs(od_path, settings, working_crs=boundary.crs, boundary=boundary)


def test_boundary_extent_keeps_every_row_as_before(tmp_path) -> None:
    loaded = _load(tmp_path, _settings(extent="boundary"))
    assert len(loaded.gdf) == 5
    info = loaded.scope_info
    assert info["scope"] == "all" and info["requested"] == "auto"
    assert info["n_flows_kept"] == 5
    # without a wider network, everything outside the city is outside the network
    assert info["n_kept_outside_network"] == 4
    assert list(loaded.gdf["origin_in_study"]) == [True, False, True, False, False]
    assert list(loaded.gdf["dest_in_study"]) == [True, True, False, False, True]


def test_auto_with_a_buffer_keeps_flows_touching_the_city(tmp_path) -> None:
    loaded = _load(tmp_path, _settings())
    info = loaded.scope_info
    assert info["scope"] == "touches_study"
    assert sorted(loaded.gdf["origin_id"]) == ["o0", "o1", "o2"]
    assert info["n_dropped_outside_network"] == 1  # far → in
    assert info["n_dropped_outside_study"] == 1  # ring → ring
    assert info["weight_in_file"] == 15.0 and info["weight_kept"] == 6.0
    assert info["n_kept_origin_outside_study"] == 1
    assert info["n_kept_dest_outside_study"] == 1


@pytest.mark.parametrize(
    ("scope", "kept"),
    [
        ("study", ["o0"]),
        ("touches_study", ["o0", "o1", "o2"]),
        ("network", ["o0", "o1", "o2", "o3"]),
        ("all", ["o0", "o1", "o2", "o3", "o4"]),
    ],
)
def test_each_scope(tmp_path, scope, kept) -> None:
    loaded = _load(tmp_path, _settings(scope=scope))
    assert sorted(loaded.gdf["origin_id"]) == kept
    info = loaded.scope_info
    assert info["n_flows_kept"] + info["n_dropped_outside_network"] + info["n_dropped_outside_study"] == 5


def test_network_scope_counts_flows_that_do_not_touch_the_city(tmp_path) -> None:
    info = _load(tmp_path, _settings(scope="network")).scope_info
    assert info["n_kept_not_touching_study"] == 1


def test_the_index_is_reset_so_flow_ids_stay_dense(tmp_path) -> None:
    loaded = _load(tmp_path, _settings())
    assert list(loaded.gdf.index) == [0, 1, 2]


def test_no_flow_left_is_a_typed_error(tmp_path) -> None:
    settings = _settings(scope="study")
    boundary_path, od_path = tmp_path / "b.gpkg", tmp_path / "od.csv"
    _write_boundary(boundary_path)
    _od(od_path, rows=[(RING, RING2), (FAR, IN)])
    boundary = load_boundary(boundary_path, settings)
    with pytest.raises(EmptyInputError) as exc:
        load_od_pairs(od_path, settings, working_crs=boundary.crs, boundary=boundary)
    assert exc.value.details["n_dropped_outside_network"] == 1
    assert exc.value.details["n_dropped_outside_study"] == 1


def test_without_a_boundary_the_loader_filters_nothing(tmp_path) -> None:
    od_path = tmp_path / "od.csv"
    _od(od_path)
    loaded = load_od_pairs(od_path, _settings(), working_crs=CRS)
    assert len(loaded.gdf) == 5 and loaded.scope_info == {}
    assert "origin_in_study" not in loaded.gdf.columns


def test_outside_origins_without_demographics_are_counted_and_warned(tmp_path) -> None:
    settings = _settings().model_copy(deep=True)
    settings.demographics.attribute_source = "demographics"
    boundary_path, od_path = tmp_path / "b.gpkg", tmp_path / "od.csv"
    _write_boundary(boundary_path)
    _od(od_path)
    boundary = load_boundary(boundary_path, settings)
    raw = load_od_pairs(
        od_path, settings.model_copy(update={"od_columns": ODColumnMapping(scope="all")}), working_crs=boundary.crs
    )
    # the demographics layer covers the city only: "o0" and "o2" (inside) are known
    demographics = SimpleNamespace(gdf=gpd.GeoDataFrame({"id": ["o0", "o2"]}, geometry=[None, None], crs=CRS))
    with pytest.warns(UserWarning, match="no matching row in the demographics layer"):
        _, info = _apply_scope(raw.gdf, boundary, settings, demographics)
    assert info["n_kept_outside_origins_without_demographics"] == 1  # o1 (ring → in)


def test_scope_is_stamped_in_the_provenance(tmp_path) -> None:
    settings = _settings()
    loaded = _load(tmp_path, settings)
    prov = build_provenance(settings, crs=None, graphs=None, stats={"od_scope": loaded.scope_info})
    assert prov["od_scope"]["scope"] == "touches_study"
    assert prov["od_scope"]["n_flows_kept"] == 3
