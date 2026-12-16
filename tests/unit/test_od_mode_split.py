"""M2: the default mode split applied to OD files without a mode column."""

from __future__ import annotations

import math

import geopandas as gpd
import networkx as nx
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from segx.config import (
    DefaultModeSplitConfig,
    DemographicAttribute,
    DemographicSchema,
    FiguresConfig,
    NetworkConfig,
    ODColumnMapping,
    RoutingConfig,
    Settings,
)
from segx.errors import ModeNotAvailableError, ModeShareUnavailableError
from segx.io.od_pairs import load_od_pairs, od_has_mode_column
from segx.io.writers import build_provenance
from segx.network.cache import cache_entry, cache_key, write_graph
from segx.orchestrator import _demo_vector_for, ingest, run_pipeline
from segx.routing.trajectories import Trajectory
from tests.unit.test_orchestrator import (
    _seed_poi_cache,
    _settings,
    _write_boundary,
    _write_demographics,
)

CRS = "EPSG:32722"
SHARES = {"walk": 0.36, "transit": 0.36, "drive": 0.28}


def _od_csv(path, n=2, **extra) -> None:
    cols = {
        "origin_id": [f"o{i}" for i in range(n)],
        "dest_id": [f"d{i}" for i in range(n)],
        "origin_lon": [-51.20 + 0.001 * i for i in range(n)],
        "origin_lat": [-30.00] * n,
        "dest_lon": [-51.10] * n,
        "dest_lat": [-30.05] * n,
        "weight": [2.0, 1.0][:n] if n <= 2 else [1.0] * n,
        **extra,
    }
    pd.DataFrame(cols).to_csv(path, index=False)


def _split_settings(**split) -> Settings:
    return Settings(
        od_columns=ODColumnMapping(default_mode_split=DefaultModeSplitConfig(enabled=True, **split)),
    )


# --------------------------------------------------------------------------- #
# Loader                                                                      #
# --------------------------------------------------------------------------- #


def test_split_gives_one_row_per_mode_and_conserves_weight(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f)
    loaded = load_od_pairs(f, _split_settings(shares=SHARES), working_crs=CRS)
    g = loaded.gdf
    assert len(g) == 6
    # flows stay in file order, their modes together
    assert list(g["origin_id"]) == ["o0"] * 3 + ["o1"] * 3
    assert list(g["mode"][:3]) == ["walk", "transit", "drive"]
    assert g.groupby("origin_id")["weight"].sum().to_dict() == pytest.approx({"o0": 2.0, "o1": 1.0})
    assert g.groupby("origin_id")["mode_share"].sum().to_dict() == pytest.approx({"o0": 1.0, "o1": 1.0})
    assert list(g.index) == list(range(6))  # "od<idx>" keys stay unique
    assert g.crs.to_epsg() == 32722

    info = loaded.mode_info
    assert info["source"] == "regional_default:override"
    assert info["method"] == "split"
    assert info["n_flows_in_file"] == 2 and info["n_flows_routed"] == 6


def test_split_drops_zero_share_modes(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f)
    g = load_od_pairs(f, _split_settings(shares={"walk": 0.5, "transit": 0.0, "drive": 0.5}), working_crs=CRS).gdf
    assert set(g["mode"]) == {"walk", "drive"}
    assert len(g) == 4


def test_split_scales_od_class_columns(tmp_path):
    """LODES-style classes on the OD file: every flow's and origin's class mass is conserved."""
    f = tmp_path / "od.csv"
    _od_csv(f, race_a=[10.0, 4.0], race_b=[30.0, 6.0])
    settings = _split_settings(shares=SHARES).model_copy(
        update={
            "demographics": DemographicSchema(
                attribute_source="od",
                attributes=[DemographicAttribute(name="race", kind="categorical", categories=["a", "b"])],
            )
        }
    )
    g = load_od_pairs(f, settings, working_crs=CRS).gdf
    per_origin = g.groupby("origin_id")[["race_a", "race_b"]].sum()
    assert per_origin.loc["o0"].tolist() == pytest.approx([10.0, 30.0])
    assert per_origin.loc["o1"].tolist() == pytest.approx([4.0, 6.0])
    walk_row = g[(g["origin_id"] == "o0") & (g["mode"] == "walk")].iloc[0]
    assert walk_row["race_a"] == pytest.approx(10.0 * 0.36)


def test_assign_keeps_one_row_per_flow_deterministically(tmp_path):
    n = 20_000
    f = tmp_path / "od.csv"
    _od_csv(f, n=n)
    settings = _split_settings(shares=SHARES, method="assign")
    first = load_od_pairs(f, settings, working_crs=CRS).gdf
    again = load_od_pairs(f, settings, working_crs=CRS).gdf
    assert len(first) == n
    assert (first["mode"] == again["mode"]).all()
    assert (first["mode_share"] == 1.0).all()
    assert first["weight"].sum() == pytest.approx(float(n))
    observed = first["mode"].value_counts(normalize=True).to_dict()
    for mode, share in SHARES.items():
        assert observed[mode] == pytest.approx(share, abs=0.02)


def test_assign_does_not_depend_on_row_order(tmp_path):
    f, g = tmp_path / "od.csv", tmp_path / "shuffled.csv"
    _od_csv(f, n=500)
    pd.read_csv(f).sample(frac=1.0, random_state=3).to_csv(g, index=False)
    settings = _split_settings(shares=SHARES, method="assign")
    a = load_od_pairs(f, settings, working_crs=CRS).gdf.set_index("origin_id")["mode"]
    b = load_od_pairs(g, settings, working_crs=CRS).gdf.set_index("origin_id")["mode"]
    assert (a.sort_index() == b.sort_index()).all()


def test_a_mode_column_wins_over_the_split(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f, mode=["bus", "walk"])
    loaded = load_od_pairs(f, _split_settings(shares=SHARES), working_crs=CRS)
    assert list(loaded.gdf["mode"]) == ["bus", "walk"]
    assert loaded.mode_info == {"source": "column:mode"}
    assert od_has_mode_column(f, ODColumnMapping())


def test_split_off_keeps_the_single_mode_default(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f)
    loaded = load_od_pairs(f, Settings(), working_crs=CRS)
    assert list(loaded.gdf["mode"]) == ["car", "car"]
    assert (loaded.gdf["mode_share"] == 1.0).all()
    assert loaded.mode_info == {"source": "single_default:commute=car"}
    assert not od_has_mode_column(f, ODColumnMapping())


def test_od_has_mode_column_reads_a_geopackage_header(tmp_path):
    f = tmp_path / "od.gpkg"
    gpd.GeoDataFrame({"mode": ["walk"], "dest_wkt": ["POINT (0 0)"]}, geometry=[Point(0, 0)], crs="EPSG:4326").to_file(
        f, driver="GPKG"
    )
    assert od_has_mode_column(f, ODColumnMapping())
    assert not od_has_mode_column(f, ODColumnMapping(mode=None))


def test_auto_without_a_location_is_a_typed_error_in_the_loader(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f)
    with pytest.raises(ModeShareUnavailableError):
        load_od_pairs(f, _split_settings(), working_crs=CRS)


# --------------------------------------------------------------------------- #
# Deposited vector                                                            #
# --------------------------------------------------------------------------- #


def _traj(dest: str, route_weight: float = 1.0) -> Trajectory:
    return Trajectory("o0", dest, "walk", "commute", "od", route_weight=route_weight)


def test_origin_vector_is_scaled_by_the_rows_share():
    origin = {"o0": {"race": {"a": 40.0, "b": 60.0}}}
    got = _demo_vector_for(_traj("od1", route_weight=0.5), origin, None, {"od1": 0.36})
    assert got["race"]["a"] == pytest.approx(40.0 * 0.36 * 0.5)
    # a row the split did not touch deposits the whole origin
    assert _demo_vector_for(_traj("od9"), origin, None, {"od1": 0.36}) == origin["o0"]


def test_per_flow_vector_is_not_scaled_twice():
    origin = {"o0": {"race": {"a": 40.0, "b": 60.0}}}
    flow = {"od1": {"race": {"a": 3.6, "b": 10.8}}}  # already scaled by the loader
    got = _demo_vector_for(_traj("od1"), origin, flow, {"od1": 0.36})
    assert got == flow["od1"]


# --------------------------------------------------------------------------- #
# Ingest + full run                                                           #
# --------------------------------------------------------------------------- #


def _write_inputs(tmp_path, settings):
    boundary, demo, od = tmp_path / "boundary.gpkg", tmp_path / "demo.gpkg", tmp_path / "od.csv"
    _write_boundary(boundary)
    _write_demographics(demo)
    # origin_id joins the demographics polygon "s1" (IBGE-style), so the run
    # deposits that origin's vector (race a=40, b=60) for the flow
    _od_csv(od, n=1)
    pd.read_csv(od).assign(origin_id="s1").to_csv(od, index=False)
    _seed_poi_cache(settings, tmp_path)
    return boundary, demo, od


def _with_split(settings: Settings, modes: list[str], **split) -> Settings:
    od_columns = settings.od_columns.model_copy(
        update={"default_mode_split": DefaultModeSplitConfig(enabled=True, **split)}
    )
    return settings.model_copy(update={"od_columns": od_columns, "network": NetworkConfig(modes=modes)})


def test_ingest_refuses_a_split_whose_graphs_are_off_before_fetching(tmp_path):
    settings = _with_split(_settings(tmp_path), [], shares=SHARES)
    boundary, demo, od = _write_inputs(tmp_path, settings)
    with pytest.raises(ModeNotAvailableError) as exc:
        ingest(settings, boundary_path=boundary, demographics_path=demo, od_pairs_path=od)
    assert exc.value.details["missing"] == ["drive", "transit", "walk"]
    assert "transit.enabled" in exc.value.message


def test_ingest_resolves_auto_against_the_study_area(tmp_path):
    """The test boundary is in Porto Alegre: auto → Brazil, band by the demographics' population (100)."""
    settings = _with_split(_settings(tmp_path), [])
    boundary, demo, od = _write_inputs(tmp_path, settings)
    with pytest.raises(ModeShareUnavailableError) as exc:
        ingest(settings, boundary_path=boundary, demographics_path=demo, od_pairs_path=od)
    assert exc.value.details["population"] == 100.0


def _seed_graph(settings, mode: str) -> None:
    g = nx.MultiDiGraph(crs="EPSG:4326")
    g.add_node(1, x=-51.20, y=-30.00)
    g.add_node(2, x=-51.19, y=-30.00)
    g.add_edge(1, 2, length=965.0, geometry=LineString([(-51.20, -30.00), (-51.19, -30.00)]))
    g.add_edge(2, 1, length=965.0, geometry=LineString([(-51.19, -30.00), (-51.20, -30.00)]))
    bbox = (-51.25, -30.05, -51.15, -29.95)
    entry = cache_entry(settings.cache_dir, cache_key(bbox, settings.network.osm_snapshot_date, mode))
    write_graph(g, entry, bbox=bbox, snapshot_date=settings.network.osm_snapshot_date, network_type=mode)


def _run(tmp_path, settings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    boundary, demo, od = _write_inputs(tmp_path, settings)
    for mode in settings.network.modes:
        _seed_graph(settings, mode)
    return run_pipeline(
        settings,
        boundary_path=boundary,
        demographics_path=demo,
        od_pairs_path=od,
        output_dir=tmp_path / "out",
    )


@pytest.fixture
def _run_settings(tmp_path) -> Settings:
    return _settings(tmp_path).model_copy(
        update={"routing": RoutingConfig(engine="networkx"), "figures": FiguresConfig(enabled=False)}
    )


def test_split_conserves_the_mass_of_a_full_run(tmp_path, _run_settings):
    """Origin vectors (IBGE-style): the split deposits the same total as one mode."""
    single = _run(
        tmp_path / "single",
        _run_settings.model_copy(
            update={"network": NetworkConfig(modes=["walk", "drive"]), "cache_dir": tmp_path / "single" / "cache"}
        ),
    )
    split_settings = _with_split(
        _run_settings.model_copy(update={"cache_dir": tmp_path / "split" / "cache"}),
        ["walk", "drive"],
        shares={"walk": 0.6, "drive": 0.4},
    )
    split = _run(tmp_path / "split", split_settings)

    # the OD flow's origin mass (100) is in the total; without the per-row share
    # each of the two mode rows would deposit the whole origin (+100)
    assert single.aggregation.ledger.emitted >= 100.0
    assert math.isclose(split.aggregation.ledger.emitted, single.aggregation.ledger.emitted, rel_tol=1e-9)
    od_rows = split.state.od_pairs.gdf
    assert sorted(od_rows["mode"]) == ["drive", "walk"]

    prov = build_provenance(split_settings, crs=None, graphs=split.state.graphs, stats=split.aggregation.stats)
    assert prov["od_mode_source"] == "regional_default:override"
    assert prov["od_mode_split"]["shares"] == {"walk": 0.6, "drive": 0.4}
    assert prov["od_mode_split"]["n_flows_routed"] == 2
    single_prov = build_provenance(_run_settings, crs=None, graphs=single.state.graphs, stats=single.aggregation.stats)
    assert single_prov["od_mode_source"] == "single_default:commute=car"
    assert single_prov["od_mode_split"] is None


def test_no_od_file_stamps_no_mode_source(tmp_path, _run_settings):
    stats = {"od_modes": None}
    assert build_provenance(_run_settings, crs=None, graphs=None, stats=stats)["od_mode_source"] is None
