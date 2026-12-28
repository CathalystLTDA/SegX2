"""OD trip purposes are pooled into one category; POI categories never are."""

from __future__ import annotations

import pandas as pd
import pytest

from segx.analysis.od_spread import analyse_od_spread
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
from segx.io.od_pairs import load_od_pairs
from segx.io.writers import build_provenance
from segx.orchestrator import run_pipeline
from tests.unit.test_od_mode_split import CRS, SHARES, _od_csv, _seed_graph
from tests.unit.test_orchestrator import _seed_poi_cache, _settings, _write_boundary, _write_demographics

RACE = DemographicSchema(
    attribute_source="od",
    attributes=[DemographicAttribute(name="race", kind="categorical", categories=["a", "b"])],
)


def _mapping(**kwargs) -> Settings:
    return Settings(od_columns=ODColumnMapping(**kwargs))


def test_purposes_are_pooled_and_recorded(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f, n=3, category=["work", "study", "work"])
    loaded = load_od_pairs(f, Settings(), working_crs=CRS)
    assert list(loaded.gdf["category"]) == ["all"] * 3
    assert list(loaded.gdf["trip_purpose"]) == ["work", "study", "work"]
    assert loaded.purpose_info == {
        "pooled": True,
        "source": "column:category",
        "n_purposes": 2,
        "n_flows_by_purpose": {"work": 2, "study": 1},
    }


def test_split_by_category_keeps_the_purposes_apart(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f, category=["work", "study"])
    loaded = load_od_pairs(f, _mapping(split_by_category=True), working_crs=CRS)
    assert list(loaded.gdf["category"]) == ["work", "study"]
    assert loaded.purpose_info["pooled"] is False


def test_without_a_purpose_column_the_default_category_is_the_source(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f)
    info = load_od_pairs(f, Settings(), working_crs=CRS).purpose_info
    assert info["source"] == "default:commute"
    assert info["n_flows_by_purpose"] == {"commute": 2}


def test_the_purpose_still_picks_the_default_mode(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f, category=["work", "study"])
    modes = {"default_mode_by_category": {"work": "car", "study": "bus"}}
    pooled = load_od_pairs(f, _mapping(**modes), working_crs=CRS)
    apart = load_od_pairs(f, _mapping(split_by_category=True, **modes), working_crs=CRS)
    assert list(pooled.gdf["mode"]) == ["car", "bus"]
    assert list(pooled.gdf["mode"]) == list(apart.gdf["mode"])
    assert pooled.mode_info == apart.mode_info


def test_pooling_does_not_change_the_assigned_modes(tmp_path):
    """The `assign` draw hashes the purpose, so it must be made before pooling."""
    f = tmp_path / "od.csv"
    n = 500
    _od_csv(f, n=n, category=["work" if i % 2 else "study" for i in range(n)])
    split = DefaultModeSplitConfig(enabled=True, shares=SHARES, method="assign")
    pooled = load_od_pairs(f, _mapping(default_mode_split=split), working_crs=CRS).gdf
    apart = load_od_pairs(f, _mapping(default_mode_split=split, split_by_category=True), working_crs=CRS).gdf
    assert list(pooled["mode"]) == list(apart["mode"])


def test_a_mode_split_does_not_inflate_the_purpose_counts(tmp_path):
    f = tmp_path / "od.csv"
    _od_csv(f, category=["work", "study"])
    split = DefaultModeSplitConfig(enabled=True, shares=SHARES)
    loaded = load_od_pairs(f, _mapping(default_mode_split=split), working_crs=CRS)
    assert len(loaded.gdf) == 6
    assert loaded.purpose_info["n_flows_by_purpose"] == {"work": 1, "study": 1}


def test_only_the_largest_purposes_are_listed(tmp_path):
    """An id column mapped as the purpose must not flood the metadata."""
    f = tmp_path / "od.csv"
    _od_csv(f, n=80, category=[f"id{i}" for i in range(80)])
    info = load_od_pairs(f, Settings(), working_crs=CRS).purpose_info
    assert info["n_purposes"] == 80
    assert len(info["n_flows_by_purpose"]) == 50


# --------------------------------------------------------------------------- #
# Full run: one street, class a goes to work on it and class b to school       #
# --------------------------------------------------------------------------- #


def _run(root, *, split: bool):
    root.mkdir()
    settings = _settings(root).model_copy(
        update={
            "demographics": RACE,
            "od_columns": ODColumnMapping(split_by_category=split, default_mode_by_category={}),
            "network": NetworkConfig(modes=["walk", "drive"]),
            "routing": RoutingConfig(engine="networkx"),
            "figures": FiguresConfig(enabled=False),
        }
    )
    boundary, demo, od = root / "boundary.gpkg", root / "demo.gpkg", root / "od.csv"
    _write_boundary(boundary)
    _write_demographics(demo)
    _od_csv(od, category=["work", "study"], race_a=[10.0, 0.0], race_b=[0.0, 10.0])
    frame = pd.read_csv(od)
    frame["origin_lon"] = -51.20  # both flows walk the same edge
    frame.to_csv(od, index=False)
    _seed_poi_cache(settings, root)
    for mode in settings.network.modes:  # both cached: nothing is downloaded
        _seed_graph(settings, mode)
    run = run_pipeline(
        settings, boundary_path=boundary, demographics_path=demo, od_pairs_path=od, output_dir=root / "out"
    )
    return settings, run


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("purposes")
    return {"pooled": _run(root / "pooled", split=False), "apart": _run(root / "apart", split=True)}


def _od_rows(frame):
    return frame[frame["binding"] == "od"]


def test_pooled_purposes_share_one_partition_and_mix_the_street(runs):
    pooled, apart = runs["pooled"][1].aggregation, runs["apart"][1].aggregation
    assert [p for p in pooled.stats["partitions"] if p[2] == "od"] == [["walk", "all", "od"]]
    assert sorted(p[1] for p in apart.stats["partitions"] if p[2] == "od") == ["study", "work"]

    # apart: two homogeneous streets; pooled: one evenly mixed street
    seg = "experienced_segregation"
    assert _od_rows(apart.metrics[seg])[seg].tolist() == [1.0, 1.0]
    assert _od_rows(pooled.metrics[seg])[seg].tolist() == [0.0]


def test_pooling_conserves_the_mass(runs):
    pooled, apart = (runs[k][1].aggregation for k in ("pooled", "apart"))
    for result in (pooled, apart):
        assert result.ledger.emitted == pytest.approx(result.ledger.deposited + result.ledger.unreachable)
    assert pooled.ledger.emitted == apart.ledger.emitted
    assert pooled.stats["edge_mass_total"] == apart.stats["edge_mass_total"]
    assert _od_rows(pooled.edge_table)["mass"].sum() == _od_rows(apart.edge_table)["mass"].sum() == 20.0


def test_poi_categories_stay_apart(runs):
    for _, run in runs.values():
        poi = {t.category for t in run.routing.trajectories if t.binding != "od"}
        assert poi == {"parks"}


def test_the_spread_analysis_pools_purposes_too(runs):
    settings, run = runs["pooled"]
    spread = analyse_od_spread(run.state.od_pairs, settings)
    assert set(spread.summary["category"]) == {"all"}


def test_the_provenance_says_what_was_pooled(runs):
    for name, pooled in (("pooled", True), ("apart", False)):
        settings, run = runs[name]
        prov = build_provenance(settings, crs=None, graphs=None, stats=run.aggregation.stats)
        assert prov["od_purposes"]["pooled"] is pooled
        assert prov["od_purposes"]["n_flows_by_purpose"] == {"work": 1, "study": 1}
    assert build_provenance(Settings(), crs=None, graphs=None, stats={})["od_purposes"] is None
