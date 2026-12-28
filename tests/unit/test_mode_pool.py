"""Travel modes pooled into one crowd per street, with optional separate modes.

The street of ``test_axis_collapse``: one roadway block (``AXIS``), a sidewalk on
each side in two 50 m pieces, and a mid-block crossing. A driver ``(low 0, high 4)``
uses the roadway and a pedestrian ``(3, 1)`` the north sidewalk, so pooled the
street holds ``(3, 5)``.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from pydantic import ValidationError
from shapely.geometry import Point, box

from segx.aggregation.mode_pool import modes_by_partition, pool_modes
from segx.config import MetricsConfig
from segx.io.boundary import LoadedBoundary
from segx.io.writers import build_provenance
from segx.metrics.exposure import GroupCentredExposureMetric
from segx.metrics.registry import available_metrics
from segx.orchestrator import IngestResult, PopulationResult, RoutingResult, aggregate, write
from segx.routing.trajectories import Trajectory
from tests.unit.test_axis_collapse import AXIS, CROSSING, CRS, NORTH, _registry, _settings
from tests.unit.test_orchestrator import _transit_population, _transit_routing, _transit_state_and_settings

VECTORS = {"driver": (0.0, 4.0), "walker": (3.0, 1.0), "half_block": (1.0, 1.0)}
KEYS = ["u", "v", "key"]


def _state() -> IngestResult:
    boundary = LoadedBoundary(geometry=box(-10, -20, 110, 20), crs=CRS, bbox_wgs84=(-75.2, 39.9, -75.1, 40.0))
    return IngestResult(boundary=boundary, demographics=None, graphs=_registry(), pois=None, od_pairs=None)


def _population() -> PopulationResult:
    vectors = [{"income": {"low": low, "high": high}} for low, high in VECTORS.values()]
    return PopulationResult(
        origins=gpd.GeoDataFrame(
            {"origin_id": list(VECTORS), "demo_vector": vectors}, geometry=[Point(0, 0)] * len(VECTORS), crs=CRS
        )
    )


def _trip(origin: str, mode: str, path, binding: str = "od") -> Trajectory:
    return Trajectory(origin, "d", mode, "all" if binding == "od" else "park", binding, path=path)


TRIPS = [
    _trip("driver", "drive", [AXIS]),
    _trip("walker", "walk", [*NORTH, CROSSING]),
    _trip("half_block", "walk", NORTH[:1]),
]


def _run(trips=TRIPS, *, separate=(), collapse=True, **overrides):
    settings = _settings(collapse_to_axis=collapse)._with_overrides(
        {"metrics.separate_modes": list(separate), **overrides}
    )
    trips = [Trajectory(t.origin_id, t.destination_id, t.mode, t.category, t.binding, path=list(t.path)) for t in trips]
    return settings, aggregate(_state(), _population(), RoutingResult(trajectories=trips, stats={}), settings)


def _masses(table: pd.DataFrame, mode: str) -> dict[tuple, tuple[float, float]]:
    """``edge -> (low, high)`` of one mode."""
    wide = table[table["mode"] == mode].pivot_table(index=KEYS, columns="class", values="mass")
    return {edge: (float(row["low"]), float(row["high"])) for edge, row in wide.iterrows()}


# --------------------------------------------------------------------------- #
# Pooling                                                                      #
# --------------------------------------------------------------------------- #


def test_every_mode_lands_on_one_street() -> None:
    _, result = _run()
    assert set(result.edge_table["mode"]) == {"all"}
    # driver (0, 4) + walker (3, 1) + half_block (1, 1); the crossing is the walker's alone
    assert _masses(result.edge_table, "all") == {AXIS: (4.0, 6.0), CROSSING: (3.0, 1.0)}
    axis = result.edge_table[(result.edge_table["u"] == AXIS[0]) & (result.edge_table["v"] == AXIS[1])]
    assert set(axis["n_paths"]) == {3}
    assert result.stats["partitions"] == [["all", "all", "od"]]


def test_the_factor_changes_exposure_and_nothing_else() -> None:
    _, one = _run()
    _, half = _run(**{"metrics.cross_mode.factor": 0.5})
    for name, frame in one.metrics.items():
        if name == "group_centred_exposure":
            assert not frame.equals(half.metrics[name])
        else:
            pd.testing.assert_frame_equal(frame, half.metrics[name], obj=name)
    # low: walkers only, 4 on the axis among (4, 2) + 0.5 * (0, 4) = (4, 4), 3 on the crossing among (3, 1)
    low = half.metrics["group_centred_exposure"].set_index("class")["group_centred_exposure"]["low"]
    assert low == pytest.approx((4 * 1.0 + 3 * 0.8112781244591328) / 7)


def test_mass_is_conserved() -> None:
    _, result = _run()
    assert result.ledger.emitted == pytest.approx(result.ledger.deposited) == pytest.approx(10.0)
    assert result.edge_table["mass"].sum() == pytest.approx(result.stats["edge_mass_total"])
    assert result.mode_table["mass"].sum() == pytest.approx(result.stats["edge_mass_total"])


def test_partitions_are_never_pooled_together() -> None:
    """Only `mode` is summed: a walk to a park does not join the OD flows."""
    trips = [*TRIPS, _trip("walker", "walk", NORTH, binding="nearest")]
    _, result = _run(trips, separate=["walk"])
    table = result.edge_table
    assert _masses(table[table["binding"] == "nearest"], "all") == {AXIS: (3.0, 1.0)}
    assert _masses(table[table["binding"] == "od"], "all")[AXIS] == (4.0, 6.0)
    # one mode only: a separate version would be a copy
    assert set(table.loc[table["binding"] == "nearest", "mode"]) == {"all"}


def test_a_tie_between_classes_keeps_the_schema_order() -> None:
    """`dominant_class` breaks ties by row order, which pooling must not shuffle."""
    _, result = _run()
    assert result.edge_table.groupby(KEYS, sort=False)["class"].apply(list).tolist() == [["low", "high"]] * 2


def test_an_empty_run_stays_empty() -> None:
    _, result = _run([], separate=["walk"])
    assert result.edge_table.empty and result.mode_table.empty
    assert result.stats["mode_pool"]["modes_pooled"] == {}


# --------------------------------------------------------------------------- #
# Without the street axis                                                      #
# --------------------------------------------------------------------------- #


def test_pooling_uses_the_axis_even_when_sidewalks_are_kept_apart() -> None:
    _, result = _run(collapse=False, separate=["walk"])
    # north sidewalk: (4, 2) on the first 50 m, (3, 1) on the second -> mean (3.5, 1.5)
    pooled = _masses(result.edge_table, "all")
    assert pooled[AXIS] == pytest.approx((3.5, 5.5))
    assert pooled[CROSSING] == (3.0, 1.0)
    assert set(pooled) == {AXIS, CROSSING}
    axis = result.edge_table[(result.edge_table["mode"] == "all") & (result.edge_table["u"] == AXIS[0])]
    assert set(axis["length_m"]) == {100.0}
    assert set(axis["n_paths"]) == {3}  # the driver + a mean of 1.5 pedestrians, rounded up
    # the separate version stays on the sidewalks the pedestrians used
    assert _masses(result.edge_table, "walk") == {NORTH[0]: (4.0, 2.0), NORTH[1]: (3.0, 1.0), CROSSING: (3.0, 1.0)}


def test_a_single_mode_keeps_its_sidewalks_when_the_axis_is_off() -> None:
    _, result = _run(TRIPS[1:], collapse=False)
    assert set(_masses(result.edge_table, "all")) == {*NORTH, CROSSING}


# --------------------------------------------------------------------------- #
# Separate modes                                                               #
# --------------------------------------------------------------------------- #


def test_separate_modes_repeat_what_a_run_of_that_mode_alone_gives() -> None:
    """The pre-pooling numbers, for every per-segment and per-group metric."""
    _, both = _run(separate=["walk", "drive"])
    for mode, trips in (("walk", TRIPS[1:]), ("drive", TRIPS[:1])):
        _, alone = _run(trips)
        for name in available_metrics():
            got = both.metrics[name]
            got = got[got["mode"] == mode].drop(columns="mode").reset_index(drop=True)
            want = alone.metrics[name].drop(columns="mode").reset_index(drop=True)
            pd.testing.assert_frame_equal(got, want, check_dtype=False, obj=f"{name} ({mode})")


def test_separate_modes_do_not_change_the_pooled_numbers() -> None:
    _, plain = _run()
    _, both = _run(separate=["walk"])
    for name, frame in plain.metrics.items():
        got = both.metrics[name]
        got = got[got["mode"] == "all"].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, frame, check_dtype=False, obj=name)


def test_the_totals_the_app_shows_ignore_separate_modes() -> None:
    """The host's result card: asking for a separate mode must not inflate the counts."""
    from segx.rpc import _diversity_summary, _pooled_segments

    _, plain = _run()
    _, both = _run(separate=["walk", "drive"])
    assert len(both.edge_table) > len(plain.edge_table)
    assert _pooled_segments(both.edge_table) == _pooled_segments(plain.edge_table) == 2
    assert _diversity_summary(both.metrics["volume_weighted_social_diversity"]) == _diversity_summary(
        plain.metrics["volume_weighted_social_diversity"]
    )
    assert _diversity_summary(plain.metrics["volume_weighted_social_diversity"])["od"]["n"] == 2


def test_the_run_says_which_modes_are_where() -> None:
    settings, result = _run(separate=["walk", "transit"])
    pool = result.stats["mode_pool"]
    assert pool == {
        "modes_pooled": {"od/all": ["drive", "walk"]},
        "separate_modes": ["walk"],
        "separate_modes_absent": ["transit"],  # asked for, not in this run
    }
    assert build_provenance(settings, crs=None, graphs=None, stats=result.stats)["mode_pool"] == pool


def test_separate_modes_are_validated_and_deduplicated() -> None:
    assert MetricsConfig().separate_modes == []
    assert MetricsConfig(separate_modes=["walk", "walk"]).separate_modes == ["walk"]
    with pytest.raises(ValidationError):
        MetricsConfig(separate_modes=["bike"])


def test_layers_name_the_version_they_hold(tmp_path) -> None:
    settings, result = _run(separate=["walk"])
    outputs = write(_state(), RoutingResult(trajectories=[], stats={}), result, settings, tmp_path)
    assert outputs.layers == ["all_street", "walk_street"]
    assert outputs.stats["n_segments_no_geometry"] == 0
    assert "audit_mode_pool" in outputs.sheets


# --------------------------------------------------------------------------- #
# Rail, paths                                                                  #
# --------------------------------------------------------------------------- #


def test_a_metro_line_never_pools_with_the_street() -> None:
    state, settings, graph = _transit_state_and_settings()
    routing = _transit_routing(graph, settings)
    before = aggregate(state, _transit_population(), routing, settings).edge_table
    # a pedestrian on every street edge of the avenue above
    routing = _transit_routing(graph, settings)
    routing.trajectories.append(Trajectory("o1", "w", "walk", "commute", "od", path=[(12, 13, 0), (13, 14, 0)]))
    after = aggregate(state, _transit_population(), routing, settings).edge_table

    def rail(table):
        return table[table["layer"] == "rail_line"].sort_values([*KEYS, "class"]).reset_index(drop=True)

    assert len(rail(before)) > 0
    pd.testing.assert_frame_equal(rail(before), rail(after))


def test_path_sums_are_pooled_with_the_separate_modes_beside_them() -> None:
    _, result = _run(separate=["walk"])
    table = result.path_table.set_index(["mode", "class"])
    assert set(result.path_table["mode"]) == {"all", "walk"}
    assert table.loc[("all", "high"), "w_total"] == pytest.approx(6.0)
    assert table.loc[("walk", "high"), "w_total"] == pytest.approx(2.0)


def test_pool_modes_reads_the_same_as_exposure_on_a_hand_sum() -> None:
    settings, result = _run()
    again = pool_modes(result.mode_table)
    pd.testing.assert_frame_equal(
        GroupCentredExposureMetric().compute(again, settings), result.metrics["group_centred_exposure"]
    )
    assert modes_by_partition(result.mode_table) == {("all", "od"): ["drive", "walk"]}
