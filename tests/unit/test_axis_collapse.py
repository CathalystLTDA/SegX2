"""Pedestrian network measured on the street axis — ``collapse_to_axis``.

Hand-built geometry, no OSM: one 100 m roadway block with a sidewalk on each
side, each sidewalk split into two pieces, and a mid-block crossing between
them. On the axis, that block is **one** segment: both sidewalks deposit on it,
a pedestrian who walks it in pieces or crosses mid-block counts once, and the
crossing stays a segment of its own.
"""

from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import pytest

from segx.aggregation.edge_accumulator import EdgeAccumulator
from segx.config import DemographicAttribute, DemographicSchema, Settings
from segx.io.writers import resolve_geometries
from segx.metrics.entropy import VolumeWeightedDiversityMetric
from segx.network.registry import GraphRegistry, with_anchor_graphs
from segx.network.street_space import resolve_street_space
from segx.orchestrator import _needs_axis_anchor, _resolve_street_space
from segx.routing.trajectories import Trajectory
from segx.validation.invariants import check_weight_conservation

CRS = "EPSG:32618"
AXIS = (1, 2, 0)
NORTH = [(10, 11, 0), (11, 12, 0)]
SOUTH = [(13, 14, 0), (14, 15, 0)]
CROSSING = (11, 14, 0)


def _settings(**street_space) -> Settings:
    return Settings.model_validate(
        {
            "demographics": DemographicSchema(
                attributes=[DemographicAttribute(name="income", kind="categorical", categories=["low", "high"])]
            ).model_dump(),
            "network": {"street_space": street_space},
        }
    )


def _graph(nodes: dict[int, tuple[float, float]], edges: list[tuple[int, int, dict]]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = CRS
    for nid, (x, y) in nodes.items():
        graph.add_node(nid, x=float(x), y=float(y))
    for u, v, data in edges:
        length = ((nodes[v][0] - nodes[u][0]) ** 2 + (nodes[v][1] - nodes[u][1]) ** 2) ** 0.5
        graph.add_edge(u, v, key=0, length=length, **data)
    return graph


def _drive() -> nx.MultiDiGraph:
    return _graph({1: (0.0, 0.0), 2: (100.0, 0.0)}, [(1, 2, {"highway": "residential"})])


def _walk() -> nx.MultiDiGraph:
    """Both sidewalks, 5 m either side of the axis, two pieces each, and a crossing at x=50."""
    nodes = {
        10: (0.0, 5.0),
        11: (50.0, 5.0),
        12: (100.0, 5.0),
        13: (0.0, -5.0),
        14: (50.0, -5.0),
        15: (100.0, -5.0),
    }
    footway = {"highway": "footway"}
    return _graph(
        nodes, [(10, 11, footway), (11, 12, footway), (13, 14, footway), (14, 15, footway), (11, 14, footway)]
    )


def _registry(*, drive: bool = True) -> GraphRegistry:
    graphs = GraphRegistry()
    graphs.register("walk", _walk())
    if drive:
        graphs.register("drive", _drive())
    return graphs


def _vec(low: float, high: float) -> dict[str, dict[str, float]]:
    return {"income": {"low": low, "high": high}}


def _traj(path, *, origin="o") -> Trajectory:
    return Trajectory(origin, "p", "walk", "park", "nearest", path=path)


def _accumulate(settings: Settings, trajectories, *, collapse: bool = True) -> EdgeAccumulator:
    space = resolve_street_space(_registry(), settings, working_crs=CRS)
    acc = EdgeAccumulator(
        settings,
        edge_corridors=space.corridors,
        axis_map=space.axis_map() if collapse else None,
    )
    for trajectory, vector in trajectories:
        acc.add(trajectory, vector)
    return acc


def _segments(acc: EdgeAccumulator) -> set[tuple[int, int, int]]:
    frame = acc.to_frame()
    return set(zip(frame["u"], frame["v"], frame["key"], strict=True))


# --------------------------------------------------------------------------- #
# The axis map                                                                 #
# --------------------------------------------------------------------------- #


def test_both_sidewalks_map_onto_the_roadway_axis_and_the_crossing_does_not() -> None:
    space = resolve_street_space(_registry(), _settings(), working_crs=CRS)
    axis = space.axis_map()
    assert {edge: axis[edge] for edge in NORTH + SOUTH} == {edge: AXIS for edge in NORTH + SOUTH}
    assert CROSSING not in axis  # perpendicular: its own street space
    assert AXIS not in axis  # the anchor already is the axis
    assert space.params["collapse_to_axis"] is True


def test_collapse_is_on_by_default() -> None:
    assert Settings().network.street_space.collapse_to_axis is True


# --------------------------------------------------------------------------- #
# Deposits on the axis                                                         #
# --------------------------------------------------------------------------- #


def test_a_block_walked_in_pieces_counts_once_on_the_axis() -> None:
    acc = _accumulate(_settings(), [(_traj(NORTH), _vec(3, 1))])
    frame = acc.to_frame()
    assert _segments(acc) == {AXIS}
    assert frame.set_index("class")["mass"].to_dict() == {"low": 3.0, "high": 1.0}
    assert set(frame["n_paths"]) == {1}
    assert set(frame["corridor"]) == {"e:1:2:0"}
    assert set(frame["length_m"]) == {100.0}  # the axis's own length, not a sidewalk piece's


def test_both_sidewalks_meet_on_one_segment() -> None:
    """Low income on the north side, high on the south: one segment, both classes."""
    settings = _settings()
    acc = _accumulate(settings, [(_traj(NORTH, origin="a"), _vec(4, 0)), (_traj(SOUTH, origin="b"), _vec(0, 4))])
    frame = acc.to_frame()
    assert _segments(acc) == {AXIS}
    assert frame.set_index("class")["mass"].to_dict() == {"low": 4.0, "high": 4.0}
    assert set(frame["n_paths"]) == {2}
    # Per sidewalk each segment is single-class (diversity 0); on the axis they mix.
    diversity = VolumeWeightedDiversityMetric().compute(frame, settings)
    assert diversity.iloc[0].iloc[-1] == pytest.approx(8.0)


def test_crossing_mid_block_keeps_the_crossing_and_counts_the_axis_once() -> None:
    acc = _accumulate(_settings(), [(_traj([NORTH[0], CROSSING, SOUTH[1]]), _vec(1, 1))])
    frame = acc.to_frame()
    assert _segments(acc) == {AXIS, CROSSING}
    assert frame.groupby(["u", "v", "key"])["mass"].sum().to_dict() == {AXIS: 2.0, CROSSING: 2.0}
    assert acc.edge_mass_total == pytest.approx(frame["mass"].sum())  # one representative mass per deposit


def test_conservation_holds_on_the_axis() -> None:
    acc = _accumulate(
        _settings(),
        [(_traj(NORTH), _vec(2, 1)), (_traj(SOUTH + [CROSSING]), _vec(1, 1)), (_traj(None), _vec(5, 0))],
    )
    check_weight_conservation(acc.ledger())
    frame = acc.to_frame()
    first_attribute = frame[frame["attribute"] == "income"]
    assert acc.edge_mass_total == pytest.approx(first_attribute["mass"].sum())


def test_switched_off_keeps_every_sidewalk_piece() -> None:
    acc = _accumulate(_settings(), [(_traj(NORTH), _vec(1, 0)), (_traj(SOUTH), _vec(0, 1))], collapse=False)
    assert _segments(acc) == set(NORTH + SOUTH)
    assert acc.n_axis_edges == 0


def test_leg_partitions_stay_aligned_after_dedup() -> None:
    """A transit trip's walking legs collapse; its ride leg keeps its own partition."""
    ride = (2, 3, 0)  # a rail edge nobody maps
    trajectory = Trajectory("o", "p", "transit", "work", "od", path=[NORTH[0], NORTH[1], ride])
    trajectory.leg_modes = ["walk", "walk", "transit"]
    acc = _accumulate(_settings(), [(trajectory, _vec(1, 0))])
    frame = acc.to_frame()
    by_mode = {mode: set(zip(g["u"], g["v"], g["key"], strict=True)) for mode, g in frame.groupby("mode")}
    assert by_mode == {"walk": {AXIS}, "transit": {ride}}


# --------------------------------------------------------------------------- #
# Walk-only runs: the drive graph as an anchor only                            #
# --------------------------------------------------------------------------- #


def test_a_walk_only_run_asks_for_an_anchor_graph() -> None:
    assert _needs_axis_anchor(Settings.model_validate({"network": {"modes": ["walk"]}}))
    assert not _needs_axis_anchor(Settings.model_validate({"network": {"modes": ["walk", "drive"]}}))
    assert not _needs_axis_anchor(
        Settings.model_validate({"network": {"modes": ["walk"], "street_space": {"collapse_to_axis": False}}})
    )


def test_an_anchor_only_drive_graph_resolves_the_axis_without_being_routed() -> None:
    anchors = GraphRegistry()
    anchors.register("drive", _drive())
    state = SimpleNamespace(graphs=_registry(drive=False), anchor_graphs=anchors, boundary=SimpleNamespace(crs=CRS))
    space = _resolve_street_space(state, _settings())
    assert space is not None
    assert space.axis_map()[NORTH[0]] == AXIS
    assert state.graphs.modes() == ["walk"]  # the routed registry is untouched


def test_without_an_anchor_a_walk_only_run_stays_per_sidewalk() -> None:
    state = SimpleNamespace(graphs=_registry(drive=False), anchor_graphs=None, boundary=SimpleNamespace(crs=CRS))
    assert _resolve_street_space(state, _settings()) is None


def test_an_axis_segment_takes_the_roadway_geometry() -> None:
    anchors = GraphRegistry()
    anchors.register("drive", _drive())
    acc = _accumulate(_settings(), [(_traj(NORTH), _vec(1, 0))])
    rows = acc.to_frame()[["mode", "u", "v", "key"]].drop_duplicates()
    geometries, n_missing = resolve_geometries(rows, with_anchor_graphs(_registry(drive=False), anchors))
    assert n_missing == 0
    assert list(geometries[0].coords) == [(0.0, 0.0), (100.0, 0.0)]
