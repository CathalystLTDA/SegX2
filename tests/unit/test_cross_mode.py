"""How the travel modes weigh on each other in ``exposure``, and whether they met — hand-computable.

One segment, ``(0, 1, 0)``, a single ``income`` attribute over ``{low, high}`` and
two modes on it:

======  =====  ======
        low    high
======  =====  ======
walk    3      1
transit 0      4
======  =====  ======

=======  =====================  ==========================
factor   walk sees              transit sees
=======  =====================  ==========================
1        (3, 5) -> 0.9544       (3, 5) -> 0.9544
0.5      (3, 3) -> 1.0          (1.5, 4.5) -> 0.8113
0        (3, 1) -> 0.8113       (0, 4) -> 0.0
=======  =====================  ==========================

``low`` is on foot only, so its exposure is what walkers see; ``high`` is one
walker and four passengers, so it is ``(1 * walk + 4 * transit) / 5``.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from segx.aggregation.mode_audit import (
    cross_mode_combination_counts,
    cross_mode_stats,
    warn_on_empty_joins,
)
from segx.aggregation.mode_pool import pool_modes
from segx.config import (
    CrossModeConfig,
    DemographicAttribute,
    DemographicSchema,
    MetricsConfig,
    Settings,
)
from segx.errors import ConfigValueError
from segx.io.writers import build_provenance
from segx.metrics.exposure import GroupCentredExposureMetric, exposure_across_modes
from segx.metrics.registry import available_metrics

H_3_5 = 0.954434002924965
H_3_1 = 0.8112781244591328


def _settings(factor: float = 0.5, overrides: dict[str, float] | None = None) -> Settings:
    return Settings(
        demographics=DemographicSchema(
            attributes=[DemographicAttribute(name="income", kind="categorical", categories=["low", "high"])]
        ),
        metrics=MetricsConfig(cross_mode=CrossModeConfig(factor=factor, overrides=dict(overrides or {}))),
    )


def _rows(records: list[tuple]) -> pd.DataFrame:
    """``(mode, u, v, key, layer, class, mass)`` -> the accumulator's frame shape."""
    return pd.DataFrame(
        [
            {
                "mode": mode,
                "category": "commute",
                "binding": "od",
                "u": u,
                "v": v,
                "key": key,
                "layer": layer,
                "attribute": "income",
                "class": cls,
                "mass": mass,
                "n_paths": 1,
            }
            for mode, u, v, key, layer, cls, mass in records
        ]
    )


def _one_segment() -> pd.DataFrame:
    return _rows(
        [
            ("walk", 0, 1, 0, "street", "low", 3.0),
            ("walk", 0, 1, 0, "street", "high", 1.0),
            ("transit", 0, 1, 0, "street", "low", 0.0),
            ("transit", 0, 1, 0, "street", "high", 4.0),
        ]
    )


def _exposure(table: pd.DataFrame, settings: Settings) -> dict[str, float]:
    """``class -> exposure`` of a mode table, as a run computes it (no separate modes)."""
    out = GroupCentredExposureMetric().compute(pool_modes(table), settings, mode_table=table)
    assert set(out["mode"]) == {"all"}
    return dict(zip(out["class"], out["group_centred_exposure"].astype(float), strict=True))


# --------------------------------------------------------------------------- #
# The factor                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("factor", "low", "high"),
    [
        (1.0, H_3_5, H_3_5),
        (0.5, 1.0, (1 * 1.0 + 4 * H_3_1) / 5),
        (0.0, H_3_1, (1 * H_3_1 + 4 * 0.0) / 5),
    ],
)
def test_hand_computed_values(factor: float, low: float, high: float) -> None:
    got = _exposure(_one_segment(), _settings(factor))
    assert got == pytest.approx({"low": low, "high": high})


def test_a_factor_between_the_two_ends() -> None:
    """0.8 -- walkers see (3, 1 + 3.2), passengers (2.4, 4 + 0.8)."""

    def h(*counts: float) -> float:
        return -sum(c / sum(counts) * math.log2(c / sum(counts)) for c in counts)

    got = _exposure(_one_segment(), _settings(0.8))
    assert got["low"] == pytest.approx(h(3.0, 4.2))
    assert got["high"] == pytest.approx((h(3.0, 4.2) + 4 * h(2.4, 4.8)) / 5)


def test_the_default_counts_every_mode_the_same() -> None:
    assert CrossModeConfig().factor == 1.0
    assert _exposure(_one_segment(), _settings(CrossModeConfig().factor)) == pytest.approx(
        {"low": H_3_5, "high": H_3_5}
    )


def _two_streets() -> pd.DataFrame:
    """The fixture street, one walked only, one ridden only and a metro segment."""
    return pd.concat(
        [
            _one_segment(),
            _rows(
                [
                    ("walk", 1, 2, 0, "street", "low", 2.0),
                    ("walk", 1, 2, 0, "street", "high", 5.0),
                    ("transit", 2, 3, 0, "street", "low", 1.0),
                    ("transit", 2, 3, 0, "street", "high", 0.0),
                    ("transit", -1, -2, 0, "rail_line", "low", 6.0),
                    ("transit", -1, -2, 0, "rail_line", "high", 2.0),
                ]
            ),
        ],
        ignore_index=True,
    )


def test_factor_1_is_the_exposure_of_the_pooled_street() -> None:
    """Computed the long way round: `compute` itself takes the short cut at 1."""
    table = _two_streets()
    long_way = exposure_across_modes(table, CrossModeConfig(factor=1.0))
    short_cut = GroupCentredExposureMetric().compute(pool_modes(table), _settings(1.0), mode_table=table)
    pd.testing.assert_frame_equal(long_way, short_cut)


def test_factor_0_is_the_presence_weighted_mean_of_each_mode_alone() -> None:
    table = _two_streets()
    alone = (
        GroupCentredExposureMetric().compute(table, _settings()).set_index(["mode", "class"])["group_centred_exposure"]
    )
    presence = table.groupby(["mode", "class"])["mass"].sum()
    expected = (alone * presence).groupby("class").sum() / presence.groupby("class").sum()
    assert _exposure(table, _settings(0.0)) == pytest.approx(expected.to_dict())


def test_a_pair_override_wins_over_the_factor() -> None:
    table = _one_segment()
    assert _exposure(table, _settings(0.0, {"transit|walk": 0.5})) == pytest.approx(_exposure(table, _settings(0.5)))
    # an override alone is enough to leave the "every mode the same" case
    assert _exposure(table, _settings(1.0, {"transit|walk": 0.0})) == pytest.approx(_exposure(table, _settings(0.0)))
    # and one for a pair this run does not have changes nothing
    assert _exposure(table, _settings(1.0, {"drive|walk": 0.0})) == pytest.approx(_exposure(table, _settings(1.0)))


def test_a_higher_factor_can_lower_the_value() -> None:
    """Counterintuitive but correct: a more concentrated neighbour *lowers* H."""
    table = _rows(
        [
            ("walk", 0, 1, 0, "street", "low", 2.0),
            ("walk", 0, 1, 0, "street", "high", 2.0),  # perfectly mixed on its own
            ("transit", 0, 1, 0, "street", "low", 8.0),  # single-class
            ("transit", 0, 1, 0, "street", "high", 0.0),
        ]
    )
    assert _exposure(table, _settings(1.0))["high"] < _exposure(table, _settings(0.0))["high"]


def test_separate_mode_rows_ignore_the_factor() -> None:
    table = _one_segment()
    walk = table[table["mode"] == "walk"]
    reported = pd.concat([pool_modes(table), walk], ignore_index=True)
    for factor in (0.0, 0.5, 1.0):
        out = GroupCentredExposureMetric().compute(reported, _settings(factor), mode_table=table)
        assert out["mode"].tolist() == ["all", "all", "walk", "walk"]
        assert out.loc[out["mode"] == "walk", "group_centred_exposure"].tolist() == pytest.approx([H_3_1, H_3_1])


def test_a_group_that_never_travels_is_nan_at_any_factor() -> None:
    table = _one_segment()
    table.loc[table["class"] == "low", "mass"] = 0.0
    for factor in (0.0, 0.5, 1.0):
        assert math.isnan(_exposure(table, _settings(factor))["low"])


def test_an_empty_table_is_an_empty_frame() -> None:
    empty = _one_segment().iloc[:0]
    out = GroupCentredExposureMetric().compute(empty, _settings(), mode_table=empty)
    assert out.empty
    assert list(out.columns) == ["mode", "category", "binding", "attribute", "class", "group_centred_exposure"]
    assert cross_mode_stats(empty)["n_modes_present"] == 0


# --------------------------------------------------------------------------- #
# Config and provenance                                                        #
# --------------------------------------------------------------------------- #


def test_overrides_are_order_independent() -> None:
    a = _settings(overrides={"transit|walk": 0.9}).metrics.cross_mode
    assert a == _settings(overrides={"walk|transit": 0.9}).metrics.cross_mode
    assert a.overrides == {"transit|walk": 0.9}  # stored canonically
    assert a.factor_for("walk", "transit") == pytest.approx(0.9)
    assert a.factor_for("walk", "walk") == 1.0
    assert a.factor_for("walk", "drive") == pytest.approx(0.5)  # falls back to `factor`


def test_an_override_survives_the_settings_override_round_trip() -> None:
    """``Settings._with_overrides`` dumps and re-validates, so a non-canonical key
    would have to be canonicalised twice — or leak through."""
    settings = Settings().model_copy()
    updated = settings._with_overrides({"metrics.cross_mode.overrides": {"walk|transit": 0.7}})
    assert updated.metrics.cross_mode.overrides == {"transit|walk": 0.7}
    assert updated._with_overrides({"metrics.cross_mode.factor": 0.25}).metrics.cross_mode.overrides == {
        "transit|walk": 0.7
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"walk|bicycle": 0.5}, "unknown mode"),
        ({"walk|walk": 0.5}, "same mode twice"),
        ({"walk": 0.5}, "mode_a|mode_b"),
        ({"walk|transit": -0.1}, ">= 0"),
    ],
)
def test_bad_overrides_are_rejected(overrides: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CrossModeConfig(overrides=overrides)


def test_a_negative_factor_is_rejected() -> None:
    with pytest.raises(ValueError, match="factor must be >= 0"):
        CrossModeConfig(factor=-0.5)


def test_the_merged_metric_is_gone_and_the_error_says_where_it_went() -> None:
    assert "cross_mode_exposure" not in available_metrics()
    with pytest.raises(ConfigValueError, match=r"merged into `group_centred_exposure`"):
        MetricsConfig(enabled=["group_centred_exposure", "cross_mode_exposure"]).active(available_metrics())


def test_the_provenance_says_what_the_factor_acts_on() -> None:
    settings = _settings(0.8, {"walk|transit": 0.3})
    stamp = build_provenance(
        settings,
        crs=None,
        graphs=None,
        stats={"metrics_enabled": ["volume_weighted_social_diversity", "group_centred_exposure"]},
    )
    assert stamp["cross_mode_weights"] == {
        "applies_to": ["group_centred_exposure"],
        "factor": 0.8,
        "overrides": {"transit|walk": 0.3},
        "per_street_metrics_weight": 1.0,
    }
    without = build_provenance(
        settings, crs=None, graphs=None, stats={"metrics_enabled": ["volume_weighted_social_diversity"]}
    )
    assert without["cross_mode_weights"] is None


# --------------------------------------------------------------------------- #
# The coverage audit                                                           #
# --------------------------------------------------------------------------- #


def test_join_rate_counts_multimode_segments() -> None:
    table = pd.concat(
        [
            _one_segment(),
            _rows(
                [
                    ("walk", 1, 2, 0, "street", "low", 1.0),
                    ("walk", 1, 2, 0, "street", "high", 1.0),
                ]
            ),
        ],
        ignore_index=True,
    )
    stats = cross_mode_stats(table)
    assert stats["n_modes_present"] == 2
    assert stats["n_segments_total"] == 2
    assert stats["n_segments_multimode"] == 1
    assert stats["cross_mode_join_rate"] == pytest.approx(0.5)


def test_combination_counts_break_the_join_rate_out_by_which_modes_met() -> None:
    """One row per *exact* mode set, so a low join rate can be diagnosed.

    Segments here: (0,1) walk+transit, (1,2) walk only, (2,3) all three, (3,4)
    drive only, and (9,9) a rail_line segment that the pooling excludes and this
    table must still *show* rather than drop."""
    table = pd.concat(
        [
            _one_segment(),  # (0, 1, 0): walk + transit
            _rows(
                [
                    ("walk", 1, 2, 0, "street", "low", 1.0),
                    ("walk", 2, 3, 0, "street", "low", 1.0),
                    ("drive", 2, 3, 0, "street", "low", 1.0),
                    ("transit", 2, 3, 0, "street", "low", 1.0),
                    ("drive", 3, 4, 0, "street", "high", 1.0),
                    ("transit", 9, 9, 0, "rail_line", "high", 1.0),
                ]
            ),
        ],
        ignore_index=True,
    )
    got = cross_mode_combination_counts(table)
    counts = {(str(r["layer"]), str(r["modes"])): int(r["n_segments"]) for _, r in got.iterrows()}
    assert counts == {
        ("rail_line", "transit"): 1,
        ("street", "drive"): 1,
        ("street", "walk"): 1,
        ("street", "transit+walk"): 1,
        ("street", "drive+transit+walk"): 1,
    }
    # every street segment is counted exactly once, so the street rows reconcile
    # with `cross_mode_stats` rather than telling a different story
    street = got[got["layer"] == "street"]
    stats = cross_mode_stats(table)
    assert int(street["n_segments"].sum()) == stats["n_segments_total"]
    assert int(street.loc[street["n_modes"] > 1, "n_segments"].sum()) == stats["n_segments_multimode"]
    # sorted single-mode first, so the table reads top to bottom
    assert list(street["n_modes"]) == sorted(street["n_modes"])


def test_combination_counts_of_an_empty_table_are_an_empty_frame() -> None:
    empty = pd.DataFrame(
        columns=["mode", "category", "binding", "u", "v", "key", "layer", "attribute", "class", "mass"]
    )
    out = cross_mode_combination_counts(empty)
    assert out.empty
    assert list(out.columns) == ["layer", "category", "binding", "modes", "n_modes", "n_segments"]


def test_two_modes_that_never_share_a_street_warn_by_name() -> None:
    """The failure mode is not a zero: it is streets that do not mix, which reads
    as a finding. Saying so is what saves a wasted week."""
    table = _rows([("walk", 0, 1, 0, "street", "low", 3.0), ("transit", 5, 6, 0, "street", "high", 4.0)])
    stats = cross_mode_stats(table)
    assert stats["cross_mode_join_rate"] == 0.0
    assert stats["pair_join_rates"]["transit|walk"]["n_shared"] == 0
    with pytest.warns(UserWarning, match=r"transit\|walk"):
        warn_on_empty_joins(stats)


def test_no_warning_for_one_mode_or_for_modes_that_met(recwarn) -> None:
    warn_on_empty_joins(cross_mode_stats(_one_segment()))
    warn_on_empty_joins(cross_mode_stats(_rows([("walk", 0, 1, 0, "street", "low", 3.0)])))
    assert [w for w in recwarn if "travel modes" in str(w.message)] == []


def _corridor_rows(records: list[tuple]) -> pd.DataFrame:
    """``(mode, u, v, key, corridor, length_m, class, mass)`` -> frame shape.

    The post-P7.2 accumulator output: same as :func:`_rows` plus the canonical
    street space each segment sits in and how long it is.
    """
    return pd.DataFrame(
        [
            {
                "mode": mode,
                "category": "commute",
                "binding": "od",
                "u": u,
                "v": v,
                "key": key,
                "layer": "street",
                "corridor": corridor,
                "length_m": length,
                "attribute": "income",
                "class": cls,
                "mass": mass,
                "n_paths": 1,
            }
            for mode, u, v, key, corridor, length, cls, mass in records
        ]
    )


def test_combination_counts_group_by_corridor() -> None:
    """The acceptance table. Two OSM ways, one corridor -> one `drive+walk` row."""
    table = _corridor_rows(
        [
            ("walk", 10, 11, 0, "e:1:2:0", 100.0, "low", 3.0),
            ("drive", 1, 2, 0, "e:1:2:0", 100.0, "high", 4.0),
        ]
    )
    out = cross_mode_combination_counts(table)
    assert out["modes"].tolist() == ["drive+walk"]
    assert int(out["n_segments"].iloc[0]) == 1
