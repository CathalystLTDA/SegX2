"""Predominance intensity and exclusive spaces — one number read two ways, by hand."""

from __future__ import annotations

import pandas as pd
import pytest

from segx.config import DemographicAttribute, DemographicSchema, Settings
from segx.metrics.registry import get_metric

KEYS = ["u", "class"]


def _settings(**overrides) -> Settings:
    schema = DemographicSchema(
        attributes=[DemographicAttribute(name="income", kind="categorical", categories=["low", "high"])]
    )
    return Settings(demographics=schema)._with_overrides(overrides)


def _table(streets: dict[int, tuple[float, float]], *, mode: str = "all", layer: str = "street") -> pd.DataFrame:
    """Streets ``u -> (low, high)``; street *u* is ``100 · u`` metres long."""
    same = {"mode": mode, "category": "all", "binding": "od", "key": 0, "attribute": "income", "n_paths": 1}
    return pd.DataFrame(
        [
            {**same, "u": u, "v": u + 1, "class": label, "mass": mass, "layer": layer, "length_m": 100.0 * u}
            for u, masses in streets.items()
            for label, mass in zip(("low", "high"), masses, strict=True)
        ]
    )


def _run(name: str, table: pd.DataFrame, **overrides):
    metric, settings = get_metric(name)(), _settings(**overrides)
    out = metric.compute(table, settings)
    return metric, settings, out


# low holds 80 of 100: the city's majority
CITY = {1: (60.0, 0.0), 2: (19.0, 1.0), 3: (1.0, 19.0)}


def test_the_values_by_hand():
    *_, out = _run("exclusive_spaces", _table(CITY))
    got = out.set_index(KEYS)
    # street 2: low 95 % there, 80 % in the city -> (0.95 - 0.8) / 0.2 = 0.75
    assert got.loc[(2, "low"), "ex"] == pytest.approx(0.75)
    assert got.loc[(2, "low"), "lq"] == pytest.approx(0.95 / 0.8)
    # high 5 % there, 20 % in the city -> (0.05 - 0.2) / 0.8
    assert got.loc[(2, "high"), "ex"] == pytest.approx(-0.1875)
    assert got.loc[(1, "low"), "ex"] == pytest.approx(1.0)
    assert got.loc[(3, "high"), "ex"] == pytest.approx((0.95 - 0.2) / 0.8)  # 0.9375


def test_the_majority_can_have_exclusive_streets():
    """The rule this replaces needed LQ >= 2, out of reach for a class above half of the city."""
    *_, out = _run("exclusive_spaces", _table(CITY))
    flagged = out[out["exclusive"]].set_index("u")["class"].to_dict()
    assert flagged == {1: "low", 3: "high"}
    assert out.loc[(out["u"] == 1) & (out["class"] == "low"), "lq"].item() < 2


def test_predominance_intensity_is_the_same_number():
    *_, ex = _run("exclusive_spaces", _table(CITY))
    *_, pi = _run("predominance_intensity", _table(CITY))
    assert pi["predominance_intensity"].tolist() == ex["ex"].tolist()


def test_the_cut_equals_a_location_quotient_of_its_own_per_class():
    """EX >= t  <=>  LQ >= [1 - (1 - t)(1 - p)] / p, the equivalence in the report (4.2)."""
    *_, out = _run("exclusive_spaces", _table({u: (float(u), 40.0 - u) for u in range(1, 40)}))
    p = {"low": 780 / 1560, "high": 780 / 1560}
    implied = out["class"].map({c: (1 - 0.1 * (1 - v)) / v for c, v in p.items()})
    assert (out["exclusive"] == (out["lq"] >= implied - 1e-9)).all()
    assert out["exclusive"].any() and not out["exclusive"].all()


def test_a_street_exactly_on_the_cut_is_exclusive():
    # city half and half; 95 % on the street is EX = 0.9 exactly
    *_, out = _run("exclusive_spaces", _table({1: (95.0, 5.0), 2: (5.0, 95.0)}))
    assert out.set_index(KEYS)["exclusive"].to_dict() == {
        (1, "low"): True,
        (1, "high"): False,
        (2, "low"): False,
        (2, "high"): True,
    }


def test_summary_in_km_and_share_of_the_network():
    metric, settings, out = _run("exclusive_spaces", _table(CITY | {4: (0.0, 0.0)}))
    got = metric.summarize(out, settings).set_index("class")
    assert got["n_segments"].tolist() == [3, 3]  # nobody uses street 4
    assert got["km"].tolist() == pytest.approx([0.6, 0.6])
    assert got["km_exclusive"].to_dict() == pytest.approx({"low": 0.1, "high": 0.3})
    assert got["share_km"].to_dict() == pytest.approx({"low": 1 / 6, "high": 0.5})


def test_the_cut_is_a_setting_and_the_table_by_cut_holds_the_same_numbers():
    metric, settings, out = _run("exclusive_spaces", _table(CITY), **{"metrics.exclusive_spaces.min_intensity": 0.75})
    assert out[out["exclusive"]].set_index("u")["class"].to_dict() == {1: "low", 2: "low", 3: "high"}
    by_cut = metric.tables(out, settings)["exclusive_spaces_by_cut"]
    at = by_cut[by_cut["min_intensity"] == 0.75].set_index("class")["km_exclusive"]
    assert at.to_dict() == pytest.approx(metric.summarize(out, settings).set_index("class")["km_exclusive"].to_dict())
    low = by_cut[by_cut["class"] == "low"].sort_values("min_intensity")["km_exclusive"]
    assert low.is_monotonic_decreasing and by_cut["min_intensity"].nunique() == 11


def test_rail_and_street_km_are_not_added_up():
    table = pd.concat([_table(CITY), _table({7: (5.0, 0.0)}, layer="rail_line")])
    metric, settings, out = _run("exclusive_spaces", table)
    got = metric.summarize(out, settings).set_index(["layer", "class"])["km"]
    assert got["street", "low"] == pytest.approx(0.6) and got["rail_line", "low"] == pytest.approx(0.7)


def test_each_mode_is_compared_with_its_own_travellers():
    walk = _table({1: (1.0, 1.0), 2: (1.0, 1.0)}, mode="walk")
    *_, out = _run("predominance_intensity", pd.concat([_table(CITY), walk]))
    assert out.loc[out["mode"] == "walk", "predominance_intensity"].tolist() == pytest.approx([0.0] * 4)


def test_undefined_is_nan_and_never_exclusive():
    # nobody on street 2; then a city with one class only
    *_, empty = _run("exclusive_spaces", _table({1: (3.0, 1.0), 2: (0.0, 0.0)}))
    assert empty.loc[empty["u"] == 2, "ex"].isna().all()
    assert not empty.loc[empty["u"] == 2, "exclusive"].any()
    *_, alone = _run("exclusive_spaces", _table({1: (3.0, 0.0), 2: (0.1, 0.0)}))
    got = alone.set_index(KEYS)
    assert got["ex"].xs("low", level="class").isna().all() and not alone["exclusive"].any()
    assert got["lq"].xs("high", level="class").isna().all()
    assert got["ex"].xs("high", level="class").tolist() == [0.0, 0.0]


def test_unknown_lengths_give_unknown_km():
    metric, settings, out = _run("exclusive_spaces", _table(CITY).drop(columns=["layer", "length_m"]))
    got = metric.summarize(out, settings)
    assert got["n_exclusive"].tolist() == [1, 1]
    assert got["km"].isna().all() and got["share_km"].isna().all()


@pytest.mark.parametrize("name", ["exclusive_spaces", "predominance_intensity"])
def test_empty_table(name):
    metric, settings, out = _run(name, pd.DataFrame())
    assert out.empty and "class" in out.columns
    assert metric.summarize(out, settings).empty


@pytest.mark.parametrize("cut", [0.5, 1.01, -1])
def test_a_cut_two_classes_could_pass_is_refused(cut):
    with pytest.raises(ValueError, match="min_intensity"):
        _settings(**{"metrics.exclusive_spaces.min_intensity": cut})


def test_the_old_threshold_is_refused_instead_of_ignored():
    with pytest.raises(ValueError, match="min_intensity"):
        Settings.model_validate({"metrics": {"exclusive_lq_threshold": 2.0}})


def test_the_host_gets_json_numbers_and_null_for_unknown_km():
    import json

    from segx.rpc import _exclusive_summary

    metric, settings, out = _run("exclusive_spaces", _table(CITY))
    got = _exclusive_summary(settings, metric.summarize(out, settings))
    assert got["min_intensity"] == 0.9
    assert [(r["group"], r["n_exclusive"], r["share_km"]) for r in got["rows"]] == [
        ("low", 1, pytest.approx(1 / 6)),
        ("high", 1, pytest.approx(0.5)),
    ]
    *_, bare = _run("exclusive_spaces", _table(CITY).drop(columns=["layer", "length_m"]))
    unknown = _exclusive_summary(settings, metric.summarize(bare, settings))
    assert unknown["rows"][0]["km"] is None
    json.dumps([got, unknown], allow_nan=False)
    assert _exclusive_summary(settings, None) is None
