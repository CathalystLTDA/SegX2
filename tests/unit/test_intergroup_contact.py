"""Intergroup contact — the directed group × group matrix, by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from segx.config import Settings
from segx.metrics.exposure import GroupCentredExposureMetric
from segx.metrics.intergroup_contact import IntergroupContactMetric, contact_matrix

CLASSES = ("low", "mid", "high")


def _table(streets: list[tuple[float, float, float]], mode: str = "all") -> pd.DataFrame:
    same = {"mode": mode, "category": "all", "binding": "od", "key": 0, "attribute": "income"}
    return pd.DataFrame(
        [
            {**same, "u": u, "v": u + 1, "class": label, "mass": mass}
            for u, masses in enumerate(streets)
            for label, mass in zip(CLASSES, masses, strict=True)
        ]
    )


def _matrix(table: pd.DataFrame) -> pd.DataFrame:
    return contact_matrix(IntergroupContactMetric().compute(table, Settings()))


def test_the_values_by_hand():
    # street 0: 6 low + 2 high; street 1: 2 low + 2 mid
    got = _matrix(_table([(6, 0, 2), (2, 2, 0)]))
    # low meets high only on street 0: 6 people see 2/8, 2 people see none
    assert got.loc["low", "high"] == pytest.approx(6 * 0.25 / 8)
    assert got.loc["low", "mid"] == pytest.approx(2 * 0.5 / 8)
    assert got.loc["low", "low"] == pytest.approx((6 * 0.75 + 2 * 0.5) / 8)
    assert got.loc["high", "low"] == pytest.approx(0.75)  # the small group meets the large one far more
    assert got.loc["high", "mid"] == 0.0  # they never share a street
    assert list(got.index) == list(got.columns) == list(CLASSES)


def test_rows_add_up_to_one_and_total_contact_balances():
    streets = np.random.default_rng(42).gamma(0.5, 20.0, size=(200, 3))
    got = _matrix(_table([tuple(s) for s in streets])).to_numpy()
    assert got.sum(axis=1) == pytest.approx(np.ones(3))
    people = streets.sum(axis=0)
    total = people[:, None] * got
    assert total == pytest.approx(total.T)
    assert got[0, 1] != pytest.approx(got[1, 0])


def test_a_city_with_the_same_mix_everywhere_gives_the_city_composition():
    got = _matrix(_table([(6, 3, 1), (12, 6, 2)])).to_numpy()
    assert got == pytest.approx(np.tile([0.6, 0.3, 0.1], (3, 1)))


def test_an_absent_class_meets_nobody_and_is_met_by_nobody():
    got = _matrix(_table([(6, 2, 0), (0, 0, 0)]))
    assert got.loc["high"].isna().all()
    assert got["high"].drop("high").tolist() == [0.0, 0.0]


def test_partitions_do_not_mix_and_the_mode_factor_does_not_apply():
    table = pd.concat([_table([(6, 0, 2)]), _table([(1, 1, 0)], mode="walk")])
    metric = IntergroupContactMetric()
    plain = metric.compute(table, Settings())
    assert contact_matrix(plain[plain["mode"] == "walk"]).loc["low", "mid"] == pytest.approx(0.5)
    half = Settings()._with_overrides({"metrics.cross_mode.factor": 0.5})
    pd.testing.assert_frame_equal(metric.compute(table, half), plain)
    assert metric.requires == () and GroupCentredExposureMetric.requires == ("mode_table",)
    sheet = metric.tables(plain, Settings())["intergroup_contact_matrix"]
    assert sheet["mode"].tolist() == ["all"] * 3 + ["walk"] * 3
    assert list(sheet.columns)[-3:] == list(CLASSES)


def test_empty_table():
    metric = IntergroupContactMetric()
    out = metric.compute(pd.DataFrame(), Settings())
    assert out.empty and {"class", "other_class", "intergroup_contact"} <= set(out.columns)
    assert metric.summarize(out, Settings()).empty


def test_the_host_gets_the_matrix_with_null_for_an_absent_class():
    from segx.rpc import _contact_matrices

    (got,) = _contact_matrices(IntergroupContactMetric().compute(_table([(6, 2, 0)]), Settings()))
    assert got["groups"] == list(CLASSES)
    assert got["matrix"] == [[0.75, 0.25, 0.0], [0.75, 0.25, 0.0], [None, None, None]]
    assert _contact_matrices(None) == []
