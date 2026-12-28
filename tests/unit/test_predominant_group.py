"""Predominant group per segment, and the km each group predominates on."""

from __future__ import annotations

import pandas as pd
import pytest

from segx.config import DemographicAttribute, DemographicSchema, Settings
from segx.metrics.registry import get_metric


def _settings() -> Settings:
    return Settings(
        demographics=DemographicSchema(
            attributes=[DemographicAttribute(name="income", kind="categorical", categories=["low", "high"])]
        )
    )


def _edge_table(segments: dict[tuple[int, int, int], dict[str, float]]) -> pd.DataFrame:
    """One partition (walk/park/nearest), one attribute (income low/high)."""
    rows = []
    for (u, v, key), classes in segments.items():
        for cls in ("low", "high"):
            rows.append(
                {
                    "mode": "walk",
                    "category": "park",
                    "binding": "nearest",
                    "u": u,
                    "v": v,
                    "key": key,
                    "attribute": "income",
                    "class": cls,
                    "mass": classes[cls],
                    "n_paths": 1,
                    "layer": "street",
                    "length_m": 100.0 * v,
                }
            )
    return pd.DataFrame(rows)


def _compute(segments):
    metric = get_metric("predominant_group")()
    out = metric.compute(_edge_table(segments), _settings())
    return out, metric.summarize(out, _settings())


def test_the_group_with_most_mass_wins_and_a_tie_goes_to_the_first_class():
    out, _ = _compute(
        {
            (0, 1, 0): {"low": 1.0, "high": 3.0},
            (1, 2, 0): {"low": 1.0, "high": 1.0},
            (2, 3, 0): {"low": 0.0, "high": 0.0},
        }
    )
    assert out["predominant_group"].tolist() == ["high", "low", None]


def test_summary_counts_segments_and_km_leaving_out_empty_streets():
    # lengths are 100 * v: high holds 100 m, low holds 200 + 300 m, nobody uses the 400 m one
    _, summary = _compute(
        {
            (0, 1, 0): {"low": 1.0, "high": 3.0},
            (1, 2, 0): {"low": 2.0, "high": 1.0},
            (2, 3, 0): {"low": 2.0, "high": 0.0},
            (3, 4, 0): {"low": 0.0, "high": 0.0},
        }
    )
    by_group = summary.set_index("predominant_group")
    assert by_group.loc["low", "n_segments"] == 2 and by_group.loc["high", "n_segments"] == 1
    assert by_group.loc["low", "km"] == pytest.approx(0.5)
    assert by_group.loc["high", "share_km"] == pytest.approx(1 / 6)


def test_a_table_without_lengths_has_unknown_km_not_zero():
    table = _edge_table({(0, 1, 0): {"low": 1.0, "high": 3.0}}).drop(columns=["layer", "length_m"])
    metric = get_metric("predominant_group")()
    summary = metric.summarize(metric.compute(table, _settings()), _settings())
    assert summary["n_segments"].tolist() == [1]
    assert summary["km"].isna().all()


def test_empty_table():
    metric = get_metric("predominant_group")()
    out = metric.compute(pd.DataFrame(), _settings())
    assert out.empty and "predominant_group" in out.columns
    assert metric.summarize(out, _settings()).empty
