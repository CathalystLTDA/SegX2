"""Predominance intensity — how far each class is above or below its share of the
city on each street segment.

``0`` is the city's own proportion, ``1`` a street with that class alone, and a
negative value a class present less than in the city. It is defined for every
class, unlike ``predominant_group``, which only names the largest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from segx.metrics._shares import CLASS_KEYS, class_shares
from segx.metrics.base import Metric
from segx.metrics.registry import register_metric

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import Settings

__all__ = ["PredominanceIntensityMetric"]


@register_metric
class PredominanceIntensityMetric(Metric):
    """``[p_g(s) − p_g(city)] / [1 − p_g(city)]`` per segment and class."""

    name = "predominance_intensity"
    description = (
        "One value per class on each segment: how far the class is above or below its share of the "
        "city's trips. Below 0 = under-represented, 0 = as in the city, 1 = that class alone. "
        "Network value: mean over segments, per class."
    )
    formula = (
        "PI_g(s) = [p_g(s) − p_g(city)] / [1 − p_g(city)]\np_g(s) = P_g(s) / Pₜ(s)   p_g(city) = Σₛ P_g(s) / Σₛ Pₜ(s)"
    )

    def compute(self, edge_table, settings: Settings):  # noqa: ARG002
        import pandas as pd

        if edge_table.empty:
            return pd.DataFrame(columns=[*CLASS_KEYS, self.name])
        return class_shares(edge_table).rename(columns={"intensity": self.name})[[*CLASS_KEYS, self.name]]

    def summarize(self, per_segment, settings: Settings):  # noqa: ARG002
        """Mean over segments, one row per class."""
        import pandas as pd

        keys = ["mode", "category", "binding", "attribute", "class"]
        if per_segment.empty:
            return pd.DataFrame(columns=[*keys, self.name])
        return per_segment.groupby(keys, sort=False)[self.name].mean().reset_index()
