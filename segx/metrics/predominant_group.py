"""Predominant group — the social group with the strongest presence on each street
segment. P5, reduced to the group itself in the 2026-12 measures review.

How sharply the group predominates is not measured here: against an even split
that is ``mobility_segregation``, and against the city's own composition it is
``predominance_intensity``.

Convention: a segment with no demographic mass has no predominant group (``None``,
invariant #2). A tie goes to the class that comes first in the schema.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from segx.metrics._segments import segment_extent, segment_groups, with_extent
from segx.metrics.base import Metric
from segx.metrics.registry import register_metric

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import Settings

__all__ = ["PredominantGroupMetric"]

#: one segment under a partition and attribute (matches ``EdgeAccumulator.to_frame``)
_SEGMENT_KEYS: tuple[str, ...] = ("mode", "category", "binding", "u", "v", "key", "attribute")


@register_metric
class PredominantGroupMetric(Metric):
    """The class with the most mass on each segment. P5."""

    name = "predominant_group"
    description = (
        "Which class has the strongest presence on each segment (its colour on the map). Network "
        "value: segments and km where each class predominates."
    )
    formula = "predominant(s) = argmaxᵢ Pᵢ(s)"

    def compute(self, edge_table, settings: Settings):  # noqa: ARG002
        import pandas as pd

        if edge_table.empty:
            return pd.DataFrame(columns=[*_SEGMENT_KEYS, self.name, "layer", "length_m"])
        groups = segment_groups(edge_table, _SEGMENT_KEYS)
        winners = [
            str(classes[int(masses.argmax())]) if math.fsum(masses) > 0.0 else None
            for masses, classes in groups.arrays("mass", "class")
        ]
        out = groups.keys
        out[self.name] = pd.Series(winners, dtype=object)
        return with_extent(out, edge_table)

    def summarize(self, per_segment, settings: Settings):  # noqa: ARG002
        """Segments and km per predominant class, and their share of the layer's km."""
        keys = ["mode", "category", "binding", "attribute", "layer"]
        return segment_extent(per_segment.dropna(subset=[self.name]), keys, self.name)
