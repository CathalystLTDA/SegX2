"""Exclusive spaces — the street segments used almost only by one social group.

For every class ``g`` and segment ``s``::

    EX_g(s) = 1 − [1 − p_g(s)] / [1 − p_g(city)]        exclusive(s, g) = EX_g(s) ≥ τ

``EX = 0.9`` reads "the other classes are present 90 % less than if the street had
the city's composition". The share a class needs on the street, ``τ + (1 − τ) ·
p_g(city)``, never passes 100 %, so any class can have exclusive streets, the
city's largest included. The fixed cut on the location quotient this replaces
(``LQ ≥ 2``) could never mark a class holding more than half of the city.

``EX`` is the same number as ``predominance_intensity`` (:mod:`segx.metrics._shares`).
``lq`` is published for description; it decides nothing.

**Few trips look exclusive.** A street with one trip has one class, hence ``EX = 1``.
Nothing here filters those: ``n_paths`` is in the output beside the flag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from segx.metrics._segments import with_extent
from segx.metrics._shares import CLASS_KEYS, class_shares
from segx.metrics.base import Metric
from segx.metrics.registry import register_metric

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import Settings

__all__ = ["SENSITIVITY_CUTS", "ExclusiveSpacesMetric"]

_NETWORK_KEYS: tuple[str, ...] = ("mode", "category", "binding", "attribute", "layer", "class")

#: the cuts of the sensitivity table: 0.50, 0.55, … 1.00
SENSITIVITY_CUTS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(11))

#: Shares are ratios of float sums: a street exactly on the cut must not fall by rounding.
_EPS = 1e-9


@register_metric
class ExclusiveSpacesMetric(Metric):
    """Per segment and class: share, LQ, EX and whether the segment is exclusive to it."""

    name = "exclusive_spaces"
    description = (
        "Segments used almost only by one class: exclusive to it when the other classes are present "
        "at least τ less than if the street had the city's composition; τ = "
        "metrics.exclusive_spaces.min_intensity (default 0.90). A street with very few trips easily "
        "passes: see n_paths beside it. Network value: segments, km and share of the network "
        "exclusive to each class."
    )
    formula = (
        "EX_g(s) = 1 − [1 − p_g(s)] / [1 − p_g(city)]\n"
        "exclusive(s, g) = EX_g(s) ≥ τ\n"
        "p_g(s) = P_g(s) / Pₜ(s)   p_g(city) = Σₛ P_g(s) / Σₛ Pₜ(s)"
    )

    def compute(self, edge_table, settings: Settings):
        import pandas as pd

        values = ["share", "lq", "ex", "exclusive"]
        if edge_table.empty:
            return pd.DataFrame(columns=[*CLASS_KEYS, *values, "layer", "length_m"])
        out = class_shares(edge_table).rename(columns={"intensity": "ex"})
        out["lq"] = out["share"] / out["city_share"].where(out["city_share"] > 0.0)
        out["exclusive"] = out["ex"] >= settings.metrics.exclusive_spaces.min_intensity - _EPS  # NaN is False
        return with_extent(out[[*CLASS_KEYS, *values]], edge_table)

    def summarize(self, per_segment, settings: Settings):  # noqa: ARG002
        """Segments and km exclusive to each class, against the layer's used network."""
        return _exclusive_network(per_segment, per_segment["exclusive"].astype(bool))

    def tables(self, per_segment, settings: Settings):  # noqa: ARG002
        """The same summary at a range of cuts: how much the conclusion hangs on τ."""
        import pandas as pd

        frames = [
            _exclusive_network(per_segment, per_segment["ex"] >= cut - _EPS).assign(min_intensity=cut)
            for cut in SENSITIVITY_CUTS
        ]
        return {"exclusive_spaces_by_cut": pd.concat(frames, ignore_index=True)}


def _exclusive_network(per_segment, flagged):
    """Per :data:`_NETWORK_KEYS`: exclusive and total segments and km. A street nobody uses counts in neither."""
    keys = list(_NETWORK_KEYS)
    used = per_segment["share"].notna()
    km = per_segment["length_m"].astype(float) / 1000.0
    frame = per_segment[keys].assign(
        n_exclusive=flagged.astype(int),
        n_segments=1,
        # unknown lengths stay unknown instead of adding 0
        km_exclusive=km.where(flagged, 0.0),
        km=km,
    )[used]
    out = frame.groupby(keys, sort=False).sum(min_count=1).reset_index()
    out["share_km"] = out["km_exclusive"] / out["km"].where(out["km"] > 0.0)
    return out
