"""Group-centred exposure — the potential group diversity each social group experiences across
the street network ("Social exposure"). P5, with the travel modes since P7.1.

For each segment the composition entropy ``H`` (Shannon, proportions/bits — how
mixed the people on that segment are) is computed. Then, per group ``g``, we
average ``H`` over the segments ``g`` actually traverses (``mass_g > 0``), weighted
by ``g``'s presence ``mass_g`` on each. The result: one exposure value per group,
per ``(mode, category, binding, attribute)`` partition — how much diversity a group
is potentially exposed to on its daily trajectories.

**How much another travel mode counts.** A traveller of mode ``m`` sees the people
of mode ``m'`` on the same street at the weight ``metrics.cross_mode.factor_for(m,
m')``:

.. code-block:: text

    P_eff(s, m) = P(s, m) + Σ_{m' ≠ m} f(m, m') · P(s, m')
    E_g         = Σ_s Σ_m P_g(s, m) · H(P_eff(s, m)) / Σ_s Σ_m P_g(s, m)

* ``f = 1`` (default): every mode counts the same, and ``E_g`` is exactly the
  exposure of the pooled street the other metrics read;
* ``f = 0``: the modes never meet, and ``E_g`` is the mean of the exposures inside
  each mode, weighted by the group's presence in it;
* in between, a pedestrian and a bus passenger are co-present, less than two
  pedestrians are.

The factor belongs to this metric alone. A per-segment measure has no observer, so
the maps always count every mode at weight 1. The rows of a separate mode
(``metrics.separate_modes``) count that mode's travellers only, whatever the factor.

Two things to know: a factor above 0 can *lower* the value, when the mode joining in
is more concentrated than the one observing; and the effect is asymmetric, since a
few bus passengers barely move what many pedestrians see while the pedestrians
dominate what the passengers see.

Convention: a group that traverses no segment (or only single-class ones with
undefined ``H``) gets ``NaN`` (invariant #2). The overall indicator (inherited
:meth:`Metric.summarize`) is the mean exposure across groups per partition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from segx.aggregation.mode_pool import POOLED_MODE
from segx.metrics._segments import per_segment_values
from segx.metrics.base import Metric
from segx.metrics.entropy import shannon_entropy
from segx.metrics.registry import register_metric

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import CrossModeConfig, Settings

__all__ = ["GroupCentredExposureMetric", "exposure_across_modes"]

_PARTITION_KEYS: tuple[str, ...] = ("mode", "category", "binding", "attribute")
_SEGMENT_KEYS: tuple[str, ...] = (*_PARTITION_KEYS, "u", "v", "key")


@register_metric
class GroupCentredExposureMetric(Metric):
    """Per-group mean segment diversity over the segments the group traverses. P5."""

    name = "group_centred_exposure"
    description = (
        "One value per social class: how much diversity that class meets along its daily "
        "trajectories, weighting each segment by how present the class is on it. People travelling "
        "by another mode on the same street count at the factor f = metrics.cross_mode.factor "
        "(1 = the same as one's own mode, 0 = not at all). The factor changes this metric only: "
        "the per-street metrics always count every mode the same."
    )
    formula = (
        "GE(g) = Σₛ Σₘ P_g(s, m) · H(Pᵉᶠᶠ(s, m)) / Σₛ Σₘ P_g(s, m)\n"
        "Pᵢᵉᶠᶠ(s, m) = Σₘ′ f(m, m′) · Pᵢ(s, m′)   with f(m, m) = 1\n"
        "with f = 1:  GE(g) = Σₛ P_g(s) · H(s) / Σₛ P_g(s)   H(s) = Shannon entropy of segment s"
    )
    #: The factor needs the modes apart; the edge table has them pooled.
    requires = ("mode_table",)

    def compute(self, edge_table, settings: Settings, mode_table=None):
        """Exposure per partition and class.

        Without a *mode_table*, or when every pair of its modes counts at 1, this is
        the plain measure on *edge_table*. Otherwise the pooled rows are replaced by
        :func:`exposure_across_modes`; separate-mode rows are plain either way.
        """
        import pandas as pd

        plain = _plain_exposure(edge_table, self.name)
        if mode_table is None or mode_table.empty:
            return plain
        weights = settings.metrics.cross_mode
        modes = [str(m) for m in pd.unique(mode_table["mode"])]
        if all(weights.factor_for(a, b) == 1.0 for a in modes for b in modes):
            return plain
        separate = plain[plain["mode"] != POOLED_MODE]
        frames = [exposure_across_modes(mode_table, weights, self.name), separate]
        return pd.concat([f for f in frames if not f.empty], ignore_index=True)


def _plain_exposure(edge_table, name: str):
    """The measure inside each partition of *edge_table*."""
    import numpy as np
    import pandas as pd

    columns = [*_PARTITION_KEYS, "class", name]
    if edge_table.empty:
        return pd.DataFrame(columns=columns)

    # per-segment composition entropy H (bits), one value per segment
    seg_h = per_segment_values(edge_table, _SEGMENT_KEYS, "mass", shannon_entropy, "_H")
    merged = edge_table.merge(seg_h, on=list(_SEGMENT_KEYS), how="left")

    records: list[dict] = []
    for keys, sub in merged.groupby([*_PARTITION_KEYS, "class"], sort=False):
        mass = sub["mass"].to_numpy(dtype=float)
        h = sub["_H"].to_numpy(dtype=float)
        mask = (mass > 0.0) & ~np.isnan(h)
        if not mask.any():
            value = float("nan")
        else:
            w = mass[mask]
            value = float((w * h[mask]).sum() / w.sum())
        records.append({**dict(zip([*_PARTITION_KEYS, "class"], keys, strict=True)), name: value})
    return pd.DataFrame.from_records(records, columns=columns)


def exposure_across_modes(mode_table, weights: CrossModeConfig, name: str = "group_centred_exposure"):
    """``E_g`` with other modes counted at *weights*: one ``mode = "all"`` row per class.

    *mode_table* has the modes apart on the segments they share. A rail segment holds
    one mode only, so nobody from the street above enters its composition.
    """
    import numpy as np
    import pandas as pd

    records: list[dict] = []
    for (category, binding, attribute), group in mode_table.groupby(["category", "binding", "attribute"], sort=False):
        modes, classes = pd.unique(group["mode"]), pd.unique(group["class"])
        segment = group.groupby(["u", "v", "key"], sort=False).ngroup().to_numpy()
        mass = np.zeros((segment.max() + 1, len(modes), len(classes)))
        at = (segment, pd.Index(modes).get_indexer(group["mode"]), pd.Index(classes).get_indexer(group["class"]))
        np.add.at(mass, at, group["mass"].to_numpy(dtype=float))

        factor = np.array([[weights.factor_for(str(a), str(b)) for b in modes] for a in modes])
        effective = np.einsum("mn,snc->smc", factor, mass)
        total = effective.sum(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = effective / total
            entropy = -np.where(p > 0.0, p * np.log2(p), 0.0).sum(axis=2)
        # Where nobody passes, H is undefined; every weight there is 0 as well.
        weighted = (mass * np.where(total[..., 0] > 0.0, entropy, 0.0)[..., None]).sum(axis=(0, 1))
        presence = mass.sum(axis=(0, 1))
        for label, num, den in zip(classes, weighted, presence, strict=True):
            keys = {"mode": POOLED_MODE, "category": category, "binding": binding, "attribute": attribute}
            records.append({**keys, "class": label, name: float(num / den) if den > 0.0 else float("nan")})
    return pd.DataFrame.from_records(records, columns=[*_PARTITION_KEYS, "class", name])
