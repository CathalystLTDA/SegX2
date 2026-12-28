"""Intergroup contact — how much each social group meets each other group.

One value per ordered pair of classes, a matrix: the average share of class ``j``
on the streets class ``g`` uses, weighted by how present ``g`` is on each::

    IC(g → j) = Σ_s P_g(s) · p_j(s) / Σ_s P_g(s)

* A row sums to 1: it is the composition of the people ``g`` moves among.
* The diagonal is the group's **isolation**, how much it meets itself.
* It is not symmetric. A small group can meet mostly the large one while the large
  one hardly meets it; only the total contact balances:
  ``P_g · IC(g → j) = P_j · IC(j → g)`` with ``P_g = Σ_s P_g(s)``.

Every travel mode counts at weight 1: ``metrics.cross_mode`` acts on
``group_centred_exposure`` alone. Until 2026-12 this name was a per-street value,
the probability that two people drawn there differ in class (Gini–Simpson).

Convention: a class nobody travels in meets no one, so its row is ``NaN``
(invariant #2); the others meet it at a true ``0``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from segx.metrics.base import Metric
from segx.metrics.registry import register_metric

if TYPE_CHECKING:  # pragma: no cover
    from segx.config import Settings

__all__ = ["IntergroupContactMetric", "contact_matrix"]

_PARTITION_KEYS: tuple[str, ...] = ("mode", "category", "binding", "attribute")


@register_metric
class IntergroupContactMetric(Metric):
    """The directed group × group contact matrix, one row per ordered pair."""

    name = "intergroup_contact"
    description = (
        "A matrix: the average share of each class on the streets another class uses, weighted by "
        "how present that class is on them. Each row adds up to 1; the diagonal is isolation, how "
        "much a class meets itself. Not symmetric: a small class can meet a large one far more than "
        "the reverse. Every travel mode counts the same here."
    )
    formula = "IC(g → j) = Σₛ P_g(s) · p_j(s) / Σₛ P_g(s)\np_j(s) = P_j(s) / Pₜ(s)"

    def compute(self, edge_table, settings: Settings):  # noqa: ARG002
        import numpy as np
        import pandas as pd

        columns = [*_PARTITION_KEYS, "class", "other_class", self.name]
        if edge_table.empty:
            return pd.DataFrame(columns=columns)
        records: list[dict] = []
        for keys, group in edge_table.groupby(list(_PARTITION_KEYS), sort=False):
            classes = pd.unique(group["class"])
            segment = group.groupby(["u", "v", "key"], sort=False).ngroup().to_numpy()
            mass = np.zeros((segment.max() + 1, len(classes)))
            np.add.at(mass, (segment, pd.Index(classes).get_indexer(group["class"])), group["mass"].to_numpy(float))
            mass = mass[mass.sum(axis=1) > 0.0]  # an unused street has no composition
            met = mass.T @ (mass / mass.sum(axis=1, keepdims=True))
            presence = mass.sum(axis=0)
            for i, label in enumerate(classes):
                for j, other in enumerate(classes):
                    value = float(met[i, j] / presence[i]) if presence[i] > 0.0 else float("nan")
                    pair = {"class": label, "other_class": other, self.name: value}
                    records.append({**dict(zip(_PARTITION_KEYS, keys, strict=True)), **pair})
        return pd.DataFrame.from_records(records, columns=columns)

    def summarize(self, per_segment, settings: Settings):  # noqa: ARG002
        """The matrix is the indicator: averaging its cells would mean nothing."""
        return per_segment

    def tables(self, per_segment, settings: Settings):  # noqa: ARG002
        """The same values laid out as a matrix, one block of rows per partition."""
        import pandas as pd

        blocks = [
            contact_matrix(sub)
            .rename_axis(columns=None)
            .reset_index()
            .assign(**dict(zip(_PARTITION_KEYS, keys, strict=True)))
            for keys, sub in per_segment.groupby(list(_PARTITION_KEYS), sort=False)
        ]
        table = pd.concat(blocks, ignore_index=True)
        front = [*_PARTITION_KEYS, "class"]
        return {"intergroup_contact_matrix": table[[*front, *(c for c in table.columns if c not in front)]]}


def contact_matrix(partition):
    """One partition's rows as a frame: the class that meets by the class it meets, in schema order."""
    order = list(dict.fromkeys(partition["class"]))
    matrix = partition.pivot(index="class", columns="other_class", values="intergroup_contact")
    return matrix.reindex(index=order, columns=order)
