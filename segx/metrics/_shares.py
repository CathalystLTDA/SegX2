"""A class's share of a street against its share of the city. Shared by
``predominance_intensity`` and ``exclusive_spaces``, which read the same number in
two ways: the first publishes it, the second cuts it.

.. code-block:: text

    p_g(s)     = P_g(s) / P_t(s)                       share of the people on segment s
    p_g(city)  = Σ_s P_g(s) / Σ_s P_t(s)               share of the partition's mass
    intensity  = [p_g(s) − p_g(city)] / [1 − p_g(city)]
               = 1 − [1 − p_g(s)] / [1 − p_g(city)]

The reference is the class's share of the *mobility*, not of the residents: a street
is compared with who travels in the city. A separate mode is compared with that
mode's own travellers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

__all__ = ["CLASS_KEYS", "class_shares"]

_PARTITION_KEYS: tuple[str, ...] = ("mode", "category", "binding", "attribute")
_SEGMENT_KEYS: tuple[str, ...] = ("mode", "category", "binding", "u", "v", "key", "attribute")
#: one class on one segment under a partition: the grain of both metrics
CLASS_KEYS: tuple[str, ...] = (*_SEGMENT_KEYS, "class")


def class_shares(edge_table: pd.DataFrame) -> pd.DataFrame:
    """:data:`CLASS_KEYS` plus ``share``, ``city_share`` and ``intensity``.

    ``NaN`` where the segment carries no mass (invariant #2). ``intensity`` is also
    undefined for a class that is the whole partition: with nobody else in the
    city, no street can be more its own than another.
    """
    mass = edge_table["mass"].astype(float)
    on_segment = mass.groupby([edge_table[k] for k in _SEGMENT_KEYS], sort=False).transform("sum")
    partition = [edge_table[k] for k in _PARTITION_KEYS]
    in_city = mass.groupby(partition, sort=False).transform("sum")
    of_class = mass.groupby([*partition, edge_table["class"]], sort=False).transform("sum")

    out = edge_table[list(CLASS_KEYS)].copy()
    out["share"] = mass / on_segment.where(on_segment > 0.0)
    out["city_share"] = of_class / in_city.where(in_city > 0.0)
    others = 1.0 - out["city_share"]
    # of_class == in_city can leave rounding dust instead of an exact 0
    out["intensity"] = (out["share"] - out["city_share"]) / others.where(others > 1e-12)
    return out
