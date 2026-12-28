"""Pool the travel modes of a run into one crowd per street, after accumulation.

:class:`~segx.aggregation.edge_accumulator.EdgeAccumulator` keeps each travel mode
apart: that is where a trip's walking and riding legs are told from each other.
What is *reported* is about the street, and a street used by drivers and
pedestrians is one street. So the metrics read a table built here, in two steps:

1. :func:`common_segments` puts every mode on the same segment of a shared street
   (the **mode table**: still one row per mode, but the modes now meet);
2. :func:`pool_modes` sums that table over ``mode``, giving ``mode = "all"``.

``metrics.separate_modes`` adds the chosen modes back as rows of their own, on the
segments they were routed on, next to the pooled ones (:func:`separate_mode_rows`).

Three things to know when reading the result:

* **Weight 1.** A person counts the same whatever they travel by. The pooled table
  says who *passes* on a street, not who meets: a street with high-income drivers
  and low-income bus passengers reads as mixed. The separate modes are the check.
* **Rail stays apart from the street** without any rule here: a ``rail_line``
  segment has an id and a corridor of its own, so nothing on the avenue above can
  land on it.
* A passenger who walks along a block and then rides down the same block is counted
  in both modes there, hence twice in the pooled segment. The conservation ledger
  is not affected: it is booked once per trajectory.

Pure module: frames in, frames out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

    from segx.network.street_space import CorridorInfo
    from segx.routing.trajectories import EdgeId

__all__ = [
    "POOLED_MODE",
    "common_segments",
    "modes_by_partition",
    "pool_modes",
    "pool_path_modes",
    "separate_mode_rows",
]

#: ``mode`` of every pooled row.
POOLED_MODE = "all"

#: ``(category, binding)`` — what is left of the partition once modes are pooled.
PartitionKey = tuple[str, str]

_SEGMENT: list[str] = ["u", "v", "key"]
_PATH_KEYS: list[str] = ["category", "binding", "attribute", "class"]


def modes_by_partition(edge_table: pd.DataFrame) -> dict[PartitionKey, list[str]]:
    """The modes that deposited in each ``(category, binding)``, sorted."""
    if edge_table.empty:
        return {}
    pairs = edge_table[["category", "binding", "mode"]].drop_duplicates()
    return {
        (str(category), str(binding)): sorted(str(m) for m in group["mode"])
        for (category, binding), group in pairs.groupby(["category", "binding"], sort=False)
    }


def _in_partitions(table: pd.DataFrame, partitions: Iterable[PartitionKey]):
    """Boolean mask of the rows whose ``(category, binding)`` is one of *partitions*."""
    import pandas as pd

    wanted = set(partitions)
    pairs = zip(table["category"].astype(str), table["binding"].astype(str), strict=True)
    return pd.Series([pair in wanted for pair in pairs], index=table.index, dtype=bool)


def common_segments(edge_table: pd.DataFrame, corridors: Mapping[EdgeId, CorridorInfo] | None) -> pd.DataFrame:
    """The mode table: *edge_table* with the modes of a shared street on one segment.

    With ``collapse_to_axis`` on (the default) every matched edge already deposited
    on its street axis and this returns the table as it is. With it off, a
    pedestrian is on a sidewalk edge and a driver on the roadway, so where a
    partition holds **more than one mode** each mode's edges of a corridor are
    replaced by one row on the corridor's anchor, carrying the mode's
    **length-weighted mean** mass: the sum would count a pedestrian once per
    sidewalk piece. A partition with a single mode keeps its own segments; there is
    nobody to meet.
    """
    import numpy as np
    import pandas as pd

    if edge_table.empty or not corridors:
        return edge_table
    anchors = {info.corridor_id: info.anchor for info in corridors.values() if info.anchor is not None}
    multi = [key for key, modes in modes_by_partition(edge_table).items() if len(modes) > 1]
    candidate = _in_partitions(edge_table, multi) & edge_table["layer"].eq("street")
    candidate &= edge_table["corridor"].isin(list(anchors))
    if not candidate.any():
        return edge_table

    rows = edge_table.loc[candidate]
    target = [anchors[c] for c in rows["corridor"]]
    moved = [edge != t for edge, t in zip(zip(rows["u"], rows["v"], rows["key"], strict=True), target, strict=True)]
    # Only the (partition, corridor)s with an edge off the axis are rebuilt, so a
    # table already on the axis passes through bit for bit.
    group = ["mode", "category", "binding", "corridor"]
    touched = pd.Series(moved, index=rows.index).groupby([rows[g] for g in group]).transform("any")
    rows = rows.loc[touched]
    if rows.empty:
        return edge_table

    # An edge with no length (synthetic graphs) would weigh nothing: such a group
    # falls back to the plain mean.
    keys = [*group, "attribute", "class"]
    length = rows["length_m"].astype(float)
    total = length.groupby([rows[k] for k in keys], sort=False).transform("sum")
    weight = length.where(total > 0.0, 1.0)
    work = rows[keys].assign(_w=weight, _m=rows["mass"] * weight, _n=rows["n_paths"] * weight)
    merged = work.groupby(keys, sort=False).sum().reset_index()
    edges = [anchors[c] for c in merged["corridor"]]
    merged["u"], merged["v"], merged["key"] = ([e[i] for e in edges] for i in range(3))
    merged["layer"] = "street"
    merged["length_m"] = [corridors[e].length_m for e in edges]
    merged["mass"] = merged["_m"] / merged["_w"]
    # whole trips; the epsilon keeps a mean of exactly 3 from becoming 4
    merged["n_paths"] = np.ceil(merged["_n"] / merged["_w"] - 1e-9).astype(int)
    return pd.concat([edge_table.drop(index=rows.index), merged[list(edge_table.columns)]], ignore_index=True)


def pool_modes(mode_table: pd.DataFrame) -> pd.DataFrame:
    """*mode_table* summed over ``mode``: same columns, ``mode = "all"``."""
    if mode_table.empty:
        return mode_table
    keys = ["category", "binding", *_SEGMENT, "attribute", "class"]
    how = {c: "sum" if c in ("mass", "n_paths") else "first" for c in mode_table.columns if c not in (*keys, "mode")}
    # sort=False keeps the class rows of a segment in schema order, which is what
    # breaks a tie between two equally present classes.
    pooled = mode_table.groupby(keys, sort=False).agg(how).reset_index()
    pooled["mode"] = POOLED_MODE
    return pooled[list(mode_table.columns)]


def separate_mode_rows(table: pd.DataFrame, separate: Iterable[str], partitions: dict[PartitionKey, list[str]]):
    """The rows of *table* for the modes asked for, where their partition has other modes too.

    In a single-mode partition the separate version would repeat the pooled one, so
    it is left out.
    """
    multi = [key for key, modes in partitions.items() if len(modes) > 1]
    if table.empty:
        return table
    return table.loc[table["mode"].isin(list(separate)) & _in_partitions(table, multi)].reset_index(drop=True)


def pool_path_modes(path_table: pd.DataFrame, separate: Iterable[str], partitions: dict[PartitionKey, list[str]]):
    """The same pooling for the per-path sums (additive), with the separate modes appended.

    Here ``mode`` is the whole trip's: a transit trip's walking legs are part of the
    transit trip, not of ``walk``.
    """
    import pandas as pd

    if path_table.empty:
        return path_table
    pooled = path_table.drop(columns="mode").groupby(_PATH_KEYS, sort=False).sum().reset_index()
    pooled["mode"] = POOLED_MODE
    rows = separate_mode_rows(path_table, separate, partitions)
    return pd.concat([pooled[list(path_table.columns)], rows], ignore_index=True)
