"""Did the travel modes of a run actually meet on a street? P7.1 / P7.2.

Pooling the modes (:mod:`segx.aggregation.mode_pool`) can only mix two of them
where both deposit on the same street. When they do not, nothing in the output
looks wrong, so these counts say it. They read the **mode table** (modes apart, on
the segments they share) and never a pooled one.
"""

from __future__ import annotations

import warnings

__all__ = [
    "cross_mode_combination_counts",
    "cross_mode_pair_rates",
    "cross_mode_stats",
    "warn_on_empty_joins",
]


def _segment_columns(edge_table) -> list[str]:
    """The columns identifying a *poolable* segment, for the coverage audits."""
    return ["corridor"] if "corridor" in getattr(edge_table, "columns", ()) else ["u", "v", "key"]


def cross_mode_stats(edge_table) -> dict:
    """Coverage audit for the cross-mode join — how much of it actually joined.

    Cross-mode mixing can only happen where two modes deposit into the **same
    pool**. Before P7.2 the pool was the raw ``(u, v, key)``, and in a real city
    two modes essentially never share one: ``walk`` and ``drive`` are separate
    OSM extracts simplified independently, and — the dominant effect — where
    sidewalks are mapped as their own ways the pedestrian and the car are on
    different geometries entirely. Measured on Philadelphia: ``walk ∩ drive`` was
    **6 segments out of 448**. P7.2 pools over the canonical ``corridor``
    instead, which is what these numbers now count.

    The failure is invisible in the output, because it does not look like a zero:
    two modes that never joined leave two streets where there is one, which reads
    as the *finding* "the modes don't mix here". Hence these numbers, the per-pair
    breakdown in :func:`cross_mode_pair_rates`, and :func:`warn_on_empty_joins`.

    Returns ``n_modes_present``, ``n_segments_total``, ``n_segments_multimode``,
    ``cross_mode_join_rate`` (the share of street pools carrying more than one
    mode) and ``pair_join_rates``.
    """
    import pandas as pd

    stats = {
        "n_modes_present": 0,
        "n_segments_total": 0,
        "n_segments_multimode": 0,
        "cross_mode_join_rate": 0.0,
        "pair_join_rates": {},
    }
    if edge_table is None or edge_table.empty:
        return stats
    stats["n_modes_present"] = int(edge_table["mode"].nunique())

    street = (
        edge_table["layer"].eq("street") if "layer" in edge_table.columns else pd.Series(True, index=edge_table.index)
    )
    seg_cols = _segment_columns(edge_table)
    group = ["category", "binding", *seg_cols]
    segments = edge_table.loc[street, ["mode", *group]]
    if segments.empty:
        return stats
    modes_per_segment = segments.drop_duplicates().groupby(group, sort=False).size()
    n_total = int(len(modes_per_segment))
    n_multimode = int((modes_per_segment > 1).sum())
    stats["n_segments_total"] = n_total
    stats["n_segments_multimode"] = n_multimode
    stats["cross_mode_join_rate"] = (n_multimode / n_total) if n_total else 0.0
    stats["pair_join_rates"] = cross_mode_pair_rates(edge_table)
    return stats


def cross_mode_pair_rates(edge_table) -> dict[str, dict]:
    """Join coverage **per mode pair** — the number the scalar rate cannot replace.

    The Philadelphia run reported ``cross_mode_join_rate = 0.64``, which reads
    like success. Broken out, ``transit ∩ walk`` was 1463 pools and
    ``walk ∩ drive`` was **six** — the 64 % was carried entirely by a join that is
    true by construction (``build_transit_graph`` copies the walk graph, so a
    transit trip's walking legs *are* walk ids). A scalar cannot show that; this
    can, and it is what the per-pair warning fires on.

    Returns ``{"drive|walk": {"n_shared": int, "n_pools_a": int, "n_pools_b": int,
    "rate": float}}``, keyed with the two modes sorted — the same symmetric
    spelling as ``metrics.cross_mode.overrides``. ``rate`` is shared over the
    *smaller* of the two mode's pool counts, so a mode covering few streets is not
    penalised for the other covering many.
    """
    import pandas as pd

    if edge_table is None or edge_table.empty:
        return {}
    street = (
        edge_table["layer"].eq("street") if "layer" in edge_table.columns else pd.Series(True, index=edge_table.index)
    )
    seg_cols = _segment_columns(edge_table)
    segments = edge_table.loc[street, ["mode", *seg_cols]].drop_duplicates()

    # Seeded from every mode in the table, not only those with street rows: a mode
    # that deposits *nothing* on a street (all of its mass on `rail_line`, or its
    # ids matching nothing) has an empty pool set, and its pairs must still be
    # reported as zero rather than vanishing from the audit.
    pools: dict[str, set] = {str(mode): set() for mode in pd.unique(edge_table["mode"])}
    for mode, group in segments.groupby("mode", sort=False):
        pools[str(mode)] = set(map(tuple, group[seg_cols].to_numpy().tolist()))
    out: dict[str, dict] = {}
    modes = sorted(pools)
    for i, a in enumerate(modes):
        for b in modes[i + 1 :]:
            shared = len(pools[a] & pools[b])
            smaller = min(len(pools[a]), len(pools[b]))
            out["|".join((a, b))] = {
                "n_shared": shared,
                f"n_pools_{a}": len(pools[a]),
                f"n_pools_{b}": len(pools[b]),
                "rate": (shared / smaller) if smaller else 0.0,
            }
    return out


def cross_mode_combination_counts(edge_table):
    """The join audit broken out: how many pools carry *which* set of modes.

    :func:`cross_mode_stats` collapses the join to one number, which answers "did
    the modes meet at all" but not "where". This returns one row per **exact**
    combination — ``drive`` alone, ``drive+walk``, ``drive+transit+walk`` — so a
    low join rate can be read: a city whose 36 % single-mode segments are all
    ``walk`` is a city of pedestrian side-streets, while one where they split
    evenly across the three modes looks much more like three id spaces that never
    matched.

    Grouping keeps ``layer``, so the ``rail_line`` segments that the metric
    deliberately excludes from pooling (a passenger in a tunnel is co-present
    with nobody above — D4) are *shown* rather than silently dropped. A segment
    has exactly one layer, so this cannot split a segment across rows.

    Columns: ``layer``, ``category``, ``binding``, ``modes`` (``+``-joined,
    sorted), ``n_modes``, ``n_segments``. Sorted by layer, then mode count, then
    name — so the single-mode rows come first and the table reads top to bottom.
    """
    import pandas as pd

    columns = ["layer", "category", "binding", "modes", "n_modes", "n_segments"]
    if edge_table is None or edge_table.empty:
        return pd.DataFrame(columns=columns)

    df = edge_table
    layer = df["layer"] if "layer" in df.columns else pd.Series("street", index=df.index)
    seg_cols = _segment_columns(df)
    segments = pd.DataFrame(
        {
            "layer": layer,
            "category": df["category"],
            "binding": df["binding"],
            **{col: df[col] for col in seg_cols},
            "mode": df["mode"],
        }
    ).drop_duplicates()

    keys = ["layer", "category", "binding", *seg_cols]
    combos = segments.sort_values("mode").groupby(keys, sort=False)["mode"].agg("+".join).reset_index(name="modes")
    out = combos.groupby(["layer", "category", "binding", "modes"], sort=False).size().reset_index(name="n_segments")
    out["n_modes"] = out["modes"].str.count(r"\+") + 1
    return out[columns].sort_values(["layer", "n_modes", "modes"], ignore_index=True)


def warn_on_empty_joins(stats: dict) -> None:
    """Warn about **each** mode pair that never meets, not just a global zero.

    The pre-P7.2 guard fired only when *no* street segment carried two modes. On
    the Philadelphia run the global rate was 0.64 and ``walk ∩ drive`` was exactly
    zero, so it stayed silent while the drive numbers were meaningless. Naming the
    dead pair is the whole point.
    """
    if stats.get("n_modes_present", 0) <= 1:
        return
    pairs = stats.get("pair_join_rates") or {}
    dead = sorted(pair for pair, info in pairs.items() if not info.get("n_shared"))
    if not dead:
        return
    scope = "every" if len(dead) == len(pairs) else "some"
    warnings.warn(
        f"travel modes: {scope} mode pair never shares a street — {', '.join(dead)} "
        f"(over {stats.get('n_segments_total', 0)} streets). Pooling cannot mix those pairs, which reads "
        "as the finding 'the modes never meet' but may instead mean their "
        "segments never joined: walk and drive are separate OSM extracts, and where sidewalks are "
        "mapped as their own ways the pedestrian and the car are on different geometries. Check "
        "stats['cross_mode'] — corridor_match_rate and pair_join_rates — before interpreting this.",
        UserWarning,
        stacklevel=3,
    )
