"""Segment-level metrics, plugin-style so new formulas can be
swapped in without touching routing or aggregation. ``base`` defines the
:class:`Metric` contract; ``registry`` is the plugin registry. ``entropy`` ships
the per-segment entropy family (``social_diversity``,
``volume_weighted_social_diversity``, ``mobility_segregation``);
``intergroup_contact`` is the group × group matrix; ``predominant_group`` names the largest group of a segment,
``predominance_intensity`` and ``exclusive_spaces`` compare each group with the city;
``exposure`` holds ``group_centred_exposure``,
which can count the other travel modes on a street at a discount
(``metrics.cross_mode``). ``fragmentation`` (P7.3) is the odd one out: it measures the
shape of a *path*, not of a segment, so it declares ``requires =
("path_table",)`` and reads the bounded sums streamed by
:class:`~segx.aggregation.path_accumulator.PathAccumulator` instead of the edge
table. Importing each module registers its metrics as a side effect."""

from segx.metrics import entropy as _entropy  # noqa: F401
from segx.metrics import exclusive_spaces as _exclusive  # noqa: F401
from segx.metrics import exposure as _exposure  # noqa: F401
from segx.metrics import fragmentation as _fragmentation  # noqa: F401
from segx.metrics import intergroup_contact as _contact  # noqa: F401
from segx.metrics import predominance_intensity as _intensity  # noqa: F401
from segx.metrics import predominant_group as _predominant  # noqa: F401
from segx.metrics.base import Metric
from segx.metrics.registry import METRICS, get_metric, register_metric

__all__ = ["METRICS", "Metric", "get_metric", "register_metric"]
