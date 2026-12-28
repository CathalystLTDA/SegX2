# SegX — How each metric is computed

> **Renamed or changed on 2026-12-28**, after the review of the measures with their authors. Files
> written before have no `metric_formulas` in their metadata.
>
> | Before | Now | |
> |---|---|---|
> | `diversity` | `volume_weighted_social_diversity` | same values |
> | `experienced_segregation` | `mobility_segregation` | same values |
> | `exposure` | `group_centred_exposure` | same values |
> | `dominant_trajectories` | `predominant_group` | the class only; `dominance` equalled `mobility_segregation` |
> | `segregated_trajectories` (`LQ ≥ 2`) | `exclusive_spaces` | **new rule** |
> | `intergroup_contact` (`1 − Σ pᵢ²`, per street) | `intergroup_contact` | **same name, new formula**: a matrix |
> | — | `social_diversity`, `predominance_intensity` | new |

**Scope of this document:** for every per-segment and per-group measure, the
**exact formula** used, the **edge-case convention**, and the **code that implements it**, with
links to the source. The path fragmentation index has its own report,
[P7.3-path-fragmentation.md](P7.3-path-fragmentation.md), because it is measured per path
rather than per segment.

Every metric is a *plugin* (`segx/metrics/`): it reads **the same
per-segment table** produced by aggregation (P4) and returns (a) its values, per
segment or per group, and (b) a network-wide indicator. None of them touch routing or aggregation.

---

## 0. The input to every metric — the per-segment table

Before any formula, we need to know **what a segment's "mass" (`mass`) is**.

Each routed trajectory (P3) carries the demographic vector of its origin
(`demo_vector` = agent counts per class, e.g. `{income: {low: 12, mid: 30, high: 5}}`).
The accumulator deposits that vector **on every edge of the traversed path**, summing per
partition `(mode, category, binding)`. The partition is the trajectory's, except for a public
transport trip (P7.2): its ride legs are deposited under `transit` and its walking legs under
`walk`, so "bus passenger" does not also count the same person on the sidewalk.

**What the metrics read: the travel modes pooled.** The accumulator keeps the modes apart; the
table every formula below reads sums them, `mode = "all"`:

$$P_i(s) = \sum_m P_i(s, m)$$

so a street used by drivers and pedestrians is one street. For that, the modes must share a
segment: with `network.street_space.collapse_to_axis` on (default) they already deposit on the
street axis; with it off, each mode's edges of a corridor are first replaced by their
length-weighted mean mass on the corridor's anchor. `rail_line` segments have ids of their own and
never pool with the street above. Implemented in
[`segx/aggregation/mode_pool.py`](../segx/aggregation/mode_pool.py).

`metrics.separate_modes` (`["walk"]`, `["walk", "drive", "transit"]`, …) adds rows per chosen mode
next to the pooled ones, counting only that mode's travellers: `mode = "walk"` is pedestrians with
pedestrians. Each has its own GeoPackage layer (`all_street`, `walk_street`, …) and figure folder. A
partition with a single mode gets no separate version, since it would be a copy. The run records what
was pooled in `mode_pool` (output metadata).

> **How to read a pooled street.** Every person weighs 1 whatever they travel by, so the numbers say
> who *passes* on the street, not who *meets* there. High-income drivers and low-income bus
> passengers on one avenue read as mixed. Compare with the separate modes before calling a street
> integrated. A passenger who walks along a block and then rides down it counts once in each mode
> there, so twice in the pooled segment.

**What `category` is.** For `nearest` / `catchment` it is the POI category, always kept apart: the
same residents are routed to every category, so summing them would count each person several times.
For `od` it would be the trip purpose, but purposes are **pooled** into `category = "all"` by
default: each OD row is a different trip, so nobody is counted twice, and a street used by
low-income workers and high-income students is one mixed street rather than two homogeneous ones.
`od_columns.split_by_category = true` brings back one partition per purpose. The run records which
in `od_purposes` (output metadata). Implemented at the end of
[`load_od_pairs` in `segx/io/od_pairs.py`](../segx/io/od_pairs.py), after the purpose has picked
the default mode, so pooling never changes a route.

[`EdgeAccumulator.add` in `segx/aggregation/edge_accumulator.py`](../segx/aggregation/edge_accumulator.py)
(simplified — the real loop also keeps the conservation ledger and the path counts):

```python
values = [demo_vector[name][label] for name, label in self._slots]  # one slot per (attribute, class)
for index, ce in enumerate(canonical):  # the path's edges, direction-free
    edges = self._acc.setdefault(partitions[index] if partitions else partition, {})
    bucket = edges.get(ce)
    if bucket is None:
        edges[ce] = [0.0 + x for x in values]
    else:
        for i in slots:
            bucket[i] += values[i]
```

Formally, for segment *s*, class *i* of a demographic attribute, and the set *T(s)* of
trajectories passing through *s* within a partition:

$$P_i(s) \;=\; \sum_{t \in T(s)} w_t \cdot v_i(t)$$

where `v_i(t)` is the agent count of class *i* at the trajectory's origin and `w_t` is the
**route-choice weight** (`route_weight`, P4.5 — equal to `1` when there is a single route;
with *k* alternative routes, `Σ wᵢ = 1`, so the flow is **split**, not duplicated):

[`_demo_vector_for` in `segx/orchestrator.py`](../segx/orchestrator.py)

```python
if trajectory.route_weight != 1.0:
    return _scale_vector(vector, trajectory.route_weight)
return vector
```

The result is a long table (`to_frame()`), one row per
`(mode, category, binding, u, v, key, attribute, class)` with columns `mass` and `n_paths`:
[`segx/aggregation/edge_accumulator.py`](../segx/aggregation/edge_accumulator.py).

**Notation used from here on:**

| Symbol | Meaning |
|---|---|
| `Pᵢ` | mass (agent count) of class *i* on the segment |
| `Pₜ` | total segment mass, `Pₜ = Σᵢ Pᵢ` |
| `pᵢ` | proportion of class *i* on the segment, `pᵢ = Pᵢ / Pₜ` |
| `n` | number of **possible** classes for the attribute (from the demographic schema, not the observed set) |
| partition | `(mode, category, binding)` with `mode = "all"` or one separate mode — everything is computed **within** a partition |

**Edge-case convention ("no data never becomes zero"):**
a segment with `Pₜ = 0` → **`NaN`** (the measure is undefined, it is not zero).
`0.0` is reserved for the real case "all mass is in a single class".

---

## 1. Base functions (shared)

Two pure mathematical functions, tested against hand-computed values on the synthetic city
(`tests/unit/test_entropy.py`, `segx/validation/synthetic_city.py`).

### 1.1 Shannon entropy `H`

$$H \;=\; -\sum_i p_i \log_2 p_i \qquad p_i = \frac{P_i}{P_t}$$

Measures the **mixing** of the segment, in *bits*, independent of how many people pass.
`H = 0` → a single class. `H = log₂ n` → all classes equally present.

[`segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
def shannon_entropy(counts: Iterable[float], base: float = 2.0) -> float:
    counts = [float(c) for c in counts]
    if any(c < 0 for c in counts):
        raise ValueError("counts must be non-negative")
    total = math.fsum(counts)
    if total <= 0.0:
        return math.nan
    log_b = math.log(base)
    h = 0.0
    for c in counts:
        if c > 0.0:
            p = c / total
            h -= p * math.log(p) / log_b
    # clamp tiny negative dust from floating-point
    return 0.0 if h < 0.0 else h
```

### 1.2 Normalized entropy `h` (Pielou evenness)

$$h \;=\; \frac{H}{\log_2 n} \;\in\; [0, 1]$$

The same entropy rescaled to 0–1 by dividing by the maximum possible — which makes segments
and cities **comparable** to one another.

[`segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
def normalized_entropy(counts: Iterable[float], n_classes: int, base: float = 2.0) -> float:
    if n_classes < 2:
        return 0.0
    h = shannon_entropy(counts, base=base)
    if math.isnan(h):
        return math.nan
    return h / (math.log(n_classes) / math.log(base))
```

---

## 2. Social diversity

Two readings of the same entropy, each a metric of its own.

### 2.1 `social_diversity`

`H(s)` of §1.1, in bits: how mixed the people on the street are, whatever their number. `0` = a single
class, `log₂ n` = every class equally present, `NaN` = nobody. **Network indicator:** mean over segments.

### 2.2 `volume_weighted_social_diversity`

**What it is.** The formula **exactly as written in Netto et al. (2018),
*A temporal geography of encounters*, fig. 5** — the social diversity of each street segment.

$$D \;=\; -\sum_i P_i \log_2\!\left(\frac{P_i}{P_t}\right)$$

Note that the `Pᵢ` stay as **absolute counts** outside the log (not proportions).
Algebraically:

$$D \;=\; P_t \cdot H$$

i.e. **entropy weighted by the segment's agent volume** — busy *and* mixed streets score
higher; an alley with 3 people from 3 different groups does not tie with an avenue carrying
3,000.

[`segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
def segment_diversity(counts: Iterable[float], base: float = 2.0) -> float:
    counts = [float(c) for c in counts]
    if any(c < 0 for c in counts):
        raise ValueError("counts must be non-negative")
    total = math.fsum(counts)
    if total <= 0.0:
        return math.nan
    log_b = math.log(base)
    d = 0.0
    for c in counts:
        if c > 0.0:
            d -= c * math.log(c / total) / log_b  # log(c/total) ≤ 0 → contribution ≥ 0
    return 0.0 if d < 0.0 else d
```

Applied to the table (one value per segment, per attribute, per partition):

[`VolumeWeightedDiversityMetric.compute` in `segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
return per_segment_values(edge_table, self.GROUP_KEYS, "mass", segment_diversity, self.name)
```

`per_segment_values` ([`segx/metrics/_segments.py`](../segx/metrics/_segments.py)) applies a
function to each segment's class-mass array; it returns exactly what
`edge_table.groupby(keys, sort=False)["mass"].apply(lambda s: fn(s.to_numpy()))` would,
without building a pandas object per group.

> Use `D` for maps, where a busy mixed avenue should stand out, and `H` to compare streets or cities.

---

## 3. Mobility segregation — `mobility_segregation`

**What it is.** The degree of **social homogeneity** of each street segment: the
complement of the normalized entropy.

$$MS(s) \;=\; 1 - h(s)$$

- `0` → perfectly mixed segment (`h = 1`);
- `1` → fully homogeneous segment (a single class);
- `NaN` → segment with no mass.

**Network indicator:** mean over segments (skipping `NaN`).

[`segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
class MobilitySegregationMetric(Metric):
    name = "mobility_segregation"

    def compute(self, edge_table, settings: Settings):
        def _seg(masses):
            h = normalized_entropy(masses, n_classes=len(masses))
            return math.nan if math.isnan(h) else 1.0 - h

        return _per_segment(edge_table, _seg, self.name)
```

The per-segment grouping is the shared helper — since `to_frame()` emits **one row per
possible class** (zeros included), `len(group)` already is the number of classes `n`:

[`_per_segment` in `segx/metrics/entropy.py`](../segx/metrics/entropy.py)

```python
return per_segment_values(edge_table, _SEGMENT_KEYS, "mass", fn, value_name)
```

---

## 4. Intergroup contact — `intergroup_contact`

**What it is.** One value per **ordered pair of groups**: the average share of group *j* on the streets
group *g* uses, weighted by how present *g* is on each.

$$IC^{g \to j} \;=\; \frac{\sum_s P_g(s)\, p_j(s)}{\sum_s P_g(s)}$$

- A row adds up to 1: it is the composition of the people *g* moves among.
- The diagonal is the group's **isolation**.
- It is **not symmetric**. A small group can meet mostly the large one, and the large one hardly meet
  it. What balances is the total contact: `P_g · IC(g→j) = P_j · IC(j→g)`.
- A group nobody travels in has a row of `NaN`; the others meet it at a true `0`.

**Worked example.** Street A carries 6 low + 2 high, street B 2 low + 2 mid. `low` meets `high` at
`(6 · 0.25 + 2 · 0) / 8 = 0.1875`; `high` meets `low` at `2 · 0.75 / 2 = 0.75`.

Every travel mode counts at 1 here: `metrics.cross_mode` acts on `group_centred_exposure` only (§5). With
a factor other than 1 the two therefore describe different compositions of the same street.

There is no single network number; the matrix is the indicator (`metrics.xlsx`: `intergroup_contact`, one
row per pair, and `intergroup_contact_matrix`).

[`segx/metrics/intergroup_contact.py`](../segx/metrics/intergroup_contact.py)

```python
met = mass.T @ (mass / mass.sum(axis=1, keepdims=True))  # mass: segment × class
value = met[g, j] / mass.sum(axis=0)[g]
```

---

## 5. Group-centred exposure — `group_centred_exposure`

**What it is.** Per **social group** (not per segment): how much diversity that group
potentially encounters along its daily trajectories.

Step 1 — what a traveller of mode *m* sees on segment *s*: the people of their own mode, and
those of every other mode *m′* at the weight `f(m, m′)`, with `f(m, m) = 1`:

$$P^{\text{eff}}_i(s, m) \;=\; \sum_{m'} f(m, m')\, P_i(s, m')$$

Step 2 — for group *g*, the average of the composition entropy `H` (§1.1) of what is seen, over
the segments and modes *g* travels, **weighted by g's presence**:

$$E_g \;=\; \frac{\displaystyle\sum_s \sum_m P_g(s, m)\, H\big(P^{\text{eff}}(s, m)\big)}{\displaystyle\sum_s \sum_m P_g(s, m)}$$

The weighting is what makes the measure *experienced*: the segments where the group spends more
time / has more people weigh more in what that group "sees".

Result: **one value per group**, per partition. A group that traverses no segment → `NaN`.

**The factor** (`metrics.cross_mode`): `factor`, one weight for every pair of different modes, and
`overrides` for single pairs, keyed `"mode_a|mode_b"` and symmetric.

| `f` | meaning | `E_g` |
|---|---|---|
| **1** (default) | every mode counts the same | the exposure of the pooled street, `Σₛ P_g(s)·H(s) / Σₛ P_g(s)` |
| 0 | the modes never meet | the mean of the exposures inside each mode, weighted by *g*'s presence in it |
| 0.8 | someone of another mode counts 80 % | in between |

**It changes this metric only.** A per-street measure has no observer, so with `f ≠ 1` it would need
one map per observer mode; the maps always count every mode at 1. A run with `f = 0.8` therefore
uses two rules, and its metadata says so (`cross_mode_weights`). The rows of a separate mode
(`metrics.separate_modes`) count that mode only, whatever the factor.

**Worked example** — one street segment, attribute `income ∈ {low, high}`:

| | low | high |
|---|---|---|
| walk | 3 | 1 |
| transit | 0 | 4 |

| `f` | walk sees | transit sees | `E_low` | `E_high` |
|---|---|---|---|---|
| 1 | (3, 5), `H` = 0.9544 | (3, 5), `H` = 0.9544 | 0.9544 | 0.9544 |
| 0.5 | (3, 3), `H` = 1.0000 | (1.5, 4.5), `H` = 0.8113 | 1.0000 | (1·1.0000 + 4·0.8113)/5 = 0.8490 |
| 0 | (3, 1), `H` = 0.8113 | (0, 4), `H` = 0 | 0.8113 | (1·0.8113 + 4·0)/5 = 0.1623 |

**Two things that look like a bug and are not:**

1. **A higher factor can lower the value.** Adding a mode whose composition is *more* concentrated
   than the observer's reduces the entropy: above, `E_low` is lower at 1 than at 0.5.
2. **The effect is asymmetric.** On a street with 1000 pedestrians and 10 bus passengers, the
   passengers barely change what the pedestrians see, while the pedestrians dominate what the
   passengers see.

**Network indicator:** mean exposure across groups.

[`GroupCentredExposureMetric` and `exposure_across_modes` in `segx/metrics/exposure.py`](../segx/metrics/exposure.py)

```python
factor = np.array([[weights.factor_for(str(a), str(b)) for b in modes] for a in modes])
effective = np.einsum("mn,snc->smc", factor, mass)  # mass: segment × mode × class
...
weighted = (mass * entropy[..., None]).sum(axis=(0, 1))  # per class, over segments and modes
value = weighted / mass.sum(axis=(0, 1))
```

### 5b. Did the modes meet at all?

> Two modes only mix where they land on the same street. `walk` and `drive` are separate OSM
> extracts, and where sidewalks are mapped as their own ways the pedestrian and the car are on
> different edges. Every edge is therefore matched to a **corridor** (the roadway block) by midpoint
> proximity plus a bearing test (`tolerance_m`, default 20 m; `max_bearing_deg`, default 30°).
> Where that fails, nothing shows up as zero: the streets just do not mix, which reads as the
> finding "the modes never meet". The run's `stats["cross_mode"]` reports the corridor match rate
> (`street_space`), `n_segments_total`, `n_segments_multimode`, and — the number to read —
> **`pair_join_rates`**, one entry per mode pair. The global `cross_mode_join_rate` can be high
> while one pair (say `drive|walk`) never meets. The run emits a `UserWarning` naming **every pair**
> that never shares a street, and `cross_mode_combination_counts` breaks the streets down by exact
> mode set (`walk`, `drive+walk`, …). See
> [`segx/aggregation/mode_audit.py`](../segx/aggregation/mode_audit.py).

Before 2026-12-28 this was a second metric, `cross_mode_exposure`, with one value per observer mode
and a default factor of 0.5, and `exposure` (as it was called) was the `f = 0` case, reported per mode.

---

## 6. Predominant group and its intensity

### 6.1 `predominant_group`

**Which group has the highest presence** on each segment, its colour on the map:

$$\text{predominant}(s) \;=\; \arg\max_i P_i(s)$$

A segment with no mass → `None`; a tie goes to the class that comes first in the schema. **Network
indicator:** segments and km where each group predominates, per layer.

[`segx/metrics/predominant_group.py`](../segx/metrics/predominant_group.py)

### 6.2 `predominance_intensity`

**How far each group is above or below its share of the city**, on every segment and for every group:

$$PI_g(s) \;=\; \frac{p_g(s) - p_g(\text{city})}{1 - p_g(\text{city})} \qquad p_g(\text{city}) = \frac{\sum_{s} P_g(s)}{\sum_{s} P_t(s)}$$

`1` → the group alone; `0` → as in the city; negative → under-represented, down to
`−p_g(city) / (1 − p_g(city))` where it is absent (below −1 for a group above half of the city).

**The city reference is the share of the *trips***, not of the residents: the mass of the partition the
row belongs to, rail included. A separate mode is compared with that mode's own travellers. A group that
is the whole partition has no defined intensity (`NaN`).

**Network indicator:** mean over segments, per group.

[`segx/metrics/_shares.py`](../segx/metrics/_shares.py), [`segx/metrics/predominance_intensity.py`](../segx/metrics/predominance_intensity.py)

---

## 7. Exclusive spaces — `exclusive_spaces`

**What it is.** The segments used almost only by one group:

$$EX_g(s) \;=\; 1 - \frac{1 - p_g(s)}{1 - p_g(\text{city})}, \qquad \text{exclusive}(s, g) = \big[\,EX_g(s) \ge \tau\,\big]$$

`τ = metrics.exclusive_spaces.min_intensity`, default **0.90**: the other groups together are present 90 %
less than if the street had the city's composition. `EX` is algebraically `PI` (§6.2); one function
computes both.

The share a group needs on the street is `τ + (1 − τ) · p_g(city)`. It never passes 100 %, so **any group
can have exclusive streets**. The rule this replaces, a location quotient `LQ ≥ 2`, asked a group above
half of the city for more than 100 %. The equivalent `LQ` cut is a different one per group:
`LQ_g ≥ [1 − (1 − τ)(1 − p_g)] / p_g`. `lq` is still written, for every group, as a description.
`τ` must be above 0.5, so that no street is exclusive to two groups.

**Outputs**, per segment and group: `share`, `lq`, `ex`, `exclusive`. **Network indicator**, per group and
layer: exclusive and used segments and km, and the share of the km. `exclusive_spaces_by_cut` repeats it
for τ from 0.50 to 1.00.

**Read with care:**

- **Few trips look exclusive.** A street with one trip has one group and `EX = 1`. No minimum and no
  statistical test is applied, by decision; `n_paths` is in the same row to look at or filter by. In Porto
  Alegre (OD 2023, all modes) 48 to 68 % of the exclusive km have three paths or fewer.
- The group is only as good as the input: in Porto Alegre, income is that of the origin's census cell.

[`segx/metrics/exclusive_spaces.py`](../segx/metrics/exclusive_spaces.py)

---

## 8. From per-segment value to network indicator

The entropy metrics (§2, §3) and the exposure (§5) reduce to **one number per partition** by the
same rule (§4, §6 and §7 say what theirs is): the **mean of the value column, skipping `NaN`** — segments with no demographic mass
simply drop out of the count, instead of dragging the mean down as if they were zeros.

$$\overline{M} \;=\; \frac{1}{|S^{*}|}\sum_{s \in S^{*}} M(s), \qquad S^{*} = \{s : M(s) \neq \text{NaN}\}$$

[`segx/metrics/base.py`](../segx/metrics/base.py)

```python
def summarize(self, per_segment, settings: Settings):
    col = self.value_column or self.name
    keys = ["mode", "category", "binding", "attribute"]
    if per_segment.empty:
        return pd.DataFrame(columns=[*keys, col])
    return per_segment.groupby(keys, sort=False)[col].mean().reset_index()
```

And the orchestrator runs **every active metric** — all registered metrics, narrowed by
`metrics.enabled` and then `metrics.disabled` — over the same table, storing each one's map +
summary. A metric that declares extra inputs in `requires` (`path_fragmentation`, the per-path table;
`group_centred_exposure`, the modes apart) receives them; every other metric gets the edge table alone:

[`aggregate` in `segx/orchestrator.py`](../segx/orchestrator.py)

```python
metric_names = settings.metrics.active(available_metrics())
...
for name in metric_names:
    metric = get_metric(name)()
    extras = {key: extra_frames[key] for key in metric.requires}
    per_segment = metric.compute(edge_table, settings, **extras)
    metrics[name] = per_segment
    summaries[name] = metric.summarize(per_segment, settings)
```

---

## 9. Full numerical example (one segment, three groups)

A segment with per-class income masses `P = (low 10, mid 30, high 60)`, so `Pₜ = 100`,
`p = (0.1 · 0.3 · 0.6)` and `n = 3` possible classes.

| Step | Computation | Result |
|---|---|---|
| Entropy `H` | `−(0.1·log₂0.1 + 0.3·log₂0.3 + 0.6·log₂0.6)` = `0.33219 + 0.52109 + 0.44218` | **1.29546 bits** |
| Normalized `h` | `1.29546 / log₂3` = `1.29546 / 1.58496` | **0.81735** |
| Volume-weighted social diversity `D` (§2.2) | `Pₜ · H` = `100 × 1.29546` | **129.546** |
| Mobility segregation (§3) | `1 − h` | **0.18265** |
| Predominant group (§6.1) | `argmax P` | **high** |
| Intensity of `high` (§6.2, §7) | with `high` = 30 % of the city's trips: `(0.6 − 0.3) / (1 − 0.3)` | **0.42857**, not exclusive (τ = 0.90) |
| Share `high` would need | `0.9 + 0.1 × 0.3` | **93 %** |

And the **exposure** (§5) of group `low`, assuming it traverses two segments — the one above
(`P_low = 10`, `H = 1.29546`) and a second with `P_low = 40`, `H = 0.5`:

```text
E_low = (10 × 1.29546 + 40 × 0.5) / (10 + 40)
      = (12.9546 + 20) / 50
      = 0.65909 bits
```

That is: although the first segment is well mixed, group `low` spends most of its path on the
second — and the weighted exposure reflects that.

---

## 10. Where each formula is verified

Every measure has a test with a hand-computed value (the synthetic city in
`segx/validation/synthetic_city.py` provides the ground truth):

| Metric | Implementation | Test |
|---|---|---|
| `shannon_entropy`, `normalized_entropy`, `segment_diversity` | [segx/metrics/entropy.py](../segx/metrics/entropy.py) | [tests/unit/test_entropy.py](../tests/unit/test_entropy.py) |
| `social_diversity`, `volume_weighted_social_diversity`, `mobility_segregation` | [segx/metrics/entropy.py](../segx/metrics/entropy.py) | [tests/unit/test_refining.py](../tests/unit/test_refining.py) |
| `intergroup_contact` | [segx/metrics/intergroup_contact.py](../segx/metrics/intergroup_contact.py) | [tests/unit/test_intergroup_contact.py](../tests/unit/test_intergroup_contact.py) |
| `group_centred_exposure` | [segx/metrics/exposure.py](../segx/metrics/exposure.py) | [tests/unit/test_exposure.py](../tests/unit/test_exposure.py) |
| `predominant_group` | [segx/metrics/predominant_group.py](../segx/metrics/predominant_group.py) | [tests/unit/test_predominant_group.py](../tests/unit/test_predominant_group.py) |
| `predominance_intensity`, `exclusive_spaces` | [segx/metrics/exclusive_spaces.py](../segx/metrics/exclusive_spaces.py) | [tests/unit/test_exclusive_spaces.py](../tests/unit/test_exclusive_spaces.py) |
| aggregated-mass conservation | [segx/aggregation/edge_accumulator.py](../segx/aggregation/edge_accumulator.py) | [tests/integration/test_pipeline_synthetic.py](../tests/integration/test_pipeline_synthetic.py) |

Reproduce: `uv run pytest -q`.
