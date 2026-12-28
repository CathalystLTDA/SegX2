"""Default travel-mode shares for OD files that carry no mode column (task M1).

When an OD file says nothing about how people travel, the run used to send every
flow down one graph (``commute → car``). That puts 100 % of the mass on the car
network and leaves the travel modes nothing to mix. This module supplies a
documented split instead, from two sources:

* **ModalShare** — the dataset behind Prieto-Curiel & Ospina, *"The ABC of
  mobility"*, Environment International 185 (2024) 108541. Bundled verbatim in
  ``segx/data/modalshare/`` at a pinned commit; see ``SOURCE.md`` there. Its
  shares are of **trips to work** (commute), which is what most OD files are.
  A (active: walking, cycling, other) → ``walk``; B (bus / public transport) →
  ``transit``; C (car, incl. motorbike and taxi) → ``drive``.
* **ANTP / SIMOB 2018** — Brazilian municipalities by population band. Inside
  Brazil the band beats the continental number: city size moves the split more
  than the continent does.

Shares per region are the **unweighted mean over cities** (one city, one vote)
of each city's latest observation (``LastObservation == "YES"``), cities of at
least :data:`MIN_POPULATION`, renormalised to sum to 1. A region with fewer than
:data:`MIN_SAMPLE` cities is listed but **not offered** — asking for it raises
:class:`~segx.errors.ModeShareUnavailableError`; the engine never falls back to
a global average (invariant #2's spirit: an unsupported answer is typed, not a
guessed number).

``region = "auto"`` resolves through the dataset itself: the ModalShare city
nearest to the study area's centroid (WGS84 great-circle distance) gives the
country and the region; past ``max_match_km`` nothing is guessed.

Nothing here changes a run on its own: the split is applied by the OD loader
only when ``od_columns.default_mode_split.enabled`` is true (task M2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from segx.errors import ModeShareUnavailableError

if TYPE_CHECKING:
    from segx.config import DefaultModeSplitConfig

#: Where the bundled ModalShare files live.
MODALSHARE_DIR = Path(__file__).resolve().parent / "modalshare"
MODALSHARE_CSV = MODALSHARE_DIR / "ModalShare.csv"
#: Upstream commit the CSV was copied from (github.com/rafaelprietocuriel/modalshare).
MODALSHARE_COMMIT = "d04f9b348ace372fd6c8127172c5ba0d2678903f"

SOURCE_MODALSHARE = "modalshare-2024"
SOURCE_ANTP = "antp-simob-2018"
SOURCE_OVERRIDE = "override"

#: Citation shown with every share the engine hands out.
SOURCES: dict[str, dict[str, str]] = {
    SOURCE_MODALSHARE: {
        "label": "ModalShare (Prieto-Curiel & Ospina 2024)",
        "citation": (
            "R. Prieto-Curiel and J. P. Ospina, 'The ABC of mobility', Environment International 185 (2024) "
            "108541. Data: github.com/rafaelprietocuriel/modalshare @ " + MODALSHARE_COMMIT[:7]
        ),
        "measures": "trips to work (commute)",
    },
    SOURCE_ANTP: {
        "label": "ANTP / SIMOB 2018 (Brazil, by population band)",
        "citation": "ANTP - Sistema de Informações da Mobilidade Urbana (SIMOB), relatório geral 2018",
        "measures": "all trips, municipalities > 60 thousand inhabitants",
    },
}

#: The engine graph modes a split may name.
SPLIT_MODES: tuple[str, ...] = ("walk", "transit", "drive")

#: Cities below this population are left out of the regional means.
MIN_POPULATION = 250_000
#: A region needs at least this many cities to be offered.
MIN_SAMPLE = 5
#: Below this many cities a region is offered but flagged as low-sample.
LOW_SAMPLE = 10

#: Region key → label. Keys are the engine's, stable (config + RPC contract);
#: the dataset's own region labels are inconsistent ("Latin America and
#: Caribbean" / "… and the Caribbean"), so regions are derived from its
#: ``continent``/``subregion`` by :func:`_region_of`.
REGIONS: dict[str, str] = {
    "north_america": "North America (US, Canada)",
    "central_america": "Central America and Mexico",
    "south_america": "South America",
    "europe": "Europe",
    "asia_east": "East Asia",
    "asia_southeast": "South-east Asia",
    "asia_south": "South Asia",
    "middle_east_north_africa": "Middle East and North Africa",
    "africa_sub_saharan": "Sub-Saharan Africa",
    "oceania": "Oceania",
}

_SUBREGION_TO_REGION: dict[str, str] = {
    "northern america": "north_america",
    "central america": "central_america",
    "south america": "south_america",
    "eastern asia": "asia_east",
    "south-eastern asia": "asia_southeast",
    "southeastern asia": "asia_southeast",
    "southern asia": "asia_south",
    "western asia": "middle_east_north_africa",
    "northern africa": "middle_east_north_africa",
    "eastern africa": "africa_sub_saharan",
    "middle africa": "africa_sub_saharan",
    "southern africa": "africa_sub_saharan",
    "western africa": "africa_sub_saharan",
    "west africa": "africa_sub_saharan",
    "australia and new zeland": "oceania",
    "oceania": "oceania",
}

#: ANTP/SIMOB 2018 — Brazil by municipal population (walk, transit, drive), as
#: recorded in the P7.4 research note. Rows are renormalised to sum to 1 (the
#: published percentages are rounded, so two rows sum to 0.99 / 1.01).
_BRAZIL_BANDS: tuple[tuple[str, str, int, int | None, tuple[float, float, float]], ...] = (
    ("brazil:>1M", "Brazil, more than 1 million", 1_000_000, None, (0.36, 0.36, 0.28)),
    ("brazil:500k-1M", "Brazil, 500 thousand – 1 million", 500_000, 1_000_000, (0.43, 0.25, 0.31)),
    ("brazil:250k-500k", "Brazil, 250 – 500 thousand", 250_000, 500_000, (0.44, 0.24, 0.32)),
    ("brazil:100k-250k", "Brazil, 100 – 250 thousand", 100_000, 250_000, (0.46, 0.22, 0.32)),
    ("brazil:60k-100k", "Brazil, 60 – 100 thousand", 60_000, 100_000, (0.50, 0.19, 0.32)),
)
BRAZIL_MIN_POPULATION = 60_000


@dataclass(frozen=True)
class ModeShareEntry:
    """One row of the share table: a region, or a Brazilian population band."""

    key: str
    label: str
    shares: dict[str, float]  # walk / transit / drive, sums to 1
    n: int | None  # cities behind the mean; None for a published band
    source: str
    offered: bool
    low_sample: bool = False
    reason: str | None = None  # why it is not offered
    population_min: int | None = None
    population_max: int | None = None  # exclusive; None = open

    def as_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "shares": dict(self.shares),
            "n": self.n,
            "source": self.source,
            "offered": self.offered,
            "low_sample": self.low_sample,
            "reason": self.reason,
            "population_min": self.population_min,
            "population_max": self.population_max,
        }


@dataclass(frozen=True)
class ModeShareTable:
    """The whole table plus the per-city rows ``auto`` matches against."""

    regions: dict[str, ModeShareEntry]
    brazil_bands: tuple[ModeShareEntry, ...]
    cities: pd.DataFrame = field(repr=False)  # City, Country, region_key, lon, lat, population

    def as_json(self) -> dict[str, Any]:
        return {
            "modes": list(SPLIT_MODES),
            "regions": [e.as_json() for e in self.regions.values()],
            "brazil_bands": [e.as_json() for e in self.brazil_bands],
            "sources": {k: dict(v) for k, v in SOURCES.items()},
            "min_population": MIN_POPULATION,
            "min_sample": MIN_SAMPLE,
            "low_sample": LOW_SAMPLE,
            "brazil_min_population": BRAZIL_MIN_POPULATION,
        }


@dataclass(frozen=True)
class ResolvedModeShare:
    """What a run will use: the shares and where they came from (provenance)."""

    key: str  # table key, or "override"
    shares: dict[str, float]
    source: str
    method: str  # "split" | "assign"
    matched_city: str | None = None  # the ModalShare city ``auto`` matched
    matched_km: float | None = None
    population: float | None = None  # the population that picked a Brazilian band

    @property
    def od_mode_source(self) -> str:
        """The provenance stamp, e.g. ``regional_default:south_america@modalshare-2024``."""
        if self.source == SOURCE_OVERRIDE:
            return "regional_default:override"
        return f"regional_default:{self.key}@{self.source}"


# --------------------------------------------------------------------------- #
# Building the table                                                          #
# --------------------------------------------------------------------------- #


def _region_of(continent: Any, subregion: Any) -> str | None:
    if str(continent).strip().lower() == "europe":
        return "europe"
    return _SUBREGION_TO_REGION.get(str(subregion).strip().lower())


def _normalised(values: tuple[float, float, float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr / arr.sum()
    return {m: float(v) for m, v in zip(SPLIT_MODES, arr, strict=True)}


def read_cities(path: Path = MODALSHARE_CSV) -> pd.DataFrame:
    """The latest observation per city, with the engine's region key and shares."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["LastObservation"].astype(str).str.upper() == "YES"].copy()
    df["region_key"] = [_region_of(c, s) for c, s in zip(df["continent"], df["subregion"], strict=True)]
    shares = df[["Active", "Bus", "Car"]].astype(float)
    total = shares.sum(axis=1)
    df["walk"] = shares["Active"] / total
    df["transit"] = shares["Bus"] / total
    df["drive"] = shares["Car"] / total
    out = df.rename(columns={"longitude": "lon", "latitude": "lat"})
    cols = ["CityID", "City", "Country", "region_key", "population", "lon", "lat", "walk", "transit", "drive"]
    return out[cols].reset_index(drop=True)


@lru_cache(maxsize=1)
def load_table() -> ModeShareTable:
    """The share table, built once from the bundled CSV."""
    cities = read_cities()
    big = cities[cities["population"] >= MIN_POPULATION]
    regions: dict[str, ModeShareEntry] = {}
    for key, label in REGIONS.items():
        rows = big[big["region_key"] == key]
        n = len(rows)
        means = rows[list(SPLIT_MODES)].mean().to_numpy()
        shares = _normalised(means) if n else {m: 0.0 for m in SPLIT_MODES}
        offered = n >= MIN_SAMPLE
        regions[key] = ModeShareEntry(
            key=key,
            label=label,
            shares=shares,
            n=n,
            source=SOURCE_MODALSHARE,
            offered=offered,
            low_sample=offered and n < LOW_SAMPLE,
            reason=None if offered else f"only {n} cities of {MIN_POPULATION:,}+ inhabitants (needs {MIN_SAMPLE})",
        )
    bands = tuple(
        ModeShareEntry(
            key=key,
            label=label,
            shares=_normalised(values),
            n=None,
            source=SOURCE_ANTP,
            offered=True,
            population_min=lo,
            population_max=hi,
        )
        for key, label, lo, hi, values in _BRAZIL_BANDS
    )
    return ModeShareTable(regions=regions, brazil_bands=bands, cities=cities)


# --------------------------------------------------------------------------- #
# Resolving a config to the shares a run uses                                 #
# --------------------------------------------------------------------------- #


def _haversine_km(lon: float, lat: float, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    lat1, lon1 = math.radians(lat), math.radians(lon)
    lat2, lon2 = np.radians(lats), np.radians(lons)
    a = np.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def nearest_city(lon: float, lat: float, table: ModeShareTable | None = None) -> tuple[pd.Series, float]:
    """The ModalShare city nearest to ``(lon, lat)`` (WGS84) and its distance in km."""
    table = table or load_table()
    d = _haversine_km(lon, lat, table.cities["lon"].to_numpy(float), table.cities["lat"].to_numpy(float))
    i = int(np.argmin(d))
    return table.cities.iloc[i], float(d[i])


def brazil_band(population: float, table: ModeShareTable | None = None) -> ModeShareEntry:
    """The ANTP band a Brazilian municipality of ``population`` falls in."""
    table = table or load_table()
    if population <= 0:
        raise ModeShareUnavailableError(
            "the Brazilian mode shares are by population band, and the study area's population is unknown. "
            "Set od_columns.default_mode_split.population.",
            details={"region": "brazil", "population": population},
        )
    for band in table.brazil_bands:
        lo = band.population_min or 0
        if population >= lo and (band.population_max is None or population < band.population_max):
            return band
    raise ModeShareUnavailableError(
        f"no Brazilian mode-share band for {population:,.0f} inhabitants: ANTP/SIMOB covers municipalities "
        f"of {BRAZIL_MIN_POPULATION:,}+. Give explicit shares in od_columns.default_mode_split.shares.",
        details={"region": "brazil", "population": population, "min_population": BRAZIL_MIN_POPULATION},
    )


def _entry(key: str, population: float, table: ModeShareTable) -> ModeShareEntry:
    if key == "brazil":
        return brazil_band(population, table)
    for band in table.brazil_bands:
        if band.key == key:
            return band
    entry = table.regions.get(key)
    if entry is None:
        known = ["auto", "brazil", *table.regions, *(b.key for b in table.brazil_bands)]
        raise ModeShareUnavailableError(
            f"unknown mode-share region {key!r}",
            details={"region": key, "known": known},
        )
    if not entry.offered:
        raise ModeShareUnavailableError(
            f"no default mode shares for {entry.label}: {entry.reason}. "
            "Give explicit shares in od_columns.default_mode_split.shares.",
            details={"region": key, "n": entry.n, "min_sample": MIN_SAMPLE},
        )
    return entry


def resolve_mode_share(
    config: DefaultModeSplitConfig,
    *,
    centroid_wgs84: tuple[float, float] | None = None,
    population: float | None = None,
) -> ResolvedModeShare:
    """The shares ``config`` stands for, with their provenance.

    ``centroid_wgs84`` (lon, lat) is needed only for ``region = "auto"``;
    ``population`` is the study area's, used when ``config.population`` is 0
    and the region is Brazilian. Explicit ``config.shares`` win over everything.
    Raises :class:`~segx.errors.ModeShareUnavailableError` rather than guessing.
    """
    if config.shares:
        return ResolvedModeShare(
            key=SOURCE_OVERRIDE, shares=_normalised_dict(config.shares), source=SOURCE_OVERRIDE, method=config.method
        )
    table = load_table()
    pop = float(config.population or population or 0)
    if config.region != "auto":
        entry = _entry(config.region, pop, table)
        return ResolvedModeShare(
            key=entry.key,
            shares=dict(entry.shares),
            source=entry.source,
            method=config.method,
            population=pop if entry.source == SOURCE_ANTP else None,
        )

    if centroid_wgs84 is None:
        raise ModeShareUnavailableError(
            "region = 'auto' needs the study area's location, which is not known here",
            details={"region": "auto"},
        )
    city, km = nearest_city(*centroid_wgs84, table=table)
    if km > config.max_match_km:
        raise ModeShareUnavailableError(
            f"no ModalShare city within {config.max_match_km:.0f} km of the study area (nearest: {city['City']}, "
            f"{city['Country']}, {km:.0f} km). Choose a region or give explicit shares.",
            details={"region": "auto", "nearest_city": str(city["City"]), "distance_km": round(km, 1)},
        )
    key = "brazil" if city["Country"] == "Brazil" else city["region_key"]
    if key is None:
        raise ModeShareUnavailableError(
            f"the nearest ModalShare city ({city['City']}, {city['Country']}) has no region in the table",
            details={"region": "auto", "nearest_city": str(city["City"])},
        )
    matched = f"{city['City']}, {city['Country']}"
    try:
        entry = _entry(str(key), pop, table)
    except ModeShareUnavailableError as exc:
        # say where `auto` landed, so a host can show "Brazil (Porto Alegre): band set at run time"
        exc.details.update({"matched_city": matched, "matched_km": round(km, 1)})
        raise
    return ResolvedModeShare(
        key=entry.key,
        shares=dict(entry.shares),
        source=entry.source,
        method=config.method,
        matched_city=matched,
        matched_km=round(km, 1),
        population=pop if entry.source == SOURCE_ANTP else None,
    )


def preview_mode_share(
    config: dict[str, Any],
    *,
    centroid: tuple[float, float] | list[float] | None = None,
    population: float | None = None,
) -> dict[str, Any]:
    """What a ``default_mode_split`` config resolves to, for the host's Setup screen.

    ``config`` is the ``od_columns.default_mode_split`` JSON; ``centroid`` the
    study area's (lon, lat) in WGS84 if the host knows it. Raises the same typed
    :class:`~segx.errors.ModeShareUnavailableError` a run would.
    """
    from segx.config import DefaultModeSplitConfig

    cfg = DefaultModeSplitConfig.model_validate({**config, "enabled": True})
    where = (float(centroid[0]), float(centroid[1])) if centroid is not None else None
    resolved = resolve_mode_share(cfg, centroid_wgs84=where, population=population)
    table = load_table()
    entry = table.regions.get(resolved.key) or next((b for b in table.brazil_bands if b.key == resolved.key), None)
    return {
        "key": resolved.key,
        "label": entry.label if entry is not None else "explicit shares",
        "shares": dict(resolved.shares),
        "source": resolved.source,
        "method": resolved.method,
        "matched_city": resolved.matched_city,
        "matched_km": resolved.matched_km,
        "population": resolved.population,
        "od_mode_source": resolved.od_mode_source,
        "low_sample": bool(entry.low_sample) if entry is not None else False,
    }


def _normalised_dict(shares: dict[str, float]) -> dict[str, float]:
    total = sum(shares.values())
    return {m: float(shares.get(m, 0.0)) / total for m in SPLIT_MODES if shares.get(m, 0.0) > 0} or {}


__all__ = [
    "BRAZIL_MIN_POPULATION",
    "LOW_SAMPLE",
    "MIN_POPULATION",
    "MIN_SAMPLE",
    "MODALSHARE_COMMIT",
    "REGIONS",
    "SOURCES",
    "SPLIT_MODES",
    "ModeShareEntry",
    "ModeShareTable",
    "ResolvedModeShare",
    "brazil_band",
    "load_table",
    "nearest_city",
    "preview_mode_share",
    "read_cities",
    "resolve_mode_share",
]
