"""M1: the default mode-share table (ModalShare + ANTP) and how a config resolves to it."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from segx import rpc
from segx.config import DefaultModeSplitConfig, ODColumnMapping, Settings
from segx.data import mode_shares as ms
from segx.errors import ConfigError, ModeShareUnavailableError

PORTO_ALEGRE = (-51.17, -30.05)
PHILADELPHIA = (-75.16, 39.95)
MID_PACIFIC = (-150.0, 0.0)


def test_bundled_csv_is_pinned_and_attributed():
    assert ms.MODALSHARE_CSV.is_file()
    source = (ms.MODALSHARE_DIR / "SOURCE.md").read_text(encoding="utf-8")
    assert ms.MODALSHARE_COMMIT in source
    assert (ms.MODALSHARE_DIR / "CITATION.cff").is_file()


def test_every_latest_city_has_a_region():
    """Every city the means are built from lands in exactly one engine region."""
    cities = ms.read_cities()
    assert len(cities) > 1000
    assert cities["region_key"].notna().all(), cities[cities["region_key"].isna()][["City", "Country"]]
    assert set(cities["region_key"]) <= set(ms.REGIONS)


def test_every_entry_sums_to_one():
    table = ms.load_table()
    for entry in [*table.regions.values(), *table.brazil_bands]:
        if entry.offered:
            assert math.isclose(sum(entry.shares.values()), 1.0, abs_tol=1e-9), entry.key
            assert set(entry.shares) == set(ms.SPLIT_MODES)


def test_regions_match_the_p74_research_numbers():
    """The P7.4 note's table (Notion), recomputed from the bundled CSV, within 2 points."""
    expected = {
        "north_america": (0.04, 0.02, 0.94),
        "europe": (0.24, 0.23, 0.53),
        "asia_east": (0.44, 0.29, 0.27),
        "south_america": (0.30, 0.38, 0.32),
    }
    table = ms.load_table()
    for key, (walk, transit, drive) in expected.items():
        got = table.regions[key].shares
        assert got["walk"] == pytest.approx(walk, abs=0.02), key
        assert got["transit"] == pytest.approx(transit, abs=0.02), key
        assert got["drive"] == pytest.approx(drive, abs=0.02), key


def test_small_samples_are_flagged_or_withheld():
    table = ms.load_table()
    for entry in table.regions.values():
        assert entry.offered == (entry.n >= ms.MIN_SAMPLE)
        assert entry.low_sample == (entry.offered and entry.n < ms.LOW_SAMPLE)
        if not entry.offered:
            assert entry.reason


def test_withheld_region_raises_typed_error(monkeypatch):
    table = ms.load_table()
    withheld = ms.ModeShareEntry(
        key="europe",
        label="Europe",
        shares={m: 0.0 for m in ms.SPLIT_MODES},
        n=2,
        source=ms.SOURCE_MODALSHARE,
        offered=False,
        reason="only 2 cities",
    )
    monkeypatch.setattr(
        ms,
        "load_table",
        lambda: ms.ModeShareTable(
            regions={**table.regions, "europe": withheld},
            brazil_bands=table.brazil_bands,
            cities=table.cities,
        ),
    )
    with pytest.raises(ModeShareUnavailableError) as exc:
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True, region="europe"))
    assert exc.value.code == "od.mode_share_unavailable"
    assert isinstance(exc.value, ConfigError)


def test_auto_resolves_porto_alegre_to_the_brazilian_band():
    got = ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True), centroid_wgs84=PORTO_ALEGRE, population=1_332_000)
    assert got.key == "brazil:>1M"
    assert got.source == ms.SOURCE_ANTP
    assert got.matched_city.startswith("Porto Alegre")
    assert got.od_mode_source == "regional_default:brazil:>1M@antp-simob-2018"


def test_auto_resolves_philadelphia_to_north_america():
    got = ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True), centroid_wgs84=PHILADELPHIA)
    assert got.key == "north_america"
    assert got.od_mode_source == "regional_default:north_america@modalshare-2024"


def test_auto_refuses_far_from_every_city():
    with pytest.raises(ModeShareUnavailableError) as exc:
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True), centroid_wgs84=MID_PACIFIC)
    assert exc.value.details["distance_km"] > 300


def test_auto_needs_a_location():
    with pytest.raises(ModeShareUnavailableError):
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True))


@pytest.mark.parametrize(
    ("population", "band"),
    [
        (2_000_000, "brazil:>1M"),
        (1_000_000, "brazil:>1M"),
        (999_999, "brazil:500k-1M"),
        (300_000, "brazil:250k-500k"),
        (150_000, "brazil:100k-250k"),
        (60_000, "brazil:60k-100k"),
    ],
)
def test_brazil_bands_by_population(population, band):
    assert ms.brazil_band(population).key == band
    cfg = DefaultModeSplitConfig(enabled=True, region="brazil", population=population)
    assert ms.resolve_mode_share(cfg).key == band


def test_brazil_needs_population_and_a_band():
    with pytest.raises(ModeShareUnavailableError):
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True, region="brazil"))
    with pytest.raises(ModeShareUnavailableError) as exc:
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True, region="brazil", population=40_000))
    assert exc.value.details["min_population"] == ms.BRAZIL_MIN_POPULATION


def test_config_population_wins_over_derived():
    cfg = DefaultModeSplitConfig(enabled=True, region="brazil", population=300_000)
    assert ms.resolve_mode_share(cfg, population=5_000_000).key == "brazil:250k-500k"


def test_unknown_region_lists_the_known_ones():
    with pytest.raises(ModeShareUnavailableError) as exc:
        ms.resolve_mode_share(DefaultModeSplitConfig(enabled=True, region="atlantis"))
    assert "europe" in exc.value.details["known"]


def test_explicit_shares_win():
    cfg = DefaultModeSplitConfig(enabled=True, region="europe", shares={"walk": 0.25, "transit": 0.25, "drive": 0.5})
    got = ms.resolve_mode_share(cfg)
    assert got.shares == {"walk": 0.25, "transit": 0.25, "drive": 0.5}
    assert got.od_mode_source == "regional_default:override"


@pytest.mark.parametrize(
    "shares",
    [{"walk": 0.5, "drive": 0.4}, {"walk": 1.2, "drive": -0.2}, {"bike": 1.0}],
)
def test_bad_shares_are_rejected(shares):
    with pytest.raises(ValidationError):
        DefaultModeSplitConfig(shares=shares)


def test_split_is_off_by_default_and_reachable_by_override():
    assert ODColumnMapping().default_mode_split.enabled is False
    assert ODColumnMapping.lodes_default().default_mode_split.enabled is False
    s = Settings.load(
        overrides={"od_columns.default_mode_split.enabled": True, "od_columns.default_mode_split.method": "assign"}
    )
    assert s.od_columns.default_mode_split.enabled is True
    assert s.od_columns.default_mode_split.method == "assign"


def test_describe_exposes_the_table():
    info = rpc._describe()["mode_shares"]
    assert info["modes"] == list(ms.SPLIT_MODES)
    assert {r["key"] for r in info["regions"]} == set(ms.REGIONS)
    assert [b["key"] for b in info["brazil_bands"]][0] == "brazil:>1M"
    assert set(info["sources"]) == {ms.SOURCE_MODALSHARE, ms.SOURCE_ANTP}
    for preset in rpc._describe()["input_presets"].values():
        assert preset["od_columns"]["default_mode_split"]["enabled"] is False


# --------------------------------------------------------------------------- #
# mode_share_preview (M3: what Setup shows)                                   #
# --------------------------------------------------------------------------- #


def test_preview_resolves_auto_for_porto_alegre():
    got = ms.preview_mode_share({"region": "auto"}, centroid=list(PORTO_ALEGRE), population=1_332_000)
    assert got["key"] == "brazil:>1M"
    assert got["label"].startswith("Brazil")
    assert got["matched_city"] == "Porto Alegre, Brazil"
    assert got["od_mode_source"] == "regional_default:brazil:>1M@antp-simob-2018"
    assert got["low_sample"] is False


def test_preview_flags_low_sample_regions():
    low = next(e for e in ms.load_table().regions.values() if e.low_sample)
    assert ms.preview_mode_share({"region": low.key})["low_sample"] is True


def test_preview_auto_brazil_without_population_names_the_matched_city():
    with pytest.raises(ModeShareUnavailableError) as exc:
        ms.preview_mode_share({"region": "auto"}, centroid=list(PORTO_ALEGRE))
    assert exc.value.details["region"] == "brazil"
    assert exc.value.details["matched_city"] == "Porto Alegre, Brazil"


def test_serve_mode_share_preview(monkeypatch):
    from tests.unit.test_rpc import _serve

    replies = _serve(
        monkeypatch,
        {"id": 1, "method": "mode_share_preview", "params": {"config": {"region": "europe"}}},
        {"id": 2, "method": "mode_share_preview", "params": {"config": {"region": "atlantis"}}},
    )
    ok, err = replies[1], replies[2]
    assert ok["ok"] is True and ok["result"]["key"] == "europe"
    assert err["ok"] is False and err["error"]["code"] == "od.mode_share_unavailable"
