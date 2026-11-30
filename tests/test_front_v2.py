"""Unit tests for src/nn_robot/data/front_v2.py (PROJECT_PLAN_V2 T1).

Covers: candidate generation, SECID->family mapping (incl. non-trivial MMI->MA),
front selection by OI/volume fallback, expiry-week exclusion, roll window,
front switches, gap days (via a global trading calendar), and the 1m coverage
report. Deterministic fixtures with realistic weekday calendars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.front_v2 import (
    UniverseV2Config,
    build_front_calendar,
    candidate_secid,
    coverage_report,
    family_candidates,
    family_of_secid,
    load_daily_lake,
)

# minimal 2-family universe (MMI proves the non-trivial prefix mapping)
_FAMILIES = [
    {"asset": "Si", "assetcode": "Si", "secid_prefix": "Si",
     "cluster": "currency", "since": "2019-01-01"},
    {"asset": "MMI", "assetcode": "MMI", "secid_prefix": "MA",
     "cluster": "index", "since": "2022-01-01"},
]


def _config(**overrides) -> UniverseV2Config:
    data = {
        "universe": "FORTS_v2",
        "start_date": "2019-01-01",
        "families": _FAMILIES,
        "roll": {"method": "max_open_interest", "fallback": "max_volume",
                 "days_before_expiry": 5, "exclude_expiry_week": True,
                 "continuity": "returns"},
    }
    data.update(overrides)
    # model_validate re-validates nested sections (unlike model_copy)
    return UniverseV2Config.model_validate(data)


def _weekdays(month: int, lo: int, hi: int, year: int = 2019) -> list[str]:
    return [f"{year:04d}-{month:02d}-{d:02d}" for d in range(lo, hi + 1)
            if pd.Timestamp(f"{year:04d}-{month:02d}-{d:02d}").weekday() < 5]


def _wk_between(start: str, end: str) -> list[str]:
    """All weekdays in [start, end] (used as an extended reference calendar so
    ``days_to_expiry`` is computed against a horizon that reaches the expiries)."""
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end)
            if d.weekday() < 5]


def _daily(secid: str, days: list[str], oi=None, vol=None,
           price: float = 100.0) -> pd.DataFrame:
    n = len(days)
    oi = oi if oi is not None else np.linspace(100, 100 + n, n)
    vol = vol if vol is not None else np.full(n, 1000.0)
    return pd.DataFrame({
        "TRADEDATE": pd.to_datetime(days),
        "OPEN": price, "HIGH": price + 1, "LOW": price - 1,
        "CLOSE": price, "VOLUME": vol, "OPENPOSITION": oi,
    })


def test_candidate_secid_standard_and_special():
    assert candidate_secid("Si", 2019, 12) == "SiZ9"
    assert candidate_secid("MA", 2022, 6) == "MAM2"
    with pytest.raises(ValueError):
        candidate_secid("Si", 2019, 13)


def test_family_of_secid_uses_real_prefixes():
    cfg = _config()
    assert family_of_secid("SiZ6", cfg) == "Si"
    assert family_of_secid("SiH9", cfg) == "Si"
    assert family_of_secid("MAZ6", cfg) == "MMI"   # MMI lists as MA...
    assert family_of_secid("MMIZ6", cfg) is None   # ...not MMI
    assert family_of_secid("SiXYZ", cfg) is None   # bad suffix
    assert family_of_secid("Si", cfg) is None      # too short


def test_family_candidates_since_window():
    cfg = _config()
    cands = family_candidates(cfg, [2019, 2022])
    si = cands[cands["asset"] == "Si"]
    mmi = cands[cands["asset"] == "MMI"]
    assert 2019 in set(si["year"])
    assert set(mmi["year"]) == {2022}          # since=2022-01-01
    assert si[si["year"] == 2019]["month"].nunique() == 12


def test_front_picks_max_oi_and_excludes_expiry_week():
    cfg = _config()
    days = _weekdays(3, 1, 31)  # March-2019 weekdays (both contracts trade daily)
    ref = _wk_between("2019-03-01", "2019-06-30")  # horizon reaches both expiries
    near = _daily("SiH9", days, oi=np.full(len(days), 500.0))
    far = _daily("SiM9", days, oi=np.full(len(days), 400.0))
    specs = {"SiH9": {"LASTTRADEDATE": "2019-03-08"},
             "SiM9": {"LASTTRADEDATE": "2019-06-28"}}
    front = build_front_calendar({"SiH9": near, "SiM9": far}, cfg, specs=specs,
                                 trading_calendar=ref)
    assert len(front) == len(days)
    # 2019-03-01: SiH9 has 5 trading days to expiry -> selectable, higher OI
    assert front.iloc[0]["secid"] == "SiH9"
    assert front.iloc[0]["days_to_expiry"] == 5
    # never select (or front) a contract inside its expiry week
    for _, row in front.iterrows():
        if row["secid"] == "SiH9":
            assert row["days_to_expiry"] >= 5
    # from 2019-03-04 (4 trading days to SiH9 expiry) the far contract is front
    after = front[front["day"] >= pd.Timestamp("2019-03-04")]
    assert (after["secid"] == "SiM9").all()
    assert int(front["front_switch"].sum()) == 1


def test_front_fallback_to_volume_when_oiless():
    cfg = _config(roll={"method": "max_volume", "fallback": "max_open_interest",
                        "days_before_expiry": 1, "exclude_expiry_week": True,
                        "continuity": "returns"})
    days = _weekdays(1, 7, 10)
    # explicit far expiries keep both contracts selectable through day 10
    specs = {"SiZ8": {"LASTTRADEDATE": "2019-01-31"},
             "SiH9": {"LASTTRADEDATE": "2019-06-28"}}
    a = _daily("SiZ8", days, oi=np.nan, vol=[100, 100, 100, 100])
    b = _daily("SiH9", days, oi=np.nan, vol=[200, 200, 200, 200])
    front = build_front_calendar({"SiZ8": a, "SiH9": b}, cfg, specs=specs,
                                 trading_calendar=_wk_between("2019-01-07", "2019-06-28"))
    assert (front["secid"] == "SiH9").all()  # volume fallback


def test_front_gap_day_relates_to_global_calendar():
    # Si family only has data on 07,08,09,14; the RI family covers 07..14
    # weekdays, so the global calendar includes 10 and 11 -> Si gaps there.
    cfg = UniverseV2Config.model_validate({
        "universe": "FORTS_v2", "start_date": "2019-01-01",
        "families": [
            {"asset": "Si", "assetcode": "Si", "secid_prefix": "Si",
             "cluster": "currency", "since": "2019-01-01"},
            {"asset": "RI", "assetcode": "RTS", "secid_prefix": "RI",
             "cluster": "index", "since": "2019-01-01"},
        ],
        "roll": {"days_before_expiry": 1, "exclude_expiry_week": True,
                 "method": "max_open_interest", "fallback": "max_volume",
                 "continuity": "returns"},
    })
    ref = _wk_between("2019-01-07", "2019-01-31")
    si_days = [d for d in _weekdays(1, 7, 14) if d not in ("2019-01-10", "2019-01-11")]
    ri_days = _weekdays(1, 7, 14)
    lake = {"SiZ8": _daily("SiZ8", si_days),
            "RIZ8": _daily("RIZ8", ri_days)}
    specs = {"SiZ8": {"LASTTRADEDATE": "2019-01-31"},
             "RIZ8": {"LASTTRADEDATE": "2019-01-31"}}
    front = build_front_calendar(lake, cfg, specs=specs,
                                 trading_calendar=ref)
    si = front[front["asset"] == "Si"]
    # Si has a row for every global trading day; 10 and 11 are gaps; 14 has data
    assert len(si) == len(ri_days)
    gap_days = {d.date() for d in si[si["is_gap"]]["day"]}
    assert gap_days == {pd.Timestamp("2019-01-10").date(),
                        pd.Timestamp("2019-01-11").date()}


def test_front_switch_and_roll_window_flags():
    cfg = _config()
    days = _weekdays(3, 1, 21)  # full March 01..21 weekdays
    ref = _wk_between("2019-03-01", "2019-06-30")
    a = _daily("SiH9", days, oi=np.full(len(days), 100.0))
    b = _daily("SiM9", days, oi=np.full(len(days), 100.0))
    specs = {"SiH9": {"LASTTRADEDATE": "2019-03-08"},
             "SiM9": {"LASTTRADEDATE": "2019-06-28"}}
    front = build_front_calendar({"SiH9": a, "SiM9": b}, cfg, specs=specs,
                                 trading_calendar=ref)
    switches = front[front["front_switch"]]
    assert len(switches) >= 1
    assert front["is_gap"].sum() == 0


def test_coverage_report_zero_when_no_lake(tmp_path):
    cfg = _config(roll={"days_before_expiry": 1, "exclude_expiry_week": True,
                        "method": "max_open_interest", "fallback": "max_volume",
                        "continuity": "returns"})
    days = _weekdays(1, 7, 10)
    lake = {"SiZ8": _daily("SiZ8", days)}
    specs = {"SiZ8": {"LASTTRADEDATE": "2019-01-31"}}
    front = build_front_calendar(lake, cfg, specs=specs,
                                 trading_calendar=_weekdays(1, 7, 12))
    assert not front["is_gap"].all()  # SiZ8 is selected (non-gap) rows exist
    cov = coverage_report(front, [tmp_path / "candles"])
    assert len(cov) > 0
    assert (cov["coverage"] == 0.0).all()


def test_coverage_report_counts_present_days(tmp_path):
    cfg = _config(roll={"days_before_expiry": 1, "exclude_expiry_week": True,
                        "method": "max_open_interest", "fallback": "max_volume",
                        "continuity": "returns"})
    days = _weekdays(1, 7, 10)
    lake = {"SiZ8": _daily("SiZ8", days)}
    specs = {"SiZ8": {"LASTTRADEDATE": "2019-01-31"}}
    front = build_front_calendar(lake, cfg, specs=specs,
                                 trading_calendar=_weekdays(1, 7, 12))
    lake_dir = tmp_path / "candles" / "SiZ8"
    lake_dir.mkdir(parents=True)
    bars = pd.DataFrame({"begin": pd.to_datetime([
        "2019-01-08 07:00:00+00:00", "2019-01-09 12:00:00+00:00"])})
    bars.to_parquet(lake_dir / "2019.parquet")
    cov = coverage_report(front, [tmp_path / "candles"])
    row = cov[cov["secid"] == "SiZ8"].iloc[0]
    assert row["front_days"] == len(days)
    assert row["days_with_1m"] == 2
    assert row["coverage"] == pytest.approx(2 / len(days))


def test_load_daily_lake_later_root_wins(tmp_path):
    a = tmp_path / "a"; a.mkdir()
    b = tmp_path / "b"; b.mkdir()
    _daily("SiZ9", ["2019-01-07"]).to_parquet(a / "SiZ9.parquet")
    df2 = pd.DataFrame({"TRADEDATE": pd.to_datetime(["2019-02-01"]),
                        "OPEN": 1.0, "HIGH": 2.0, "LOW": 0.5, "CLOSE": 1.0,
                        "VOLUME": 1, "OPENPOSITION": 1})
    df2.to_parquet(b / "SiZ9.parquet")
    lake = load_daily_lake([a, b])
    assert "SiZ9" in lake
    assert lake["SiZ9"]["TRADEDATE"].iloc[0] == pd.Timestamp("2019-02-01")
