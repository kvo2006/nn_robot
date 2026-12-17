"""Synthetic, no-network tests for the H0 hourly data layer (PLAN-20261217n,
pre-reg T-20261217-50): 1m -> hourly aggregation, the 1m cross-check gate,
the ADR-0040 entry-price table, and CLI helpers."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_hourly as hh

VAL_END_ANY = date(2026, 12, 31)      # permissive cap for synthetic (data is 2024)
SESSION_OPEN = 600                     # 10:00 MSK = minute-of-day


def _mk_1m(days: int = 60, hours: tuple[int, ...] = tuple(range(7, 16)),
           seed: int = 11, secid: str = "SYN") -> pd.DataFrame:
    """Deterministic synthetic 1m candles (UTC) for one name.

    ``begin`` is stored in the real-leak convention: UTC = MSK-3, so session
    hours 07..14 UTC become 10:00..17:59 MSK after the module's ``+3h`` shift
    (minute-of-day 600..1079, matching ``session_open_min=600``).  9 session
    hours => 60*9 = 540 hourly bars, above the QA floor (500); each hour has
    exactly 60 contributing rows so none are dropped by the ``>=40`` rule.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    rows = []
    px = 100.0
    for d in dates:
        for h in hours:
            for minute in range(60):
                ret = rng.normal(0, 0.0002)
                o = px
                c = px * (1 + ret)
                hi = max(o, c) * (1 + abs(rng.normal(0, 0.0001)))
                lo = min(o, c) * (1 - abs(rng.normal(0, 0.0001)))
                rows.append((pd.Timestamp(d) + pd.Timedelta(hours=h, minutes=minute),
                             secid, o, c, hi, lo,
                             int(rng.integers(100, 1000)), round(float(c * 1000), 1)))
                px = c
    df = pd.DataFrame(rows, columns=["begin", "secid", "open", "close", "high",
                                     "low", "volume", "value"])
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    return df


def _write_1m(root: pd.Path | str, df: pd.DataFrame, secid: str = "SYN"):
    p = root / secid
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "1m.parquet", index=False)
    return p / "1m.parquet"


# ---------------------------------------------------------------------------
# hourly_from_1m + verify_hourly_vs_1m
# ---------------------------------------------------------------------------


def test_hourly_from_1m_synthetic(tmp_path):
    d = _mk_1m(days=60, seed=11)
    _write_1m(tmp_path, d)
    g = hh.hourly_from_1m("SYN", candles_root=tmp_path, val_end=VAL_END_ANY,
                          min_rows=40)
    assert len(g) >= 500
    assert g["day"].max() <= pd.Timestamp(VAL_END_ANY)
    assert (g["n"] >= 40).all()                    # no hour dropped by QA
    assert {"secid", "day", "hour", "open", "close", "high", "low",
            "volume", "value", "n", "h_bp"}.issubset(g.columns)
    assert g["secid"].eq("SYN").all()
    # aggregation correctness: hourly close == last 1m close of the hour
    assert abs(g["close"].iloc[5] - d.iloc[5 * 60 + 59]["close"]) < 1e-9


def test_verify_hourly_vs_1m_ok(tmp_path):
    d = _mk_1m(days=60, seed=13)
    _write_1m(tmp_path, d)
    g = hh.hourly_from_1m("SYN", candles_root=tmp_path, val_end=VAL_END_ANY,
                          min_rows=40)
    res = hh.verify_hourly_vs_1m(g, "SYN", candles_root=tmp_path, atol_bp=1.0)
    assert res["ok"] is True
    assert res["n_bars_checked"] == len(g)
    for col in ("open", "close", "high", "low"):
        v = res["col_max_abs_bp"][col]
        assert v is not None and v <= 1.0


def test_verify_hourly_vs_1m_detects_mismatch(tmp_path):
    d = _mk_1m(days=60, seed=17)
    _write_1m(tmp_path, d)
    g = hh.hourly_from_1m("SYN", candles_root=tmp_path, val_end=VAL_END_ANY)
    g = g.copy()
    g.loc[g.index[3], "close"] = g.loc[g.index[3], "close"] * 1.05   # 5% bar
    res = hh.verify_hourly_vs_1m(g, "SYN", candles_root=tmp_path, atol_bp=1.0)
    assert res["ok"] is False
    assert any(v is not None and v > 1.0 for v in res["col_max_abs_bp"].values())


# ---------------------------------------------------------------------------
# entry-price table (ADR-0040 fills)
# ---------------------------------------------------------------------------


def test_build_entry_table_synthetic(tmp_path):
    d = _mk_1m(days=60, seed=19)
    _write_1m(tmp_path, d)
    out = tmp_path / "entry.parquet"
    df = hh.build_entry_table(["SYN"], candles_root=tmp_path, out_path=out,
                              val_end=VAL_END_ANY, delays=(7, 15, 60),
                              session_open_min=SESSION_OPEN)
    assert set(df["delay_min"].unique()).issubset({7, 15, 60})
    assert df["day"].max() <= pd.Timestamp(VAL_END_ANY)      # no test-period rows
    assert float(df["has"].mean()) > 0.99
    assert (df["entry_begin_min"] >= SESSION_OPEN + 7).all()
    # the first 1m bar at/after open+7 of the first trading day is minute 607
    first = df[(df["delay_min"] == 7)].sort_values("day").iloc[0]
    assert first["entry_begin_min"] == SESSION_OPEN + 7
    assert bool(first["has"])
    assert out.is_file()


def test_build_entry_table_asserts_val_end(tmp_path):
    """A 1m row beyond val_end must not appear in the table (no ``test`` leak)."""
    d = _mk_1m(days=60, seed=23)
    # push everything into 2025 so val_end mid-window still cuts it
    shift = pd.Timestamp("2025-04-20", tz="UTC") - d["begin"].min()
    d["begin"] = d["begin"] + shift
    _write_1m(tmp_path, d)
    end = date(2025, 4, 23)
    df = hh.build_entry_table(["SYN"], candles_root=tmp_path,
                              out_path=tmp_path / "e.parquet", val_end=end)
    assert pd.Timestamp(df["day"].max()).date() <= end
    assert pd.Timestamp(df["day"].max()).date() >= date(2025, 4, 20)


# ---------------------------------------------------------------------------
# CLI / helpers
# ---------------------------------------------------------------------------


def test_secids_40_missing_cache(tmp_path):
    with pytest.raises(FileNotFoundError):
        hh.secids_40(tmp_path / "nope.parquet")


def test_fetch_tinkoff_hourly_token_required():
    with pytest.raises(RuntimeError):
        hh.fetch_tinkoff_hourly("FIGI1", date(2024, 1, 1), date(2024, 1, 2))
    with pytest.raises(NotImplementedError):
        hh.fetch_tinkoff_hourly("FIGI1", date(2024, 1, 1), date(2024, 1, 2),
                                token="read-only")


def test_top_of_last_closed_hour():
    now = pd.Timestamp("2024-01-02 14:37")
    tb = hh._top_of_last_closed_hour_msk(now.to_pydatetime())
    assert tb == pd.Timestamp("2024-01-02 13:00")
    now2 = pd.Timestamp("2024-01-02 10:00")
    tb2 = hh._top_of_last_closed_hour_msk(now2.to_pydatetime())
    assert tb2 == pd.Timestamp("2024-01-02 09:00")
