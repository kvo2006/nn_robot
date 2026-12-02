"""Tests for the F2/v1 feature store (features-v2.md) -- synthetic fixtures only.

Covers: fixed schema, PIT no-lookahead (OPEN[D] affects only gap_d0; CLOSE[D]
never read), ATR QA vs the carried label, golden daily/front values, G3
cross-asset, G4 off, segments/au/cls_w, liquidity gate, determinism, and the
split assert against an expected frozen split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.dataset_v2 import (
    DATASET_V2_SCHEMA,
    apply_liquidity_gate,
    assemble_dataset,
    segment_stats,
)
from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FEATURES_V2_SCHEMA,
    FLAG_COLUMNS_V2,
    G3_COLUMNS,
    FeatureV2Config,
    build_cross_asset_series,
    build_features_for_contract,
)
from nn_robot.data.labels_v2 import day_axis_split
from nn_robot.data.labels import atr_wilder

CAL_START = "2024-11-01"


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _trading_days(n: int, start: str = CAL_START) -> pd.DatetimeIndex:
    """n consecutive Mo-Fr trading days starting at/after start."""
    return pd.DatetimeIndex(pd.bdate_range(start=start, periods=n)).normalize()


def make_daily(n_days: int = 70, seed: int = 7) -> pd.DataFrame:
    """Realistic daily frame (OHLCV + OI) for a synthetic front contract."""
    rng = np.random.default_rng(seed)
    days = _trading_days(n_days)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.008, n_days))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, n_days))
    spread = rng.uniform(0.003, 0.012, n_days)
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = rng.uniform(50, 300, n_days)
    oi = 100_000 + np.cumsum(rng.integers(-500, 600, n_days))
    return pd.DataFrame({
        "TRADEDATE": days,
        "OPEN": open_,
        "HIGH": high,
        "LOW": low,
        "CLOSE": close,
        "VOLUME": vol,
        "OPENPOSITION": oi,
    })


def _atr_pct_at(daily: pd.DataFrame, day: pd.Timestamp) -> float:
    """Labeler-style atr_pct at day D: Wilder ATR(14) of bars <= D-1 / CLOSE[D-1]."""
    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"]).dt.normalize()
    d = d.dropna(subset=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"])
    d = d[d["CLOSE"] != 0].sort_values("TRADEDATE").reset_index(drop=True)
    atr = atr_wilder(d, 14)
    dates = d["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    pos = int(np.searchsorted(dates, np.datetime64(day, "ns"), side="left")) - 1
    return float(atr["atr_pct"].iloc[pos])


def make_labels(daily: pd.DataFrame, label_days: list[pd.Timestamp],
                contract_id: str = "SiZ6") -> pd.DataFrame:
    """Labels for the given decision days (one per day, long)."""
    rows = []
    for i, day in enumerate(label_days):
        atr = _atr_pct_at(daily, day)
        decision_ts = pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(
            hours=16, minutes=5)
        t1_ts = decision_ts + pd.Timedelta(days=7)
        rows.append({
            "day": pd.Timestamp(day).normalize(),
            "decision_ts": decision_ts,
            "contract_id": contract_id,
            "side": np.int8(1),
            "entry": 100.0,
            "sl": 98.0, "tp": 104.0,
            "y": np.int8(1 if i % 3 == 0 else 0),
            "barrier": "tp" if i % 3 == 0 else ("sl" if i % 3 == 1 else "time"),
            "is_timeout": bool(i % 3 == 2),
            "is_gap_sl": False,
            "fill_price": 100.0,
            "r_multiple": 2.0,
            "atr_pct": atr,
            "t1_ts": t1_ts,
            "k_sl": 1.5, "k_tp": 3.0, "h": 7,
        })
    return pd.DataFrame(rows)


_FAMILY_SI = {"asset": "Si", "cluster": "currency", "mpp": 1.0, "fee": 3.88}
_FAMILY_CR = {"asset": "CR", "cluster": "currency", "mpp": 1000.0, "fee": 0.59}


def _front_slice(daily: pd.DataFrame, start: int = 40) -> pd.DataFrame:
    """Family front calendar slice indexed by day."""
    days = pd.DatetimeIndex(pd.to_datetime(daily["TRADEDATE"])).normalize()
    n = len(days)
    out = pd.DataFrame({
        "days_to_expiry": np.linspace(60, 0, n),
        "is_roll_window": (np.arange(n) // 5) % 10 < 2,
        "front_switch": np.zeros(n, dtype=bool),
    }, index=days)
    out.loc[out.index[start], "front_switch"] = True
    return out


def _cross_close(daily: pd.DataFrame, n_assets: int = 3) -> pd.DataFrame:
    """Wide cross close frame (index=day, cols=Si, CR, ...)."""
    days = pd.DatetimeIndex(pd.to_datetime(daily["TRADEDATE"])).normalize()
    base = daily["CLOSE"].to_numpy(dtype=float)
    cols = {c: base * (1.0 + 0.01 * i) for i, c in
            enumerate(["Si", "CR", "RI", "BR", "GD"][:n_assets])}
    return pd.DataFrame(cols, index=days)


def _cfg(**overrides) -> FeatureV2Config:
    return FeatureV2Config(**overrides)


def _label_days(n_days: int = 70, lo: int = 40, hi: int | None = None) -> list[pd.Timestamp]:
    hi = n_days if hi is None else hi
    return list(_trading_days(n_days)[lo:hi])


def _spaced_label_days(positions, n_days: int = 70) -> list[pd.Timestamp]:
    """Sparse decision days so no shock day leaks into another row's lookback.

    A row at day D reads completed bars ``[D-21, D-1]`` (body_k / upbar_ratio_21
    use the 21-bar window) plus ``OPEN[D]`` for ``gap_d0``. To make a shock test
    with expectation ``changed == ['gap_d0']`` hold, every pair of decision days
    must be >= 22 tick-positions apart, and each needs a warm lookback (>= 21
    bars before it). ``[35, 60]`` satisfies both on a 70-day calendar.
    """
    return list(_trading_days(n_days)[positions])


# ---------------------------------------------------------------------------
# Schema + G4 gate
# ---------------------------------------------------------------------------


def test_schema_fixed_no_duplicates():
    assert len(FEATURES_V2_SCHEMA) == len(set(FEATURES_V2_SCHEMA))
    assert len(FEATURE_V2_NAMES) == len(set(FEATURE_V2_NAMES))
    # identity/labels first, flags at the end, gate last
    assert FEATURES_V2_SCHEMA[:9] == [
        "contract_id", "day", "decision_ts", "side", "y", "r_multiple",
        "barrier", "is_timeout", "is_gap_sl"]
    assert FEATURES_V2_SCHEMA[-6:] == ["cluster", *FLAG_COLUMNS_V2,
                                       "n_daily_closed"]
    assert set(FEATURE_V2_NAMES).issubset(FEATURES_V2_SCHEMA)
    # dataset schema inserts segment/au/cls_w after is_gap_sl, before G1
    assert DATASET_V2_SCHEMA[9:12] == ["segment", "au", "cls_w"]
    assert DATASET_V2_SCHEMA[12:14] == FEATURE_V2_NAMES[:2]


def test_g4_off_raises():
    # G4 is implemented in F2/v1b (ADR-0016): include_intraday=true no longer
    # raises; it requires coverage_ok aligned to the rows (else hard ValueError).
    cfg = _cfg(include_intraday=True)
    cfg.check_intraday_flag()  # no-op (interface hook kept)
    daily = make_daily()
    labels = make_labels(daily, _label_days(70, 60))
    with pytest.raises(ValueError):  # no coverage_ok for the G4 build
        build_features_for_contract(daily, labels, _front_slice(daily),
                                    _FAMILY_SI, None, cfg=cfg)


# ---------------------------------------------------------------------------
# PIT: OPEN[D] only for gap_d0; CLOSE[D] never read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_cross", [False, True])
def test_pit_open_day_changes_only_gap_d0(include_cross):
    daily = make_daily()
    labels = make_labels(daily, _spaced_label_days([35, 60]))
    cross = {"close": _cross_close(daily), "asset": "Si"} if include_cross else None
    base = build_features_for_contract(daily, labels, _front_slice(daily),
                                       _FAMILY_SI, cross)
    # shock OPEN of the decision days D
    daily2 = daily.copy()
    idx = daily2.index[pd.to_datetime(daily2["TRADEDATE"]).dt.normalize().isin(
        pd.DatetimeIndex(labels["day"]))]
    daily2.loc[idx, "OPEN"] *= 1.05
    got = build_features_for_contract(daily2, labels, _front_slice(daily2),
                                      _FAMILY_SI, cross)
    num_cols = [c for c in FEATURES_V2_SCHEMA
                if pd.api.types.is_numeric_dtype(base[c])]
    changed = [c for c in num_cols
               if not np.allclose(base[c].to_numpy(), got[c].to_numpy(),
                                  equal_nan=True)]
    assert changed == ["gap_d0"], f"OPEN[D] changed more than gap_d0: {changed}"


@pytest.mark.parametrize("include_cross", [False, True])
def test_pit_close_day_never_read(include_cross):
    # A single decision day D: every feature reads completed bars <= D-1 and
    # gap_d0 reads OPEN[D] + CLOSE[D-1]. Shocking CLOSE/HIGH/LOW/VOLUME[D] must
    # change nothing (and with a single day there is no other decision day whose
    # long lookback -- ATR/upbar windows legitimately include a shocked past bar
    # -- could trip the ATR QC against the unshocked carried label).
    daily = make_daily()
    day_D = _trading_days(70)[50]
    labels = make_labels(daily, [day_D])
    cross = {"close": _cross_close(daily), "asset": "Si"} if include_cross else None
    base = build_features_for_contract(daily, labels, _front_slice(daily),
                                       _FAMILY_SI, cross)
    # shock HIGH/LOW/CLOSE/VOL of the decision day D
    daily2 = daily.copy()
    idx = daily2.index[pd.to_datetime(daily2["TRADEDATE"]).dt.normalize().isin(
        pd.DatetimeIndex(labels["day"]))]
    daily2.loc[idx, ["CLOSE", "HIGH", "LOW", "VOLUME"]] *= 1.1
    got = build_features_for_contract(daily2, labels, _front_slice(daily2),
                                      _FAMILY_SI, cross)
    num_cols = [c for c in FEATURES_V2_SCHEMA
                if pd.api.types.is_numeric_dtype(base[c])]
    changed = [c for c in num_cols
               if not np.allclose(base[c].to_numpy(), got[c].to_numpy(),
                                  equal_nan=True)]
    assert changed == [], f"CLOSE/HIGH/LOW[D] must never be read: {changed}"


# ---------------------------------------------------------------------------
# ATR QA + golden daily/front values
# ---------------------------------------------------------------------------


def test_atr_qc_matches_carried_label():
    daily = make_daily()
    labels = make_labels(daily, _label_days(70, 40, 46))
    feats = build_features_for_contract(daily, labels, _front_slice(daily),
                                        _FAMILY_SI, None)
    assert float(np.abs(feats["vol_atr"] - feats["atr_pct"]).max()) <= 1e-6


def test_atr_qc_fails_loudly_on_mismatch():
    daily = make_daily()
    labels = make_labels(daily, _label_days(70, 40, 46))
    labels = labels.copy()
    labels.loc[0, "atr_pct"] = float(labels.loc[0, "atr_pct"]) + 1e-3
    with pytest.raises(ValueError, match="ATR QC FAIL"):
        build_features_for_contract(daily, labels, _front_slice(daily),
                                    _FAMILY_SI, None)


def test_golden_daily_features():
    daily = make_daily(n_days=70, seed=3)
    labels = make_labels(daily, _label_days(70, 45, 47))
    feats = build_features_for_contract(daily, labels, _front_slice(daily),
                                        _FAMILY_SI, None)

    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"]).dt.normalize()
    d = d[d["CLOSE"] != 0].sort_values("TRADEDATE").reset_index(drop=True)
    closes = d["CLOSE"].to_numpy(dtype=float)
    opens = d["OPEN"].to_numpy(dtype=float)
    vals = d["VOLUME"].to_numpy(dtype=float)
    lc = np.log(closes)
    dts = d["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    for _, row in feats.iterrows():
        day = pd.Timestamp(row["day"])
        pos = int(np.searchsorted(dts, np.datetime64(day, "ns"), side="left"))
        prev = pos - 1
        assert row["ret_1"] == pytest.approx(lc[prev] - lc[prev - 1], abs=1e-12)
        assert row["ret_5"] == pytest.approx(lc[prev] - lc[prev - 5], abs=1e-12)
        assert row["gap_d0"] == pytest.approx(opens[pos] / closes[prev] - 1.0,
                                              abs=1e-12)
        assert row["vol_ratio"] == pytest.approx(
            vals[prev] / np.mean(vals[prev - 20:prev + 1]), abs=1e-9)


def test_gap_d0_uses_open_of_day_d():
    daily = make_daily(n_days=70, seed=4)
    labels = make_labels(daily, _label_days(70, 45, 47))
    daily2 = daily.copy()
    idx = daily2.index[pd.to_datetime(daily2["TRADEDATE"]).dt.normalize().isin(
        pd.DatetimeIndex(labels["day"]))]
    daily2.loc[idx, "OPEN"] *= 1.0 + 0.5
    a = build_features_for_contract(daily, labels, _front_slice(daily), _FAMILY_SI, None)
    b = build_features_for_contract(daily2, labels, _front_slice(daily2), _FAMILY_SI, None)
    assert not np.allclose(a["gap_d0"].to_numpy(), b["gap_d0"].to_numpy(), equal_nan=True)


# ---------------------------------------------------------------------------
# G3 cross-asset
# ---------------------------------------------------------------------------


def test_cross_asset_features():
    daily = make_daily(n_days=70, seed=11)
    labels = make_labels(daily, _label_days(70, 45, 48))
    wide = _cross_close(daily, 3)
    cross = {"close": wide, "asset": "Si"}
    feats = build_features_for_contract(daily, labels, _front_slice(daily),
                                        _FAMILY_SI, cross)

    g3 = build_cross_asset_series(wide, "Si", _cfg())
    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"]).dt.normalize()
    d = d[d["CLOSE"] != 0].sort_values("TRADEDATE").reset_index(drop=True)
    dts = d["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    for _, row in feats.iterrows():
        day = pd.Timestamp(row["day"])
        pos = int(np.searchsorted(dts, np.datetime64(day, "ns"), side="left")) - 1
        assert row["fret_asset_1"] == pytest.approx(
            float(g3["fret_asset_1"].iloc[pos]), abs=1e-12)
        assert row["fret_mkt_1"] == pytest.approx(
            float(g3["fret_mkt_1"].iloc[pos]), abs=1e-12)
        assert not row["cross_na"]


def test_cross_none_all_na_flags():
    daily = make_daily()
    labels = make_labels(daily, _label_days(70, 40, 44))
    feats = build_features_for_contract(daily, labels, _front_slice(daily),
                                        _FAMILY_SI, None)
    assert bool(feats["cross_na"].all())
    for c in G3_COLUMNS:
        assert feats[c].isna().all()


def test_cross_g3_precomputed_equals_computed():
    daily = make_daily(n_days=70, seed=13)
    labels = make_labels(daily, _label_days(70, 45, 48))
    wide = _cross_close(daily, 3)
    pre = build_cross_asset_series(wide, "Si", _cfg())
    a = build_features_for_contract(daily, labels, _front_slice(daily),
                                    _FAMILY_SI, {"close": wide, "asset": "Si"})
    b = build_features_for_contract(daily, labels, _front_slice(daily),
                                    _FAMILY_SI, {"g3": pre, "asset": "Si"})
    assert_frame_equal(a[G3_COLUMNS], b[G3_COLUMNS])


# ---------------------------------------------------------------------------
# dataset: segments / au / cls_w / gate / determinism / split assert
# ---------------------------------------------------------------------------


def _build_two_contracts(n_days: int = 60, start: int = 30):
    """Two contracts (Si, CR) sharing the same trading-day axis."""

    def one(secid: str, family: dict, seed: int):
        daily = make_daily(n_days, seed=seed)
        days = pd.DatetimeIndex(pd.to_datetime(daily["TRADEDATE"])).normalize()
        lbl = make_labels(daily, list(days[start:start + 8]), contract_id=secid)
        feats = build_features_for_contract(
            daily, lbl, _front_slice(daily), family,
            {"close": _cross_close(daily, 3), "asset": family["asset"]})
        return lbl, feats

    lb_si, f_si = one("SiZ6", _FAMILY_SI, seed=5)
    lb_cr, f_cr = one("CRU6", _FAMILY_CR, seed=6)
    features = {"CRU6": f_cr, "SiZ6": f_si}          # sorted keys
    labels_full = pd.concat([lb_cr, lb_si], ignore_index=True)  # same order
    return features, labels_full


def _tiny_split(day_values):
    days = np.asarray(pd.DatetimeIndex(pd.to_datetime(day_values)).normalize()
                      .to_numpy(dtype="datetime64[ns]"))
    return day_axis_split(days, train_fraction=0.70, validation_fraction=0.15,
                          test_fraction=0.15)


def test_assembled_segments_au_cls_w():
    features, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    out = assemble_dataset(features, labels_full, split, config=_cfg())
    assert set(out["segment"].unique()) <= {"train", "val", "test", "excluded"}
    tr = (out["segment"] == "train").to_numpy()
    assert out.loc[tr, "au"].between(0.0, 1.0).all()
    assert (out.loc[~tr, "au"] == 0.0).all()
    assert (out.loc[~tr, "cls_w"] == 0.0).all()
    # balanced class weights on train: w = n/(K*n_c)
    y_tr = labels_full["y"].to_numpy()[tr]
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    m_pos = (out["segment"] == "train") & (out["y"] == 1)
    m_neg = (out["segment"] == "train") & (out["y"] == 0)
    if n_pos:
        assert np.allclose(out.loc[m_pos, "cls_w"].to_numpy(), len(y_tr) / (2 * n_pos))
    if n_neg:
        assert np.allclose(out.loc[m_neg, "cls_w"].to_numpy(), len(y_tr) / (2 * n_neg))
    st = segment_stats(out)
    assert sum(v["n"] for v in st.values()) == len(out)


def test_misaligned_features_labels_raises():
    features, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    bad = labels_full.copy()
    bad.loc[0, "contract_id"] = "XXX"
    with pytest.raises(ValueError, match="misaligned"):
        assemble_dataset(features, bad, split, config=_cfg())


def test_split_assert_expected():
    features, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    tr, va, te = split.masks(labels_full["day"], purge_days=7, embargo_days=5)
    expected = {"rows_train": int(tr.sum()), "rows_val": int(va.sum()),
                "rows_test": int(te.sum())}
    assemble_dataset(features, labels_full, split,
                     config=_cfg(), expected_split=expected)
    with pytest.raises(ValueError, match="split assert failed"):
        assemble_dataset(features, labels_full, split, config=_cfg(),
                         expected_split={**expected, "rows_train": expected["rows_train"] + 5})


def test_liquidity_gate_drops_short_history():
    features, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    out = assemble_dataset(features, labels_full, split, config=_cfg())
    kept, stats = apply_liquidity_gate(out, min_daily_days=30)
    assert "n_daily_closed" not in kept.columns
    assert stats["by_reason"]["insufficient_daily_days"] >= 0
    assert stats["n_kept"] + stats["n_dropped"] == stats["n_input"]
    assert "by_segment" in stats and "by_reason" in stats
    assert set(kept.columns) == set(DATASET_V2_SCHEMA)


def test_gate_zero_min_daily_keeps_all_minus_purged():
    features, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    out = assemble_dataset(features, labels_full, split, config=_cfg())
    kept, stats = apply_liquidity_gate(out, min_daily_days=0)
    n_excluded = int((out["segment"] == "excluded").sum())
    assert stats["n_dropped"] == n_excluded


def test_determinism():
    features1, _ = _build_two_contracts()
    features2, _ = _build_two_contracts()
    for secid in sorted(features1):
        assert_frame_equal(features1[secid], features2[secid])
    _, labels_full = _build_two_contracts()
    split = _tiny_split(pd.to_datetime(labels_full["day"]))
    a = assemble_dataset(features1, labels_full, split, config=_cfg())
    b = assemble_dataset(features2, labels_full, split, config=_cfg())
    assert_frame_equal(a, b)


def test_missing_label_day_raises():
    daily = make_daily(n_days=70, seed=2)
    labels = make_labels(daily, _label_days(70, 42, 48))
    extra = make_labels(daily, [pd.Timestamp(CAL_START) - pd.Timedelta(days=60)],
                        contract_id="SiZ6")
    labels = pd.concat([extra, labels], ignore_index=True)
    with pytest.raises(ValueError):
        build_features_for_contract(daily, labels, _front_slice(daily),
                                    _FAMILY_SI, None)


def test_front_switch_lag1_is_prev_day():
    daily = make_daily(n_days=70, seed=21)
    labels = make_labels(daily, _label_days(70, 45, 49))
    fs = _front_slice(daily)
    # force a switch strictly on the day before the second label day
    days = pd.DatetimeIndex(fs.index)
    second_day = pd.Timestamp(labels["day"].iloc[1])
    pos = int(np.searchsorted(days.to_numpy(dtype="datetime64[ns]"),
                              np.datetime64(second_day, "ns"), side="left")) - 1
    fs2 = fs.copy()
    fs2.iloc[pos, fs.columns.get_loc("front_switch")] = True
    feats = build_features_for_contract(daily, labels, fs2, _FAMILY_SI, None)
    assert feats["front_switch_lag1"].iloc[1] == 1.0  # switch at D-1 -> 1
    assert feats["front_switch_lag1"].iloc[0] == 0.0
