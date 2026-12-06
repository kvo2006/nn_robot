"""Unit tests for the W2 side selector (PLAN-20261206 SS2).

Pure functions only; WFCV tests run on CPU (device="cpu") so the test suite is
CI-safe (RULES 7.3). All RNG is seeded; determinism is asserted by re-running.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.side_selector import (
    DECISION_THRESHOLD,
    SIDE_ABSTAIN,
    SIDE_LONG,
    SIDE_PREDICTIONS_SCHEMA,
    SIDE_SHORT,
    SideSelectorConfig,
    accuracy_by_year,
    accuracy_ci_by_day,
    build_side_predictions,
    cuda_available_xgb,
    d_y_nonzero,
    longwin_target,
    maxcell_accuracy_null,
    null_accuracy_within_day,
    rule_decision,
    side_chosen_columns,
    side_correct,
    side_decision,
    wfcv_side,
    wfcv_summary,
)


def _pairs(n: int = 100, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        yl = int(rng.integers(0, 2))
        ys = 1 - yl if rng.random() < 0.7 else yl  # mostly exactly-one-wins
        frames.append({
            "contract_id": f"S{i % 5}H0",
            "day": f"2024-01-{1 + (i % 20):02d}",
            "y_long": yl, "y_short": ys,
            "r_long": 1.65 if yl else -1.0,
            "r_short": 1.65 if ys else -1.0,
        })
    df = pd.DataFrame(frames)
    df["d_y"] = df["y_long"] - df["y_short"]
    df["d_r"] = df["r_long"] - df["r_short"]
    df["asset"] = "AF"
    df["segment"] = np.where(df["day"] <= "2024-01-10", "train", "val")
    df["year"] = df["day"].str[:4]
    return df


def test_dy_helpers() -> None:
    p = _pairs()
    nz = d_y_nonzero(p)
    assert nz.dtype == bool
    assert set(np.unique(p["d_y"])) <= {-1.0, 0.0, 1.0}
    tgt = longwin_target(p)
    assert set(np.unique(tgt)) <= {0, 1}
    mask = nz
    assert np.array_equal(tgt[mask].astype(bool), p["d_y"][mask].to_numpy() == 1.0)


def test_side_decision_and_correct() -> None:
    p = _pairs()
    dec = side_decision(np.array([0.9, 0.5, 0.1]))
    assert dec.tolist() == [SIDE_LONG, SIDE_LONG, SIDE_SHORT]
    d = p["d_y"].to_numpy(dtype=float)
    nz = np.abs(d) > 0
    dd = side_decision(np.full(len(p), 0.9))
    corr = side_correct(dd[nz], d[nz])
    want = p["y_long"][nz].to_numpy() == 1.0
    assert corr.tolist() == want.tolist()
    # NaN p -> short (documented)
    assert side_decision([np.nan]).tolist() == [SIDE_SHORT]


def test_rule_decision() -> None:
    df = pd.DataFrame({
        "carry_rank": [0.9, 0.1, 0.5, 0.8, np.nan],
        "vol_adj_trend": [1.2, -0.7, 0.4, -0.2, 0.3],
    })
    dec = rule_decision(df)
    assert dec.tolist() == [SIDE_LONG, SIDE_SHORT, SIDE_ABSTAIN, SIDE_ABSTAIN, SIDE_ABSTAIN]


def test_accuracy_ci_by_day_deterministic() -> None:
    day = [f"2024-01-{1 + i // 4:02d}" for i in range(80)]
    correct = [i % 2 for i in range(80)]
    a = accuracy_ci_by_day(day, correct, n_boot=200, seed=99)
    b = accuracy_ci_by_day(day, correct, n_boot=200, seed=99)
    assert a == b
    assert a["accuracy"] == pytest.approx(0.5)
    assert a["ci_lb"] <= a["accuracy"] <= a["ci_ub"]
    assert a["n_days"] == 20


def test_null_within_day_zero_signal_does_not_reject() -> None:
    rng = np.random.default_rng(3)
    n = 200
    day = np.array([f"2024-01-{1 + i // 10:02d}" for i in range(n)])
    d_y = rng.choice([-1.0, 1.0], size=n)          # random winning side
    dec = rng.integers(0, 2, size=n) * 2 - 1       # random decisions
    res = null_accuracy_within_day(day, dec, d_y, dy_mask=np.ones(n, bool),
                                   n_perm=50, seed=5)
    assert 0.4 <= res["observed"] <= 0.6
    assert 0.4 <= res["null_mean"] <= 0.6
    assert res["p"] > 0.01  # weak evidence against the null (not rejected)


def test_null_within_day_oracle_rejects() -> None:
    n = 400
    day = np.array([f"2024-01-{1 + i // 10:02d}" for i in range(n)])
    # use only valid dates (Jan has 31 days)
    day = np.array([f"2023-12-{1 + (i // 10) % 31:02d}" for i in range(n)])
    d_y = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)   # known pattern per pair
    dec = d_y.astype(np.int64)                          # perfect decisions (long when +1)


    res = null_accuracy_within_day(day, dec, d_y,
                                   dy_mask=np.ones(n, bool), n_perm=50, seed=11)
    assert res["observed"] == pytest.approx(1.0)
    assert res["null_mean"] == pytest.approx(0.5, abs=0.1)
    assert res["p"] <= 0.05


def test_accuracy_by_year_table() -> None:
    p = _pairs()
    p["year"] = np.where(np.arange(len(p)) % 2 == 0, "2023", "2024")
    d = p["d_y"].to_numpy(dtype=float)
    pcal = np.where(d == 1.0, 0.99, np.where(d == -1.0, 0.01, 0.5))
    tab = accuracy_by_year(p, pcal, feature_denom="oof")
    assert list(tab.columns) == ["year", "n", "base", "accuracy", "over_floor",
                                 "p_origin", "adequate_n"]
    assert set(tab["p_origin"]) == {"oof"}
    assert tab["accuracy"].between(0.0, 1.0).all()


def test_build_side_predictions_schema_and_pick() -> None:
    p = _pairs(50)
    p["t1_ts_long"] = pd.to_datetime(p["day"]) + pd.Timedelta(days=3)
    p["t1_ts_long"] = pd.to_datetime(p["t1_ts_long"], utc=True)
    p["t1_ts_short"] = pd.to_datetime(p["day"]) + pd.Timedelta(days=4)
    p["t1_ts_short"] = pd.to_datetime(p["t1_ts_short"], utc=True)
    p["c_R"] = 0.05
    p["c_R_cash"] = 0.03
    n = len(p)
    p_raw = np.full(n, 0.9)                      # always long
    p_cal = np.full(n, 0.8)
    out = build_side_predictions(p, p_raw=p_raw, p_calibrated=p_cal)
    assert list(out.columns) == SIDE_PREDICTIONS_SCHEMA
    assert len(out) == n
    assert (out["side"] == SIDE_LONG).all()
    assert out["p_calibrated"].to_numpy().max() == pytest.approx(0.8)
    assert out["p_calibrated"].to_numpy().min() == pytest.approx(0.8)
    assert np.array_equal(out["r_multiple"].to_numpy(), p["r_long"].to_numpy())
    assert np.array_equal(out["y"].to_numpy(), p["y_long"].to_numpy())
    assert out["day"].dtype == np.dtype("datetime64[ns]")
    assert out["day"].isna().sum() == 0
    assert out["t1_ts"].dtype == np.dtype("datetime64[ns]")
    assert (pd.to_datetime(out["t1_ts"]).dt.tz is None) or not any(
        pd.Series(out["t1_ts"]).dt.tz.notna())
    # mirror case: always short -> short params
    p2 = p.copy()
    out2 = build_side_predictions(p2, p_raw=np.full(n, 0.1), p_calibrated=np.full(n, 0.2))
    assert (out2["side"] == SIDE_SHORT).all()
    assert np.array_equal(out2["r_multiple"].to_numpy(), p["r_short"].to_numpy())


def test_build_side_predictions_regression_day_ns_scale() -> None:
    """String ``day`` input must still emit ns-days (judge ``_union_day_rank``
    contract: both ``day`` and ``t1_ts`` axes on the nanosecond int64 scale;
    a ``datetime64[us]`` day would put them on incomparable scales)."""
    p = _pairs(30)
    p["t1_ts_long"] = (pd.to_datetime(p["day"]) + pd.Timedelta(days=3))
    p["t1_ts_long"] = pd.to_datetime(p["t1_ts_long"], utc=True)
    p["t1_ts_short"] = (pd.to_datetime(p["day"]) + pd.Timedelta(days=4))
    p["t1_ts_short"] = pd.to_datetime(p["t1_ts_short"], utc=True)
    p["c_R"] = 0.05
    p["c_R_cash"] = 0.03
    n = len(p)
    out = build_side_predictions(p, p_raw=np.full(n, 0.9),
                                 p_calibrated=np.full(n, 0.8))
    assert out["day"].dtype == np.dtype("datetime64[ns]")
    assert out["t1_ts"].dtype == np.dtype("datetime64[ns]")
    day_ns = out["day"].to_numpy().astype("int64")
    t1_ns = out["t1_ts"].to_numpy().astype("int64")
    # both axes must sit on the ~1.7e18 (nanosecond) scale, not 1.7e15 (us)
    assert (day_ns > 1e18).all() and (t1_ns > 1e18).all()
    assert float(t1_ns.max()) > float(day_ns.max())  # exits after entries


def test_side_chosen_columns_guard() -> None:
    p = _pairs(10)
    with pytest.raises(ValueError):
        side_chosen_columns(p, [0, SIDE_LONG] * 5)  # abstain not allowed here


def _wfcv_dataset(n_days: int = 200, n_per_day: int = 8, seed: int = 21) -> pd.DataFrame:
    """Synthetic side frame with a binary oracle feature + t1_day + day axis."""
    rng = np.random.default_rng(seed)
    rows = []
    day0 = pd.Timestamp("2023-01-02")
    days = pd.bdate_range(day0, periods=n_days)
    for day in days:
        for k in range(n_per_day):
            z = rng.normal()
            # oracle: feature sign == winning side, with clean margin
            win_long = z > 0.0
            rows.append({
                "contract_id": f"F{k}H0",
                "day": day.strftime("%Y-%m-%d"),
                "t1_day": (day + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                "feat": float(z) * 5.0 + 1.0,
                "d_y": 1.0 if win_long else -1.0,
                "y_long": 1 if win_long else 0,
                "y_short": 0 if win_long else 1,
                "r_long": 1.65 if win_long else -1.0,
                "r_short": -1.0 if win_long else 1.65,
                "asset": "AF",
                "segment": "train",
                "year": str(day.year),
            })
    df = pd.DataFrame(rows)
    return df


def test_wfcv_side_oracle_reaches_high_accuracy() -> None:
    cfg = SideSelectorConfig(device="cpu", folds=3, purge_trading_days=10,
                             embargo_trading_days=2, min_train_fraction=0.15,
                             n_estimators=120, max_depth=3, seed=20261206)
    ds = _wfcv_dataset(n_days=180, n_per_day=8)
    res = wfcv_side(ds, cfg, feature_columns=["feat"])
    used = [r for r in res["folds"] if r.get("used")]
    assert len(used) >= 1
    assert all(r["accuracy"] > 0.9 for r in used)
    summ = wfcv_summary(res["folds"], cfg)
    assert summ["n_pass"] == len(used)


def test_wfcv_side_deterministic() -> None:
    cfg = SideSelectorConfig(device="cpu", folds=3, purge_trading_days=10,
                             embargo_trading_days=2, min_train_fraction=0.15,
                             n_estimators=120, max_depth=3, seed=42)
    ds = _wfcv_dataset(n_days=150, n_per_day=6, seed=5)
    a = wfcv_side(ds, cfg, ["feat"])
    b = wfcv_side(ds, cfg, ["feat"])
    x = np.nan_to_num(a["oof_p"])
    y = np.nan_to_num(b["oof_p"])
    np.testing.assert_array_equal(x, y)


def test_decision_threshold_constant() -> None:
    assert DECISION_THRESHOLD == 0.5


def test_maxcell_null_oracle_rejects() -> None:
    n_days = 40
    per = 10
    n = n_days * per
    day = np.array([f"2024-01-{1 + (i // per) % 28:02d}" for i in range(n)])
    asset = np.array([f"A{i % 4}" for i in range(n)])
    # asset A0: perfectly predictable winning side; others random
    d_y = np.where((asset == "A0") & (np.arange(n) % 2 == 0), 1.0,
                   np.where((asset != "A0") & (np.random.default_rng(2).random(n) < 0.5), 1.0, -1.0))
    dec = d_y.astype(np.int64)
    res = maxcell_accuracy_null(day, asset, dec, d_y,
                                dy_mask=np.ones(n, bool), n_perm=99, seed=13)
    assert res["observed"] == pytest.approx(1.0)
    assert res["max_cell"] == "A0"
    assert res["p"] <= 0.05


def test_maxcell_null_no_signal_does_not_reject() -> None:
    n_days = 40
    per = 10
    n = n_days * per
    day = np.array([f"2024-01-{1 + (i // per) % 28:02d}" for i in range(n)])
    asset = np.array([f"A{i % 4}" for i in range(n)])
    rng = np.random.default_rng(7)
    d_y = rng.choice([-1.0, 1.0], size=n)
    dec = rng.choice([-1, 1], size=n)
    res = maxcell_accuracy_null(day, asset, dec, d_y,
                                dy_mask=np.ones(n, bool), n_perm=399, seed=13)
    assert 0.35 <= res["observed"] <= 0.65
    assert res["null_mean"] <= 0.7
    assert res["p"] > 0.05


def test_null_within_day_rejects_nat() -> None:
    with pytest.raises(ValueError):
        null_accuracy_within_day(["not-a-date", "2024-01-02"], [1, -1], [1.0, -1.0],
                                 dy_mask=np.ones(2, bool), n_perm=10, seed=1)


def _reset_gpu_probe_cache() -> None:
    """Drop the cached toy-fit probe result so a fail-closed test actually
    exercises the probe body instead of a stale in-session GPU ``True``."""
    import nn_robot.models.gbdt_v2 as gbdt_v2

    gbdt_v2._cuda_cache = None


def test_cuda_available_xgb_fail_closed_when_device_count_missing(monkeypatch) -> None:
    """RULES 6: no silent CPU fallback. The shared gbdt_v2 toy-fit probe is
    fail-closed: when xgboost cannot GPU-fit (device_count absent, no
    XGBClassifier, ...) it returns False, so the caller FAILS FAST on the
    device='cuda' fit instead of silently running on CPU (A2 LOW-1)."""

    class FakeXgbNoDeviceCount:
        DEVICE_CUDA = 0  # attribute present, fit machinery absent

    _reset_gpu_probe_cache()
    monkeypatch.setitem(__import__("sys").modules, "xgboost", FakeXgbNoDeviceCount)
    assert cuda_available_xgb() is False
    _reset_gpu_probe_cache()  # restore: later real call re-probes the GPU


def test_cuda_available_xgb_fail_closed_on_error(monkeypatch) -> None:
    class FakeXgbError:
        DEVICE_CUDA = 0

        @staticmethod
        def device_count(*args, **kwargs):
            raise RuntimeError("device_count unavailable")

    _reset_gpu_probe_cache()
    monkeypatch.setitem(__import__("sys").modules, "xgboost", FakeXgbError)
    assert cuda_available_xgb() is False
    _reset_gpu_probe_cache()
