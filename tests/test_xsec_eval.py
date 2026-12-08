"""S0 judge tests: 5 mandatory judge tests + formula/regression guards.

Mandatory tests (PROMPT §S0 / src/nn_robot/data/xsec_eval.py):
  1. day-level IC == ``scipy.stats.spearmanr`` at 1e-12;
  2. day mask via numpy ``el & active[:, None]``, NOT ``df & series`` (the
     naive pandas form silently yields an all-False mask);
  3. monotonicity by-days != monotonicity by-all-observations;
  4. ``excluded``-windows flow into the book -> counted in turnover;
  5. P&L computed from ``close.pct_change().shift(-1)`` only, never from
     ``fwd_ret_*`` (which are censored on ``bad_event`` days).

Plus: lowturn formula, the judge never emits ``test`` keys, reproducibility of
the canonical baseline report (integration, skips if the frozen panel is not
present) and the anti-test verdict logic.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from nn_robot.data.xsec_eval import (ACCEPTANCE_LOWTURN, XsecJudgeConfig,
                                     anti_test, build_book, build_judge_frames,
                                     daily_ic, day_mask, decile_profile,
                                     diff_vs_baseline, evaluate_signal,
                                     judge_report, lowrange_signal,
                                     lowturn_signal, monotonicity_by_all_obs,
                                     monotonicity_by_days, next_return)

PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
BASELINE = "reports/xsec-s0-baseline.json"

# ---------------------------------------------------------------------------
# synthetic builders
# ---------------------------------------------------------------------------
def _make_panel(n_names: int = 46, n_days: int = 40, seed: int = 7,
                seg_split: tuple[int, int] = (25, 8)) -> pd.DataFrame:
    """Small full-schema panel (all columns the judge widens)."""
    rng = np.random.default_rng(seed)
    names = [f"S{i:02d}" for i in range(n_names)]
    days = pd.bdate_range("2021-01-04", periods=n_days)
    n_tr, n_va = seg_split
    rows = []
    for i_name, secid in enumerate(names):
        px = 100.0
        for i, d in enumerate(days):
            px *= 1 + rng.normal(0, 0.01)
            o = px * (1 + rng.normal(0, 0.003))
            h = max(o, px) * (1 + abs(rng.normal(0, 0.005)))
            l = min(o, px) * (1 - abs(rng.normal(0, 0.005)))
            c = px
            value = rng.uniform(60e6, 200e6)
            rows.append({
                "secid": secid, "day": d, "open": o, "high": h, "low": l,
                "close": c, "value": value, "volume": value / c,
                "numtrades": value / 30000.0, "waprice": c * (1 + rng.normal(0, 0.001)),
                "bad_event": False, "age_days": i + 1, "liquid20": True,
                "segment": ("train" if i < n_tr
                            else "val" if i < n_tr + n_va else "test"),
                "excluded": False,
            })
    return pd.DataFrame(rows).sort_values(["secid", "day"],
                                          kind="mergesort").reset_index(drop=True)


@pytest.fixture(scope="module")
def syn() -> dict:
    panel = _make_panel()
    return {"panel": panel,
            "config": XsecJudgeConfig(panel="<synthetic>", baseline_report="",
                                      train_end="2021-02-05")}


def _full_true(signal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All-eligible / all-active wide masks aligned to ``signal``."""
    el = pd.DataFrame(True, index=signal.index, columns=signal.columns)
    active = pd.Series(True, index=signal.index)
    return el, active


# ---------------------------------------------------------------------------
# 1. day-level IC == scipy.stats.spearmanr at 1e-12
# ---------------------------------------------------------------------------
def test_daily_ic_matches_scipy_per_day():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2022-01-03", periods=6)
    cols = [f"n{i:02d}" for i in range(46)]
    sig = pd.DataFrame(rng.normal(size=(6, 46)), index=days, columns=cols)
    ret = pd.DataFrame(rng.normal(size=(6, 46)), index=days, columns=cols)
    ret.iloc[-1, :] = np.nan          # simulate close.pct_change().shift(-1)
    el, active = _full_true(sig)
    mask = day_mask(el, active)
    ic = daily_ic(sig, ret, mask).dropna()
    assert len(ic) == len(days) - 1  # last day's r_next shift -> NaN
    for i, ts in enumerate(ic.index):
        s = sig.loc[ts].to_numpy(float)
        r = ret.loc[ts].to_numpy(float)
        fin = np.isfinite(s) & np.isfinite(r)
        expect, _ = spearmanr(s[fin], r[fin])
        assert np.isclose(float(ic.loc[ts]), float(expect), atol=1e-12, rtol=1e-12), ts


# ---------------------------------------------------------------------------
# 2. numpy day mask vs the df & series footgun
# ---------------------------------------------------------------------------
def test_day_mask_numpy_not_df_and_series():
    days = pd.bdate_range("2022-01-03", periods=5)
    cols = [f"n{i:02d}" for i in range(40)]
    el = pd.DataFrame(np.random.default_rng(1).random((5, 40)) > 0.3,
                      index=days, columns=cols)
    active = pd.Series([True, True, False, True, True], index=days)
    mask = day_mask(el, active)
    # numpy broadcast keeps the (day, secid) shape and is non-empty
    assert mask.shape == (5, 40)
    assert mask.sum() > 0
    assert not np.all(mask[2])  # inactive day fully zeroed
    # the naive pandas form silently yields an all-False mask (footgun)
    naive = el & active  # noqa: PD002 - must stay here to document the trap
    assert isinstance(naive, pd.DataFrame)
    assert not naive.any().any()


# ---------------------------------------------------------------------------
# 3. monotonicity by-days != by-all-observations
# ---------------------------------------------------------------------------
def test_monotonicity_by_days_differs_from_all_obs():
    # Three days: two with 10 names (fwd increasing with rank) and one with 400
    # names (fwd decreasing).  by-days equal-weights each day -> increasing
    # profile -> ~ +1; by-all is dominated by the 400-name day -> ~ -1.
    # Different aggregation -> different statistic (mandatory judge test 3).
    days = pd.bdate_range("2022-01-03", periods=3)
    cols0 = [f"a{i:02d}" for i in range(10)]
    cols1 = [f"b{i:02d}" for i in range(10)]
    cols2 = [f"c{i:03d}" for i in range(400)]
    rank0 = (np.arange(10) + 0.5) / 10.0
    rank2 = (np.arange(400) + 0.5) / 400.0
    sig = pd.DataFrame([
        np.r_[rank0, np.full(10, np.nan), np.full(400, np.nan)],
        np.r_[np.full(10, np.nan), rank0, np.full(400, np.nan)],
        np.r_[np.full(10, np.nan), np.full(10, np.nan), rank2],
    ], index=days, columns=cols0 + cols1 + cols2)
    ret = pd.DataFrame([
        np.r_[rank0, np.full(10, np.nan), np.full(400, np.nan)],
        np.r_[np.full(10, np.nan), rank0, np.full(400, np.nan)],
        np.r_[np.full(10, np.nan), np.full(10, np.nan), -rank2],
    ], index=days, columns=cols0 + cols1 + cols2)
    mask = np.ones((3, 420), dtype=bool)
    prof = decile_profile(sig, ret, mask, min_names=2)
    by_days = monotonicity_by_days(prof)
    by_all = monotonicity_by_all_obs(sig, ret, mask)
    assert by_days > 0.5           # increasing days outnumber the decreasing one
    assert by_all < -0.5           # 400-name day dominates the pooled profile
    assert abs(by_days - by_all) > 0.3


# ---------------------------------------------------------------------------
# 4. excluded-windows flow into the book -> counted in turnover
# ---------------------------------------------------------------------------
def test_excluded_flows_into_turnover():
    days = pd.bdate_range("2022-01-03", periods=4)
    cols = [f"n{i:02d}" for i in range(41)]
    # signal ranks the 41 names by simple linear pattern per day
    sig = pd.DataFrame(np.tile(np.linspace(0.0, 1.0, 41), (4, 1)),
                       index=days, columns=cols)
    liq = pd.DataFrame(True, index=days, columns=cols)
    exc = pd.DataFrame(False, index=days, columns=cols)
    exc.loc[days[1], "n40"] = True      # one name excluded exactly on day 1
    active = pd.Series(True, index=days)
    el = liq & ~exc
    book = build_book(sig, el, active, hold=1)
    el_noexc = liq.copy()                # contr; excluded NOT applied
    book_noexc = build_book(sig, el_noexc, active, hold=1)
    # the excluded name has zero weight on day 1 in the real book ...
    assert float(book.loc[days[1], "n40"]) == 0.0
    # ... but keeps a position when excluded is ignored
    assert float(book_noexc.loc[days[1], "n40"]) != 0.0
    # and the change of weight (drop) is counted in turnover
    turn_real = (book - book.shift(1)).abs().sum(axis=1)
    turn_ignored = (book_noexc - book_noexc.shift(1)).abs().sum(axis=1)
    assert turn_real.loc[days[1]] > turn_ignored.loc[days[1]]


# ---------------------------------------------------------------------------
# 5. P&L only from close.pct_change().shift(-1), never fwd_ret_*
# ---------------------------------------------------------------------------
def test_next_return_is_close_based():
    close = pd.DataFrame([[10.0, 11.0, 12.0], [12.0, 11.0, 13.0]],
                         index=pd.bdate_range("2022-01-03", periods=2),
                         columns=["a", "b", "c"])
    r = next_return(close)
    assert pd.isna(r.iloc[-1]).all()            # shift(-1) -> last day NaN
    assert round(float(r.iloc[0, 0]), 6) == round(12.0 / 10.0 - 1.0, 6)
    assert round(float(r.iloc[0, 1]), 6) == round(11.0 / 11.0 - 1.0, 6)


@pytest.mark.skipif(__import__("pathlib").Path(PANEL).exists() is False,
                    reason="frozen panel not present")
def test_pnl_independent_of_fwd_ret_columns():
    """Zeroing all fwd_ret_* columns changes nothing (judge never reads them)."""
    cfg = XsecJudgeConfig(panel=PANEL, baseline_report="")
    frames = build_judge_frames(PANEL, cfg)
    meta, results = judge_report(cfg, frames)
    # Build an identical copy of the panel with every fwd_ret_* nuked to NaN.
    import pandas as _pd
    df = _pd.read_parquet(PANEL)
    for c in [c for c in df.columns if c.startswith("fwd_ret")]:
        df[c] = float("nan")
    from pathlib import Path
    tmp = Path(".tmp") / "xsec-eval-no-fwdret.parquet"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tmp, index=False)
    frames2 = build_judge_frames(str(tmp), cfg)
    _, results2 = judge_report(cfg, frames2)
    for seg in ("train", "val"):
        for k in ("rank_ic", "net_sharpe_mo", "turnover_day", "gross_bps_day",
                  "net_mean_pct_mo"):
            assert results["lowturn"][seg][k] == results2["lowturn"][seg][k], (seg, k)
    tmp.unlink(missing_ok=True)
    # audit: the panel actually carries fwd_ret columns (they exist on disk)
    fwd_cols = [c for c in df.columns if c.startswith("fwd_ret")]
    assert len(fwd_cols) >= 1


# ---------------------------------------------------------------------------
# formula + structural guards
# ---------------------------------------------------------------------------
def test_lowturn_signal_is_neg_z20():
    rng = np.random.default_rng(9)
    vals = pd.DataFrame(rng.uniform(1e7, 1e8, size=(40, 5)),
                        columns=[f"n{i}" for i in range(5)])
    s = lowturn_signal(vals, window=20, min_periods=12)
    assert set(s.columns) == set(vals.columns)
    x = np.log(vals.where(vals > 0))
    mu = x.rolling(20, min_periods=12).mean()
    sd = x.rolling(20, min_periods=12).std(ddof=0)
    expect = -(x - mu) / sd.replace(0.0, np.nan)
    pd.testing.assert_frame_equal(s.dropna(), expect.dropna())


def test_lowrange_sign_and_flip(syn):
    """Anti-test signal is negative vol; judge verdict logic flags a flip."""
    from pathlib import Path
    tmp = Path(".tmp") / "xsec-eval-syn.parquet"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    syn["panel"].to_parquet(tmp, index=False)
    frames = build_judge_frames(str(tmp), syn["config"])
    tmp.unlink(missing_ok=True)
    lr = lowrange_signal(frames["high"], frames["low"])
    lt = lowturn_signal(frames["value"])
    results = {
        "lowturn": evaluate_signal(lt, frames["r_next"], frames["el"],
                                   frames["active"], frames["seg"],
                                   frames["months"], frames["mkt"], cost=0.0007,
                                   hold=5),
        "lowrange": evaluate_signal(lr, frames["r_next"], frames["el"],
                                    frames["active"], frames["seg"],
                                    frames["months"], frames["mkt"], cost=0.0007,
                                    hold=5),
    }
    # judge never emits a 'test' key
    assert set(results["lowturn"]) <= {"train", "val"}
    assert set(results["lowrange"]) <= {"train", "val"}
    at = anti_test(results)
    assert at["pass"] is False  # synthetic lowrange is not a market-down bet


def test_anti_test_verdict_logic():
    good = {"lowrange": {"train": {"monotonicity": -0.78, "pnl_bps_down": 14.3,
                                   "pnl_bps_up": -27.9}}}
    assert anti_test(good)["pass"] is True
    no_flip = {"lowrange": {"train": {"monotonicity": -0.78, "pnl_bps_down": -3.0,
                                      "pnl_bps_up": 2.0}}}
    assert anti_test(no_flip)["pass"] is False
    flat = {"lowrange": {"train": {"monotonicity": 0.1, "pnl_bps_down": 1.0,
                                   "pnl_bps_up": -1.0}}}
    assert anti_test(flat)["pass"] is False
    void = {"lowrange": {}}
    assert anti_test(void)["pass"] is False


# ---------------------------------------------------------------------------
# integration: reproduces the canonical baseline report within tolerance
# ---------------------------------------------------------------------------
@pytest.mark.skipif(__import__("pathlib").Path(PANEL).exists() is False,
                    reason="frozen panel not present")
@pytest.mark.skipif(__import__("pathlib").Path(BASELINE).exists() is False,
                    reason="baseline report not present")
def test_judge_reproduces_canonical_report():
    cfg = XsecJudgeConfig(panel=PANEL, baseline_report=BASELINE)
    baseline = json.loads(__import__("pathlib").Path(BASELINE).read_text(encoding="utf-8"))
    frames = build_judge_frames(PANEL, cfg)
    _, results = judge_report(cfg, frames)
    diffs, ok = diff_vs_baseline(results, baseline, cfg.tolerance)
    assert ok, diffs
    # the acceptance table itself is inside the tolerance
    for seg in ("train", "val"):
        for k, v in ACCEPTANCE_LOWTURN[seg].items():
            got = results["lowturn"][seg][k]
            assert np.isclose(got, v, atol=0.0005 if k in ("rank_ic",) else 0.05), (seg, k, got, v)
    # lowrange anti-test: market-down bet visible on the frozen panel
    st = results["lowrange"]["train"]
    assert st["monotonicity"] < -0.5
    assert st["pnl_bps_down"] > 0.0 > st["pnl_bps_up"]
    # test rows never enter: train+val keys only
    assert set(results["lowturn"]) == {"train", "val"}
