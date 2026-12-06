"""Unit tests for ``src/nn_robot/models/meta_portfolio_v1.py`` (W6 harness core).

Pure functions only, CPU, deterministic, hermetic (RULES 7.3). Coverage of the
pre-registered gate math (T-20261206-06, SpecAudit M1–M3):

* M1 — tier-2 EV target is ``7.5/N_realized`` (code value 7.5, NOT 0.75);
* M2 — tier-2 is evaluated at the REALIZED rate (judge rate), the nominal N is
  only the cap;
* M3 — tier-1 ``n >= 100`` is a HARD bit: EV high + CI excluding 0 still FAIL
  below the floor (power caveat reported);
* MED-1 bridge — ``w6_judge_frame`` keeps EV̂ (unbounded) in ``p_raw`` and the
  calibrated meta probability in ``p_calibrated`` with ``day``/``t1_ts`` as
  tz-naive ``datetime64[ns]`` (single choke point);
* MED-2 — the no-meta arm is the SAME ``p_raw >= q_train`` funnel ranked by the
  frozen primary directly (no calibration/conformal layers);
* MED-3 — selection asymmetry (n/base_rate) reported per segment;
* determinism of selection / random-null / WFCV gate.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.meta_portfolio_v1 import (
    ECON_JSON_B_NET,
    MetaConfig,
    MetaGateConfig,
    MetaInnerConfig,
    apply_group_calibration,
    cluster_liquidity_quartiles,
    compute_ev,
    conformal_confident_win,
    conformal_quantile,
    conformal_set_counts,
    ev_statistics_from_train,
    fit_isotonics_by_group,
    gate_controls,
    meta_and_primary_wfcv,
    null_p_metric,
    portfolio_table,
    primary_select_threshold,
    quartile_of,
    random_null_ev,
    selected_masks,
    selection_asymmetry,
    tier1_checks,
    tier2_checks,
    tier2_ev_target,
    tier2_hit_target,
    w6_judge_frame,
    wfcv_meta_vs_primary_gate,
)
from nn_robot.models.sig_v1 import SigWfConfig, SigXgbConfig

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# M1 / M2 tier-2 math
# ---------------------------------------------------------------------------


def test_tier2_ev_target_m1_is_7_5_over_n():
    # 7.5 over the realized N, not 0.75 (SpecAudit M1 shows 0.75 is a
    # 10x error that would have made N=20 pass at EV 0.0375 instead of 0.375)
    assert tier2_ev_target(8, 7.5) == pytest.approx(0.9375)
    assert tier2_ev_target(13, 7.5) == pytest.approx(7.5 / 13)
    assert tier2_ev_target(20, 7.5) == pytest.approx(0.375)
    assert tier2_ev_target(30, 7.5) == pytest.approx(0.25)
    assert MetaGateConfig().tier2_ev_numerator == 7.5


def test_tier2_hit_target_formula():
    # hit >= (1 + 7.5/N)/(1 + b_net) — exact arithmetic at b_net=1.585:
    # 20 -> 1.375/2.585 = 0.531915, 30 -> 1.25/2.585 = 0.483559
    assert tier2_hit_target(20, 1.585, 7.5) == pytest.approx(
        (1 + 0.375) / (1 + 1.585), rel=1e-12)
    assert tier2_hit_target(20, 1.585, 7.5) == pytest.approx(0.5319, abs=1e-3)
    assert tier2_hit_target(30, 1.585, 7.5) == pytest.approx(0.4836, abs=1e-3)


def test_tier2_checks_uses_realized_rate_m2():
    gate = MetaGateConfig()
    # EV meets 7.5/20 but the realized rate is 10 -> target is 0.75 -> FAIL
    fails = tier2_checks({"ev_net": 0.50, "precision": 0.60, "n_nominal": 20},
                         n_realized=10.0, gate=gate)
    assert fails["pass"] is False
    assert fails["N_nominal"] == 20 and fails["N_realized"] == 10.0
    assert fails["ev_target"] == pytest.approx(0.75)
    # at the realized N=20 the same EV passes both bits
    passes = tier2_checks({"ev_net": 0.50, "precision": 0.60, "n_nominal": 20},
                          n_realized=20.0, gate=gate)
    assert passes["pass"] is True
    # M2: nominal N alone must never gate — a low realized rate is disciplined
    assert passes["N_nominal"] == 20 and passes["N_realized"] == 20.0


# ---------------------------------------------------------------------------
# M3 tier-1 hard n
# ---------------------------------------------------------------------------


def test_tier1_m3_hard_n_floor():
    gate = MetaGateConfig()
    ok = tier1_checks({
        "ev_net": 0.25, "ev_ci_95": [0.02, 3.0],   # excludes 0
        "monthly_dd_p5_pct": -1.5, "n": 100,
    }, gate)
    assert ok["pass"] is True and ok["n_ge_100"] is True

    low = tier1_checks({
        "ev_net": 0.25, "ev_ci_95": [0.02, 3.0],
        "monthly_dd_p5_pct": -1.5, "n": 99,
    }, gate)
    assert low["pass"] is False          # HARD: 99 < 100
    assert low["power_caveat"] is True
    assert low["ev_ge_0_10"] is True and low["ev_ci_excl_0"] is True
    assert low["dd_p5_ge_minus3"] is True


def test_tier1_gates_are_conjunctive():
    gate = MetaGateConfig()
    no_ci = tier1_checks({
        "ev_net": 0.25, "ev_ci_95": [-1.0, 1.0],   # covers 0
        "monthly_dd_p5_pct": -1.5, "n": 120,
    }, gate)
    assert no_ci["pass"] is False
    bad_dd = tier1_checks({
        "ev_net": 0.25, "ev_ci_95": [0.02, 3.0],
        "monthly_dd_p5_pct": -4.0, "n": 120,
    }, gate)
    assert bad_dd["pass"] is False


# ---------------------------------------------------------------------------
# Selection (MED-3) / thresholds
# ---------------------------------------------------------------------------


def _frame(n_days=12, n_clusters=4, rows_per_day=3):
    days = list(pd.bdate_range("2024-01-01", periods=n_days))
    rows = []
    for i, d in enumerate(days):
        for j in range(rows_per_day):
            cluster = f"C{j % n_clusters}"
            rows.append({
                "contract_id": f"{cluster}{d:%Y%m%d}",
                "day": pd.Timestamp(d),
                "segment": "train" if i < n_days * 2 // 3 else "val",
                "y": int((i + j) % 3 == 0),
                "p_raw": float(np.sin(i * 2 + j) * 0.5 + 0.5),
                "c_R": 0.04 + 0.01 * (j % n_clusters),
                "c_R_cash": 0.02 + 0.005 * (j % n_clusters),
                "r_multiple": 1.65 if (i + j) % 3 == 0 else -1.0,
                "cluster": cluster,
                "t1_ts": pd.Timestamp(d) + pd.tseries.offsets.BDay(5),
                "f_0": float(i), "f_1": float(j),
            })
    return pd.DataFrame(rows)


def test_primary_select_threshold_targets_rate():
    fr = _frame(12, 4, 3)  # 36 rows, train = 8 days (2/3 of 12)
    train = fr[fr["segment"] == "train"]
    n_train_days = int(pd.DatetimeIndex(
        pd.to_datetime(train["day"], errors="coerce")).nunique())
    q = primary_select_threshold(train["p_raw"].to_numpy(float),
                                 n_train_days, rate=15.0)
    sel_n = int((train["p_raw"].to_numpy(float) >= q).sum())
    expected = max(1, int(15.0 * n_train_days / 21.0))
    # target = floor(15*8/21) = 5; q is the 5th-largest p_raw, so p >= q picks
    # the 5th-largest plus any ties — never less than the target
    assert expected == 5
    assert sel_n >= expected
    order = np.sort(train["p_raw"].to_numpy(float))[::-1]
    assert q == pytest.approx(order[expected - 1])


def test_selection_asymmetry_med3_fields():
    fr = _frame()
    p = fr["p_raw"].to_numpy(float)
    train_days = int(pd.DatetimeIndex(
        pd.to_datetime(fr[fr.segment == "train"]["day"])).nunique())
    q = primary_select_threshold(p[fr.segment == "train"], train_days, 15.0)
    asym = selection_asymmetry(fr, p, q)
    for seg in ("train", "val"):
        assert {"n_selected", "n_total", "base_rate_selected",
                "base_rate_all"} <= set(asym[seg])
    # masks partition correctly
    m = selected_masks(fr, p, q)
    assert (m["train"] | m["val"]).sum() == (p >= q).sum()


# ---------------------------------------------------------------------------
# MED-1 bridge: w6_judge_frame choke point
# ---------------------------------------------------------------------------


def test_w6_judge_frame_ns_day_and_even_unbounded_p_raw():
    fr = _frame(6, 3, 2)
    fr["day"] = pd.to_datetime(fr["day"]).dt.tz_localize("UTC")
    fr["t1_ts"] = pd.to_datetime(fr["t1_ts"]).dt.tz_localize("UTC")
    ev = np.linspace(-0.5, 1.0, len(fr))      # EV̂ unbounded (negative ok)
    cal = np.linspace(0.2, 0.9, len(fr))      # calibrated in [0,1]
    out = w6_judge_frame(fr, ev, cal)
    assert out["day"].dtype == np.dtype("datetime64[ns]")
    assert out["t1_ts"].dtype == np.dtype("datetime64[ns]")
    assert float(out["p_raw"].min()) < 0.0    # unbounded EV̂ permitted in p_raw
    assert out["p_calibrated"].between(0.0, 1.0).all()
    assert list(out.columns) == ["contract_id", "day", "segment",
                                 "p_calibrated", "p_raw", "y", "r_multiple",
                                 "c_R", "cluster", "t1_ts", "c_R_cash"]


def test_w6_judge_frame_rejects_out_of_range_calibrated():
    fr = _frame(3, 2, 2)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        w6_judge_frame(fr, np.ones(len(fr)), np.ones(len(fr)) + 0.1)
    with pytest.raises(ValueError, match="finite"):
        w6_judge_frame(fr, np.array([np.nan] * len(fr)), np.ones(len(fr)) * 0.5)


def test_w6_judge_frame_med2_no_meta_funnel_is_plain_primary():
    """MED-2: the no-meta arm feeds the SAME selected rows ranked by the frozen
    primary p_raw directly — the constructor must store p_raw/p_calibrated
    unchanged (no calibration/conformal layer in between)."""
    fr = _frame(6, 3, 2)
    primary = fr["p_raw"].to_numpy(dtype=float)
    out = w6_judge_frame(fr, primary, primary)
    assert np.array_equal(out["p_raw"].to_numpy(dtype=float), primary)
    assert np.array_equal(out["p_calibrated"].to_numpy(dtype=float), primary)


# ---------------------------------------------------------------------------
# EV statistics / compute_ev
# ---------------------------------------------------------------------------


def test_ev_statistics_and_compute_ev_formula():
    fr = _frame()
    e = ev_statistics_from_train(fr.drop(columns=["p_raw"]))
    y = fr["y"].to_numpy(int)
    r = fr["r_multiple"].to_numpy(float)
    assert e["e_win"] == pytest.approx(r[y == 1].mean())
    assert e["e_loss"] == pytest.approx(r[y == 0].mean())
    c = np.full(len(fr), 0.05)
    p = np.linspace(0.2, 0.8, len(fr))
    ev = compute_ev(p, c, e["e_win"], e["e_loss"])
    manual = p * e["e_win"] - (1 - p) * abs(e["e_loss"]) - c
    assert np.allclose(ev, manual)


# ---------------------------------------------------------------------------
# Conformal + isotonic (deterministic, split-conformal α=0.10)
# ---------------------------------------------------------------------------


def test_conformal_quantile_and_confident_win():
    rng = np.random.default_rng(20261206)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0.0, 1.0, 200)
    qhat, info = conformal_quantile(p, y, alpha=0.10, split_frac=0.5)
    assert info["alpha"] == 0.10 and info["n_total"] == 200
    assert 0.0 <= qhat <= 1.0
    win = conformal_confident_win(p, qhat)
    assert win.dtype == bool and int(win.sum()) <= 200
    sets = conformal_set_counts(p, qhat)
    assert sets["n_total"] == 200
    assert (sets["n_confident_win"] + sets["n_confident_loss"]
            + sets["n_empty"] + sets["n_ambiguous"]) == 200


def test_isotonic_group_fallback_to_pooled():
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.integers(0, 2, 40), np.zeros(10, dtype=int)])  # g1 no pos
    p = np.concatenate([rng.uniform(0.2, 0.9, 40), rng.uniform(0.1, 0.4, 10)])
    groups = np.concatenate([np.zeros(40, dtype=int), np.ones(10, dtype=int)])
    cals, info = fit_isotonics_by_group(y, p, groups, 2)
    assert info[0]["method"] == "isotonic" and info[1]["method"] == "pooled_fallback"
    out = apply_group_calibration(p, groups, cals)
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0


# ---------------------------------------------------------------------------
# WFCV + gate
# ---------------------------------------------------------------------------


def test_wfcv_meta_vs_primary_gate_counts_used_folds():
    fr = _frame(30, 4, 3)          # 90 rows, 20 train days
    fr["segment"] = "train"        # WFCV operates on train rows only
    fr["t1_day"] = fr["t1_ts"].dt.strftime("%Y-%m-%d")
    xgb = SigXgbConfig(device="cpu", n_estimators=10, max_depth=2, max_bin=16)
    wf = SigWfConfig(folds=5, purge_trading_days=2, embargo_trading_days=1,
                     min_train_fraction=0.05, require_used_folds=3)
    prim = fr["p_raw"].to_numpy(float)
    res = meta_and_primary_wfcv(fr, ["f_0", "f_1"], prim, xgb, wf)
    assert res["n_used"] >= 3
    oof = res["oof_p"]
    assert np.isfinite(oof[np.isfinite(oof)]).all()
    gate = wfcv_meta_vs_primary_gate(res["folds"], MetaGateConfig(
        wfcv_n_used_min=3, wfcv_n_pass_min=1))
    assert gate["ok"] in (True, False)
    assert gate["n_used"] == res["n_used"]
    assert len(gate["folds"]) == wf.folds


# ---------------------------------------------------------------------------
# Random null + null_p (25 fixed seeds, deterministic)
# ---------------------------------------------------------------------------


def test_random_null_ev_deterministic():
    fr = _frame(20, 4, 3)
    fr = fr[fr["segment"] == "val"]
    cands = w6_judge_frame(fr, fr["p_raw"].to_numpy(float),
                           fr["p_raw"].to_numpy(float))
    seeds = (2026120601, 2026120602, 2026120603)
    a = random_null_ev(cands, n_pick=6, seeds=seeds)
    b = random_null_ev(cands, n_pick=6, seeds=seeds)
    assert a["n_seeds"] == 3 and a["evs"] == b["evs"]
    np_ = null_p_metric(0.5, a["evs"])
    assert 1e-9 < np_["p"] <= 1.0
    assert np_["K"] == 3


# ---------------------------------------------------------------------------
# gate_controls aggregate
# ---------------------------------------------------------------------------


def test_gate_controls_pass_is_wfcv_and_null():
    wfcv_ok = {"n_used": 6, "n_pass": 4, "n_used_min": 6, "n_pass_min": 4,
               "ok": True}
    gate = MetaGateConfig()
    ok = gate_controls({"1": {"null_p": 0.02, "pass": True, "stress_x1_5_ok": True}},
                       wfcv_ok, gate)
    assert ok["pass"] is True and ok["controls_ok"] is True
    bad_null = gate_controls({"1": {"null_p": 0.3, "pass": True, "stress_x1_5_ok": True}},
                             wfcv_ok, gate)
    assert bad_null["pass"] is False
    no_stress = gate_controls({"1": {"null_p": 0.02, "pass": False,
                                     "stress_x1_5_ok": False}},
                              wfcv_ok, gate)
    assert no_stress["pass"] is False
    assert any("stress x1.5" in r for r in no_stress["reasons"])


# ---------------------------------------------------------------------------
# portfolio_table on a tiny synthetic frame with the REAL judge module
# ---------------------------------------------------------------------------


def _load_judge_module():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_for_meta_test", ROOT / "scripts" / "eval_harness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_portfolio_table_structure_and_determinism():
    eh = _load_judge_module()
    fr = _frame(24, 4, 3)          # 72 rows, 16 train / 8 val days
    fr["day"] = pd.to_datetime(fr["day"])
    fr["t1_ts"] = pd.to_datetime(fr["t1_ts"])
    val = fr[fr["segment"] == "val"].reset_index(drop=True)
    base_ev = np.zeros(len(val))
    val_full = w6_judge_frame(val, base_ev, np.full(len(val), 0.5))
    # meta candidates & no-meta over a subset (the "selected population")
    chosen = val.index[::2].to_numpy()
    sel = val.iloc[chosen].reset_index(drop=True)
    ev = np.linspace(-0.2, 0.9, len(sel))
    cal = np.linspace(0.3, 0.95, len(sel))
    meta_val = w6_judge_frame(sel, ev, cal)
    no_meta = w6_judge_frame(sel, sel["p_raw"].to_numpy(float),
                             sel["p_raw"].to_numpy(float))
    cands = meta_val[meta_val["c_R"] <= 0.10].reset_index(drop=True)
    gate = MetaGateConfig()
    inner = MetaInnerConfig(ns=(8, 13), random_seeds=(2026120601, 2026120602))

    def run():
        return portfolio_table(
            eh, val_full, meta_val, no_meta, cands,
            ns=(8, 13), max_positions=3, cost_r_max=0.10, holding=7,
            holding_ts_col="t1_ts", gate=gate, inner=inner,
            base=float(val_full["y"].mean()))

    base = float(val_full["y"].mean())
    t1 = run()
    t2 = run()
    for N in ("8", "13"):
        assert N in t1
        row = t1[N]
        for key in ("meta", "no_meta", "tier1", "tier2", "stress",
                    "null_p", "L_meta", "L_no_meta", "pass"):
            assert key in row
        assert set(row["stress"]) == {"x1.5", "x2"}
        assert row["tier1"]["n_min"] == 100
    assert t1["8"]["meta"]["rate_per_month"] == t2["8"]["meta"]["rate_per_month"]  # determinism
    assert t1 == t2


# ---------------------------------------------------------------------------
# Config defaults pinning
# ---------------------------------------------------------------------------


def test_meta_config_defaults():
    cfg = MetaConfig()
    assert cfg.val_end == "2025-09-26"
    assert cfg.xgb.device == "cuda"
    assert cfg.meta.q_train_rate == 15.0
    assert cfg.meta.conformal_alpha == 0.10
    assert cfg.meta.n_cluster_quartiles == 4
    assert cfg.meta.ns == (8, 13, 20, 30)
    assert cfg.meta.capacity_slots == (3, 4, 6)
    assert len(cfg.meta.random_seeds) == 25
    assert cfg.gate.tier2_ev_numerator == 7.5  # M1
    assert cfg.gate.n_min == 100               # M3
    assert cfg.gate.tier2_b_net == 1.585
    assert ECON_JSON_B_NET == pytest.approx(1.569043)
    # W6 has no shuffled-SG nulls: empty by design
    assert cfg.null_seeds == ()
