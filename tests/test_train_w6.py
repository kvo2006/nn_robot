"""Synthetic tests for ``scripts/train_w6.py`` (W6 harness, T-20261206-06).

CPU / deterministic / hermetic (RULES 7.3): the synthetic fixture reuses the W5
universe (shared schema) plus a deterministic primary score with real train/val
signal; the harness gate math and report structure are checked, determinism is
asserted by re-running, and ``--smoke`` must be side-effect free (no ledger, no
artifacts). Config pinning re-asserts the pre-registered contract on disk
(M1 ``7.5/N``, M3 ``n_min=100``, frozen primary paths exist). Non-smoke paths
(canonical CLI judge, ledger row, capacity) are NOT exercised here — they need
the frozen primary + GPU and run in the canonical execution.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nn_robot.models.meta_portfolio_v1 import MetaConfig
from nn_robot.models.sig_v1 import SG_FEATURE_COLUMNS, SG_NA_FLAG

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_w6.py"
LEDGER_PATH = ROOT / "reports" / "lift-ledger.json"
PRED_ROOT = ROOT / "data" / "processed" / "w6_predictions"

W6_JUDGE_COLUMNS = ["contract_id", "day", "segment", "p_calibrated", "p_raw",
                    "y", "r_multiple", "c_R", "cluster", "t1_ts", "c_R_cash"]

_tw6 = None


def tw6():
    global _tw6
    if _tw6 is None:
        spec = importlib.util.spec_from_file_location("train_w6_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _tw6 = mod
    return _tw6


def _smoke_cfg() -> MetaConfig:
    """Same overrides ``main --smoke`` applies (kept in sync by construction)."""
    cfg = MetaConfig()
    return cfg.model_copy(update={
        "xgb": cfg.xgb.model_copy(update={"device": "cpu", "n_estimators": 30}),
        "walk_forward": cfg.walk_forward.model_copy(update={
            "folds": 3, "purge_trading_days": 2, "embargo_trading_days": 1,
            "min_train_fraction": 0.01, "require_used_folds": 2}),
        "gate": cfg.gate.model_copy(update={
            "wfcv_n_used_min": 2, "wfcv_n_pass_min": 1}),
        "meta": cfg.meta.model_copy(update={
            "ns": (8, 13), "capacity_slots": (), "q_train_rate": 60.0}),
    })


# ---------------------------------------------------------------------------
# Script / config pinning
# ---------------------------------------------------------------------------


def test_script_loads():
    mod = tw6()
    for name in ("main", "run_meta", "smoke_frame", "load_primary",
                 "measure_capacity", "run_judge_cli", "assert_cli_matches"):
        assert callable(getattr(mod, name))


def test_config_pinned_from_yaml():
    raw = yaml.safe_load((ROOT / "configs" / "train_w6.yaml").read_text(
        encoding="utf-8"))["train_w6"]
    cfg = MetaConfig.model_validate(raw)
    assert cfg.val_end == "2025-09-26"
    # meta XGB: GPU deterministic_histogram (fail-fast CPU without --smoke)
    assert cfg.xgb.device == "cuda"
    assert cfg.xgb.deterministic_histogram is True
    # purged WFCV
    assert cfg.walk_forward.folds == 7
    assert cfg.walk_forward.purge_trading_days == 7
    assert cfg.walk_forward.embargo_trading_days == 5
    assert cfg.walk_forward.require_used_folds == 6
    # judge (canonical, threshold, cap)
    assert cfg.judge.score_col == "p_raw"
    assert cfg.judge.protocol == "threshold"
    assert cfg.judge.max_rate == pytest.approx(10.0)
    assert cfg.judge.cost_r_max == pytest.approx(0.10)
    assert cfg.judge.holding == 7
    assert cfg.judge.max_positions == 3
    assert cfg.judge.holding_ts_col == "t1_ts"
    # meta / capacity
    assert cfg.meta.q_train_rate == pytest.approx(15.0)
    assert cfg.meta.conformal_alpha == pytest.approx(0.10)
    assert cfg.meta.n_cluster_quartiles == 4
    assert cfg.meta.ns == (8, 13, 20, 30)
    assert cfg.meta.capacity_slots == (3, 4, 6)
    assert len(cfg.meta.random_seeds) == 25
    assert cfg.meta.random_seeds[0] == 2026120601
    assert cfg.meta.random_seeds[-1] == 2026120625
    # gate: M1 (7.5, not 0.75), M3 (n_min hard 100)
    assert cfg.gate.tier2_ev_numerator == pytest.approx(7.5)
    assert cfg.gate.n_min == 100
    assert cfg.gate.tier2_b_net == pytest.approx(1.585)
    assert cfg.gate.null_p_max == pytest.approx(0.05)
    assert cfg.gate.wfcv_n_pass_min == 4 and cfg.gate.wfcv_n_used_min == 6
    # data-integrity contracts + frozen primary exists
    assert cfg.expect_f4_features == 160
    assert cfg.expect_sg_features == 27
    for rel in (raw["primary_predictions"], raw["f4_dir"],
                raw["sg_dir"], raw["capacity"]["econ_json"],
                raw["capacity"]["families_config"],
                raw["capacity"]["front_artifact"]):
        assert (ROOT / rel).exists(), f"frozen input missing: {rel}"


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def test_smoke_frame_schema_and_signal():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw6().smoke_frame(cfg)
    assert frame["day"].max() <= pd.Timestamp("2025-09-26")
    assert set(frame["segment"].unique()) == {"train", "val"}
    assert SG_NA_FLAG in frame.columns
    for c in sg_feats:
        assert c in frame.columns
    # primary p_raw is a deterministic sigmoid of F4 -> in (0,1) and signal-carrying
    assert bool(np.isfinite(frame["p_raw"].to_numpy(dtype=float)).all())
    assert 0.0 < float(frame["p_raw"].min()) <= float(frame["p_raw"].max()) < 1.0
    corr = np.corrcoef(frame["p_raw"], frame["y"])[0, 1]
    assert corr > 0.10, "smoke primary must carry a real signal"
    assert frame["c_R"].notna().all() and frame["c_R_cash"].notna().all()


def test_smoke_frame_determinism():
    cfg = _smoke_cfg()
    f1, *_ = tw6().smoke_frame(cfg)
    f2, *_ = tw6().smoke_frame(cfg)
    pd.testing.assert_frame_equal(f1, f2)


# ---------------------------------------------------------------------------
# run_meta on the smoke fixture (mechanics + report contract)
# ---------------------------------------------------------------------------


def test_run_meta_smoke_structure():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw6().smoke_frame(cfg)
    report, meta_val, portfolio = tw6().run_meta(
        cfg, frame, f4_feats, sg_feats, smoke=True)
    # report blocks present
    for key in ("val_end", "n_rows", "selection", "wfcv", "wfcv_folds",
                "calibration", "base_always_long", "b_net", "tier2_b_net",
                "portfolio", "controls", "gradient"):
        assert key in report
    assert report["smoke"] is True
    # M1 / M3 knobs surface in the report config
    assert report["tier2_b_net"] == pytest.approx(1.585)
    # portfolio per nominal N with the judge metric contract
    assert set(portfolio) == {"8", "13"}
    for N, row in portfolio.items():
        m = row["meta"]
        for key in ("n_nominal", "n", "rate_per_month", "precision", "ev_net",
                    "ev_basis", "wilson_lb_95", "random"):
            assert key in m
        assert set(row["stress"]) == {"x1.5", "x2"}
        assert row["tier1"]["n_min"] == 100          # M3
        assert row["tier2"]["N_realized"] > 0        # M2 realized rate
        assert row["tier2"]["ev_target"] == pytest.approx(7.5 / row["tier2"]["N_realized"])
    # judge frame schema (MED-1 bridge)
    assert list(meta_val.columns) == W6_JUDGE_COLUMNS
    assert meta_val["day"].dtype == np.dtype("datetime64[ns]")
    assert meta_val["t1_ts"].dtype == np.dtype("datetime64[ns]")
    # controls carry the full gate verdict
    assert "pass" in report["controls"] and isinstance(
        report["controls"]["pass"], bool)
    assert len(report["wfcv_folds"]) == cfg.walk_forward.folds


def _rec_eq(a, b) -> bool:
    """Recursive equality where NaN == NaN (stress.x2 ev_net can be NaN while
    a zero-selected stress pool is reported; plain dict == would treat
    NaN != NaN and fail determinism on identical runs)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_rec_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_rec_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        if np.isnan(a) and np.isnan(b):
            return True
        return a == b
    return a == b


def test_run_meta_smoke_determinism():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw6().smoke_frame(cfg)
    r1, mv1, p1 = tw6().run_meta(cfg, frame, f4_feats, sg_feats, smoke=True)
    r2, mv2, p2 = tw6().run_meta(cfg, frame, f4_feats, sg_feats, smoke=True)
    assert r1["base_always_long"] == r2["base_always_long"]
    assert _rec_eq(r1["portfolio"], r2["portfolio"])
    assert _rec_eq(r1["controls"], r2["controls"])
    pd.testing.assert_frame_equal(mv1, mv2)


def test_run_meta_selection_med3_report():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw6().smoke_frame(cfg)
    report, _, _ = tw6().run_meta(cfg, frame, f4_feats, sg_feats, smoke=True)
    asym = report["selection"]["asymmetry"]
    assert set(asym) == {"train", "val"}
    for seg in ("train", "val"):
        for key in ("n_selected", "n_total", "base_rate_selected",
                    "base_rate_all", "n_days_selected"):
            assert key in asym[seg]
    assert asym["train"]["n_selected"] >= 1 and asym["val"]["n_selected"] >= 1


def _degenerate_frame(cfg):
    """Smoke frame whose primary is in-sample on train: funnel selects 0 val
    rows (val p_raw below every train threshold) — the canonical crash case
    (XGB single-class / empty judge pool)."""
    frame, f4_feats, sg_feats = tw6().smoke_frame(cfg)
    seg = frame["segment"].astype(str).to_numpy()
    p = np.full(len(frame), 0.05, dtype=float)
    p[seg == "train"] = 0.9
    frame = frame.copy()
    frame["p_raw"] = p
    return frame, f4_feats, sg_feats


def test_run_meta_degenerate_funnel_zero_val():
    """Frozen primary without OOS generalization -> PIT funnel selects 0 val
    rows. The harness must return an honest FAIL report (empty portfolio,
    fail_reason, empty judge frame) — NOT crash on single-class XGB."""
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = _degenerate_frame(cfg)
    report, meta_val, portfolio = tw6().run_meta(
        cfg, frame, f4_feats, sg_feats, smoke=True)
    assert report["selection"]["n_sel_val"] == 0
    assert "fail_reason" in report
    assert bool(report["fail_reason"])
    assert report["portfolio"] == {}
    assert portfolio == {}
    assert report["controls"]["pass"] is False
    # M3: no val rows -> tier-1 n=0 < 100 by construction
    assert report["controls"]["wfcv_ok"] is False
    # MED-3 asymmetry reported even in the degenerate case
    assert report["selection"]["asymmetry"]["val"]["n_selected"] == 0
    # judge frame keeps the schema (artifact may be written empty)
    assert list(meta_val.columns) == W6_JUDGE_COLUMNS
    assert len(meta_val) == 0
    assert report["degenerate"]["n_sel_val"] == 0


def test_run_meta_degenerate_funnel_determinism():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = _degenerate_frame(cfg)
    r1, mv1, p1 = tw6().run_meta(cfg, frame, f4_feats, sg_feats, smoke=True)
    r2, mv2, p2 = tw6().run_meta(cfg, frame, f4_feats, sg_feats, smoke=True)
    assert _rec_eq(r1, r2)     # NaN-safe (spearman NaN on constant score)
    pd.testing.assert_frame_equal(mv1, mv2)
    assert p1 == p2 == {}


# ---------------------------------------------------------------------------
# main --smoke: no side effects
# ---------------------------------------------------------------------------


def test_main_smoke_no_side_effects():
    mod = tw6()
    ledger_before = (LEDGER_PATH.read_bytes()
                     if LEDGER_PATH.exists() else None)
    pred_root_existed = PRED_ROOT.exists()
    before = {p: p.read_bytes() for p in PRED_ROOT.rglob("*") if p.is_file()} if pred_root_existed else {}
    rc = mod.main(["--smoke"])
    assert rc == 0
    if ledger_before is None:
        assert not LEDGER_PATH.exists()
    else:
        assert LEDGER_PATH.read_bytes() == ledger_before
    assert PRED_ROOT.exists() == pred_root_existed
    after = {p: p.read_bytes() for p in PRED_ROOT.rglob("*") if p.is_file()} if PRED_ROOT.exists() else {}
    assert after == before


# ---------------------------------------------------------------------------
# test-guard: no test rows anywhere on the synthetic path
# ---------------------------------------------------------------------------


def test_smoke_path_has_no_test_rows():
    cfg = _smoke_cfg()
    frame, *_ = tw6().smoke_frame(cfg)
    assert (frame["segment"] != "test").all()
    assert frame["day"].max() <= pd.Timestamp("2025-09-26")
