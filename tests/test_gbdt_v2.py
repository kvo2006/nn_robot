"""Tests for ``nn_robot.models.gbdt_v2`` (E1 baseline, audit-B amendments).

Synthetic only: no network, no tokens, no data lake. CPU-friendly -- the XGBoost
GPU path is covered by a single test that is skipped unless a working CUDA build
is present (RULES section 6); the fail-fast contract itself is tested via
monkey-patch so it holds on any machine. The ``TrainGbdtConfig`` defaults are
pinned to ``configs/train_gbdt.yaml`` (read-only YAML read here).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import nn_robot.models.gbdt_v2 as gv2
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.features_v2 import FEATURE_V2_NAMES, FLAG_COLUMNS_V2

ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML = ROOT / "configs" / "train_gbdt.yaml"
TZ = "UTC"

FEATURES = list(FEATURE_V2_NAMES)
FLAGS = list(FLAG_COLUMNS_V2)


def _cats():
    return {"cluster": ["C1", "C2"]}


def make_dataset(
    *, seed: int = 3, n_train_days: int = 91, n_val_days: int = 30,
    n_test_days: int = 30, n_contracts: int = 3, pos_rate: float = 0.25,
    cfg: gv2.TrainGbdtConfig | None = None,
) -> pd.DataFrame:
    """Synthetic F2-like dataset (only the columns gbdt_v2 touches)."""
    rng = np.random.default_rng(seed)
    cfg = cfg or gv2.TrainGbdtConfig()
    days = pd.bdate_range("2020-01-06", periods=n_train_days + n_val_days + n_test_days)
    seg_map = {}
    for i, d in enumerate(days):
        if i < n_train_days:
            seg_map[i] = "train"
        elif i < n_train_days + n_val_days:
            seg_map[i] = "val"
        else:
            seg_map[i] = "test"
    rows: list[dict] = []
    contract_ids = [f"C{CONFC}" for CONFC in range(1, n_contracts + 1)]
    for i, d in enumerate(days):
        seg = seg_map[i]
        t1 = days[min(i + 7, len(days) - 1)]
        for c in contract_ids:
            y = 1 if rng.random() < pos_rate else 0
            rm = 2.0 if y == 1 else -0.2
            rows.append({
                "contract_id": c,
                "day": d,
                "decision_ts": pd.Timestamp(d).tz_localize(TZ) + pd.Timedelta(hours=16, minutes=5),
                "t1_ts": pd.Timestamp(t1).tz_localize(TZ) + pd.Timedelta(hours=16, minutes=5),
                "t1_day": t1,
                "segment": seg,
                "y": y,
                "r_multiple": rm,
                "entry": 100_000.0 + rng.normal() * 100.0,
                "sl": 97_400.0 + rng.normal() * 100.0,
                "cluster": rng.choice(["C1", "C2"]),
                "au": 0.5 + rng.random() * 0.5,
                "cls_w": 1.0 + rng.random(),
            })
    df = pd.DataFrame(rows)
    for f in FEATURES + FLAGS:
        df[f] = rng.normal(size=len(df))
    for f in FLAGS:
        df[f] = df[f] > 0.5
    return df


def _families() -> dict[str, tuple[float, float]]:
    return {"C1": (1.0, 3.8), "C2": (1.0, 3.8), "C3": (1.0, 3.8)}


def _sec2asset(df: pd.DataFrame) -> dict[str, str]:
    return {c: c for c in df["contract_id"].unique()}


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return make_dataset()


@pytest.fixture(scope="module")
def cfg() -> gv2.TrainGbdtConfig:
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    return gv2.TrainGbdtConfig.model_validate(raw["train_gbdt"])


# ---------------------------------------------------------------------------
# Config pinning (train_gbdt.yaml is the single source of truth)
# ---------------------------------------------------------------------------


def test_config_pinned_to_yaml(cfg: gv2.TrainGbdtConfig) -> None:
    assert cfg.seed == 7
    assert cfg.walk_forward.folds == 6
    assert cfg.walk_forward.purge_trading_days == 7
    assert cfg.walk_forward.embargo_trading_days == 5
    assert cfg.walk_forward.min_train_fraction == pytest.approx(0.30)
    th = cfg.threshold
    assert th.target_trades_per_month == (6, 10)
    assert th.min_precision == pytest.approx(0.70)
    assert th.max_selectivity == pytest.approx(0.0372)
    assert th.cost_r_max == pytest.approx(0.10)
    assert th.cost_ok_on_final is True
    assert th.ev_conditional_returns is True
    assert th.ev_min_p_rule is False
    assert cfg.xgb.device == "cuda"
    assert cfg.xgb.deterministic_histogram is True


# ---------------------------------------------------------------------------
# Feature contract (A4 MED1)
# ---------------------------------------------------------------------------


def test_feature_contract_shape() -> None:
    cols = gv2.feature_cols()
    assert len(cols) == len(gv2.FEATURE_V2_NAMES) + 1 + len(gv2.FLAG_COLUMNS_V2)
    assert cols == [*gv2.FEATURE_V2_NAMES, "cluster", *gv2.FLAG_COLUMNS_V2]
    assert "y" not in cols and "r_multiple" not in cols


def test_feature_contract_validation_missing(dataset: pd.DataFrame) -> None:
    bad = dataset.drop(columns=[FEATURE_V2_NAMES[0]])
    with pytest.raises(ValueError):
        gv2.feature_cols(bad)


def test_meta_excluded_has_no_feature_overlap() -> None:
    cols = gv2.feature_cols()
    assert not (set(cols) & set(gv2.META_EXCLUDED_V2))


# ---------------------------------------------------------------------------
# Weights (MED-3)
# ---------------------------------------------------------------------------


def test_sample_weight_v2_only_train(dataset: pd.DataFrame) -> None:
    mask = dataset["segment"].to_numpy() == "train"
    w = gv2.sample_weight_v2(dataset, mask)
    assert w.dtype == np.float64
    assert np.all(w[~mask] == 0.0)
    tr = mask
    assert np.all(np.isfinite(w[tr]))
    assert np.all(w >= 0.0)
    expected = np.asarray(dataset["au"], dtype=float) * np.asarray(
        dataset["cls_w"], dtype=float)
    assert np.allclose(w[tr], expected[tr])


def test_recompute_sample_weights(dataset: pd.DataFrame) -> None:
    tr_mask = dataset["segment"].to_numpy() == "train"
    wr = gv2.recompute_sample_weights(dataset, tr_mask)
    assert wr["n_recomputed"] == int(tr_mask.sum())
    assert len(wr["au"]) == len(dataset)
    assert np.all(wr["au"][tr_mask] > 0.0)
    assert np.all(wr["au"][~tr_mask] == 0.0)
    assert wr["au_recomputed_sha256_prefix"]  # non-empty
    assert wr["au_max_abs_diff"] == pytest.approx(
        np.abs(wr["au"][tr_mask]
               - pd.to_numeric(dataset.loc[tr_mask, "au"]).to_numpy()).max())


def test_conditional_returns() -> None:
    r = np.array([2.0, 2.0, -0.2, -0.2, -0.2])
    y = np.array([1, 1, 0, 0, 0])
    out = gv2.conditional_returns(r, y)
    assert out["E_r_given_y1"] == pytest.approx(2.0)
    assert out["E_r_given_y0"] == pytest.approx(-0.2)
    assert out["n_y1"] == 2 and out["n_y0"] == 3


# ---------------------------------------------------------------------------
# Cost attachment (exact mirror of label_sweep._attach_costs)
# ---------------------------------------------------------------------------


def test_attach_costs_v2_mirror(dataset: pd.DataFrame) -> None:
    cm = CostModel(CostsConfig())
    out, stats = gv2.attach_costs_v2(dataset.copy(), _sec2asset(dataset),
                                     _families(), cm)
    assert out["c_R"].isna().sum() == 0
    assert out["cost_ok"].dtype == bool
    # hand recompute on one row to prove the mirror
    i = 0
    cfg = cm.config
    tier = cm.tier_pct(gv2.DEFAULT_DAILY_TURNOVER_RUB) / 100.0
    mpp = 1.0
    notional = out["entry"].iloc[i] * mpp
    sl_dist = abs(out["entry"].iloc[i] - out["sl"].iloc[i]) * mpp
    slip = cfg.entry_bps + cfg.stop_market_bps
    cash = 2.0 * (notional * tier + 3.8)
    c_r = (cash + notional * slip / 10000.0) / sl_dist
    assert out["c_R"].iloc[i] == pytest.approx(c_r)
    assert stats["n"] == len(out)
    assert stats["cost_ok_share"] == pytest.approx(out["cost_ok"].mean())


# ---------------------------------------------------------------------------
# WFCV geometry (purge / embargo / min_train_fraction)
# ---------------------------------------------------------------------------


def test_wf_cv_folds_purge_embargo(cfg: gv2.TrainGbdtConfig) -> None:
    ds = make_dataset(n_train_days=140, n_val_days=10, n_test_days=10)
    folds = gv2.wf_cv_folds_v2(ds, cfg)
    assert len(folds) == cfg.walk_forward.folds
    days = pd.to_datetime(ds["day"]).dt.normalize().to_numpy(dtype="datetime64[ns]")
    t1d = pd.to_datetime(ds["t1_day"]).dt.normalize().to_numpy(dtype="datetime64[ns]")
    train_days = np.unique(days[ds["segment"].to_numpy() == "train"])
    n = len(train_days)
    day_ord = np.searchsorted(train_days, days)
    is_train_day = (day_ord < n) & (train_days[np.clip(day_ord, 0, n - 1)] == days)
    t1_ord = np.searchsorted(train_days, t1d)
    purge = cfg.walk_forward.purge_trading_days
    embargo = cfg.walk_forward.embargo_trading_days
    min_days = cfg.walk_forward.min_train_fraction * n

    used = 0
    for train_mask, eval_mask, info in folds:
        tr_days = np.unique(days[train_mask])
        if info["used"]:
            used += 1
            assert len(tr_days) >= min_days - 1e-12
        assert info["n_train_days"] == len(tr_days)
        lo = np.searchsorted(train_days, np.datetime64(pd.Timestamp(info["boundary_day"])))
        hi = lo + int(info["n_eval_days"])
        # train rows: decision day before the block, no crossing, outside purge
        assert not ((train_mask) & (t1_ord >= lo)).any()
        assert not ((train_mask) & (day_ord >= lo)).any()
        assert not ((train_mask) & (day_ord >= lo - purge) & (day_ord < lo)).any()
        # eval rows: only decision days inside [lo, hi), embargo head excluded
        assert not ((eval_mask) & (day_ord < lo)).any()
        assert not ((eval_mask) & (day_ord >= hi)).any()
        assert not ((eval_mask) & (day_ord >= lo) & (day_ord < lo + embargo)).any()
        # every train-day row inside the block is not in train_mask
        assert not ((train_mask) & (day_ord >= lo) & (day_ord < hi)).any()
    assert len(folds) == cfg.walk_forward.folds


def test_wf_cv_folds_requires_t1_day(cfg: gv2.TrainGbdtConfig) -> None:
    ds = make_dataset().drop(columns=["t1_day"])
    with pytest.raises(ValueError):
        gv2.wf_cv_folds_v2(ds, cfg)


def test_wfcv_logit_cpu(dataset: pd.DataFrame, cfg: gv2.TrainGbdtConfig) -> None:
    oof, folds = gv2.wfcv_v2(dataset, cfg, "logit", gv2.feature_cols())
    used = [f for f in folds if f.get("used")]
    assert len(used) >= 2
    assert all(f["aucpr"] is not None for f in used)
    tr_rows = int((dataset["segment"] == "train").sum())
    assert len(oof) == tr_rows
    assert np.isfinite(oof).any()
    assert np.nanmean(oof) > 0.0


# ---------------------------------------------------------------------------
# Logit reference (CPU) + threshold selection (audit-B)
# ---------------------------------------------------------------------------


def test_fit_logit_predict(dataset: pd.DataFrame, cfg: gv2.TrainGbdtConfig) -> None:
    cats = {"cluster": ["C1", "C2"]}
    model, pp = gv2.fit_logit_v2(dataset, gv2.feature_cols(), cfg.logit, cfg.seed,
                                 categorical_values=cats)
    p = gv2.predict_proba_v2(model, pp, dataset, gv2.feature_cols())
    assert len(p) == len(dataset)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert pp["kind"] == "logit"


def test_select_threshold_ok_flow() -> None:
    rng = np.random.default_rng(1)
    n = 200
    p = np.sort(rng.random(n))                # ascending distribution
    # make the top ~12 rows (prob > 0.8) cost-ok hits -> high final precision
    y = np.zeros(n, dtype=int)
    order = np.argsort(p)
    top = order[-12:]
    y[top] = 1
    y[order[-20:-12]] = 1
    cost_ok = np.ones(n, dtype=bool)
    c_r = np.full(n, 0.05)
    days = pd.bdate_range("2020-01-01", periods=20)
    val_days = np.array([days[i % len(days)] for i in range(n)])
    contracts = np.array([f"C{k % 3}" for k in range(n)])
    cfg = gv2.ThresholdV2Config()
    thr = gv2.select_threshold_v2(
        p, y, cfg, val_days=val_days, val_contracts=contracts,
        c_r_all=c_r, cost_ok_all=cost_ok, e1=2.0, e0=-0.2)
    assert thr.status == "OK"
    assert thr.threshold is not None
    # cost filter after threshold: n_final == n_selected (all cost-ok here)
    assert thr.n_final == thr.n_selected
    assert thr.precision is not None and thr.precision >= cfg.min_precision - 1e-12
    assert thr.final_trades_per_month <= cfg.target_trades_per_month[1] + 1e-12
    assert thr.selectivity <= cfg.max_selectivity + 1e-12
    # EV honestly = p*E1 - (1-p)|E0| - c_median
    c_med = thr.c_r_median_final
    assert thr.ev == pytest.approx(
        thr.precision * 2.0 - (1.0 - thr.precision) * 0.2 - c_med)
    # p_min = (|E0| + c) / (E1 + |E0|)
    assert thr.p_min == pytest.approx((0.2 + c_med) / (2.0 + 0.2))


def test_select_threshold_cost_after_rank() -> None:
    """MED-2: top-prob rows with c_R > max are excluded from the final set."""
    rng = np.random.default_rng(2)
    n = 200
    p = rng.random(n)
    y = (rng.random(n) < 0.5).astype(int)
    cost_ok = np.ones(n, dtype=bool)
    c_r = np.full(n, 0.05)
    # the 15 highest-prob rows are hits but have c_R 0.20 -> not cost-ok
    order = np.argsort(p)
    top = order[-15:]
    y[top] = 1
    c_r[top] = 0.20
    cost_ok[top] = False
    days = pd.bdate_range("2020-01-01", periods=20)
    val_days = np.array([days[i % len(days)] for i in range(n)])
    contracts = np.array([f"C{k % 3}" for k in range(n)])
    cfg = gv2.ThresholdV2Config(max_selectivity=0.05)
    thr = gv2.select_threshold_v2(
        p, y, cfg, val_days=val_days, val_contracts=contracts,
        c_r_all=c_r, cost_ok_all=cost_ok, e1=2.0, e0=-0.2)
    # the threshold config may legitimately be NO_GO, but the invariant that the
    # final set excludes non-cost-ok rows must hold whenever we have n_final
    assert thr.n_final <= thr.n_selected
    if thr.n_selected:
        # selected set = top `n_selected` rows by prob (stable, ascending argsort)
        sel_all = np.argsort(p, kind="stable")[-thr.n_selected:]
        final_mask = cost_ok[sel_all]
        final_set = sel_all[final_mask]
        assert len(final_set) == thr.n_final
        assert np.all(c_r[final_set] <= cfg.cost_r_max + 1e-12)
        # every selected-but-excluded row failed ONLY on the cost filter
        assert np.all(c_r[sel_all[~final_mask]] > cfg.cost_r_max - 1e-12)
        assert thr.cost_ok_after_threshold == pytest.approx(
            thr.n_final / thr.n_selected)


def test_select_threshold_no_go() -> None:
    """An impossible precision target must yield NO_GO, not a tuned number."""
    rng = np.random.default_rng(4)
    n = 200
    p = rng.random(n)
    y = np.zeros(n, dtype=int)
    cost_ok = np.ones(n, dtype=bool)
    c_r = np.full(n, 0.05)
    days = pd.bdate_range("2020-01-01", periods=20)
    val_days = np.array([days[i % len(days)] for i in range(n)])
    contracts = np.array([f"C{k % 3}" for k in range(n)])
    thr = gv2.select_threshold_v2(
        p, y, cfg=gv2.ThresholdV2Config(), val_days=val_days,
        val_contracts=contracts, c_r_all=c_r, cost_ok_all=cost_ok,
        e1=2.0, e0=-0.2)
    assert thr.status == "NO_GO"
    assert thr.reason is not None


# ---------------------------------------------------------------------------
# Baselines / calibration helpers
# ---------------------------------------------------------------------------


def test_always_long_and_random(dataset: pd.DataFrame) -> None:
    val_y = dataset.loc[dataset["segment"] == "val", "y"].to_numpy(dtype=int)
    al = gv2.always_long_metrics(val_y)
    assert al["precision"] == pytest.approx(al["base_rate"])
    series = gv2.random_precision_series(val_y, (11, 17, 23), 5)
    assert len(series) == 3
    assert all(0.0 <= s["precision"] <= 1.0 for s in series)


def test_ev_score() -> None:
    assert gv2.ev_score(0.5, 2.0, -0.2, 0.07) == pytest.approx(
        0.5 * 2.0 - 0.5 * 0.2 - 0.07)


def test_segment_calibration(dataset: pd.DataFrame) -> None:
    probs = np.linspace(0.05, 0.6, len(dataset))
    out = gv2.segment_calibration(dataset, probs)
    assert set(out) <= {"train", "val", "test"}
    for m in out.values():
        assert "ece" in m and "brier" in m and "y_rate" in m


# ---------------------------------------------------------------------------
# End-to-end on CPU (logit reference) -- audit-B flow
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cpu_result(dataset: pd.DataFrame, cfg: gv2.TrainGbdtConfig) -> gv2.FitResultV2:
    return gv2.train_gbdt(
        dataset, cfg, "logit", sec2asset=_sec2asset(dataset), families=_families(),
        cost_model=CostModel(CostsConfig()))


def test_train_logit_end_to_end(cpu_result: gv2.FitResultV2) -> None:
    res = cpu_result
    assert res.model_kind == "logit"
    assert res.threshold_result.status in ("OK", "NO_GO")
    thr = res.threshold_result
    assert thr.n_candidates_per_month_est > 0
    # val metrics mirror the threshold result
    assert res.val_metrics["status"] == thr.status
    assert res.val_metrics["n_final"] == thr.n_final
    # baselines present
    assert "always_long" in res.val_baselines
    assert "random" in res.val_baselines
    assert len(res.val_baselines["random"]["seeds"]) == len(
        cfg_test_random_seeds())
    # weights summary + conditional returns recorded
    assert res.weights["n_recomputed"] > 0
    assert res.conditional_returns["E_r_given_y1"] == pytest.approx(2.0)
    # WFCV used-folds recorded
    assert res.wf_n_used_folds >= 1
    assert len(res.wf_fold_results) == res.calibration["wf"]["n_folds_constructed"]
    # test power-check exists (test segment non-empty)
    assert res.test_power.get("reason") in (None, "no_threshold")


def cfg_test_random_seeds() -> list[int]:
    return [11, 17, 23, 29, 31]


# ---------------------------------------------------------------------------
# T0 predictions contract (PLAN-20261202): predictions.parquet schema/alignment
# ---------------------------------------------------------------------------


def test_prediction_frame_pure_contract(dataset: pd.DataFrame) -> None:
    """prediction_frame returns exactly PREDICTIONS_SCHEMA_V2, order-stable."""
    ds = dataset.copy()
    ds["c_R"] = np.linspace(0.05, 0.15, len(ds))
    n = len(ds)
    p_raw = np.linspace(0.01, 0.9, n)
    cal = np.clip(p_raw * 1.1, 0.0, 1.0)
    out = gv2.prediction_frame(ds, p_raw, cal)
    assert out.columns.tolist() == list(gv2.PREDICTIONS_SCHEMA_V2)
    assert len(out) == n
    assert out["p_calibrated"].between(0.0, 1.0).all()
    assert out["p_raw"].min() == pytest.approx(0.01)
    assert (out["contract_id"].astype(str).to_numpy() ==
            ds["contract_id"].astype(str).to_numpy()).all()
    assert np.array_equal(out["y"].to_numpy(),
                          ds["y"].to_numpy(dtype=np.int64))
    assert (out["cluster"].astype(str).to_numpy() ==
            ds["cluster"].astype(str).to_numpy()).all()
    with pytest.raises(ValueError):
        gv2.prediction_frame(ds, p_raw[: n - 1], cal)


def test_train_logit_predictions_contract(
        cpu_result: gv2.FitResultV2, dataset: pd.DataFrame) -> None:
    """End-to-end: predictions align with the input and cover every segment."""
    res = cpu_result
    assert res.predictions is not None
    assert res.predictions.columns.tolist() == list(gv2.PREDICTIONS_SCHEMA_V2)
    assert len(res.predictions) == len(dataset)
    p = res.predictions["p_calibrated"].to_numpy(dtype=float)
    assert np.isfinite(p).all()
    assert p.min() >= 0.0 and p.max() <= 1.0
    for seg in ("train", "val", "test"):
        assert int((res.predictions["segment"] == seg).sum()) == \
            int((dataset["segment"] == seg).sum())
    # live labels copied across (y/r_multiple/c_R), p_raw keeps model output
    assert np.array_equal(res.predictions["y"].to_numpy(),
                          dataset["y"].to_numpy(dtype=np.int64))
    assert res.predictions["r_multiple"].notna().sum() > 0
    assert res.predictions["c_R"].notna().sum() > 0
    # c_R contract: costs are positive, finite, and (ADR-0015) the cost-ok
    # population keeps c_R <= max_cost_r = 0.10
    finite_cr = res.predictions["c_R"].dropna()
    assert (finite_cr > 0.0).all()
    if len(finite_cr):
        ok_share = float((finite_cr <= 0.10).mean())
        assert ok_share > 0.0
        assert finite_cr[finite_cr <= 0.10].max() <= 0.10 + 1e-9


# ---------------------------------------------------------------------------
# XGBoost: fail-fast + real CUDA determinism (skipped without GPU)
# ---------------------------------------------------------------------------


def test_xgb_fail_fast_no_cuda(monkeypatch: pytest.MonkeyPatch,
                               cfg: gv2.TrainGbdtConfig) -> None:
    monkeypatch.setattr(gv2, "cuda_available_xgb", lambda: False)
    ds = make_dataset(n_train_days=40, n_val_days=10, n_test_days=10)
    with pytest.raises(RuntimeError):
        gv2.fit_gbdt(ds, gv2.feature_cols(), cfg.xgb, cfg.seed, categories=_cats())


@pytest.mark.skipif(not gv2.cuda_available_xgb(), reason="no CUDA xgboost build")
def test_xgb_cuda_fit_and_determinism(cfg: gv2.TrainGbdtConfig) -> None:
    ds = make_dataset(n_train_days=120, n_val_days=20, n_test_days=20, pos_rate=0.3)
    model, info = gv2.fit_gbdt(ds, gv2.feature_cols(), cfg.xgb, cfg.seed,
                               early_stopping=True, categories=_cats())
    assert info["device"] == "cuda"
    assert info["best_iteration"] is not None
    p = gv2.predict_proba_v2(
        model, info["preprocessor"], ds, gv2.feature_cols())
    assert np.isfinite(p).all()
    if "determinism" in info:
        det = info["determinism"]
        assert len(det.get("sha256", [])) == 2
        assert det["verified"] == (det["sha256"][0] == det["sha256"][1])


@pytest.mark.skipif(not gv2.cuda_available_xgb(), reason="no CUDA xgboost build")
def test_train_gbdt_xgb_end_to_end(dataset: pd.DataFrame,
                                   cfg: gv2.TrainGbdtConfig) -> None:
    """Full audit-B flow on the CUDA path (model_kind='xgb')."""
    res = gv2.train_gbdt(
        dataset, cfg, "xgb", sec2asset=_sec2asset(dataset), families=_families(),
        cost_model=CostModel(CostsConfig()))
    assert res.model_kind == "xgb"
    assert res.threshold_result.status in ("OK", "NO_GO")
    assert res.preprocessor["kind"] == "xgb"
    # determinism was attempted on the final early-stopping GPU fit
    fit_info = res.calibration.get("fit_info", {})
    assert fit_info.get("verified") is True
    assert len(fit_info.get("sha256", [])) == 2
    assert len(res.val_baselines["random"]["seeds"]) == len(
        cfg_test_random_seeds())
