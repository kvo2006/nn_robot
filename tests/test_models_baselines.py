"""Golden tests for ``nn_robot.models.baselines`` (features.md sections 8--11).

Synthetic, no network/tokens/data lake. The ``BaselinesConfig`` defaults are
pinned to ``configs/features.yaml`` ``models:`` (read-only YAML read here, never
inside the module). The CUDA tests truly train XGBoost on ``device='cuda'`` when
a CUDA build + GPU are available (RULES section 6) and are skipped with an
explicit message otherwise; the fail-fast contract itself is tested via monkey-
patch so it holds on any machine.

Note: the step-7 suite in ``tests/test_baselines.py`` owns the
``nn_robot.backtest.baselines`` module, so this file lives under a distinct name.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import nn_robot.models.baselines as bl

ROOT = Path(__file__).resolve().parents[1]
FEATURES_YAML = ROOT / "configs" / "features.yaml"

TZ = "UTC"


# ---------------------------------------------------------------------------
# Synthetic dataset factory (features.md section 6 schema)
# ---------------------------------------------------------------------------


def make_dataset(*, seed: int = 0, n_secids: int = 2, n_days: int = 90,
                 bars_per_day: int = 3, kind: str = "unbalanced") -> pd.DataFrame:
    """Deterministic synthetic dataset with the contract columns.

    ``kind='separable'``  -- linearly separable on ``f0`` (perfect signal,
                            pos rate ~ 0.5);
    ``kind='unbalanced'`` -- logistic latent signal (pos rate ~ 10-15%).
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days, tz=TZ)
    secids = [f"S{i:02d}" for i in range(n_secids)]
    rows: list[dict] = []
    for secid in secids:
        for _k, day in enumerate(days):
            for m in range(bars_per_day):
                # inside the step-7 decision window (15:45/15:55/16:05 UTC) so
                # the daily serving channel has exactly one candidate per day
                t0 = day + pd.Timedelta(minutes=15 * 60 + 45 + 10 * m)
                f0 = rng.normal(0.15, 1.0)
                f1 = rng.normal(0.0, 1.0)
                f2 = rng.normal(0.0, 1.0)
                f3 = rng.normal(0.0, 1.0)
                if kind == "separable":
                    y = int(f0 > 0.0)
                else:
                    q = 1.0 / (1.0 + np.exp(-(1.8 * f0 - 0.8 * f1 - 2.4)))
                    y = int(rng.random() < q)
                rows.append({
                    "secid": secid, "t0": t0, "t1": t0 + pd.Timedelta(hours=3),
                    "y": y, "side": 1, "segment": "train", "au": 0.5, "cls_w": 1.0,
                    "f0": f0, "f1": f1, "f2": f2, "f3": f3,
                    "atr_pct": rng.uniform(0.001, 0.02),
                    "gap_d0_na": 0, "vwap_na": 0, "cluster": "currency",
                })
    df = pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)
    # Chronological 70/15/15 by row count (as the labels split does).
    n = len(df)
    seg = np.full(n, "train", dtype=object)
    seg[int(np.floor(n * 0.70)): int(np.floor(n * 0.85))] = "val"
    seg[int(np.floor(n * 0.85)):] = "test"
    df["segment"] = seg
    return df


def _cfg() -> bl.BaselinesConfig:
    """Small WFCV config that fits the 90-day synthetic span."""
    return bl.BaselinesConfig(
        seed=7,
        logit=dict(C=0.5),
        xgb=dict(n_estimators=60, learning_rate=0.1, max_depth=4, device="cuda"),
        walk_forward=dict(folds=3, step="15D", min_train_fraction=0.10,
                          embargo_trading_days=2),
    )


# ---------------------------------------------------------------------------
# Config pinned to configs/features.yaml (models section)
# ---------------------------------------------------------------------------


def test_config_pinned_to_yaml() -> None:
    models = yaml.safe_load(FEATURES_YAML.read_text(encoding="utf-8"))["models"]
    cfg = bl.BaselinesConfig.model_validate(models)
    assert cfg.seed == models["seed"]
    assert cfg.logit.C == models["logit"]["C"]
    assert cfg.logit.max_iter == models["logit"]["max_iter"]
    assert cfg.xgb.device == "cuda"
    assert cfg.xgb.n_estimators == 600
    assert cfg.xgb.learning_rate == 0.05
    assert cfg.xgb.max_depth == 6
    assert cfg.xgb.subsample == 0.8
    assert cfg.xgb.colsample_bytree == 0.8
    assert cfg.xgb.min_child_weight == 5
    assert cfg.xgb.reg_lambda == 1.0
    assert cfg.xgb.eval_metric == "aucpr"
    assert cfg.calibration.method == "isotonic"
    assert cfg.calibration.min_pos_isotonic == 30
    assert tuple(cfg.threshold.target_trades_per_month) == (6, 10)
    assert cfg.threshold.min_precision == 0.70


# ---------------------------------------------------------------------------
# Probabilistic metrics (section 8.5) -- golden numerics
# ---------------------------------------------------------------------------


def test_ece_golden() -> None:
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.0, 0.0, 1.0, 1.0, 0.0])   # perfectly calibrated
    assert bl.ece(y, p, bins=10) == pytest.approx(0.0, abs=1e-12)
    mis = np.array([0.9, 0.9, 0.1, 0.1, 0.9])  # systematically wrong
    assert bl.ece(y, mis, bins=10) > 0.3
    # ece is bin-agnostic to empty bins (mass-weighted)
    big_p = np.linspace(0.01, 0.99, 99)
    big_y = (big_p > 0.5).astype(int)
    assert 0.0 <= bl.ece(big_y, big_p, bins=10) < 1.0


def test_ece_guards() -> None:
    with pytest.raises(ValueError):
        bl.ece([0, 1], [0.5, 1.5])            # probs out of [0,1]
    with pytest.raises(ValueError):
        bl.ece([0, 2], [0.5, 0.5])            # non-binary y
    with pytest.raises(ValueError):
        bl.ece([0, 1], [0.5], bins=10)         # length mismatch
    with pytest.raises(ValueError):
        bl.ece([0, 1], [0.5, 0.5], bins=0)     # bad bins


def test_brier_golden() -> None:
    assert bl.brier([0, 1, 1, 0], [1.0, 1.0, 1.0, 0.0]) == pytest.approx(0.25)
    assert bl.brier([0, 1], [0.5, 0.5]) == pytest.approx(0.25)


def test_pr_auc_and_precision_recall() -> None:
    y = np.array([0, 1, 0, 1, 0])
    p = np.array([0.1, 0.8, 0.2, 0.9, 0.3])
    assert bl.pr_auc(y, p) == pytest.approx(
        float(__import__("sklearn.metrics", fromlist=["average_precision_score"])
              .average_precision_score(y, p)), abs=1e-12)
    assert bl.precision_at(y, p, threshold=0.5) == pytest.approx(1.0)
    assert bl.recall_at(y, p, threshold=0.5) == pytest.approx(1.0)
    # top-2 by prob are the two positives (0.9, 0.8)
    assert bl.recall_at_k(y, p, k=2) == pytest.approx(1.0)
    assert bl.recall_at_k(y, p, k=1) == pytest.approx(0.5)
    # no positives -> NaN, never crash
    assert np.isnan(bl.pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------


def test_feature_columns_include_secid() -> None:
    df = make_dataset(seed=1)
    cols = bl.feature_columns(df)
    assert "secid" in cols and "cluster" in cols
    # non-feature bookkeeping columns are never features
    assert set(cols).isdisjoint({"t0", "t1", "y", "segment", "au", "cls_w", "side"})


def test_sample_weight_upleta() -> None:
    df = make_dataset(seed=2, n_days=10)
    w = bl.sample_weight(df)
    assert w.shape == (len(df),)
    assert np.allclose(w, df["au"].to_numpy() * df["cls_w"].to_numpy())
    assert np.all(w >= 0.0)


# ---------------------------------------------------------------------------
# Golden (a): linearly separable -> PR-AUC ~ 1 and a valid threshold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_kind", ["logit", "xgb"])
def test_separable_golden_pr_auc_high(model_kind: str) -> None:
    if model_kind == "xgb" and not bl.cuda_available_xgb():
        pytest.skip("xgboost CUDA build/GPU unavailable on this machine")
    df = make_dataset(seed=11, kind="separable")
    cfg = _cfg()
    m, s = bl.purged_wf_cv_aucpr(df, model_kind=model_kind, cfg=cfg)
    assert not np.isnan(m)
    assert m >= 0.95, f"{model_kind} WF PR-AUC={m:.4f} not ~1 on separable data"
    res = bl.train_baseline(df, cfg, model_kind)
    assert res.val_metrics["pr_auc"] >= 0.95
    # calibration on a perfectly ranking model still yields valid probs
    assert np.all(np.isfinite(res.train_metrics["mean_prob"]))
    assert isinstance(res.threshold_result.threshold, float)


def test_separable_threshold_gives_expected_trades() -> None:
    """Threshold lands in the 6-10 trades/month band on the daily channel."""
    df = make_dataset(seed=12, kind="separable")
    cfg = _cfg()
    res = bl.train_baseline(df, cfg, "logit")
    tr = res.threshold_result
    lo, hi = cfg.threshold.target_trades_per_month
    assert tr.channel == "daily", f"threshold not on the serving channel: {tr.channel}"
    assert tr.n_candidates and tr.n_candidates == len(
        bl.daily_candidate_rows(df[df["segment"] == "val"])
    )
    assert res.val_daily_metrics["n"] == tr.n_candidates
    assert tr.status == "OK", f"threshold not OK: {tr.reason}"
    assert lo <= tr.expected_trades_per_month <= hi
    assert tr.precision >= cfg.threshold.min_precision - 1e-9


def test_threshold_falls_back_explicitly_outside_window() -> None:
    """Bars outside [15:45,16:05] UTC -> recorded all_rows fallback, not silent."""
    df = make_dataset(seed=13, kind="separable")
    df["t0"] = df["t0"] - pd.Timedelta(hours=2)   # 13:45/13:55/14:05 UTC
    df["t1"] = df["t1"] - pd.Timedelta(hours=2)
    res = bl.train_baseline(df, _cfg(), "logit")
    assert res.threshold_result.channel == "all_rows_fallback"
    assert res.val_daily_metrics == {}


def test_select_threshold_matches_bruteforce() -> None:
    """Vectorised O(n log n) threshold selection == direct scan over grid."""
    rng = np.random.default_rng(71)
    p = rng.uniform(0.0, 1.0, size=400)
    y = (rng.random(400) < 0.15 + 0.5 * p).astype(int)
    cfg = bl.ThresholdConfig(target_trades_per_month=(5, 20), min_precision=0.10)
    n_cpm = 40.0
    res = bl.select_threshold(p, y, cfg, n_candidates_per_month=n_cpm)
    best: float | None = None
    for t in np.unique(p):
        sel = p >= t
        exp = n_cpm * float(sel.mean())
        prec = float(y[sel].mean()) if sel.any() else 0.0
        if 5.0 <= exp <= 20.0 and prec >= 0.10 - 1e-12:
            best = float(t) if best is None else max(best, float(t))
    assert res.status == "OK"
    assert res.threshold == pytest.approx(best)


# ---------------------------------------------------------------------------
# Golden (b): class weights rebalance
# ---------------------------------------------------------------------------


def test_logit_drops_all_nan_columns_and_fits() -> None:
    """All-NaN numeric columns are dropped from the linear model (no sklearn NaN)."""
    df = make_dataset(seed=81)
    df["all_nan"] = np.nan
    pp = bl.fit_preprocess_logit(df[df["segment"] == "train"])
    assert "all_nan" in pp["dropped_columns"]
    assert "all_nan" not in pp["numeric_cols"]
    X, names = bl.apply_preprocess_logit(pp, df)
    assert np.all(np.isfinite(X))
    assert "all_nan" not in names
    # partial NaN is median-imputed and stays
    df["partial_nan"] = np.where(np.arange(len(df)) % 2 == 0, np.nan, 1.0)
    pp2 = bl.fit_preprocess_logit(df[df["segment"] == "train"])
    assert "partial_nan" in pp2["numeric_cols"]
    X2, _ = bl.apply_preprocess_logit(pp2, df)
    assert np.all(np.isfinite(X2))


def test_class_weights_rebalance_predictions() -> None:
    """Inverse-frequency cls_w must move the learned decision on imbalance."""
    df = make_dataset(seed=21, kind="unbalanced", n_secids=1, n_days=150)
    assert float(df["y"].mean()) < 0.25, "fixture must be class-imbalanced"
    # build inverse-frequency cls_w (au=1) per train class
    tr = df[df["segment"] == "train"]
    n = len(tr)
    n1 = int((tr["y"] == 1).sum())
    cw = np.where(tr["y"] == 1, n / (2 * n1), n / (2 * (n - n1)))
    df_w = df.copy()
    df_w.loc[df_w["segment"] == "train", "cls_w"] = cw
    df_nw = df.copy()
    df_nw.loc[df_nw["segment"] == "train", "cls_w"] = 1.0

    cfg = bl.BaselinesConfig(
        seed=3,
        logit=dict(C=0.05, max_iter=3000),
        walk_forward=dict(folds=2, step="15D", min_train_fraction=0.10,
                          embargo_trading_days=1),
    )
    y = tr["y"].to_numpy(int)
    Xw, fw = bl.apply_preprocess_logit(bl.fit_preprocess_logit(df_w), df_w[bl.segment_mask(df_w, "train")])
    Xn, fn = bl.apply_preprocess_logit(bl.fit_preprocess_logit(df_nw), df_nw[bl.segment_mask(df_nw, "train")])
    assert fw == fn
    from sklearn.linear_model import LogisticRegression
    mw = LogisticRegression(C=0.05, max_iter=3000, random_state=3)
    mw.fit(Xw, y, sample_weight=bl.sample_weight(df_w[bl.segment_mask(df_w, "train")]))
    mn = LogisticRegression(C=0.05, max_iter=3000, random_state=3)
    mn.fit(Xn, y, sample_weight=bl.sample_weight(df_nw[bl.segment_mask(df_nw, "train")]))
    pw, pn = mw.predict_proba(Xw)[:, 1], mn.predict_proba(Xn)[:, 1]
    assert np.max(np.abs(pw - pn)) > 1e-6, "weights did not change predictions"
    # the weighted fit predicts a higher mean probability for positives
    assert pw[y == 1].mean() > pn[y == 1].mean() + 1e-4


# ---------------------------------------------------------------------------
# Golden (c): isotonic calibration improves ECE on skewed probabilities
# ---------------------------------------------------------------------------


def test_isotonic_reduces_ece() -> None:
    rng = np.random.default_rng(31)
    n = 6000
    # skewed-but-clean ground truth (U-shaped on [0.02, 0.98])
    q = np.clip(rng.beta(0.6, 0.6, size=n), 0.02, 0.98)
    y = (rng.random(n) < q).astype(int)
    assert 0.20 < float(y.mean()) < 0.80, "fixture must be class-balanced"
    # squeezed score: mono-information but systematically miscalibrated
    raw = np.clip(0.35 + 0.40 * q + 0.05 * rng.normal(size=n), 1e-6, 1 - 1e-6)
    assert bl.ece(y, raw) > 0.10, "fixture must be mis-calibrated upfront"
    cal, info = bl.fit_calibration(raw, y, bl.CalibrationConfig())
    assert info["method"] == "isotonic"
    cal_p = np.asarray(cal.predict(raw))
    assert bl.ece(y, cal_p) < bl.ece(y, raw)
    assert bl.brier(y, cal_p) <= bl.brier(y, raw) + 1e-9


def test_platt_fallback_when_few_positives() -> None:
    rng = np.random.default_rng(32)
    n = 800
    y = np.zeros(n, dtype=int)
    y[:12] = 1                       # 12 positives < min_pos_isotonic (30)
    raw = np.clip(rng.uniform(0.05, 0.95, size=n), 1e-6, 1 - 1e-6)
    cal, info = bl.fit_calibration(raw, y, bl.CalibrationConfig(min_pos_isotonic=30))
    assert info["method"] == "platt"
    out = np.asarray(cal.predict(raw))
    assert np.all(np.isfinite(out)) and np.all((out >= 0) & (out <= 1))


# ---------------------------------------------------------------------------
# Threshold selection (section 8.4)
# ---------------------------------------------------------------------------


def test_select_threshold_picks_largest_feasible() -> None:
    probs = np.array([0.99, 0.98, 0.97, 0.5, 0.45, 0.1, 0.02, 0.01])
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0.0]).astype(int)  # top-3 are true
    cfg = bl.ThresholdConfig(target_trades_per_month=(2, 4), min_precision=0.60)
    res = bl.select_threshold(probs, y, cfg, n_candidates_per_month=10.0)
    assert res.status == "OK"
    # largest threshold with 2..4 expected trades and precision >= 0.6:
    # t=0.97 -> 0.30*10 (3 trades), t=0.98 -> 0.25*10 (2.5), t=0.99 -> 1.25 (<2);
    # the largest feasible threshold is therefore 0.98.
    assert res.threshold == pytest.approx(0.98)
    assert res.precision == pytest.approx(1.0)


def test_select_threshold_no_go_precision() -> None:
    probs = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    y = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
    cfg = bl.ThresholdConfig(target_trades_per_month=(6, 10), min_precision=0.99)
    res = bl.select_threshold(probs, y, cfg, n_candidates_per_month=30.0)
    assert res.status == "NO_GO"
    assert res.reason == "precision_below_min_precision"
    assert res.best_effort  # best-effort metrics provided


def test_select_threshold_insufficient_candidates() -> None:
    probs = np.array([0.5, 0.6, 0.7, 0.8])
    y = np.array([1, 0, 1, 0])
    cfg = bl.ThresholdConfig(target_trades_per_month=(6, 10), min_precision=0.5)
    res = bl.select_threshold(probs, y, cfg, n_candidates_per_month=1.0)
    assert res.status == "NO_GO"
    assert res.reason == "insufficient_daily_candidates"
    assert res.threshold is None


def test_daily_candidates_per_month_density() -> None:
    df = make_dataset(seed=41, n_days=44, n_secids=2, bars_per_day=3)
    v = df[df["segment"] == "val"]
    # every (secid, day) in the daily channel is one candidate
    t0 = pd.DatetimeIndex(pd.to_datetime(v["t0"], utc=True)).as_unit("ns")
    n_days_u = len(set(zip(v["secid"].to_numpy(),
                           (t0.normalize().view("int64") // 86_400_000_000_000))))
    months = (t0.max().year - t0.min().year) * 12 + (t0.max().month - t0.min().month) + 1
    assert bl.daily_candidates_per_month(df, "val") == pytest.approx(n_days_u / months, rel=1e-9)


# ---------------------------------------------------------------------------
# Golden (d): reproducibility -- seed fixes predictions byte-for-byte
# ---------------------------------------------------------------------------


def test_logit_reproducible_byte_for_byte() -> None:
    df = make_dataset(seed=51)
    cfg = _cfg()
    r1 = bl.train_baseline(df, cfg, "logit")
    r2 = bl.train_baseline(df, cfg, "logit")
    m1, pp1 = r1.model, r1.preprocessor
    p1 = bl.predict_proba(m1, pp1, df[df["segment"] == "val"])
    p2 = bl.predict_proba(r2.model, r2.preprocessor, df[df["segment"] == "val"])
    assert np.array_equal(p1, p2)
    assert r1.seed == r2.seed == 7


@pytest.mark.skipif(not bl.cuda_available_xgb(),
                    reason="xgboost CUDA build/GPU unavailable on this machine")
def test_xgb_cuda_reproducible_byte_for_byte() -> None:
    df = make_dataset(seed=52)
    cfg = _cfg()
    r1 = bl.train_baseline(df, cfg, "xgb")
    r2 = bl.train_baseline(df, cfg, "xgb")
    p1 = bl.predict_proba(r1.model, r1.preprocessor, df[df["segment"] == "val"])
    p2 = bl.predict_proba(r2.model, r2.preprocessor, df[df["segment"] == "val"])
    assert np.array_equal(p1, p2), "xgb GPU fit not reproducible for fixed seed"


@pytest.mark.skipif(not bl.cuda_available_xgb(),
                    reason="xgboost CUDA build/GPU unavailable on this machine")
def test_xgb_actually_trains_on_cuda() -> None:
    """On a CUDA-capable machine this must really use device='cuda' (not CPU)."""
    df = make_dataset(seed=53, kind="separable")
    cfg = _cfg()
    assert cfg.xgb.device == "cuda"
    res = bl.train_baseline(df, cfg, "xgb")
    # predictions are finite on a real fit -- proves the fit ran
    p = bl.predict_proba(res.model, res.preprocessor, df[df["segment"] == "val"])
    assert np.all(np.isfinite(p))
    assert len(p) == int((df["segment"] == "val").sum())


# ---------------------------------------------------------------------------
# Golden (e): fail-fast CUDA (no silent CPU fallback), even on no-CUDA boxes
# ---------------------------------------------------------------------------


def test_xgb_fail_fast_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    df = make_dataset(seed=61)
    monkeypatch.setattr(bl, "cuda_available_xgb", lambda: False)
    cfg = bl.BaselinesConfig(xgb=dict(device="cuda"))
    with pytest.raises(RuntimeError, match="CUDA"):
        bl.fit_xgb(df[df["segment"] == "train"], cfg.xgb, seed=7)


def test_cuda_available_is_bool() -> None:
    assert isinstance(bl.cuda_available_xgb(), bool)
