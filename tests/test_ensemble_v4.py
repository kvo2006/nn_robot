"""Tests for ``nn_robot.models.ensemble_v4`` (D4/D5 constrained stack +
split-conformal abstention + EV gate + veto, PLAN-20261202 section 7 P8).

Synthetic only: no network, no tokens, no real F3 store / frozen predictions
(RULES 7/9). The stack fit itself is a few-ms SLSQP solve on CPU -- fully
within the CPU budget; nothing here hits CUDA. Config defaults are pinned to
``configs/train_d4.yaml`` (config parity test).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import nn_robot.models.ensemble_v4 as e
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.models.tcn_v3 import synthetic_tcn_frame

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "train_d4.yaml"

N_FAM = 6


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_cfg(
    *,
    folds: int = 4,
    require_used_folds: int = 3,
    stack_input_mode: str = "rank",
    loss: str = "brier",
    veto_enabled: bool = True,
    ev_min_p_rule: bool = True,
    alpha: float = 0.10,
    min_pos_isotonic: int = 20,
    prior_cols: dict[str, str] | None = None,
    **kw: object,
) -> e.EnsembleV4Config:
    return e.EnsembleV4Config(
        seed=7,
        stack_input_mode=stack_input_mode,
        loss=loss,
        base_model_keys=("tree", "tcn", "attn"),
        prior_cols=prior_cols if prior_cols is not None else {
            "carry": "carry_rank",
            "trend": "mkt_trend_60",
            "regime": "x_vol_percentile_252",
        },
        cluster_col="cluster",
        calibration=e.CalibrationConfig(method="isotonic",
                                        min_pos_isotonic=min_pos_isotonic),
        walk_forward=e.WfCvV2Config(
            folds=folds, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=require_used_folds),
        conformal=e.ConformalV4Config(alpha=alpha, score="1_minus_p",
                                      fit_frac=0.5),
        threshold=e.ThresholdV2Config(
            target_trades_per_month=(2, 10), min_precision=0.70,
            max_selectivity=0.20, cost_r_max=0.10, cost_ok_on_final=True,
            ev_conditional_returns=True, ev_min_p_rule=ev_min_p_rule),
        veto=e.VetoV4Config(enabled=veto_enabled, tercile_q=1.0 / 3.0),
        baselines=e.BaselinesV2Config(always_long=True,
                                      random_seeds=(11, 17)),
        **kw,
    )


def _d4_frame(
    *,
    n_train: int = 80,
    n_val: int = 24,
    n_test: int = 24,
    n_families: int = N_FAM,
    seed: int = 3,
) -> pd.DataFrame:
    """Synthetic F3-shape frame with D4 prior columns + base-score columns."""
    rng = np.random.default_rng(seed + 900)
    df = synthetic_tcn_frame(n_train_days=n_train, n_val_days=n_val,
                             n_test_days=n_test, n_families=n_families,
                             seed=seed)
    carry = pd.to_numeric(df["carry_rank"], errors="coerce").to_numpy(float)
    df["mkt_trend_60"] = np.where(
        rng.random(len(df)) < 0.03, np.nan,
        carry * 0.7 + rng.normal(size=len(df)) * 0.10)
    df["x_vol_percentile_252"] = np.clip(
        0.30 + 0.40 * carry + rng.normal(size=len(df)) * 0.05, 0.0, 1.0)
    sig = carry * 1.5 + rng.normal(size=len(df)) * 0.10
    df["p_tree_raw"] = sig
    df["p_tcn_raw"] = np.clip(0.9990 + sig * 0.0006, 0.9, 1.0)
    df["p_attn_raw"] = np.clip(0.99995 + sig * 0.00004, 0.99, 1.0)
    return (df[df["segment"].astype(str).isin(["train", "val", "test"])]
            .reset_index(drop=True))


def _env():
    fams = {f"C{i + 1}": (1.0, 3.88) for i in range(N_FAM)}
    go = {f"C{i + 1}": 0.15 for i in range(N_FAM)}
    sec2 = {f"C{i + 1}": f"C{i + 1}" for i in range(N_FAM)}
    cm = CostModel(CostsConfig(commission_basis="margin", max_cost_r=0.10))
    return sec2, fams, go, cm


@pytest.fixture(scope="module")
def eh():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# ---------------------------------------------------------------------------
# Config parity with configs/train_d4.yaml
# ---------------------------------------------------------------------------


def test_config_parity_with_train_d4_yaml():
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = e.EnsembleV4Config.model_validate(raw["train_d4"])
    assert cfg.stack_input_mode == "rank"
    assert cfg.loss == "brier"
    assert cfg.base_model_keys == ("tree", "tcn", "attn")
    assert set(cfg.prior_cols) == {"carry", "trend", "regime"}
    assert cfg.prior_cols["carry"] == "carry_rank"
    assert cfg.cluster_col == "cluster"
    # WFCV / protocol pins
    assert cfg.walk_forward.folds == 7
    assert cfg.walk_forward.purge_trading_days == 7
    assert cfg.walk_forward.embargo_trading_days == 5
    assert cfg.walk_forward.min_train_fraction == 0.10
    assert cfg.walk_forward.require_used_folds == 6
    # calibration / conformal / veto
    assert cfg.calibration.method == "isotonic"
    assert cfg.calibration.min_pos_isotonic == 30
    assert cfg.conformal.alpha == 0.10
    assert cfg.conformal.score == "1_minus_p"
    assert cfg.conformal.fit_frac == 0.5
    assert cfg.threshold.ev_min_p_rule is True   # EV condition p >= p_min
    assert cfg.veto.enabled is True
    assert abs(cfg.veto.tercile_q - 1.0 / 3.0) < 1e-9


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------


def test_within_day_pct_ranks_within_day():
    df = pd.DataFrame({
        "day": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 2),
        "v": [0.1, 0.7, 0.4, 0.9, 0.2],
    })
    pct = e.within_day_pct(df["v"], df["day"])
    assert abs(pct[0] - 0.0) < 1e-12          # worst of 3
    assert abs(pct[1] - 1.0) < 1e-12          # best of 3
    assert abs(pct[2] - 0.5) < 1e-12          # middle of 3
    assert abs(pct[3] - 1.0) < 1e-12          # best of 2
    assert abs(pct[4] - 0.0) < 1e-12          # worst of 2
    assert set(np.unique(pct)) <= {0.0, 0.5, 1.0}


def test_within_day_pct_nan_and_single_value_fill():
    df = pd.DataFrame({
        "day": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02",
                               "2020-01-03"]),
        "v": [float("nan"), 0.5, float("nan"), float("nan")],
    })
    pct = e.within_day_pct(df["v"], df["day"])
    # 2020-01-01: single finite value (0.5) -> fill 0.5
    assert abs(pct[1] - 0.5) < 1e-12
    # NaN row -> fill 0.5
    assert abs(pct[0] - 0.5) < 1e-12
    # all-NaN days -> fill 0.5
    assert abs(pct[2] - 0.5) < 1e-12
    assert abs(pct[3] - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# Constrained simplex fit
# ---------------------------------------------------------------------------


def _signal_x(n: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    x_sig = np.clip(rng.normal(size=n) + rng.binomial(1, 0.15, n), 0, 1)
    x_noise = rng.random(n)
    x_inv = 0.5 * (1 - x_sig) + 0.2 * rng.random(n)
    X = np.column_stack([x_sig, x_noise, x_inv])
    p = 0.1 + 0.6 * x_sig
    y = (rng.random(n) < p).astype(int)
    return X, y


def test_fit_simplex_weights_simplex_and_signal():
    X, y = _signal_x()
    w, info = e.fit_simplex_weights(X, y, "brier")
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0.0).all()
    # informative feature must dominate (convex combo concentrates on signal)
    assert w[0] > 0.7
    # deterministic for fixed input
    w2, _ = e.fit_simplex_weights(X, y, "brier")
    assert np.array_equal(np.round(w, 12), np.round(w2, 12))


def test_fit_simplex_weights_logit_variant():
    X, y = _signal_x()
    w, info = e.fit_simplex_weights(X, y, "logit")
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0.0).all()
    assert info["loss"] == "logit"
    w2, _ = e.fit_simplex_weights(X, y, "logit")
    assert np.array_equal(np.round(w, 12), np.round(w2, 12))


def test_fit_projected_gradient_simplex_and_deterministic():
    """Deterministic fallback solver: simplex + repeatable, flat-safe."""
    X, y = _signal_x()
    w0 = np.full(X.shape[1], 1.0 / X.shape[1])
    w, info = e._fit_projected_gradient(X, y, "brier", w0)
    assert abs(w.sum() - 1.0) < 1e-9
    assert (w >= 0.0).all()
    assert info["fallback"] is True and info["solver"] == "projected_gradient"
    assert np.isfinite(info["objective"])
    w2, _ = e._fit_projected_gradient(X, y, "brier", w0)
    assert np.array_equal(np.round(w, 12), np.round(w2, 12))


def test_fit_simplex_weights_flat_degenerate_robust():
    """Nearly-degenerate design (duplicate columns) must still return weights,
    via SLSQP or the deterministic fallback -- never a RuntimeError."""
    rng = np.random.default_rng(11)
    n = 3000
    base = rng.normal(size=n) * 0.5
    X = np.column_stack([base, 0.999 * base, rng.random(n) * 1e-6,
                         np.full(n, 0.5), rng.random(n) * 1e-6])
    y = (rng.random(n) < 0.12).astype(int)
    w, info = e.fit_simplex_weights(X, y, "brier")
    assert abs(w.sum() - 1.0) < 1e-9 and (w >= 0.0).all()
    assert np.isfinite(info["objective"])


def test_fit_simplex_weights_rejects_bad_input():
    X, y = _signal_x()
    y_bad = (y * 2).astype(int)          # not in {0, 1}
    with pytest.raises(ValueError):
        e.fit_simplex_weights(X, y_bad, "brier")
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        e.fit_simplex_weights(X_nan, y, "brier")


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------


def _prior_stats(df: pd.DataFrame, cfg: e.EnsembleV4Config):
    tr = df["segment"].astype(str).to_numpy() == "train"
    return {p: e.fit_train_median_minmax(df.loc[tr, cfg.prior_cols[p]])
            for p in cfg.prior_cols}


def test_stack_matrix_rank_and_prior_columns():
    df = _d4_frame()
    cfg = _make_cfg()
    model_raw = {k: pd.to_numeric(df[f"p_{k}_raw"], errors="coerce")
                 .to_numpy(float) for k in cfg.base_model_keys}
    model_pct = {k: e.within_day_pct(df[f"p_{k}_raw"], df["day"])
                 for k in cfg.base_model_keys}
    prior_stats = _prior_stats(df, cfg)
    X, names, norm = e.stack_matrix(
        df, cfg, model_pct=model_pct, prior_stats=prior_stats,
        model_raw=model_raw)
    assert X.shape == (len(df), 6)            # 3 ranks + 3 priors
    assert names == ["p_tree_rank", "p_tcn_rank", "p_attn_rank",
                     "carry_norm", "trend_norm", "regime_norm"]
    assert np.isfinite(X).all()
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert set(norm) == set(names)


def test_stack_matrix_missing_prior_raises():
    df = _d4_frame()
    cfg = _make_cfg(prior_cols={"carry": "no_such_column",
                                "trend": "mkt_trend_60",
                                "regime": "x_vol_percentile_252"})
    model_pct = {k: e.within_day_pct(df[f"p_{k}_raw"], df["day"])
                 for k in cfg.base_model_keys}
    tr = df["segment"].astype(str).to_numpy() == "train"
    prior_stats = {
        "carry": e.fit_train_median_minmax(df.loc[tr, "carry_rank"]),
        "trend": e.fit_train_median_minmax(df.loc[tr, "mkt_trend_60"]),
        "regime": e.fit_train_median_minmax(df.loc[tr, "x_vol_percentile_252"]),
    }
    # stack_matrix must fail fast on an unknown F3 prior column
    with pytest.raises(ValueError):
        e.stack_matrix(df, cfg, model_pct=model_pct, prior_stats=prior_stats)


def test_stack_matrix_mix_mode_has_rank_and_raw():
    df = _d4_frame()
    cfg = _make_cfg(stack_input_mode="mix")
    model_raw = {k: pd.to_numeric(df[f"p_{k}_raw"], errors="coerce")
                 .to_numpy(float) for k in cfg.base_model_keys}
    model_pct = {k: e.within_day_pct(df[f"p_{k}_raw"], df["day"])
                 for k in cfg.base_model_keys}
    prior_stats = _prior_stats(df, cfg)
    X, names, _ = e.stack_matrix(df, cfg, model_pct=model_pct,
                                 prior_stats=prior_stats, model_raw=model_raw)
    assert X.shape[1] == 9                     # 3 rank + 3 raw + 3 priors
    assert "p_tree_rank" in names and "p_tree_raw" in names
    # raw mode: no rank columns
    cfg_raw = _make_cfg(stack_input_mode="raw")
    Xr, names_r, _ = e.stack_matrix(
        df, cfg_raw, model_pct=model_pct, prior_stats=prior_stats,
        model_raw=model_raw)
    assert "p_tree_rank" not in names_r and "p_tree_raw" in names_r
    assert Xr.shape[1] == 6


# ---------------------------------------------------------------------------
# Honest own WFCV of the stack
# ---------------------------------------------------------------------------


def test_wfcv_stack_oof_train_only_and_simplex():
    df = _d4_frame()
    cfg = _make_cfg(require_used_folds=4)
    model_pct = {k: e.within_day_pct(df[f"p_{k}_raw"], df["day"])
                 for k in cfg.base_model_keys}
    prior_stats = _prior_stats(df, cfg)
    X, names, _ = e.stack_matrix(df, cfg, model_pct=model_pct,
                                 prior_stats=prior_stats)
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(np.int64)
    oof, results = e.wfcv_stack(df, X, y, cfg)
    used = [r for r in results if r.get("used")]
    assert len(used) == 4                      # no degenerate folds here
    seg = df["segment"].astype(str).to_numpy()
    # OOF exists only on train rows (val/test never leak into fold fits)
    assert np.isnan(oof[seg != "train"]).all()
    assert np.isfinite(oof[seg == "train"]).sum() > 0
    # every used fold's weight stays on the simplex
    for r in used:
        w = np.asarray(r["weight"])
        assert abs(w.sum() - 1.0) < 1e-9 and (w >= 0.0).all()


# ---------------------------------------------------------------------------
# Conformal / veto layers
# ---------------------------------------------------------------------------


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 101, dtype=float)
    q = e.conformal_quantile(scores, 0.10)
    # ceil((100+1)*0.9)/100 = ceil(90.9)/100 = 91/100 -> 91st order stat = 91.0
    assert abs(q - 91.0) < 1e-12
    assert e.conformal_quantile([], 0.10) == float("inf")
    # tiny n: correction exceeds n -> nothing rejected
    assert e.conformal_quantile([0.5], 0.10) == float("inf")


def test_veto_quantiles_bottom_tercile():
    c = np.linspace(0.0, 1.0, 101)
    qc, qt = e.veto_quantiles(c, c, 1.0 / 3.0)
    assert abs(qc - 1.0 / 3.0) < 1e-6
    c_nan = c.copy()
    c_nan[::3] = np.nan
    qc2, _ = e.veto_quantiles(c_nan, c, 1.0 / 3.0)
    assert abs(qc2 - 1.0 / 3.0) < 0.02


# ---------------------------------------------------------------------------
# Cluster calibration
# ---------------------------------------------------------------------------


def test_cluster_calibrators_weak_cluster_fallback():
    rng = np.random.default_rng(5)
    n = 800
    p = np.clip(rng.uniform(0.02, 0.5, n), 0.001, 0.999)
    cluster = np.array(["strong"] * (n // 2) + ["weak"] * (n // 2))
    y = (rng.random(n) < (0.1 + 0.5 * p)).astype(int)
    # force the "weak" cluster far below min_pos_isotonic positives
    weak_idx = np.flatnonzero(cluster == "weak")
    y[weak_idx] = 0
    y[weak_idx[:5]] = 1
    strong_pos = int((y[cluster == "strong"] == 1).sum())
    assert strong_pos >= 30
    weak_pos = int((y[cluster == "weak"] == 1).sum())
    assert weak_pos == 5 and weak_pos < 30
    cfg = e.CalibrationConfig(method="isotonic", min_pos_isotonic=30)
    cal_map, global_cal, info = e.fit_cluster_calibrators(p, y, cluster, cfg)
    assert info["n_clusters"] == 2
    assert info["per_cluster"]["strong"]["method"] == "isotonic"
    assert info["per_cluster"]["weak"]["method"] == "global_fallback"
    # applying the map yields finite [0, 1] predictions
    out = e.apply_cluster_calibrators(p, cluster, cal_map, global_cal)
    assert np.isfinite(out).all()
    assert (out >= 0.0).all() and (out <= 1.0).all()


# ---------------------------------------------------------------------------
# Predictions frame / T0 contract
# ---------------------------------------------------------------------------


def test_predictions_frame_abstention_semantics():
    df = _d4_frame()
    cfg = _make_cfg()
    n = len(df)
    rng = np.random.default_rng(1)
    p_raw = rng.uniform(0.02, 0.5, n)
    p_cal = rng.uniform(0.02, 0.5, n)
    conf_score = 1.0 - p_cal
    conformal_reject = rng.random(n) < 0.15
    below = rng.random(n) < 0.1
    vetoed = rng.random(n) < 0.05
    rejected = conformal_reject | below | vetoed
    norm = {
        "carry_norm": rng.random(n), "trend_norm": rng.random(n),
        "regime_norm": rng.random(n),
    }
    df = df.copy()
    df["c_R"] = rng.uniform(0.02, 0.09, n)       # predictions_frame_v4 reads c_R
    out = e.predictions_frame_v4(
        df, cfg, p_raw=p_raw, p_cal_no_abstain=p_cal,
        conformal_score=conf_score, conformal_reject=conformal_reject,
        below_threshold=below, vetoed=vetoed, rejected=rejected,
        norm=norm, model_pct={"tree": rng.random(n)})
    # T0 schema columns present
    for col in ("contract_id", "day", "segment", "p_calibrated", "p_raw",
                "y", "r_multiple", "c_R", "cluster"):
        assert col in out.columns
    # abstention: rejected rows get p_calibrated == 0 exactly
    assert (out.loc[rejected, "p_calibrated"] == 0.0).all()
    assert (out.loc[~rejected, "p_calibrated"].between(0.0, 1.0)).all()
    # diagnostic column keeps the plain value
    assert np.allclose(out["p_cal_no_abstain"], p_cal)
    assert "p_tree_pct" in out.columns
    assert "conformal_score" in out.columns and "vetoed" in out.columns


# ---------------------------------------------------------------------------
# End-to-end trainer
# ---------------------------------------------------------------------------


def test_train_ens_v4_end_to_end_synthetic():
    df = _d4_frame()
    cfg = _make_cfg(require_used_folds=4)
    sec2, fams, go, cm = _env()
    res = e.train_ens_v4(df, cfg, sec2asset=sec2, families=fams,
                         cost_model=cm, go_ratios=go)
    # features: 3 ranks + 3 priors
    assert len(res.feature_names) == 6
    final = res.weight_stability.final
    assert abs(final.sum() - 1.0) < 1e-6 and (final >= 0.0).all()
    assert res.oof["n_used_folds"] == 4
    assert res.oof["coverage"] > 0.0
    # conformal quantile computed on the disjoint OOF subset
    assert np.isfinite(res.conformal["quantile"])
    assert res.conformal["n_conformal_rows"] > 0
    # veto thresholds produced
    assert np.isfinite(res.veto["carry_q"]) and np.isfinite(res.veto["trend_q"])
    # predictions cover all three segments, p_calibrated in [0, 1]
    pred = res.predictions
    assert pred is not None
    assert set(pred["segment"].astype(str)) == {"train", "val", "test"}
    assert pred["p_calibrated"].between(0.0, 1.0).all()
    assert int((pred["rejected"] == False).sum()) > 0   # noqa: E712
    assert res.threshold_result.status in ("OK", "NO_GO")
    assert set(res.cluster_ece) >= {"_overall", "c0", "c1"}


def test_train_ens_v4_require_used_folds_raises():
    df = _d4_frame()
    cfg = _make_cfg(require_used_folds=99)
    sec2, fams, go, cm = _env()
    with pytest.raises(RuntimeError):
        e.train_ens_v4(df, cfg, sec2asset=sec2, families=fams,
                       cost_model=cm, go_ratios=go)


def test_train_ens_v4_byte_determinism():
    runs: list[e.FitResultV4] = []
    for _ in range(2):
        df = _d4_frame(seed=3)
        cfg = _make_cfg(require_used_folds=4)
        sec2, fams, go, cm = _env()
        res = e.train_ens_v4(df, cfg, sec2asset=sec2, families=fams,
                             cost_model=cm, go_ratios=go)
        runs.append(res)
    a, b = runs
    assert np.array_equal(np.round(a.weight_stability.final, 12),
                          np.round(b.weight_stability.final, 12))
    assert abs(a.conformal["quantile"] - b.conformal["quantile"]) < 1e-12
    pd.testing.assert_frame_equal(a.predictions, b.predictions)


@pytest.mark.parametrize("mode", ["mix", "raw"])
def test_train_ens_v4_other_input_modes_run(mode: str):
    df = _d4_frame()
    cfg = _make_cfg(require_used_folds=4, stack_input_mode=mode)
    sec2, fams, go, cm = _env()
    res = e.train_ens_v4(df, cfg, sec2asset=sec2, families=fams,
                         cost_model=cm, go_ratios=go)
    assert abs(res.weight_stability.final.sum() - 1.0) < 1e-6
    n_feat = 9 if mode == "mix" else 6
    assert len(res.feature_names) == n_feat


# ---------------------------------------------------------------------------
# Judge integration: D5 abstention semantics survive the judge
# ---------------------------------------------------------------------------


def test_judge_validates_d4_predictions_and_abstains(eh):
    df = _d4_frame()
    cfg = _make_cfg(require_used_folds=4)
    sec2, fams, go, cm = _env()
    res = e.train_ens_v4(df, cfg, sec2asset=sec2, families=fams,
                         cost_model=cm, go_ratios=go)
    pred = res.predictions.copy()
    # judge contract: every prediction row must be valid
    val = pred[pred["segment"].astype(str) == "val"].copy()
    validated = eh.validate_predictions(val)
    assert len(validated) == len(val)
    # decision-score ranking uses p_calibrated: rejected rows (p_calibrated=0)
    # must rank strictly below any kept row on every day where both exist
    ranked = eh.rank_within_day(validated, score_col="p_calibrated")
    grouped = ranked.groupby("day")
    for _, g in grouped:
        abst = g["p_calibrated"] == 0.0
        if abst.any() and (~abst).any():
            assert g.loc[abst, "rank_within_day"].min() > \
                   g.loc[~abst, "rank_within_day"].max()
    # full judge run completes on the val segment (decision layer = p_calibrated)
    metrics = eh.judge_metrics(validated, score_col="p_calibrated",
                               selectivity=0.20)
    assert isinstance(metrics, dict)
    assert metrics["n"] == len(val)
    assert "precision" in metrics and "wilson_lb_95" in metrics
