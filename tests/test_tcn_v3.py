"""Tests for ``nn_robot.models.tcn_v3`` (D2 dilated-causal TCN on F3/v1).

Synthetic only: no network, no tokens, no real F3 store (RULES 7/9). CPU-only
(``device='cpu'``, no AMP); the CUDA fail-fast contract is tested via
monkey-patch. Config defaults are pinned to ``configs/train_d2.yaml`` -- the
``feature_meta_excluded`` there must still close the ``tp``/``fill_price``/
``k_sl``/``k_tp``/``h`` leak that the raw F3 ``schema`` would otherwise feed
into the D1-style manifest resolution (this is asserted, not assumed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import nn_robot.models.gbdt_v2 as gv2
import nn_robot.models.tcn_v3 as tcn
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.models.tcn_v3 import (
    PREDICTIONS_SCHEMA_TCN,
    TcnTargets,
    TcnV3,
    TcnV3Config,
    _CausalBlock,
    barrier_id_map,
    build_sequences,
    ensemble_stats,
    fit_sequence_preprocessor,
    fit_tcn_model,
    gpu_info,
    hazard_nll,
    multitask_loss,
    predict_tcn,
    resolve_device,
    synthetic_tcn_frame,
    time_to_barrier_targets,
    window_day_dates,
    within_day_pr_auc,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML = ROOT / "configs" / "train_d2.yaml"


# ---------------------------------------------------------------------------
# Fixtures (synthetic F3-shape, CPU, tiny net)
# ---------------------------------------------------------------------------


def _cpu_cfg(*, folds: int = 4, seeds: tuple[int, ...] = (1, 3)) -> TcnV3Config:
    return TcnV3Config(
        window=6, d_model=8, blocks=2, kernel=3, dropout=0.10,
        max_epochs=2, lr=1e-3, weight_decay=1e-5, batch_size=32,
        early_stopping_rounds=2, early_stopping_eval_frac=0.15,
        device="cpu", amp_bf16=False, seeds=seeds,
        walk_forward=gv2.WfCvV2Config(
            folds=folds, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        calibration=__import__("nn_robot.models.baselines",
                               fromlist=["CalibrationConfig"]).CalibrationConfig(
                                   method="platt", min_pos_isotonic=30),
        baselines=gv2.BaselinesV2Config(always_long=True, random_seeds=(11, 17)),
    )


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return synthetic_tcn_frame(n_train_days=50, n_val_days=15, n_test_days=15,
                               n_families=4)


def _families(n: int = 4) -> dict[str, tuple[float, float]]:
    return {f"C{i + 1}": (1.0, 3.88) for i in range(n)}


def _go_ratios(n: int = 4) -> dict[str, float]:
    return {f"C{i + 1}": 0.15 for i in range(n)}


def _sec2asset(df: pd.DataFrame) -> dict[str, str]:
    return {c: c for c in df["contract_id"].unique()}


def _cost_model() -> CostModel:
    return CostModel(CostsConfig(
        commission_basis="margin", max_cost_r=0.10,
        entry_bps=2.0, stop_market_bps=10.0))


@pytest.fixture(scope="module")
def cfg() -> TcnV3Config:
    return _cpu_cfg()


@pytest.fixture(scope="module")
def input_matrix(dataset: pd.DataFrame) -> dict:
    pp = fit_sequence_preprocessor(dataset, ["carry_rank", "ret_1", "vol_atr"],
                                   "cluster", window=6)
    X, cat_ids = build_sequences(dataset, pp)
    return {"pp": pp, "X": X, "cat_ids": cat_ids}


@pytest.fixture(scope="module")
def result(dataset: pd.DataFrame, cfg: TcnV3Config) -> tcn.FitResultTcnV3:
    return tcn.train_tcn_v3(
        dataset, cfg,
        sec2asset=_sec2asset(dataset), families=_families(),
        cost_model=_cost_model(), go_ratios=_go_ratios())


# ---------------------------------------------------------------------------
# Config pinning (train_d2.yaml is the single source of truth)
# ---------------------------------------------------------------------------


def test_config_pinned_to_yaml() -> None:
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    c = TcnV3Config.model_validate(raw["train_d2"])
    assert c.window == 90
    assert c.d_model == 128
    assert c.blocks == 7            # 6-8 dilated causal blocks
    assert c.kernel == 3
    assert c.dropout == pytest.approx(0.15)
    assert c.max_epochs == 30
    assert c.device == "cuda"
    assert c.amp_bf16 is True
    assert c.seeds == (7, 11, 15, 19, 23)
    assert c.hazard_bins == 8
    assert c.barrier_classes == ("sl", "time", "tp")
    wf = c.walk_forward
    assert (wf.folds, wf.purge_trading_days, wf.embargo_trading_days) == (7, 7, 5)
    assert wf.min_train_fraction == pytest.approx(0.10)
    assert wf.require_used_folds == 6
    th = c.threshold
    assert th.target_trades_per_month == (6, 10)
    assert th.min_precision == pytest.approx(0.70)
    assert th.max_selectivity == pytest.approx(0.0250)
    assert th.cost_r_max == pytest.approx(0.10)
    assert c.calibration.method == "isotonic" and c.calibration.min_pos_isotonic == 30


def test_config_excludes_frozen_label_config_columns() -> None:
    """The yaml guard must cover the 5 F3 served columns not in META_EXCLUDED_V2."""
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    excl = set(raw["train_d2"]["feature_meta_excluded"])
    for col in ("tp", "fill_price", "k_sl", "k_tp", "h"):
        assert col in excl
        assert col not in gv2.META_EXCLUDED_V2


# ---------------------------------------------------------------------------
# PIT sequence builder (no-lookahead on concrete dates)
# ---------------------------------------------------------------------------


def _window_reference_dates(dataset: pd.DataFrame, w: int, i: int) -> np.ndarray:
    """Brute-force PIT reference, independent of ``window_day_dates``: the last
    ``w`` decision days of the same contract that are **on or before** row
    ``i``'s own decision day (ascending; unique (contract, day) rows make this
    well-defined). Future days of the contract must NOT be visible.
    """
    day = pd.DatetimeIndex(pd.to_datetime(dataset["day"])).normalize().to_numpy(
        dtype="datetime64[ns]")
    cid = dataset["contract_id"].astype(str).to_numpy()
    subs = day[(cid == cid[i]) & (day <= np.datetime64(day[i]))]
    subs = subs[np.argsort(subs, kind="stable")]
    return subs[-int(w):] if len(subs) >= w else subs


def test_window_no_lookahead_and_monotonic(dataset: pd.DataFrame) -> None:
    w = 6
    dates = window_day_dates(dataset, w)
    assert dates.shape == (len(dataset), w)
    own = pd.DatetimeIndex(pd.to_datetime(dataset["day"])).normalize()
    for i in range(len(dataset)):
        row = dates[i]
        d_own = np.datetime64(own[i])
        assert row[-1] == d_own                    # current decision day at pos w-1
        valid = ~np.isnat(row)
        n_valid = int(valid.sum())
        ref = _window_reference_dates(dataset, w, i)
        assert n_valid == len(ref)
        # no future rows, right-aligned against the brute-force reference
        assert np.array_equal(row[valid], ref.astype("datetime64[ns]"))
        # strictly increasing (unique (contract, day) rows) -> no repeats, PIT
        assert bool((np.diff(row[valid]) > np.timedelta64(0, "ns")).all())
        # every window element is on or before the decision day
        assert bool((row[valid] <= d_own).all())


# ---------------------------------------------------------------------------
# Purged WFCV: purity / purge / embargo on concrete fold masks
# ---------------------------------------------------------------------------


def test_wfcv_folds_purge_embargo_purity(dataset: pd.DataFrame) -> None:
    seg = dataset["segment"].astype(str).to_numpy()
    cfg = gv2.WfCvV2Config(folds=4, purge_trading_days=7, embargo_trading_days=5,
                           min_train_fraction=0.05, require_used_folds=0)
    folds = gv2.wf_cv_folds_v2(dataset, cfg)
    days = pd.to_datetime(dataset["day"]).dt.normalize()
    ordered = pd.DatetimeIndex(days).unique().sort_values()
    ord_map = {d: i for i, d in enumerate(ordered)}
    ords = np.array([ord_map[d] for d in days])
    used = [(tm, em, info) for (tm, em, info) in folds if info["used"]]
    assert len(used) > 0
    for tm, em, info in used:
        assert not bool((tm & em).any()), "train/eval must be disjoint"
        assert bool((tm & (seg != "train")).sum() == 0), "train masks are train-only"
        assert bool((em & (seg != "train")).sum() == 0), "eval masks are train-only"
        if bool(tm.sum()) and bool(em.sum()):
            gap = int(ords[em].min()) - int(ords[tm].max())
            assert gap >= cfg.purge_trading_days, \
                f"purge/embargo boundary gap {gap} < {cfg.purge_trading_days}"


def test_wfcv_oof_covers_train_rows(result: tcn.FitResultTcnV3) -> None:
    # On the tiny 4-fold synthetic fixture the warm-up prefix + min_train_fraction
    # leave only a fraction of train rows inside a *used* eval fold (0.4 here);
    # the invariant that matters: oof covers at least one used fold, is finite,
    # and used-fold AUC-PR is a real number (real F3 run => ~all train rows).
    assert 0.0 < result.oof["coverage"] <= 1.0
    assert result.wf_n_used_folds >= 1
    assert all(np.isfinite(f.get("aucpr")) if f.get("used")
               else True for f in result.wf_fold_results)


# ---------------------------------------------------------------------------
# Causal dilated conv: step t can never see t+1
# ---------------------------------------------------------------------------


def test_causal_block_no_future(dataset: pd.DataFrame) -> None:
    torch.manual_seed(0)
    blk = _CausalBlock(d=8, kernel=3, dilation=1, dropout=0.0)
    blk.eval()
    rng = np.random.default_rng(0)
    a = torch.as_tensor(rng.normal(size=(1, 12, 8)), dtype=torch.float32)
    b = a.clone()
    b[0, 5, :] = 99.0                     # perturb input at step 5
    with torch.no_grad():
        oa = blk(a)
        ob = blk(b)
    # causal: outputs at steps 0..4 must not depend on input step 5
    assert torch.allclose(oa[0, :5], ob[0, :5], atol=1e-5)
    # residual + pad keep length
    assert oa.shape == a.shape
    # a deeper dilated block too
    torch.manual_seed(1)
    blk2 = _CausalBlock(d=8, kernel=3, dilation=4, dropout=0.0)
    blk2.eval()
    cc = torch.as_tensor(rng.normal(size=(1, 12, 8)), dtype=torch.float32)
    with torch.no_grad():
        assert blk2(cc).shape == cc.shape


# ---------------------------------------------------------------------------
# Architecture: heads, params, multi-task loss
# ---------------------------------------------------------------------------


def test_tcn_head_shapes() -> None:
    m = TcnV3(n_channels=8, n_cats=4, d_model=16, blocks=2, kernel=3, dropout=0.0,
              n_barrier=3, n_hazard_bins=5)
    m.eval()
    x = torch.randn(3, 20, 8)
    cat = torch.tensor([0, 1, 2])
    with torch.no_grad():
        out = m(x, cat)
    assert out["y"].shape == (3,)
    assert out["r"].shape == (3,)
    assert out["barrier"].shape == (3, 3)
    assert out["hazard"].shape == (3, 5)


def test_params_under_2m() -> None:
    m = TcnV3(n_channels=139, n_cats=4, d_model=128, blocks=7, kernel=3,
              dropout=0.15, n_barrier=3, n_hazard_bins=8)
    assert m.param_count() < 2_000_000


def test_multitask_loss_and_hazard_finite(dataset: pd.DataFrame, cfg: TcnV3Config) -> None:
    m = TcnV3(n_channels=8, n_cats=4, d_model=16, blocks=2, kernel=3, dropout=0.0,
              n_barrier=3, n_hazard_bins=5)
    m.eval()
    x = torch.randn(8, 20, 8)
    cat = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    with torch.no_grad():
        out = m(x, cat)
    tgts_y = torch.tensor([0, 1, 0, 1, 0, 0, 1, 1])
    tgts_r = torch.tensor([-0.2, 2.0, -0.2, 2.0, -0.2, -0.2, 2.0, 2.0])
    tgts_b = torch.tensor([0, 2, 0, 2, 1, 1, 2, 2])
    tgts_dur = torch.tensor([0, 2, 1, 3, 4, 2, 1, 0])
    tgts_ev = torch.tensor([True, True, False, True, False, True, True, True])
    w = torch.ones(8)
    loss = multitask_loss(out, tgts_y, tgts_r, tgts_b, tgts_dur, tgts_ev, w,
                          torch.tensor(2.0), cfg)
    for k, v in loss.items():
        assert torch.isfinite(v), k
        assert v.ndim == 0, k
    # hazard NLL standalone (all-censored + mixed) stays finite
    logits = torch.randn(8, 5)
    h1 = hazard_nll(logits, tgts_dur, tgts_ev)
    h2 = hazard_nll(logits, torch.zeros(8, dtype=torch.long), torch.zeros(8, dtype=torch.bool))
    assert torch.isfinite(h1) and torch.isfinite(h2)


def test_time_to_barrier_targets(dataset: pd.DataFrame) -> None:
    dur, ev = time_to_barrier_targets(dataset, hazard_bins=5)
    assert dur.shape == (len(dataset),) and ev.shape == (len(dataset),)
    bar = dataset["barrier"].astype(str).to_numpy()
    assert bool((ev == (bar != "time")).all())
    assert int(dur.min()) == 0
    # timeout rows are censored -> event False
    m = bar == "time"
    assert bool((ev[m] == False).all())  # noqa: E712
    assert bool((dur >= 0).all())


# ---------------------------------------------------------------------------
# Ensemble: mean/std across seeds + freshwater determinism
# ---------------------------------------------------------------------------


def test_ensemble_stats() -> None:
    s = ensemble_stats([np.array([0.2, 0.8]), np.array([0.4, 0.6]),
                        np.array([0.3, 0.5])])
    assert s["n_seeds"] == 3
    assert np.allclose(s["mean"], [0.3, 0.63333333])
    assert np.allclose(s["std"], np.std(np.column_stack(
        [[0.2, 0.8], [0.4, 0.6], [0.3, 0.5]]), axis=1, ddof=0))
    single = ensemble_stats([np.array([0.9, 0.1])])
    assert np.allclose(single["std"], 0.0)


def test_fit_determinism_byte_identical(dataset: pd.DataFrame, cfg: TcnV3Config,
                                        input_matrix: dict) -> None:
    pp, X, cat_ids = input_matrix["pp"], input_matrix["X"], input_matrix["cat_ids"]
    tgts = TcnTargets(
        y=pd.to_numeric(dataset["y"]).to_numpy(dtype=np.int64),
        r=pd.to_numeric(dataset["r_multiple"]).to_numpy(dtype=np.float64),
        barrier_id=np.array([barrier_id_map(cfg.barrier_classes)[b] for b in
                             dataset["barrier"].astype(str)]),
        dur_bin=np.zeros(len(dataset), dtype=np.int64),
        event=np.zeros(len(dataset), dtype=bool))
    tr = dataset["segment"].astype(str) == "train"
    w = gv2.sample_weight_v2(dataset, tr.to_numpy())
    m1, i1 = fit_tcn_model(dataset, pp, X, cat_ids, tgts, cfg, seed=9, device="cpu",
                           row_mask=tr.to_numpy(), weights=w)
    m2, i2 = fit_tcn_model(dataset, pp, X, cat_ids, tgts, cfg, seed=9, device="cpu",
                           row_mask=tr.to_numpy(), weights=w)
    assert i1["state_dict_sha256"] == i2["state_dict_sha256"]
    p1 = predict_tcn(m1, X, cat_ids, cfg, "cpu")
    p2 = predict_tcn(m2, X, cat_ids, cfg, "cpu")
    assert np.array_equal(p1, p2), "deterministic fits must be byte-identical"


def test_different_seeds_give_different_probs(dataset: pd.DataFrame,
                                              cfg: TcnV3Config,
                                              input_matrix: dict) -> None:
    pp, X, cat_ids = input_matrix["pp"], input_matrix["X"], input_matrix["cat_ids"]
    tr = dataset["segment"].astype(str) == "train"
    w = gv2.sample_weight_v2(dataset, tr.to_numpy())
    tgts = TcnTargets(
        y=np.ones(len(dataset), dtype=np.int64),
        r=np.zeros(len(dataset), dtype=np.float64),
        barrier_id=np.zeros(len(dataset), dtype=np.int64),
        dur_bin=np.zeros(len(dataset), dtype=np.int64),
        event=np.ones(len(dataset), dtype=bool))
    pa = []
    for seed in (5, 6):
        m, _ = fit_tcn_model(dataset, pp, X, cat_ids, tgts, cfg, seed=seed,
                             device="cpu", row_mask=tr.to_numpy(), weights=w)
        pa.append(predict_tcn(m, X, cat_ids, cfg, "cpu"))
    assert not np.allclose(pa[0], pa[1], atol=0.0)


def test_fit_weight_index_scattered_train_indices() -> None:
    """P6-FIX regression: sample weights are indexed by GLOBAL row indices, so
    the weight tensor must stay full-length. On the real F3 layout train rows are
    scattered across contracts and global indices exceed len(fit_idx): the old
    ``w_fit = w_all[fit_idx]; w_fit[chunk]`` raised IndexError (CPU) / CUDA
    device-side assert (GPU). Rebuild a frame where train rows start after a large
    non-train prefix, then a full fit must complete.
    """
    df = synthetic_tcn_frame(n_train_days=40, n_val_days=8, n_test_days=8,
                             n_families=3)
    cfg = _cpu_cfg(folds=3, seeds=(1,))
    feats = tcn.feature_columns_v3(df, extra=())
    pp = tcn.fit_sequence_preprocessor(df, feats, cfg.cat_column, cfg.window)
    X, cat_ids = tcn.build_sequences(df, pp)
    tgts = TcnTargets(
        y=pd.to_numeric(df["y"]).to_numpy(dtype=np.int64),
        r=pd.to_numeric(df["r_multiple"]).to_numpy(dtype=np.float64),
        barrier_id=np.array([barrier_id_map(cfg.barrier_classes)[b] for b in
                             df["barrier"].astype(str)]),
        dur_bin=np.zeros(len(df), dtype=np.int64),
        event=df["barrier"].astype(str).ne("time").to_numpy())
    # Scatter train rows AFTER a large non-train prefix so global train indices
    # exceed the number of train rows (real-F3 contract-major layout).
    df2 = df.copy()
    cids = sorted(df2["contract_id"].astype(str).unique())
    prefix = cids[:1]                       # first contract(s) -> not train
    df2.loc[df2["contract_id"].astype(str).isin(prefix), "segment"] = "val"
    tr2 = df2["segment"].astype(str) == "train"
    fit_idx = np.flatnonzero(tr2.to_numpy())
    assert len(fit_idx) > 0
    assert int(fit_idx.max()) >= len(fit_idx), (
        "test precondition: train global indices must exceed len(fit_idx)")
    w2 = gv2.sample_weight_v2(df2, tr2.to_numpy())
    m, info = fit_tcn_model(df2, pp, X, cat_ids, tgts, cfg, seed=9,
                            device="cpu", row_mask=tr2.to_numpy(), weights=w2)
    p = predict_tcn(m, X, cat_ids, cfg, "cpu")
    assert np.isfinite(p).all()
    assert isinstance(info["state_dict_sha256"], str) and len(info["state_dict_sha256"]) == 64



# ---------------------------------------------------------------------------
# Top-level result: T0 prediction contract, costs, within-day ranking, guards
# ---------------------------------------------------------------------------


def test_predictions_contract(result: tcn.FitResultTcnV3) -> None:
    pred = result.predictions
    assert pred is not None
    assert list(pred.columns) == PREDICTIONS_SCHEMA_TCN
    assert set(pred["segment"]) == {"train", "val", "test"}
    assert len(pred) == int((pred["segment"].isin(["train", "val", "test"])).sum())
    for col in ("p_raw", "p_calibrated", "p_std"):
        v = pred[col].to_numpy(dtype=float)
        assert np.isfinite(v).all()
    assert pred["p_calibrated"].between(0.0, 1.0).all()
    assert pred["p_std"].ge(0.0).all()
    assert pred["y"].isin([0, 1]).all()
    assert pred["cluster"].eq(pred["cluster"].astype(str)).all()


def test_cost_filter_attached(result: tcn.FitResultTcnV3) -> None:
    assert result.cost_stats["n"] == len(result.predictions)
    cr = result.predictions["c_R"].to_numpy(dtype=float)
    assert np.isfinite(cr).all()
    assert np.all(cr > 0.0)
    assert result.threshold_result.status in ("OK", "NO_GO")
    # cost_ok share on all-val is a fraction in [0, 1] (cost filter not applied
    # yet); the threshold module applies c_R <= cost_r_max after ranking.
    assert 0.0 <= result.threshold_result.cost_ok_base_share <= 1.0


def test_within_day_pr_auc(result: tcn.FitResultTcnV3) -> None:
    pred = result.predictions
    a = within_day_pr_auc(pred)
    assert np.isnan(a) or (0.0 <= a <= 1.0)
    # a crafted frame with a perfect within-day signal ranks at the top
    small = pd.DataFrame({
        "day": ["2020-01-06"] * 4 + ["2020-01-07"] * 4,
        "p_calibrated": [0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2],
        "y": [1, 0, 0, 0, 1, 0, 0, 0],
    })
    assert within_day_pr_auc(small) > 0.95


def test_m4_leak_guard_closed(dataset: pd.DataFrame) -> None:
    """tp/fill_price/k_sl/k_tp/h are rejected even if a caller passes them."""
    leaky = TcnV3Config.model_validate(_cpu_cfg().model_dump())
    leaky.feature_meta_excluded = ()               # caller forgot the guard
    with pytest.raises(ValueError, match="M4"):
        tcn.train_tcn_v3(
            dataset, leaky,
            sec2asset=_sec2asset(dataset), families=_families(),
            cost_model=_cost_model(), go_ratios=_go_ratios(),
            feature_columns=["tp", "fill_price", "k_sl", "k_tp", "h"])
    # with the guard in feature_meta_excluded the columns are dropped, no raise
    guarded = TcnV3Config.model_validate(_cpu_cfg().model_dump())
    guarded.feature_meta_excluded = ("tp", "fill_price", "k_sl", "k_tp", "h")
    feats = tcn.feature_columns_v3(dataset, extra=["tp", "carry_rank"],
                                   meta_excluded=guarded.feature_meta_excluded)
    assert "tp" not in feats and "carry_rank" in feats


def test_resolve_device_failfast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tcn, "cuda_available_torch", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")
    assert resolve_device("cpu") == "cpu"


def test_gpu_info_dict() -> None:
    info = gpu_info()
    assert isinstance(info, dict)
    if info.get("available"):
        assert "name" in info and "vram_total_bytes" in info
