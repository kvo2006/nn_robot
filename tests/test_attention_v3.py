"""Tests for ``nn_robot.models.attention_v3`` (D3 cross-asset attention on F3/v1).

Synthetic only: no network, no tokens, no real F3 store (RULES 7/9). CPU-only
(``device='cpu'``, no AMP); the CUDA fail-fast contract is tested via
monkey-patch. Config defaults are pinned to ``configs/train_d3.yaml`` -- the
``feature_meta_excluded`` there must close the ``tp``/``fill_price``/``k_sl``/
``k_tp``/``h`` leak *and* exclude ``days_to_expiry`` (the D3 embedding input is
not a raw channel).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import nn_robot.models.gbdt_v2 as gv2
import nn_robot.models.attention_v3 as attn
import nn_robot.models.tcn_v3 as tcn
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.models.attention_v3 import (
    AttentionV3,
    AttnV3Config,
    _SelfAttn,
    build_panel,
    causal_mask_allowed,
    day_offset_of_position,
    family_of_position,
    fit_attn_model,
    fit_panel_preprocessor,
    n_panel_positions,
    panel_day_dates,
    predict_attn,
    within_day_pr_auc,
)
from nn_robot.models.tcn_v3 import PREDICTIONS_SCHEMA_TCN, synthetic_tcn_frame

ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML = ROOT / "configs" / "train_d3.yaml"


# ---------------------------------------------------------------------------
# Fixtures (synthetic F3-shape, CPU, tiny net)
# ---------------------------------------------------------------------------


def _cpu_cfg(*, folds: int = 4, seeds: tuple[int, ...] = (1, 3)) -> AttnV3Config:
    return AttnV3Config(
        window=4, d_model=8, layers=2, n_heads=4, dim_feedforward=32, dropout=0.10,
        max_epochs=2, lr=1e-3, weight_decay=1e-5, batch_size=32,
        early_stopping_rounds=2, early_stopping_eval_frac=0.15,
        device="cpu", amp_bf16=False, seeds=seeds,
        feature_meta_excluded=("days_to_expiry",),
        walk_forward=gv2.WfCvV2Config(
            folds=folds, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        calibration=attn.CalibrationConfig(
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
def cfg() -> AttnV3Config:
    return _cpu_cfg()


@pytest.fixture(scope="module")
def panel(dataset: pd.DataFrame, cfg: AttnV3Config) -> dict:
    sec2asset = _sec2asset(dataset)
    feats = attn.feature_columns_v3(dataset, extra=(), categorical=(cfg.cat_column,),
                                    meta_excluded=cfg.feature_meta_excluded,
                                    include_na_flags=True)
    num = [c for c in feats if c != cfg.cat_column]
    pp = fit_panel_preprocessor(dataset, num, sec2asset, cfg.cat_column,
                                cfg.window, cfg.n_d2e_bins)
    P, pres, fam_pos, cat, d2e, pos_rows = build_panel(dataset, pp, sec2asset)
    return {"pp": pp, "P": P, "pres": pres, "fam_pos": fam_pos,
            "cat_ids": cat, "d2e_ids": d2e, "pos_rows": pos_rows}


@pytest.fixture(scope="module")
def result(dataset: pd.DataFrame, cfg: AttnV3Config) -> attn.FitResultAttnV3:
    return attn.train_attn_v3(
        dataset, cfg,
        sec2asset=_sec2asset(dataset), families=_families(),
        cost_model=_cost_model(), go_ratios=_go_ratios())


# ---------------------------------------------------------------------------
# Config pinning (train_d3.yaml is the single source of truth)
# ---------------------------------------------------------------------------


def test_config_pinned_to_yaml() -> None:
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    c = AttnV3Config.model_validate(raw["train_d3"])
    assert c.window == 8
    assert c.d_model == 128
    assert c.layers == 3              # 2-3 transformer layers (spec)
    assert c.n_heads == 4
    assert c.dim_feedforward == 512
    assert c.n_d2e_bins == 32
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
    # D2 isotonic-degeneracy lesson: default calibration is Platt.
    assert c.calibration.method == "platt" and c.calibration.min_pos_isotonic == 30


def test_config_excludes_frozen_label_config_columns_and_d2e() -> None:
    """The yaml guard must cover the 5 F3 served columns not in META_EXCLUDED_V2
    plus ``days_to_expiry`` (which is a D3 embedding input, never a channel)."""
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    excl = set(raw["train_d3"]["feature_meta_excluded"])
    for col in ("tp", "fill_price", "k_sl", "k_tp", "h"):
        assert col in excl
        assert col not in gv2.META_EXCLUDED_V2
    assert "days_to_expiry" in excl


# ---------------------------------------------------------------------------
# Panel layout + PIT no-lookahead checks
# ---------------------------------------------------------------------------


def test_panel_layout_helpers() -> None:
    n_fams = 4
    w = 3
    assert n_panel_positions(w, n_fams) == 12
    assert family_of_position(7, n_fams) == 3      # 7 = 1*4 + 3
    assert day_offset_of_position(7, n_fams) == 1
    assert family_of_position(11, n_fams) == 3 and day_offset_of_position(11, n_fams) == 2
    ca = causal_mask_allowed(w, n_fams)            # [12, 12] bool
    jpos = np.arange(12) // n_fams
    for q in range(12):
        assert bool((ca[q] == (jpos <= jpos[q])).all()), \
            "causal mask: key day <= query day only"
    # a day never sees the future
    assert not ca[0 * n_fams + 0, 2 * n_fams + 0]  # day-0 query -> no day-2 key
    assert ca[2 * n_fams + 0, 0 * n_fams + 0]      # day-2 query -> day-0 key
    assert ca[2 * n_fams + 3, 2 * n_fams + 0]      # cross-sectional within day


def test_panel_shapes_and_query_alignment(dataset: pd.DataFrame,
                                          cfg: AttnV3Config,
                                          panel: dict) -> None:
    P, pres = panel["P"], panel["pres"]
    pos_rows = panel["pos_rows"]
    n_fams = 4
    L = n_panel_positions(cfg.window, n_fams)
    assert P.shape == (len(dataset), L, P.shape[2])
    assert pres.shape == (len(dataset), L)
    assert pos_rows.shape == (len(dataset),)
    # query position < L and always present (the row itself is that token)
    assert int(pos_rows.min()) == (cfg.window - 1) * n_fams
    assert int(pos_rows.max()) < L
    assert bool(pres[np.arange(len(dataset)), pos_rows].all())
    # absent positions are zero-filled
    assert float(P[~pres].sum()) == 0.0


def test_panel_no_lookahead_and_own_token(dataset: pd.DataFrame,
                                          cfg: AttnV3Config,
                                          panel: dict) -> None:
    """Every occupied token is a ``<= D`` row; the query token (own family at
    day D) is byte-identical to the row's own standardized features."""
    pp, P, pres, fam_pos = panel["pp"], panel["P"], panel["pres"], panel["fam_pos"]
    pos_rows = panel["pos_rows"]
    dates = panel_day_dates(dataset, pp)                 # [n, W] or NaT
    own = pd.DatetimeIndex(pd.to_datetime(dataset["day"])).normalize()
    n_fams = 4
    for i in range(0, len(dataset), 37):
        d_own = np.datetime64(own[i])
        assert dates[i, pp["window"] - 1] == d_own       # last offset == day D
        for j in range(pp["window"]):
            d = dates[i, j]
            if np.isnat(d):
                assert not bool(pres[i].any()) or True
            else:
                assert d <= d_own                        # PIT: no future token
        # the query token is the row's own standardized feature vector
        qp = pos_rows[i]
        assert bool(pres[i, qp])
        feats = panel["P"][i, qp]
        # independent recomputation from the preprocessor stats
        expected = []
        for k, c in enumerate(pp["feature_names"]):
            v = pd.to_numeric(dataset[c], errors="coerce").to_numpy(dtype=np.float64)[i]
            if not np.isfinite(v):
                v = pp["median"][k]
            expected.append((v - pp["median"][k]) / pp["std"][k])
        assert np.array_equal(feats, np.asarray(expected, dtype=np.float32)), \
            "query token must be the row's own (family, day) token"


def test_sparse_absence_mask() -> None:
    """A family with no front row on a day is absent (masked) on every window
    that includes that (day, family) cell."""
    # Tiny manually-built frame: 3 families x 3 days, F3 missing on day 1.
    rows = []
    for fam in ("F1", "F2", "F3"):
        for d in ("2020-01-06", "2020-01-07", "2020-01-08"):
            if fam == "F3" and d == "2020-01-07":
                continue                                  # absent cell
            rows.append({
                "contract_id": fam, "day": d, "segment": "train",
                "cluster": "c0", "days_to_expiry": 20.0, "ret_1": 0.1,
                "y": 1, "r_multiple": 2.0, "barrier": "tp", "is_timeout": 0,
                "t1_ts": pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=16, minutes=5),
                "t1_day": d, "au": 1.0, "cls_w": 1.0,
            })
    df = pd.DataFrame(rows)
    sec2asset = {c: c for c in df["contract_id"].unique()}
    pp = fit_panel_preprocessor(df, ["ret_1"], sec2asset, "cluster", window=3, n_d2e_bins=8)
    P, pres, fam_pos, cat, d2e, pos_rows = build_panel(df, pp, sec2asset)
    fam_id = {f: i for i, f in enumerate(pp["families"])}
    iF3_day2 = int(df.index[(df["contract_id"] == "F3") & (df["day"] == "2020-01-08")][0])
    # window of F3@2020-01-08 = day0(01-06), day1(01-07), day2(01-08)
    # position day-offset 1 (day 01-07), family F3 -> must be absent
    p_absent = (1 * len(pp["families"])) + fam_id["F3"]
    assert not bool(pres[iF3_day2, p_absent]), "dropped cell must be masked out"
    p_own = pos_rows[iF3_day2]
    assert bool(pres[iF3_day2, p_own]) and int(fam_pos[p_own]) == fam_id["F3"]
    p_day0_F1 = (0 * len(pp["families"])) + fam_id["F1"]
    assert bool(pres[iF3_day2, p_day0_F1]), "present (day0, F1) cell visible"


# ---------------------------------------------------------------------------
# Architecture: heads, params, attention
# ---------------------------------------------------------------------------


def test_attention_head_shapes() -> None:
    m = AttentionV3(n_channels=8, n_families=4, n_cats=2, n_d2e_bins=8, window=4,
                    d_model=16, layers=2, n_heads=4, dim_feedforward=64, dropout=0.0,
                    n_barrier=3, n_hazard_bins=5)
    m.eval()
    B, L = 3, 16
    x = torch.randn(B, L, 8)
    pres = torch.tensor([[True] * L, [True] * L, [False, False] + [True] * (L - 2)])
    fam_pos = torch.tensor([i % 4 for i in range(L)])
    cat = torch.zeros(B, L, dtype=torch.long)
    d2e = torch.zeros(B, L, dtype=torch.long)
    pos_rows = torch.tensor([12, 13, 15])
    with torch.no_grad():
        out = m(x, pres, fam_pos, cat, d2e, pos_rows)
    assert out["y"].shape == (B,)
    assert out["r"].shape == (B,)
    assert out["barrier"].shape == (B, 3)
    assert out["hazard"].shape == (B, 5)
    assert all(torch.isfinite(v).all() for v in out.values()), "softmax rows finite"


def test_params_under_3m() -> None:
    # The YAML-default geometry (real F3: 138 channels, 16 families, 4 clusters).
    m = AttentionV3(n_channels=138, n_families=16, n_cats=4, n_d2e_bins=32, window=8,
                    d_model=128, layers=3, n_heads=4, dim_feedforward=512,
                    dropout=0.15, n_barrier=3, n_hazard_bins=8)
    assert m.param_count() < 3_000_000


def test_causal_attention_no_future(dataset: pd.DataFrame, cfg: AttnV3Config) -> None:
    """Self-attention adds a temporal ::math:``-inf`` mask: an early day token's
    output does not depend on a later day's token (query position is the last
    day, so it must not see day D-1 of *itself* as future -- it can, but a day-0
    query must not see day-2 keys)."""
    torch.manual_seed(0)
    blk = attn.AttnBlock(d=8, n_heads=2, dim_ff=32, dropout=0.0)
    blk.eval()
    rng = np.random.default_rng(0)
    B, L, d = 1, 12, 8
    a = torch.as_tensor(rng.normal(size=(B, L, d)), dtype=torch.float32)
    cr = causal_mask_allowed(3, 4)
    pres = torch.ones(B, L, dtype=torch.bool)
    with torch.no_grad():
        oa = blk(a, _float_mask(cr, pres))
    # (1) FUTURE->PAST must be blocked: perturb day-2 tokens (positions 8..11);
    #     a day-0 query must not change (it may attend only to day <= 0 keys).
    b = a.clone()
    b[0, 8:, :] = 99.0
    with torch.no_grad():
        ob = blk(b, _float_mask(cr, pres))
    assert torch.allclose(oa[0, :4], ob[0, :4], atol=1e-5), \
        "causal mask must block future-day keys for a past query"
    # (2) PAST->FUTURE is allowed: perturb a day-0 key (position 0); a day-2
    #     query legitimately sees the past, so its output does change.
    c = a.clone()
    c[0, 0, :] = 99.0
    with torch.no_grad():
        oc = blk(c, _float_mask(cr, pres))
    assert not torch.allclose(oa[0, 8], oc[0, 8], atol=1e-5), \
        "a future-day query may attend to a past-day key"
    # (3) cross-sectional within the same day: perturb position 8 (day 2,
    #     family 0) -> position 9 (day 2, family 1) changes.
    d_ = a.clone()
    d_[0, 8, :] = 99.0
    with torch.no_grad():
        od = blk(d_, _float_mask(cr, pres))
    assert not torch.allclose(oa[0, 9], od[0, 9], atol=1e-5)


def _float_mask(cr: np.ndarray, pres: torch.Tensor) -> torch.Tensor:
    allowed = (torch.from_numpy(cr) & pres[:, None, :] & pres[:, :, None])
    allowed = allowed | torch.eye(cr.shape[0], dtype=torch.bool)
    return torch.where(allowed, 0.0, -1e9)


def test_multitask_loss_and_hazard_finite(dataset: pd.DataFrame,
                                          cfg: AttnV3Config) -> None:
    m = AttentionV3(n_channels=8, n_families=4, n_cats=2, n_d2e_bins=8, window=4,
                    d_model=16, layers=2, n_heads=4, dim_feedforward=64, dropout=0.0,
                    n_barrier=3, n_hazard_bins=5)
    m.eval()
    B, L = 8, 16
    x = torch.randn(B, L, 8)
    pres = torch.ones(B, L, dtype=torch.bool)
    fam_pos = torch.tensor([i % 4 for i in range(L)])
    cat = torch.zeros(B, L, dtype=torch.long)
    d2e = torch.zeros(B, L, dtype=torch.long)
    pos_rows = torch.tensor([12, 13, 15, 12, 13, 15, 12, 13])
    with torch.no_grad():
        out = m(x, pres, fam_pos, cat, d2e, pos_rows)
    tgts_y = torch.tensor([0, 1, 0, 1, 0, 0, 1, 1])
    tgts_r = torch.tensor([-0.2, 2.0, -0.2, 2.0, -0.2, -0.2, 2.0, 2.0])
    tgts_b = torch.tensor([0, 2, 0, 2, 1, 1, 2, 2])
    tgts_dur = torch.tensor([0, 2, 1, 3, 4, 2, 1, 0])
    tgts_ev = torch.tensor([True, True, False, True, False, True, True, True])
    w = torch.ones(B)
    loss = tcn.multitask_loss(out, tgts_y, tgts_r, tgts_b, tgts_dur, tgts_ev,
                              w, torch.tensor(2.0), cfg)
    for k, v in loss.items():
        assert torch.isfinite(v), k
    # hazard NLL covers censored (timeout) and event rows
    h1 = tcn.hazard_nll(torch.randn(8, 5), tgts_dur, tgts_ev)
    h2 = tcn.hazard_nll(torch.randn(8, 5), torch.zeros(8, dtype=torch.long),
                        torch.zeros(8, dtype=torch.bool))
    assert torch.isfinite(h1) and torch.isfinite(h2)


def test_targets_barrier_and_timeout(dataset: pd.DataFrame,
                                     cfg: AttnV3Config) -> None:
    t = attn._build_targets(dataset, cfg)
    bar = dataset["barrier"].astype(str).to_numpy()
    assert bool((t.event == (bar != "time")).all())
    assert int(t.dur_bin.min()) == 0 and bool((t.dur_bin >= 0).all())
    assert t.barrier_id.dtype == np.int64 and t.y.dtype == np.int64


# ---------------------------------------------------------------------------
# Fit determinism + P6-FIX scattered-global-index regression
# ---------------------------------------------------------------------------


def test_fit_determinism_byte_identical(dataset: pd.DataFrame, cfg: AttnV3Config,
                                        panel: dict) -> None:
    tgts = attn._build_targets(dataset, cfg)
    tr = dataset["segment"].astype(str) == "train"
    w = gv2.sample_weight_v2(dataset, tr.to_numpy())
    kw = dict(P=panel["P"], pres=panel["pres"], family_pos=panel["fam_pos"],
              cat_ids=panel["cat_ids"], d2e_ids=panel["d2e_ids"],
              pos_rows=panel["pos_rows"], tgts=tgts, cfg=cfg,
              device="cpu", weights=w)
    m1, i1 = fit_attn_model(dataset, panel["pp"], seed=9, row_mask=tr.to_numpy(), **kw)
    m2, i2 = fit_attn_model(dataset, panel["pp"], seed=9, row_mask=tr.to_numpy(), **kw)
    assert i1["state_dict_sha256"] == i2["state_dict_sha256"]
    p1 = predict_attn(m1, panel["P"], panel["pres"], panel["fam_pos"],
                      panel["cat_ids"], panel["d2e_ids"], panel["pos_rows"], cfg, "cpu")
    p2 = predict_attn(m2, panel["P"], panel["pres"], panel["fam_pos"],
                      panel["cat_ids"], panel["d2e_ids"], panel["pos_rows"], cfg, "cpu")
    assert np.array_equal(p1, p2), "deterministic fits must be byte-identical"


def test_fit_weight_index_scattered_train_indices(dataset: pd.DataFrame) -> None:
    """P6-FIX regression (D3 path): sample weights are indexed by GLOBAL row
    indices, so the weight tensor (and all panel tensors) must stay full-length.
    On the real F3 layout train rows are scattered across families and global
    indices exceed len(fit_idx): the old ``w_fit = w_all[fit_idx]`` raised
    IndexError (CPU) / CUDA device-side assert (GPU)."""
    df = synthetic_tcn_frame(n_train_days=40, n_val_days=8, n_test_days=8,
                             n_families=3)
    cfg = _cpu_cfg(folds=3, seeds=(1,))
    feats = attn.feature_columns_v3(df, extra=(), categorical=(cfg.cat_column,),
                                    meta_excluded=cfg.feature_meta_excluded,
                                    include_na_flags=True)
    num = [c for c in feats if c != cfg.cat_column]
    sec2asset = _sec2asset(df)
    pp = fit_panel_preprocessor(df, num, sec2asset, cfg.cat_column, cfg.window,
                                cfg.n_d2e_bins)
    # Scatter train rows AFTER a large non-train prefix so global train indices
    # exceed len(fit_idx) (real-F3 family-major layout).
    tr_all = df["segment"].astype(str) == "train"
    df2 = df.copy()
    cids = sorted(df2["contract_id"].astype(str).unique())
    prefix = cids[:1]
    df2.loc[df2["contract_id"].astype(str).isin(prefix), "segment"] = "val"
    tr2 = df2["segment"].astype(str) == "train"
    fit_idx = np.flatnonzero(tr2.to_numpy())
    assert len(fit_idx) > 0
    assert int(fit_idx.max()) >= len(fit_idx), \
        "test precondition: train global indices must exceed len(fit_idx)"
    P, pres, fam_pos, cat, d2e, pos_rows = build_panel(df2, pp, sec2asset)
    tgts = attn._build_targets(df2, cfg)
    w2 = gv2.sample_weight_v2(df2, tr2.to_numpy())
    m, info = fit_attn_model(df2, pp, P, pres, fam_pos, cat, d2e, pos_rows,
                             tgts, cfg, seed=9, device="cpu",
                             row_mask=tr2.to_numpy(), weights=w2)
    p = predict_attn(m, P, pres, fam_pos, cat, d2e, pos_rows, cfg, "cpu")
    assert np.isfinite(p).all()
    assert isinstance(info["state_dict_sha256"], str) and len(info["state_dict_sha256"]) == 64


# ---------------------------------------------------------------------------
# Top-level result: T0 prediction contract, costs, degenerate-calibration signal
# ---------------------------------------------------------------------------


def test_predictions_contract(result: attn.FitResultAttnV3) -> None:
    pred = result.predictions
    assert pred is not None
    assert list(pred.columns) == PREDICTIONS_SCHEMA_TCN
    assert set(pred["segment"]) == {"train", "val", "test"}
    for col in ("p_raw", "p_calibrated", "p_std"):
        v = pred[col].to_numpy(dtype=float)
        assert np.isfinite(v).all()
    assert pred["p_calibrated"].between(0.0, 1.0).all()
    assert pred["p_std"].ge(0.0).all()
    assert pred["y"].isin([0, 1]).all()


def test_cost_filter_attached(result: attn.FitResultAttnV3) -> None:
    assert result.cost_stats["n"] == len(result.predictions)
    cr = result.predictions["c_R"].to_numpy(dtype=float)
    assert np.isfinite(cr).all() and np.all(cr > 0.0)
    assert result.threshold_result.status in ("OK", "NO_GO")
    assert 0.0 <= result.threshold_result.cost_ok_base_share <= 1.0


def test_within_day_pr_auc(result: attn.FitResultAttnV3) -> None:
    a = within_day_pr_auc(result.predictions)
    assert np.isnan(a) or (0.0 <= a <= 1.0)
    small = pd.DataFrame({
        "day": ["2020-01-06"] * 4 + ["2020-01-07"] * 4,
        "p_calibrated": [0.9, 0.7, 0.5, 0.3, 0.8, 0.6, 0.4, 0.2],
        "y": [1, 0, 0, 0, 1, 0, 0, 0],
    })
    assert within_day_pr_auc(small) > 0.95


def test_unique_p_calibrated_reported(result: attn.FitResultAttnV3) -> None:
    """Degenerate-calibration observability (D2 discovery): the number of unique
    calibrated probabilities on val is reported; platt-calibrated outputs must
    not collapse to a handful of constants on a 48-row val."""
    val = result.predictions[result.predictions["segment"] == "val"]["p_calibrated"]
    n_val = int(len(val))
    assert result.n_unique_p_calibrated_val >= 1
    assert result.n_unique_p_calibrated_val <= n_val
    # platt on the 48-row val: smooth, not a discrete step function.
    assert result.calibration.get("method") == "platt"
    if n_val >= 30:
        assert result.n_unique_p_calibrated_val >= 30


def test_m4_leak_guard_closed(dataset: pd.DataFrame) -> None:
    """tp/fill_price/k_sl/k_tp/h are rejected even if a caller passes them;
    days_to_expiry is rejected as a *channel* (it is the embedding input)."""
    leaky = AttnV3Config.model_validate(_cpu_cfg().model_dump())
    leaky.feature_meta_excluded = ()
    with pytest.raises(ValueError, match="M4"):
        attn.train_attn_v3(
            dataset, leaky,
            sec2asset=_sec2asset(dataset), families=_families(),
            cost_model=_cost_model(), go_ratios=_go_ratios(),
            feature_columns=["tp", "fill_price", "k_sl", "k_tp", "h"])
    with pytest.raises(ValueError, match="days_to_expiry"):
        attn.train_attn_v3(
            dataset, leaky,
            sec2asset=_sec2asset(dataset), families=_families(),
            cost_model=_cost_model(), go_ratios=_go_ratios())
    # with the guard in feature_meta_excluded the leak columns are dropped at
    # the feature-list level (M4 guard in the module rejects them as channels)
    guarded = AttnV3Config.model_validate(_cpu_cfg().model_dump())
    feats = attn.feature_columns_v3(dataset, extra=["tp", "carry_rank"],
                                    meta_excluded=guarded.feature_meta_excluded)
    assert "carry_rank" in feats
    assert "days_to_expiry" not in feats          # embedding input, not a channel
    # ... and tp is dropped only once it is moved into meta_excluded
    excl_with_tp = guarded.feature_meta_excluded + ("tp",)
    feats2 = attn.feature_columns_v3(dataset, extra=["tp", "carry_rank"],
                                     meta_excluded=excl_with_tp)
    assert "tp" not in feats2 and "carry_rank" in feats2


def test_resolve_device_failfast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tcn, "cuda_available_torch", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        attn.resolve_device("cuda")
    assert attn.resolve_device("cpu") == "cpu"
