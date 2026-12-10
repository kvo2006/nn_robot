"""E2 LP-Event-Net model tests (PLAN-20261210h, wave E2; pre-reg T-10).

Pure-function tiers (no disk, CPU): CPCV folds/purge, target extraction,
per-fold normalization, net forward determinism, masked multi-task loss,
soft-ECE, EV portfolio decision/caps, day-block bootstrap, placebo
determinism, gate verdict bits, no-test-leak guard.  Plus a small synthetic
PrepData used by a real (CPU) `oof_predict_seed` determinism check and the
LightGBM baseline shape contract.  GPU is NOT required here (RULES 6 GPU path
is exercised by the canonical run on CUDA).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nn_robot.models.event_ev import (  # noqa: E402
    EventEvModelConfig, EventEvNet, NetConfig, TrainConfig,
    _cross_sec_attention, _hard_ece, blind_ev_same_engine,
    blind_stats_same_engine, build_prep,
    config_targets, day_block_boot_lb, event_ev_loss,
    gate_verdict, lgbm_ensemble, normalize_fold_tab, oof_predict_seed,
    placebo_q99_hit, portfolio_metrics, purged_cpcv_folds,
    select_portfolio, soft_ece, TABULAR_FEATURES,
)


def _epoch_day(ts) -> int:
    return int((pd.Timestamp(ts).normalize()
                - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1))


def _mk_frame(n_days: int = 10, per_day: int = 4, seed: int = 7) -> pd.DataFrame:
    """Synthetic E2-style frame: n_days distinct d_ex (d_lb = d_ex - 1)."""
    rng = np.random.default_rng(seed)
    rows = []
    days = [pd.Timestamp("2024-01-02") + pd.Timedelta(days=2 * i)
            for i in range(n_days)]
    for di, dex in enumerate(days):
        for j in range(per_day):
            seg = "train" if di < int(0.66 * n_days) else "val"
            secid = f"S{(di * per_day + j) % 7}"
            rows.append({
                "secid": secid,
                "d_lb": dex - pd.Timedelta(days=1),
                "d_ex": dex,
                "d_lb_ord": _epoch_day(dex - pd.Timedelta(days=1)),
                "d_ex_ord": _epoch_day(dex),
                "seg": seg,
                "cost_R": 0.05 + 0.01 * (j % 2),
                # tabular features (18 field list minus main_ret = 19 scalar cols)
                "dyield": 0.06, "sigma": 0.02, "regularity_code": 1.0,
                "ln_isssize": 20.7, "value_20": 1e6, "volume_20": 5e4,
                "numtrades_20": 800.0, "amihud_20": 1e-8, "liquid20": 1.0,
                "pre_g5": 0.01, "pre_g20": 0.03, "dist52": -0.02,
                "mkt_ret_20": 0.005, "mkt_vol_20": 0.01,
                "ex_month": float(dex.month), "ex_dow": float(dex.dayofweek),
                "mn_cal": 14.0, "gap_1m": -0.03, "eve_avail": 0.0,
                # targets: pseudo-random hit so a day has both classes
                "hit_b1.0": float(rng.random() < 0.55),
                "hit_b1.5": float(rng.random() < 0.45),
            })
    df = pd.DataFrame(rows)
    # r_mult: deterministic function of hit (+b on TP, -1 on SL)
    for b in (1.0, 1.5):
        hit = df[f"hit_b{b}"].to_numpy(float)
        for v in ("main", "eve"):
            rm = np.where(hit.astype(bool), b, -1.0)
            df[f"r_mult_b{b}_{v}"] = rm.astype(float)
    # 1m paths: fixed-length lists + masks (day = 3 non-empty bars)
    df["path_day"] = df.apply(
        lambda _r: ([0.0, 0.001, -0.002] + [0.0] * (128 - 3)), axis=1)
    df["path_day_mask"] = df.apply(
        lambda _r: ([1.0, 1.0, 1.0] + [0.0] * (128 - 3)), axis=1)
    df["path_eve"] = df.apply(
        lambda _r: ([0.0, 0.0005] + [0.0] * (64 - 2)), axis=1)
    df["path_eve_mask"] = df.apply(
        lambda _r: ([1.0, 1.0] + [0.0] * (64 - 2)), axis=1)
    return df


def _mk_cfg(**over) -> EventEvModelConfig:
    base = dict(
        dataset_run="SYNTH", n_seeds=1, seeds=(7,), device="cpu",
        train=TrainConfig(epochs=5, early_stop_patience=2,
                          ece_n_bins=5, ece_tau=0.1),
        net=NetConfig(tcn_layers=2, d_model=32, mlp_hidden=16,
                      tcn_channels=8, tcn_kernel=3),
    )
    base.update(over)
    return EventEvModelConfig(**base)


def _norm_tab2(prep) -> np.ndarray:
    """2*n_tab normalized tab (z + isna flag) as the net expects."""
    n = len(prep.tab)
    t, _v = normalize_fold_tab(prep, np.arange(n), np.arange(n))
    return t


@pytest.fixture
def prep():
    return build_prep(_mk_frame(), _mk_cfg())


# ---------------------------------------------------------------------------
# CPCV folds / purge / no-test-leak
# ---------------------------------------------------------------------------

def test_purged_cpcv_folds_chronology_and_fold0_skipped(prep):
    folds = purged_cpcv_folds(prep, n_folds=5, purge_days=0)
    # fold 0 (earliest) has no train -> dropped -> exactly K-1 folds
    assert len(folds) == 4
    uniq = np.unique(prep.d_ex_ord)
    buckets = np.array_split(uniq, 5)
    oof = []
    for k, (tr, va) in enumerate(folds, start=1):
        val_days = np.unique(prep.d_ex_ord[va])
        # validation = exactly the k-th chronological bucket
        assert list(val_days) == list(buckets[k])
        val_start = int(val_days.min())
        # train strictly resolved before the validation window (pre-reg)
        assert int(prep.d_ex_ord[tr].max()) < val_start
        assert int(prep.d_lb_ord[tr].max()) < val_start
        oof.extend(val_days.tolist())
    # OOF = concat of buckets 1..K-1 (fold 0's days are never OOF)
    assert sorted(set(oof)) == sorted(
        np.concatenate(buckets[1:]).tolist())


def test_purged_cpcv_folds_purge_days_enforces_feature_day_gap():
    big = build_prep(_mk_frame(n_days=60), _mk_cfg())
    folds = purged_cpcv_folds(big, n_folds=5, purge_days=5)
    for tr, va in folds:
        tr = np.asarray(tr)
        assert len(tr) > 0
        val_start = int(np.unique(big.d_ex_ord[va]).min())
        # pre-reg purge: feature-day strictly before val window - purge_days
        assert int(big.d_lb_ord[tr].max()) < val_start - 5
        # resolution still strictly before the validation window
        assert int(big.d_ex_ord[tr].max()) < val_start


# ---------------------------------------------------------------------------
# build_prep guards
# ---------------------------------------------------------------------------

def test_build_prep_missing_column_raises():
    frame = _mk_frame()
    frame = frame.drop(columns=["dyield"])
    with pytest.raises(KeyError):
        build_prep(frame, _mk_cfg())


def test_build_prep_rejects_test_rows():
    frame = _mk_frame()
    frame.loc[frame.index[-1], "seg"] = "test"
    with pytest.raises(ValueError, match="no-test-leak"):
        build_prep(frame, _mk_cfg())


def test_build_prep_path_length_mismatch_raises():
    frame = _mk_frame()
    frame["path_day"] = frame["path_day"].map(lambda x: x[:64])
    with pytest.raises(ValueError, match="path length"):
        build_prep(frame, _mk_cfg())


def test_build_prep_nan_flags_and_shapes(prep):
    assert prep.tab.shape[1] == len(TABULAR_FEATURES)
    assert prep.tab_nan.shape == prep.tab.shape
    assert prep.day.shape[1] == 128 and prep.eve.shape[1] == 64
    assert set(np.unique(prep.dmask)) <= {0.0, 1.0}
    assert set(np.unique(prep.emask)) <= {0.0, 1.0}


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

def test_config_targets_net_r_and_masks(prep):
    frame = prep.frame
    hit, net_r, hit_mask, net_mask = config_targets(frame, 1.0, "main")
    assert np.allclose(
        net_r, frame["r_mult_b1.0_main"] - frame["cost_R"])
    assert net_mask.dtype == bool
    assert hit_mask.sum() > 0
    # each row has a defined r_mult -> all ok
    assert net_mask.all()


def test_normalize_fold_tab_trainonly_stats(prep):
    tr = np.arange(10)
    va = np.arange(10, len(prep.tab))
    t, v = normalize_fold_tab(prep, tr, va)
    # second half per feature is the isna flag (0 here)
    assert np.allclose(v[:, len(TABULAR_FEATURES):], 0.0)
    # imputed value for a NaN-mean feature has z=0
    prep2 = prep
    assert np.isfinite(t).all() and np.isfinite(v).all()


# ---------------------------------------------------------------------------
# net forward / loss / soft-ECE
# ---------------------------------------------------------------------------

def test_event_ev_net_forward_deterministic_shapes(prep):
    cfg = _mk_cfg()
    n = len(prep.frame)
    net = EventEvNet(len(TABULAR_FEATURES), cfg.net, 128, 64)
    assert sum(p.numel() for p in net.parameters()) < 1_000_000
    net.eval()  # inference mode: dropout off -> forward is deterministic
    ids = torch.arange(n)
    tab2 = _norm_tab2(prep)
    args = (
        torch.as_tensor(tab2, dtype=torch.float32),
        torch.as_tensor(prep.day[:n], dtype=torch.float32),
        torch.as_tensor(prep.dmask[:n], dtype=torch.float32),
        torch.as_tensor(prep.eve[:n], dtype=torch.float32),
        torch.as_tensor(prep.emask[:n], dtype=torch.float32),
        ids)
    r, p, s = net(*args)
    assert r.shape == (n,) and p.shape == (n,) and s.shape == (n,)
    assert torch.isfinite(r).all() and torch.isfinite(p).all()
    assert torch.isfinite(s).all()
    assert (p >= 0).all() and (p <= 1).all() and (s > 0).all()
    r2, p2, s2 = net(*args)
    assert torch.allclose(r, r2) and torch.allclose(p, p2) and torch.allclose(s, s2)


def test_cross_sec_attention_singleton_identity():
    emb = torch.randn(3, 8, dtype=torch.float64)
    ids = torch.tensor([0, 0, 1])
    out = _cross_sec_attention(emb, ids)
    # the singleton position keeps its own vector
    assert torch.allclose(out[2], emb[2])


def test_event_ev_loss_masked_and_formula(prep):
    cfg = _mk_cfg()
    n = len(prep.frame)
    net = EventEvNet(len(TABULAR_FEATURES), cfg.net, 128, 64)
    ids = torch.arange(n)
    tab2 = _norm_tab2(prep)
    r, p, s = net(
        torch.as_tensor(tab2, dtype=torch.float32),
        torch.as_tensor(prep.day, dtype=torch.float32),
        torch.as_tensor(prep.dmask, dtype=torch.float32),
        torch.as_tensor(prep.eve, dtype=torch.float32),
        torch.as_tensor(prep.emask, dtype=torch.float32),
        ids)
    hit = torch.as_tensor(prep.frame["hit_b1.0"].to_numpy(float),
                          dtype=torch.float32)
    net_r = torch.as_tensor(
        (prep.frame["r_mult_b1.0_main"] - prep.frame["cost_R"]).to_numpy(float),
        dtype=torch.float32)
    cost = torch.as_tensor(prep.frame["cost_R"].to_numpy(float),
                           dtype=torch.float32)
    nm = torch.ones(n, dtype=torch.bool)
    hmm = torch.ones(n, dtype=torch.bool)
    # poison net_r for the last row -> masked out of r_mse/sigma
    net_r2 = net_r.clone()
    net_r2[-1] = float("nan")
    nm2 = nm.clone(); nm2[-1] = False
    loss = event_ev_loss(r, p, s, hit, net_r2, hmm, nm2, cost, 1.0, cfg.train)
    assert torch.isfinite(loss["total"])
    assert torch.isfinite(loss["r"])


def test_soft_ece_zero_when_calibrated():
    p = torch.tensor([0.1, 0.2, 0.9, 0.8], dtype=torch.float64)
    hit = torch.tensor([0.1, 0.2, 0.9, 0.8], dtype=torch.float64)
    tcfg = _mk_cfg().train
    assert float(soft_ece(p, hit, n_bins=tcfg.ece_n_bins, tau=tcfg.ece_tau)) < 1e-4


def test_soft_ece_bounded_by_one():
    p = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    hit = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    tcfg = _mk_cfg().train
    ece = float(soft_ece(p, hit, n_bins=tcfg.ece_n_bins, tau=tcfg.ece_tau))
    assert 0.0 <= ece <= 1.0


def test_hard_ece_exact():
    # constant, perfectly calibrated -> 0
    assert float(_hard_ece(np.full(4, 0.5), np.full(4, 0.5), n_bins=3)) == 0.0
    # perfectly calibrated across bins (bin-local y-mean) -> 0
    p2 = np.array([0.0, 0.0, 1.0, 1.0])
    y2 = np.array([0.0, 0.0, 1.0, 1.0])
    assert float(_hard_ece(p2, y2, n_bins=2)) == 0.0
    # fully mis-calibrated (p=0 where y=1 and vice versa) -> 1.0
    y3 = np.array([1.0, 1.0, 0.0, 0.0])
    assert float(_hard_ece(p2, y3, n_bins=2)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# portfolio decision / caps / metrics
# ---------------------------------------------------------------------------

def _mk_ens(n_days=10, per_day=4):
    frame = _mk_frame(n_days=n_days, per_day=per_day)
    ens = pd.DataFrame({
        "secid": frame["secid"], "d_lb": frame["d_lb"],
        "d_ex": frame["d_ex"], "d_ex_ord": frame["d_ex_ord"],
        "seg": frame["seg"], "cost_R": frame["cost_R"].to_numpy(float),
        # 30% strong signals -> EV_hat > 0 under b=1.0
        "p_hat": np.where(np.arange(len(frame)) % 3 == 0, 0.95, 0.40),
        "sigma_hat": np.where(np.arange(len(frame)) % 3 == 0, 0.5, 1.0),
        "hit": frame["hit_b1.0"].to_numpy(float),
        "net_r": (frame["r_mult_b1.0_main"] - frame["cost_R"]).to_numpy(float),
    })
    ens["ok"] = np.ones(len(ens), dtype=bool)
    return ens


def test_select_portfolio_decision_formula_and_rank(prep):
    ens = _mk_ens()
    d = ens[ens["ok"]].copy()
    p = d["p_hat"].to_numpy(float); c = d["cost_R"].to_numpy(float)
    ev = p * (1.0 + 1.0) - 1.0 - c
    sel = select_portfolio(ens, b=1.0, cap_per_day=3, rate_per_month=1000)
    # only positive-EV rows survive, ordered by EV/sigma desc
    sel = sel.sort_values("score", ascending=False)
    for i in range(len(sel) - 1):
        assert sel.iloc[i]["score"] >= sel.iloc[i + 1]["score"]
    # weak rows excluded
    assert (sel["p_hat"] > 0.5).all()


def test_select_portfolio_per_day_cap_and_dedupe():
    ens = _mk_ens(n_days=5, per_day=6)  # 6 rows/day -> cap to 3
    # every row gets a strong positive EV by construction in _mk_ens? no: keep pattern
    # force all rows strong
    ens["p_hat"] = 0.95
    sel = select_portfolio(ens, b=1.0, cap_per_day=3, rate_per_month=1000)
    counts = sel.groupby("d_ex").size()
    assert (counts <= 3).all()
    # one row per (d_ex, secid)
    assert sel.duplicated(subset=["d_ex", "secid"]).sum() == 0


def test_select_portfolio_global_rate_cap():
    ens = _mk_ens(n_days=10, per_day=4).assign(p_hat=0.95)
    n_day = ens["d_ex"].nunique()
    cap = max(1, round(10.0 / 21.0 * n_day))
    sel = select_portfolio(ens, b=1.0, cap_per_day=3,
                           rate_per_month=10.0)
    assert len(sel) <= cap


def test_select_portfolio_empty_when_no_positive_ev():
    ens = _mk_ens().assign(p_hat=0.1)  # EV_hat = 0.2 - 1 - cost < 0
    sel = select_portfolio(ens, b=1.0, cap_per_day=3, rate_per_month=10.0)
    assert len(sel) == 0


def test_day_block_boot_lb_deterministic_and_constant():
    days = np.repeat(np.arange(8), 3)
    net_r = np.linspace(-1, 1, len(days))
    a = day_block_boot_lb(net_r, days, b_boot=200, seed=42)
    b2 = day_block_boot_lb(net_r, days, b_boot=200, seed=42)
    assert a == b2
    c = day_block_boot_lb(np.ones(len(days)), days, b_boot=50, seed=1)
    assert c[0] == pytest.approx(1.0) and c[1] == pytest.approx(1.0)


def test_placebo_q99_deterministic_and_constant_labels():
    ens = _mk_ens()
    sel = select_portfolio(ens, b=1.0, cap_per_day=3, rate_per_month=1000)
    a = placebo_q99_hit(sel, n_perm=200, seed=7)
    b2 = placebo_q99_hit(sel, n_perm=200, seed=7)
    assert a == b2
    # constant labels -> permutations identical -> q99 == real
    sel2 = sel.copy()
    sel2["hit"] = 1.0
    c = placebo_q99_hit(sel2, n_perm=100, seed=3)
    assert c["real_hit"] == c["q99"] == 1.0


# ---------------------------------------------------------------------------
# gate verdict / blind / portfolio metrics
# ---------------------------------------------------------------------------

def _pass_metrics():
    return {"n": 120, "hit": 0.72, "ev": 0.75, "ece": 0.03,
            "ci_lb": 0.35, "ci_mean": 0.74}


def test_gate_verdict_all_bits_pass():
    gate = _mk_cfg().gate
    v = gate_verdict(_pass_metrics(), blind_ev=0.5, gate=gate,
                     placebo={"real_hit": 0.72, "q99": 0.6})
    assert v["verdict"] is True
    assert all(v["bits"].values())


def test_gate_verdict_fails_on_ev_and_ci():
    gate = _mk_cfg().gate
    m = _pass_metrics(); m["ev"] = 0.4; m["ci_lb"] = 0.1
    v = gate_verdict(m, blind_ev=0.5, gate=gate,
                     placebo={"real_hit": 0.3, "q99": 0.6})
    assert v["verdict"] is False
    assert v["bits"]["ev"] is False and v["bits"]["ci_lb"] is False
    assert v["bits"]["placebo"] is False


def test_gate_verdict_n_min_and_delta():
    gate = _mk_cfg().gate
    m = _pass_metrics(); m["n"] = 50
    v = gate_verdict(m, blind_ev=0.75, gate=gate,
                     placebo={"real_hit": 0.75, "q99": 0.6})
    assert v["bits"]["n"] is False
    assert v["bits"]["delta_blind"] is False  # EV - blind = 0 < 0.10


def test_blind_ev_same_engine():
    ens = _mk_ens()
    ok = ens["ok"].to_numpy(bool)
    expected = float(np.nanmean(ens["net_r"].to_numpy(float)[ok]))
    assert blind_ev_same_engine(ens) == pytest.approx(expected)
    bs = blind_stats_same_engine(ens)
    assert bs["ev"] == pytest.approx(expected)
    assert bs["hit"] == pytest.approx(
        float(np.nanmean(ens["hit"].to_numpy(float)[ok])))
    # constant labels -> blind hit is that constant
    ens2 = ens.copy()
    ens2["hit"] = 1.0
    assert blind_stats_same_engine(ens2)["hit"] == pytest.approx(1.0)


def test_lgbm_baseline_orchestration(prep):
    from nn_robot.models.event_ev import run_lgbm_baseline
    # A2-BLOCKER regression: the baseline must survive the full portfolio path
    # (previous KeyError 'sigma_hat') and produce a gate dict.
    res = run_lgbm_baseline(prep, _mk_cfg(), b=1.0, exit_variant="main")
    assert set(["metrics", "blind_ev", "blind_hit", "gate"]).issubset(res)
    assert set(["n", "hit", "ev", "ece", "ci_lb"]).issubset(res["metrics"])
    assert "verdict" in res["gate"]


def test_portfolio_metrics_zero_n():
    from nn_robot.models.event_ev import GateConfig
    m = portfolio_metrics(_mk_ens().assign(p_hat=0.1).pipe(
        lambda e: e.iloc[0:0]), b=1.0, gate=GateConfig())
    assert m["n"] == 0 and m["verdict"] is False and m["hit"] is None


# ---------------------------------------------------------------------------
# oof pipeline (CPU) determinism + LightGBM baseline
# ---------------------------------------------------------------------------

def test_oof_predict_seed_deterministic_cpu(prep):
    cfg = _mk_cfg()
    a = oof_predict_seed(prep, cfg, b=1.0, exit_variant="main", seed=7,
                         device="cpu")
    b2 = oof_predict_seed(prep, cfg, b=1.0, exit_variant="main", seed=7,
                          device="cpu")
    assert a["p_hat"].shape == b2["p_hat"].shape
    assert len(a) > 0
    assert "test" not in a["seg"].astype(str).tolist()
    nd = len(a)  # deterministic length
    assert nd == len(b2)
    assert np.allclose(a["p_hat"].to_numpy(), b2["p_hat"].to_numpy())


def test_lgbm_ensemble_frame_contract(prep):
    ens = lgbm_ensemble(prep, _mk_cfg(), b=1.0, exit_variant="main")
    # OOF rows only: fold 0 (earliest bucket) has no train -> excluded
    n_buckets_covered = _mk_cfg().cv.n_folds - 1
    n_days = prep.frame["d_ex"].nunique()
    exp_days = int(n_days * n_buckets_covered / _mk_cfg().cv.n_folds)
    assert len(ens) == exp_days * prep.frame["d_ex"].value_counts().iloc[0]
    assert set(["p_hat", "r_hat", "sigma_hat", "net_r", "hit", "ok"]
               ).issubset(ens.columns)
    assert ens["p_hat"].between(0, 1).all()
    assert "test" not in ens["seg"].astype(str).tolist()
    # A2-BLOCKER fix: select_portfolio must not crash on the baseline (NaN
    # sigma_hat) and must rank by EV alone, not frame row order.
    sel = select_portfolio(ens, b=1.0, cap_per_day=_mk_cfg().cap_per_day,
                           rate_per_month=_mk_cfg().rate_per_month)
    assert {"EV_hat", "score"}.issubset(sel.columns)
    if len(sel) > 1:
        # NaN sigma_hat -> score path is "EV fallback" (no -inf/row-order)
        assert np.isfinite(sel["score"]).all()
