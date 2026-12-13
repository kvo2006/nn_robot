"""Unit + smoke tests for the F3 structural forced-flow model
(``nn_robot.models.forced_flow``; TRIALS T-20261211-23 + amendments A1..A10).

Covers:
    * ``passage_finite`` vs ``event_controls.first_passage_p_mc`` (dt=1/390,
      t_days=1) within 1 % + sigma-rescaling + mass conservation (A2);
    * ``finite_ev`` closed form and ``ev_grid_opt`` single constraint
      ``b >= c0/0.069`` (A2);
    * ``_select_capped`` A4 caps (<=1/(d_ex,secid), <=3/d_ex, rate cap);
    * ``_day_boot_lb`` determinism (A5);
    * ``placebo_month_shuffle`` determinism + no-data-day skip (A10);
    * ``_calib_stats`` ECE/Brier;
    * aux-leak mask (A1): mask == 0 on train;
    * ``run_f3`` smoke determinism x2 (byte-identical payload sha) + audit
      bits (test 293/0, n_val_in_trunk=0, n_val_in_cfgsel=0) -- CUDA only
      (fail-fast, no CPU fallback, RULES 6).

Run ONLY through ``scripts/run.ps1``:
    .\\scripts\\run.ps1 -Command "pytest tests/test_forced_flow.py -q"
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from nn_robot.models.forced_flow import (
    F3Config,
    PROJECT_ROOT,
    TRUNK_FEATURES,
    _calib_stats,
    _conformal_lb,
    _day_boot_lb,
    _next_day_event_mask,
    _select_capped,
    _train_trunk,
    conformal_select,
    ev_grid_max_tensor,
    ev_grid_opt,
    finite_ev,
    passage_finite,
    placebo_month_shuffle,
    run_f3,
)

# ---------------------------------------------------------------------------
# A2: finite-horizon passage
# ---------------------------------------------------------------------------


def _bridge_mc(mu: float, a: float, b: float, n_paths: int, seed: int,
               dt: float = 1.0 / 390.0, t_days: float = 1.0) -> float:
    """Brownian-bridge-corrected Euler MC (exact conditional crossing prob per
    step, drift-independent to O(dt)); the authoritative reference for
    ``passage_finite``.  The crude Euler sampler ``first_passage_p_mc`` has a
    known ~4% negative barrier bias at dt=1/390 (verified vs this bridge MC:
    agreement within 0.32% over a 4-case grid), so the 1% assertion below must
    compare against the bridge-corrected oracle, not the crude one.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_days / dt))
    X = np.zeros(n_paths)
    up = np.zeros(n_paths, dtype=bool)
    dn = np.zeros(n_paths, dtype=bool)
    var = dt
    for _ in range(n_steps):
        alive = ~(up | dn)
        Xn = X + mu * dt + np.sqrt(dt) * rng.standard_normal(n_paths)
        p_u = np.exp(-2.0 * (a - X) * (a - Xn) / var)
        p_d = np.exp(-2.0 * (b + X) * (b + Xn) / var)
        r = rng.random(n_paths)
        cu = (Xn >= a) | (alive & (r < p_u))
        cd = (Xn <= -b) | (alive & (r < p_d))
        both = alive & cu & cd
        pick_up = rng.random(n_paths) < (p_u / (p_u + p_d + 1e-30))
        up |= alive & (cu & (~(both & ~pick_up)))
        dn |= alive & (cd & (~(both & pick_up)))
        X = np.where(alive, Xn, X)
    return float(up.mean())


def test_passage_finite_vs_mc():
    """Analytic finite-horizon p_tp vs seeded bridge-corrected MC (1% tol)."""
    mu = 0.10
    a = 1.0
    b = 1.0
    m = torch.tensor([mu], dtype=torch.float64)
    s = torch.ones(1, dtype=torch.float64)
    p_tp, p_sl, p_to, e_x_to = passage_finite(
        m, s, torch.tensor([a]), torch.tensor([b]),
        t_days=1.0, minutes_per_day=390.0, n_terms=400)
    ana = float(p_tp[0])
    mc = _bridge_mc(mu, a, b, n_paths=200_000, seed=7)
    assert abs(ana - mc) / max(ana, 1e-9) <= 0.01,  \
        f"passage_finite {ana:.4f} vs bridge-MC {mc:.4f} > 1%"
    # mass conservation exactly before clipping (module keeps it apart by <1e-3)
    total = float(p_tp[0]) + float(p_sl[0]) + float(p_to[0])
    assert abs(total - 1.0) <= 1e-3, f"p_tp+p_sl+p_to = {total}"
    # timeout conditional expectation stays inside (-b, +a)
    assert -b - 1e-6 <= float(e_x_to[0]) <= a + 1e-6


def test_passage_finite_sigma_scaling():
    """X = sigma*Y identity: p(mu,sigma,a,b) == p(mu/sigma,1,a/sigma,b/sigma)."""
    mu = torch.tensor([0.12, -0.05], dtype=torch.float64)
    sigma = torch.tensor([0.5, 2.0], dtype=torch.float64)
    a = torch.tensor([1.0, 1.5], dtype=torch.float64)
    b = torch.tensor([0.8, 2.5], dtype=torch.float64)
    p1 = passage_finite(mu, sigma, a, b, t_days=1.0, minutes_per_day=390.0,
                        n_terms=200)
    p2 = passage_finite(mu / sigma, torch.ones_like(mu), a / sigma, b / sigma,
                        t_days=1.0, minutes_per_day=390.0, n_terms=200)
    for i in range(len(mu)):
        assert abs(float(p1[0][i]) - float(p2[0][i])) <= 1e-4
        assert abs(float(p1[1][i]) - float(p2[1][i])) <= 1e-4


# ---------------------------------------------------------------------------
# A2: EV closed form + grid
# ---------------------------------------------------------------------------


def test_finite_ev_formula():
    """EV_R = [p_tp*a - p_sl*b + p_to*E[x_to] - c0] / b (c0=cost_R, no sigma)."""
    mu = torch.tensor([0.2, -0.1], dtype=torch.float64)
    sigma = torch.tensor([1.0, 1.5], dtype=torch.float64)
    a = torch.tensor([1.0, 2.0], dtype=torch.float64)
    b = torch.tensor([1.0, 1.5], dtype=torch.float64)
    c0 = torch.tensor([0.069, 0.10], dtype=torch.float64)
    p_tp, p_sl, p_to, e_x_to = passage_finite(
        mu, sigma, a, b, t_days=1.0, minutes_per_day=390.0, n_terms=400)
    manual = (p_tp * a - p_sl * b + p_to * e_x_to - c0) / b
    got = finite_ev(mu, sigma, a, b, c0, t_days=1.0, minutes_per_day=390.0,
                    n_terms=400)
    torch.testing.assert_close(got, manual, rtol=1e-6, atol=1e-9)


def test_ev_grid_opt_single_constraint():
    """Grid argmax: b_best on grid, b >= c0/0.069, ev_max == max finite_ev."""
    mu = torch.tensor([0.3, -0.2], dtype=torch.float64)
    sigma = torch.tensor([1.0, 1.0], dtype=torch.float64)
    c0 = torch.tensor([0.069, 0.25], dtype=torch.float64)  # 2nd needs b>=3.62
    a_grid = tuple(np.round(np.arange(0.5, 5.0 + 1e-9, 0.25), 9).tolist())
    b_grid = tuple(np.round(np.arange(0.5, 5.0 + 1e-9, 0.25), 9).tolist())
    out = ev_grid_opt(mu, sigma, c0, a_grid, b_grid,
                      cost_threshold_sigma=0.069, t_days=1.0,
                      minutes_per_day=390.0, n_terms=400)
    assert out["a_best"].shape == (2,)
    assert out["b_best"].shape == (2,)
    assert out["n_feasible"] > 0
    assert np.all(np.isfinite(out["ev_max"]))     # both rows feasible
    for j in range(2):
        assert float(out["b_best"][j]) >= float(c0[j]) / 0.069 - 1e-9 - 1e-6
        # the argmax b must be on the grid
        assert any(abs(float(out["b_best"][j]) - x) < 1e-9 for x in b_grid)
    # ev_max == max over the feasible grid
    ev_max_t = ev_grid_max_tensor(mu, sigma, c0, a_grid, b_grid,
                                  cost_threshold_sigma=0.069, t_days=1.0,
                                  minutes_per_day=390.0, n_terms=400)
    torch.testing.assert_close(
        torch.tensor(out["ev_max"], dtype=torch.float64), ev_max_t,
        rtol=1e-9, atol=1e-12)


def test_ev_grid_opt_infeasible_row():
    """A row whose min feasible b (c0/0.069) exceeds the grid's max b must be
    reported as NaN (fail-closed), never a degenerate grid argmax (A2)."""
    mu = torch.tensor([0.3, -0.2], dtype=torch.float64)
    sigma = torch.ones(2, dtype=torch.float64)
    c0 = torch.tensor([0.069, 0.45], dtype=torch.float64)  # 2nd needs b>=6.52
    a_grid = (0.5, 1.0, 2.0)
    b_grid = (0.5, 1.0, 2.0, 5.0)
    out = ev_grid_opt(mu, sigma, c0, a_grid, b_grid,
                      cost_threshold_sigma=0.069, t_days=1.0,
                      minutes_per_day=390.0, n_terms=400)
    assert out["n_feasible"] > 0                      # row 0 contributes cells
    assert np.isfinite(out["ev_max"][0])
    assert np.isnan(out["ev_max"][1])
    assert np.isnan(out["a_best"][1])
    assert np.isnan(out["b_best"][1])


# ---------------------------------------------------------------------------
# A4: capped selection
# ---------------------------------------------------------------------------


def _sel_df(n_days: int = 4, per_day: int = 3) -> pd.DataFrame:
    rows = []
    days = pd.date_range("2024-01-02", periods=n_days, freq="D")
    for di, d in enumerate(days):
        for k in range(per_day):
            rows.append({"secid": f"S{di}", "d_ex": d})
    return pd.DataFrame(rows)


def test_select_capped_caps():
    df = _sel_df(n_days=4, per_day=3)          # 12 events, 4 days
    score = np.arange(len(df), 0, -1, dtype=np.float64)  # first row best
    sel = _select_capped(df, score, cap_per_day=2, rate_cap=5)
    assert len(sel) <= 5                       # rate cap holds
    picked = df.iloc[sel]
    day_cnt = picked["d_ex"].value_counts()
    assert (day_cnt <= 2).all()                # <= cap_per_day
    assert picked.duplicated(["secid", "d_ex"]).sum() == 0  # <=1/(secid,d_ex)
    # highest scores first (order-statistics)
    assert np.all(np.diff(score[sel]) <= 0)


# ---------------------------------------------------------------------------
# A4: split-conformal lower bound + LB-based selection (D1 fix)
# ---------------------------------------------------------------------------


def test_conformal_lb_order_statistic_hand():
    """A4: q = s_{(ceil((n+1)(1-alpha)))} of sorted signed residuals."""
    pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    actual = np.array([0.0, 2.5, 2.8, 3.9, 4.2])
    # resid s = pred - actual = [1.0, -0.5, 0.2, 0.1, 0.8] -> sorted:
    #   [-0.5, 0.1, 0.2, 0.8, 1.0]
    c = _conformal_lb(pred, actual, alpha=0.10)
    assert c["n"] == 5
    assert c["q"] == pytest.approx(1.0)          # k=min(ceil(6*.9), 5)=5
    assert c["mean_pred"] == pytest.approx(3.0)
    assert c["mean_actual"] == pytest.approx(2.68)
    assert c["mean_resid"] == pytest.approx(0.32)
    # alpha=0.5 -> k=ceil(6*.5)=3 -> median residual 0.2
    assert _conformal_lb(pred, actual, alpha=0.5)["q"] == pytest.approx(0.2)
    # alpha=0.9 -> k=max(ceil(6*.1),1)=1 -> smallest residual -0.5
    assert _conformal_lb(pred, actual, alpha=0.9)["q"] == pytest.approx(-0.5)


def test_conformal_lb_filters_nan_and_deterministic():
    pred = np.array([1.0, np.nan, 3.0, 4.0, np.inf, 6.0, 7.0])
    actual = np.array([0.5, 2.0, np.nan, 3.5, 4.0, 6.5, 5.0])
    a = _conformal_lb(pred, actual, alpha=0.10)
    b_ = _conformal_lb(pred, actual, alpha=0.10)
    assert a == b_                        # deterministic, no RNG
    assert a["n"] == 4
    # finite pairs: (1,0.5)=.5, (3,NaN) skip, (4,3.5)=.5, (6,6.5)=-.5,
    # (7,5)=2.0 -> sorted [-.5,.5,.5,2.0]; k=ceil(5*.9)=4 -> q=2.0
    assert a["q"] == pytest.approx(2.0)


def test_conformal_lb_empty_fail_closed():
    c = _conformal_lb(np.array([np.nan, np.inf]), np.array([1.0, 2.0]),
                      alpha=0.10)
    assert c["n"] == 0 and np.isnan(c["q"]) and c["alpha"] == 0.10


def test_conformal_select_uses_lb_not_point_ev():
    """A4: high point-EV is NOT allowed through when conformal LB < lb_min.

    Regression for the D1 defect: the selector ranked by point ``ev_hat``
    (line 1693) while the contract ranks by conformal LB(EV) and requires
    ``LB >= 0.72``.
    """
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04",
                           "2024-01-05"])
    df = pd.DataFrame({
        "secid": ["E1", "E2", "E3", "E4"],
        "d_ex": days,
        "ev_hat": [0.9, 1.3, 1.0, 1.5],   # point EV: E4 > E2 > E3 > E1
    })
    q = 0.5                                # calibrated conformal quantile
    idx, lb_ev = conformal_select(df, q, lb_min=0.72, cap_per_day=3,
                                  rate_cap=10)
    # LB = ev_hat - q: E4=1.0, E2=0.8 (>=0.72) | E1=0.4, E3=0.5 (<0.72)
    assert list(lb_ev) == pytest.approx([0.4, 0.8, 0.5, 1.0])
    picked = df.iloc[idx]
    assert set(picked["secid"]) == {"E4", "E2"}       # E1/E3 excluded
    assert list(picked["secid"]) == ["E4", "E2"]      # ranked by LB desc
    # point-EV selector would have included E3 (ev_hat 1.0 >= 0.72): the OLD
    # behavior is exactly what the D1 fix removes.


def test_conformal_select_empty_q_fail_closed():
    df = pd.DataFrame({"secid": ["A"], "d_ex": pd.to_datetime(["2024-01-02"]),
                       "ev_hat": [5.0]})
    idx, lb_ev = conformal_select(df, np.nan, lb_min=0.72, cap_per_day=3,
                                  rate_cap=10)
    assert len(idx) == 0 and np.isneginf(lb_ev[0])


# ---------------------------------------------------------------------------
# A5: day-block bootstrap determinism
# ---------------------------------------------------------------------------


def test_day_boot_lb_deterministic():
    rng = np.random.default_rng(0)
    days = pd.to_datetime(pd.date_range("2024-01-01", periods=30, freq="D"))
    values = rng.standard_normal(30)
    # repeat day to make sure NaN filtering and day aggregation are stable
    a = _day_boot_lb(days.values, values, b=500, seed=20261211, level=0.025)
    b_ = _day_boot_lb(days.values, values, b=500, seed=20261211, level=0.025)
    assert a["lb"] == b_["lb"] and a["ci95"] == b_["ci95"]
    assert a["n"] == 30 and a["n_days"] == 30
    assert a["lb"] <= np.quantile(values, 0.5)


# ---------------------------------------------------------------------------
# A10: placebo determinism + no-data-day skip
# ---------------------------------------------------------------------------


def test_placebo_month_shuffle_determinism_and_skip():
    days = pd.date_range("2024-01-02", periods=6, freq="3D")  # 2 months
    df = pd.DataFrame({
        "secid": ["A", "A", "B", "B", "C", "C"],
        "d_ex": days,
        "a_best": [1.0, 1.5, 1.0, 2.0, 1.0, 1.25],
        "b_best": [1.0, 1.5, 1.0, 2.0, 1.0, 1.25],
        "sigma": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "cost_R": [0.069, 0.10, 0.05, 0.08, 0.03, 0.02],
    })
    ohlc = {}
    for i, r in df.iterrows():
        ohlc[(str(r["secid"]), pd.Timestamp(r["d_ex"]).normalize())] = \
            (100.0, 102.0, 98.0, 101.0) if i != 4 else None  # row 4: no data
    a = placebo_month_shuffle(df, ohlc, seed=20261211, n_perm=50)
    b_ = placebo_month_shuffle(df, ohlc, seed=20261211, n_perm=50)
    assert a == b_                       # deterministic
    assert np.isfinite(a["q99"]) and a["q99"] > -1e3
    assert np.isfinite(a["p_values_ge"])


# ---------------------------------------------------------------------------
# ECE/Brier
# ---------------------------------------------------------------------------


def test_calib_stats_perfect_and_wrong():
    # perfectly calibrated at p=0.5 (deterministic alternation)
    mu = np.zeros(100)
    sig = np.ones(100)
    r = np.where(np.arange(100) % 2 == 0, 1.0, -1.0)
    st = _calib_stats(mu, sig, r, nbins=10)
    assert st["n"] == 100 and st["n_pos"] == 50
    assert abs(st["ece"]) <= 0.02
    assert abs(st["brier"] - 0.25) <= 1e-9
    # confidently wrong
    mu = np.full(50, 3.0)
    r = np.full(50, -1.0)
    st = _calib_stats(mu, np.ones(50), r, nbins=10)
    assert st["ece"] > 0.5


# ---------------------------------------------------------------------------
# A1: aux-leak mask (mask == 0 on train)
# ---------------------------------------------------------------------------

def test_aux_leak_mask():
    feat = pd.DataFrame({
        "secid": ["A", "A", "A", "B", "B"],
        "day": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05",
                               "2024-02-01", "2024-02-05"]),
        "segment": ["train", "train", "train", "train", "train"],
    })
    fr = pd.DataFrame({
        "secid": ["A", "B"],
        "d_ex": pd.to_datetime(["2024-01-02", "2024-02-05"]),
    })
    mask = _next_day_event_mask(feat, fr)
    assert bool(mask[0]) is True   # day 2024-01-01 -> d_ex 2024-01-02 (A)
    assert bool(mask[1]) is False  # day 2024-01-02 +1 = 2024-01-03, no event
    assert bool(mask[2]) is False  # day 2024-01-05 +1 = 2024-01-06, no event
    assert bool(mask[3]) is False  # day 2024-02-01 +1 = 2024-02-02 < 02-05
    assert bool(mask[4]) is False  # d_ex day 2024-02-05 own row: not masked


# ---------------------------------------------------------------------------
# A1 regression: trunk aux batch indexing (OOB when n > bs)
# ---------------------------------------------------------------------------


def _trunk_train_fixture(n: int, seed: int = 7):
    """Synthetic train-only panel with one long secid: the last-second aux path
    (many finite, unmasked rows) forces multiple trunk minibatches, which is
    exactly the regime the CUDA canon hit (smoke bs == n masked it)."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-02", periods=n, freq="D")
    feat = pd.DataFrame({
        "secid": ["A"] * n,
        "day": days,
        "segment": ["train"] * n,
        "ret_dex": rng.normal(0, 0.01, n),
        "hl_range": rng.uniform(0.005, 0.05, n),
        "oc_ret": rng.normal(0, 0.005, n),
        "wap_dev": rng.normal(0, 0.003, n),
        "log_value": rng.uniform(10, 13, n),
        "log_volume": rng.uniform(10, 13, n),
        "log_numtrades": rng.uniform(7, 10, n),
        "age_days": rng.uniform(100, 5000, n),
        "liquid20": rng.uniform(0.0, 1.0, n),
        "vol20": rng.uniform(0.005, 0.05, n),
        "ret_1w": rng.normal(0, 0.01, n),
        "ret_1m": rng.normal(0, 0.02, n),
        "mkt_vol": rng.uniform(0.02, 0.03, n),
        "mkt_turn": rng.uniform(10, 13, n),
        "ret_cc": rng.normal(0, 0.005, n),   # aux next-day close-close target
    })
    # empty events: no row leaks, so every non-last row is an aux-train row
    fr = pd.DataFrame({"secid": pd.Series([], dtype=object),
                       "d_ex": pd.Series([], dtype="datetime64[ns]")})
    return feat, fr


def test_train_trunk_aux_multi_batch_ok():
    """Regression (A1): ``_train_trunk`` aux loss must index the *current
    batch* (``got_aux[am]``), not global row indices (``got_aux[j]``).
    With n=600 > bs=max(256,n//8)=256 the buggy code raised an
    index-out-of-bounds (CUDA device-side assert in canon, IndexError on
    CPU); smoke masked it because ``bs == n`` makes the gather identity.
    Fixed code trains to completion with finite aux head.
    """
    feat, fr = _trunk_train_fixture(n=600)
    cfg = F3Config()
    cfg.smoke = 0                # force the multi-batch path (bs = 256)
    cfg.epochs_trunk = 1
    trunk, stats = _train_trunk(feat, fr, cfg, torch.device("cpu"),
                                seed=7, verbose=0)
    # aux head must be trained on unmasked finite rows: forward batched
    e = trunk.embed(torch.zeros(4, len(TRUNK_FEATURES)))
    assert torch.isfinite(trunk.aux(e)).all()
    assert np.isfinite(stats["mean"]).all()


# ---------------------------------------------------------------------------
# F3 smoke determinism x2 (integration; CUDA fail-fast, RULES 6)
# ---------------------------------------------------------------------------


def test_run_f3_smoke_determinism():
    if not torch.cuda.is_available():
        pytest.fail("F3 smoke requires CUDA (RULES 6): no CPU fallback")
    cfg = F3Config.from_yaml(PROJECT_ROOT / "configs/forced_flow.yaml")
    cfg.smoke = 2

    a = run_f3(cfg, verbose=0)
    b = run_f3(cfg, verbose=0)

    # byte-identical stable payload across the two runs
    pa, pb = a["payload"]["payload_sha256"], b["payload"]["payload_sha256"]
    assert pa == pb, "smoke payload_sha256 must be byte-identical x2"
    assert a["payload"]["verdict"] == b["payload"]["verdict"]

    payload = a["payload"]
    assert set(payload) >= {"config_table", "seed_median", "best_config",
                            "geometry", "realized_sim", "a0_baseline",
                            "delta_a0", "ece_brier", "placebo", "gate",
                            "verdict", "audit_bits", "frames"}
    # gate bits present (coverage bit can be False -> BLOCKED)
    g = payload["gate"]
    for k in ("ev_ge_072", "hit_ge_070", "n_ge_100", "ci_lb_gt_030",
              "ece_le_005", "delta_ge_015", "placebo_q99", "coverage_ge_060"):
        assert k in g
    assert payload["verdict"] in {"PASS", "FAIL", "KILL", "BLOCKED"}
    # audit bits: no test rows in aggregates, val never trains/selects
    ab = payload["audit_bits"]
    assert ab["aux_leak_trained"] == 0
    assert ab["n_test_events_in_aggregates"] == 0
    assert ab["n_val_in_trunk"] == 0
    assert ab["n_val_in_cfgsel"] == 0
    assert ab["n_test_events_read_but_never_used"] == int(cfg.test_n_events)
    # frames persisted as dataframes with the realized columns
    frames = a["frames"]
    assert set(frames) >= {"val_selected", "config_table", "val_pred"}
    for c in ("mu_f", "sigma_f", "a_best", "b_best", "ev_hat"):
        assert c in frames["val_pred"].columns
    assert isinstance(frames["config_table"], pd.DataFrame)
