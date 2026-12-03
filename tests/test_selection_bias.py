"""Tests for ``nn_robot.backtest.selection_bias`` (W4 selection-bias harness).

The protocol is mirrored from P9-B (``reports/pbo-P9.md`` + ``.tmp/pbo_cpcv.py``,
NOTE-20261203-P9-NO-GO.md section 4). Known-answer tests pin the formulas to the
reported P9-B numbers; everything runs on synthetic fixtures only (no network,
no GPU, no frozen artifacts).
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from nn_robot.backtest import selection_bias as sb

# P9-B reported values (pbo-P9.md sections 3.1/3.2/2) used as golden refs.
P9B_EV = 0.1428        # D2 EV_net R/decision
P9B_SD_R = 1.033
P9B_N = 96             # entered decisions
P9B_AUC = 0.1447       # D2 val AUC-PR
P9B_MU0 = 0.1195       # leave-one-out family mean
P9B_SIGMA_FOLD = 0.031  # honest per-fold noise scale
P9B_M12_PBO = 0.05714285714285714  # 12x7 matrix, full enumeration of 35 pairs
P9B_M12_REVERSAL = 0.05714285714285714
P9B_M12_BEST = {"D2_s2": 33, "D2_s0": 2}


# ---------------------------------------------------------------------------
# normal CDF / PPF / zbar
# ---------------------------------------------------------------------------

def test_normal_cdf_known_values():
    assert sb.normal_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    assert sb.normal_cdf(1.9599639845400545) == pytest.approx(0.975, abs=1e-9)


def test_normal_ppf_known_values():
    assert sb.normal_ppf(0.975) == pytest.approx(1.9599639845400545, abs=1e-9)
    assert sb.normal_ppf(0.5) == 0.0
    assert sb.normal_ppf(0.5 + 0.3413447460685429) == pytest.approx(1.0, abs=1e-8)


def test_normal_ppf_cdf_are_inverse():
    for p in (0.001, 0.01, 0.1, 0.3, 0.7, 0.9, 0.99, 0.999):
        x = sb.normal_ppf(p)
        assert sb.normal_cdf(x) == pytest.approx(p, abs=1e-9)


def test_normal_ppf_validation():
    with pytest.raises(ValueError):
        sb.normal_ppf(0.0)
    with pytest.raises(ValueError):
        sb.normal_ppf(1.0)


def test_zbar_known_p9_and_single_trial():
    # P9-B: SR*_N16 = zbar(16)/sqrt(95) = 0.185 -> zbar(16) ~= 0.185*sqrt(95)
    assert sb.zbar(16) == pytest.approx(0.185 * math.sqrt(95), abs=0.01)
    assert sb.zbar(1) == 0.0          # no multiplicity on a single trial
    assert sb.zbar(2) < sb.zbar(16) < sb.zbar(1000)  # monotone in N


def test_zbar_validation():
    with pytest.raises(ValueError):
        sb.zbar(0)
    with pytest.raises(TypeError):
        sb.zbar(2.5)


# ---------------------------------------------------------------------------
# deflated Sharpe (P9-B section 3.1)
# ---------------------------------------------------------------------------

def test_deflated_sharpe_single_trial_approximately_zero():
    # N=1 -> SR* = 0 (no multiplicity): threshold ~ 0, PSR(SR_obs=0) ~ 0.5
    out = sb.deflated_sharpe(sharpe_obs=0.0, n_obs=100, n_trials=1)
    assert out["sr_star"] == pytest.approx(0.0, abs=1e-9)
    assert out["psr"] == pytest.approx(0.5, abs=1e-9)


def test_deflated_sharpe_matches_p9b():
    sr_obs = P9B_EV / P9B_SD_R
    out = sb.deflated_sharpe(sr_obs, n_obs=P9B_N, n_trials=16)
    # P9-B: SR* = 0.185, PSR ~ 0.33 (0.025 = R/trade sd 1.033 basis)
    assert out["sr_star"] == pytest.approx(0.185, abs=0.01)
    assert out["psr"] == pytest.approx(0.33, abs=0.05)


def test_deflated_sharpe_more_trials_worse_psr():
    one = sb.deflated_sharpe(0.2, n_obs=96, n_trials=1)
    many = sb.deflated_sharpe(0.2, n_obs=96, n_trials=91)
    assert many["psr"] <= one["psr"] + 1e-12  # multiplicity punishes the same SR
    assert many["sr_star"] > one["sr_star"]


def test_deflated_sharpe_validation():
    with pytest.raises(ValueError):
        sb.deflated_sharpe(0.5, n_obs=1, n_trials=10)   # n_obs < 2
    with pytest.raises(ValueError):
        sb.deflated_sharpe(0.5, n_obs=100, n_trials=0)  # n_trials < 1


# ---------------------------------------------------------------------------
# deflated AUC-PR (P9-B section 3.2)
# ---------------------------------------------------------------------------

def test_deflated_aupr_matches_p9b():
    out = sb.deflated_aupr(P9B_AUC, n_trials=16, mu0=P9B_MU0,
                           sigma=P9B_SIGMA_FOLD)
    assert out["e_max_null"] == pytest.approx(0.176, abs=0.005)
    assert out["p_beat_max"] == pytest.approx(0.98, abs=0.02)
    assert not out["beats_emax"]


def test_deflated_aupr_probability_bounds_and_edges():
    # auc_obs == mu0 -> P = 1 - 0.5^N exactly
    out = sb.deflated_aupr(P9B_MU0, n_trials=16, mu0=P9B_MU0, sigma=0.05)
    assert out["p_beat_max"] == pytest.approx(1 - 0.5 ** 16, abs=1e-12)
    # overwhelming AUC (z ~ 12.9 above null) -> noise max ~ never reaches it:
    # p_beat_max tiny (> 0), i.e. the observed IS significant vs the null max
    big = sb.deflated_aupr(0.5, n_trials=16, mu0=0.1, sigma=0.031)
    assert 0.0 < big["p_beat_max"] < 1e-30
    # far below null -> noise max always beats it: p_beat_max -> 1
    low = sb.deflated_aupr(0.0, n_trials=16, mu0=0.1, sigma=0.031)
    assert 0.99 <= low["p_beat_max"] <= 1.0
    # all probabilities in [0, 1]
    for n in (1, 2, 5, 16, 91):
        o = sb.deflated_aupr(0.14, n_trials=n, mu0=0.1, sigma=0.031)
        assert 0.0 <= o["p_beat_max"] <= 1.0


def test_deflated_aupr_validation():
    with pytest.raises(ValueError):
        sb.deflated_aupr(0.14, n_trials=0)


# ---------------------------------------------------------------------------
# CSCV / PBO (P9-B section 2)
# ---------------------------------------------------------------------------

# P9-B M12 (12 strategies x 7 folds, D1-D3) exactly as reported in pbo-P9.md.
P9B_M12 = np.array([
    [0.1614, 0.1468, 0.1201, 0.0806, 0.1437, 0.1665, 0.0994],  # D1xgb
    [0.1602, 0.1478, 0.1192, 0.0782, 0.1263, 0.1540, 0.1130],  # D1lgbm
    [0.1593, 0.1242, 0.1403, 0.0739, 0.1223, 0.1778, 0.1717],  # D2_s0
    [0.1585, 0.1374, 0.1453, 0.0620, 0.1308, 0.1689, 0.1359],  # D2_s1
    [0.2161, 0.1763, 0.1353, 0.1073, 0.1857, 0.1986, 0.1300],  # D2_s2
    [0.1803, 0.1230, 0.1290, 0.0706, 0.1254, 0.1824, 0.1545],  # D2_s3
    [0.1618, 0.1208, 0.1253, 0.0613, 0.1262, 0.1608, 0.1197],  # D2_s4
    [0.1618, 0.1443, 0.1051, 0.0675, 0.1041, 0.1654, 0.1245],  # D3_s0
    [0.1804, 0.1251, 0.1125, 0.0686, 0.1053, 0.1484, 0.1178],  # D3_s1
    [0.1912, 0.1234, 0.0948, 0.0833, 0.1215, 0.1679, 0.1283],  # D3_s2
    [0.1707, 0.1443, 0.1168, 0.0626, 0.1246, 0.1331, 0.1297],  # D3_s3
    [0.1751, 0.1219, 0.1095, 0.0754, 0.1251, 0.1538, 0.1234],  # D3_s4
])
P9B_M12_NAMES = ["D1xgb", "D1lgbm"] + [f"D2_s{i}" for i in range(5)] + \
                [f"D3_s{i}" for i in range(5)]


def test_pboc_cscv_dominant_strategy_is_zero_pbo():
    # row 0 wins on every fold -> IS-best stays OOS-best in all pairs
    M = np.array([[2.0, 2, 2, 2], [1, 1, 1, 1], [0, 0, 0, 0]])
    r = sb.pboc_cscv(M, n_splits_cv=0, n_trials=50, seed=1)
    assert r["PBO_le_0.5"] == pytest.approx(0.0, abs=1e-12)
    assert r["rel_rank_mean"] == pytest.approx(1.0, abs=1e-12)
    assert r["frac_rank_reversal"] == pytest.approx(0.0, abs=1e-12)
    assert r["n_pairs"] == 6          # C(4, 2) == 6


def test_pboc_cscv_pure_noise_pbo_high():
    rng = np.random.default_rng(7)
    M = rng.normal(0.0, 1.0, (6, 7))
    r = sb.pboc_cscv(M, n_splits_cv=0, n_trials=500, seed=9)
    assert 0.15 <= r["PBO_le_0.5"] <= 0.85       # noise ~ coin flip
    assert r["full_enumeration"] is True
    assert r["n_pairs"] == 35                     # C(7, 3) == 35


def test_pboc_cscv_reproduces_p9b_m12():
    r = sb.pboc_cscv(P9B_M12, n_splits_cv=0, n_trials=2000, seed=1234,
                     names=P9B_M12_NAMES)
    assert r["PBO_le_0.5"] == pytest.approx(P9B_M12_PBO, abs=1e-12)
    assert r["frac_rank_reversal"] == pytest.approx(P9B_M12_REVERSAL, abs=1e-12)
    assert r["is_best_names"] == P9B_M12_BEST
    # permutation null of the PBO centers near ~0.5 under label shuffling
    assert 0.3 <= r["deflated_pbo"]["null_mean"] <= 0.7


def test_pboc_cscv_split_counts():
    M = np.arange(3 * 8, dtype=float).reshape(3, 8)
    r = sb.pboc_cscv(M, n_splits_cv=0, n_trials=20, seed=3)
    assert r["S"] == 3 and r["T"] == 8
    assert r["n_pairs"] == math.comb(8, 4) == 70   # C(8, 4) == 70
    assert 0.0 <= r["PBO_le_0.5"] <= 1.0
    assert 0.0 <= r["frac_rank_reversal"] <= 1.0
    assert r["full_enumeration"] is True


def test_pboc_cscv_sampled_pairs_are_bounded():
    # large pair space T=8 -> C(8,4)=70; n_splits_cv=10 samples 10 pairs
    rng = np.random.default_rng(1)
    M = rng.normal(0.0, 1.0, (5, 8))
    r = sb.pboc_cscv(M, n_splits_cv=10, n_trials=50, seed=4)
    assert r["n_pairs"] == 10
    assert r["full_enumeration"] is False


def test_pboc_cscv_reproducible_same_seed():
    rng = np.random.default_rng(123)
    M = rng.normal(0.0, 1.0, (5, 7))
    a = sb.pboc_cscv(M, n_splits_cv=0, n_trials=200, seed=42)
    b = sb.pboc_cscv(M, n_splits_cv=0, n_trials=200, seed=42)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_pboc_cscv_max_sharpe_repetition():
    rng = np.random.default_rng(5)
    M = rng.normal(0.0, 1.0, (4, 7))
    r = sb.pboc_cscv(M, n_splits_cv=0, n_trials=16, seed=2, n_obs=96,
                     n_deflation=91)
    # expected max of 91 noise Sharpe estimates: zbar(91)/sqrt(95)
    assert r["max_sharpe_repetition"] == pytest.approx(
        sb.zbar(91) / math.sqrt(95), abs=1e-12)
    assert r["expected_max_normal"] == pytest.approx(sb.zbar(91), abs=1e-12)


def test_pboc_cscv_validation():
    with pytest.raises(ValueError):
        sb.pboc_cscv(np.zeros((1, 7)))               # < 2 strategies
    with pytest.raises(ValueError):
        sb.pboc_cscv(np.zeros((3, 3)))               # < 4 folds
    with pytest.raises(ValueError):
        sb.pboc_cscv(np.array([[1.0, 2, 3, 4, 5, 6, np.nan]] * 2))
    with pytest.raises(ValueError):
        sb.pboc_cscv(np.zeros((3, 7)), n_splits_cv=-1)
    with pytest.raises(ValueError):
        sb.pboc_cscv(np.zeros((3, 7)), n_trials=0)


def test_pboc_cscv_full_enum_huge_t_raises_fast():
    # Regression for the 2026-12-04 OOM incident: t=299 -> C(299,149) ~ 4e88
    # pairs; n_splits_cv=0 must fail fast, never materialize the combination
    # list (C(40,20) ~ 1.38e11 already exceeds the enumeration cap).
    with pytest.raises(ValueError, match="not feasible"):
        sb.pboc_cscv(np.zeros((2, 40)), n_splits_cv=0, n_trials=16, seed=1)


def test_pboc_cscv_large_t_samples_without_enumeration():
    # t=300 -> C(300,150) ~ 9e88 pairs: sampling must be cheap, exact and
    # memory-safe (no list(combinations) anywhere near this size).
    rng = np.random.default_rng(7)
    M = rng.normal(0.0, 1.0, (3, 300))
    r = sb.pboc_cscv(M, n_splits_cv=6, n_trials=16, seed=11)
    assert r["n_pairs"] == 6
    assert r["full_enumeration"] is False
    assert 0.0 <= r["PBO_le_0.5"] <= 1.0
    assert 0.0 <= r["frac_rank_reversal"] <= 1.0
    assert r["deflated_pbo"]["n_trials"] == 16


def test_combination_at_rank_matches_enumeration():
    # unranking reproduces itertools.combinations lexicographic ordering exactly
    n, k = 9, 4                                   # C(9, 4) == 126, enumerable
    enum = list(itertools.combinations(range(n), k))
    for r_i in (0, 1, 42, 77, 125):
        assert sb._combination_at_rank(n, k, r_i) == enum[r_i]
    with pytest.raises(ValueError):
        sb._combination_at_rank(n, k, 126)        # out of range


# ---------------------------------------------------------------------------
# selection lift audit
# ---------------------------------------------------------------------------

def _gen_candidate(precision=0.379, ev_net=0.0, auc_pr=0.12, n=96,
                   rate=8.0, random_mean=0.379, random_std=0.02, n_hits=None,
                   per_seed=None):
    if n_hits is None:
        n_hits = int(round(precision * n))
    return {
        "precision": precision, "n_hits": n_hits, "n_selected": n,
        "wilson_lb_95": None, "ev_net": ev_net, "ev_basis": "c_R_cash",
        "auc_pr": auc_pr, "rate_per_month": rate, "n_cost_ok": 7318,
        "random": {"mean": random_mean, "std": random_std, "n_pick": n},
        "random_auc": {"mean": 0.11, "std": 0.006},
        "always_long": {"precision": 0.379, "n": 7318, "n_hits": 2774},
        "per_seed": per_seed or [],
    }


def test_selection_lift_audit_clear_candidate():
    c = _gen_candidate(precision=0.70, ev_net=0.75, random_mean=0.379,
                       random_std=0.03, n_hits=67)
    r = sb.selection_lift_audit(c, protocol="threshold")
    assert r["clears_w2_acceptance"] is True
    assert r["w2_gates"]["hit_ok_ge_0.70"] is True
    assert r["w2_gates"]["ev_ok_ge_0.75"] is True
    assert r["controls"]["precision_z"] == pytest.approx(
        (0.70 - 0.379) / 0.03, abs=1e-9)
    assert r["controls"]["precision_p_one_sided"] < 1e-10
    # Wilson recomputed independently via metrics.wilson_lower_bound
    from nn_robot.backtest.metrics import wilson_lower_bound
    assert r["candidate"]["wilson_lb_recomputed"] == pytest.approx(
        wilson_lower_bound(67, 96), abs=1e-12)


def test_selection_lift_audit_no_edge():
    c = _gen_candidate(precision=0.379, ev_net=-0.05, random_mean=0.379,
                       random_std=0.02, n_hits=36)
    r = sb.selection_lift_audit(c)
    assert r["clears_w2_acceptance"] is False
    assert r["controls"]["precision_z"] == pytest.approx(0.0, abs=1e-9)
    assert r["controls"]["precision_p_one_sided"] == pytest.approx(0.5, abs=1e-9)
    assert r["w2_gates"]["hit_ok_ge_0.70"] is False


def test_selection_lift_audit_trigger_and_per_seed():
    c = _gen_candidate(precision=0.70, ev_net=0.8, n_hits=67, rate=12.0,
                       per_seed=[{"seed": 7, "precision": 0.75, "n_hits": 72,
                                  "auc_pr": 0.15},
                                 {"seed": 11, "precision": 0.60, "n_hits": 58,
                                  "auc_pr": 0.12}])
    r = sb.selection_lift_audit(c)
    assert r["w2_gates"]["trigger_ok_7.5_10"] is False   # 12/mo out of band
    assert r["per_seed"]["n_seeds"] == 2
    assert r["per_seed"]["best_precision"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# module hygiene: no network / GPU dependency
# ---------------------------------------------------------------------------

def test_module_source_has_no_forbidden_imports():
    src = Path(sb.__file__).read_text(encoding="utf-8")
    for token in ("import torch", "from torch", "import scipy", "import requests",
                  "import urllib", "import socket", "sklearn"):
        assert token not in src, f"{token} must not appear in selection_bias.py"
