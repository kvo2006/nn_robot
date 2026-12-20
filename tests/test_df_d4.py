"""D4 — tests of the cost-aware policy layer (PLAN-20261219s, pre-reg T-20261219-65).

Pure-CPU tests (fast gate, ADR-0043): the policy is deterministic numpy; the
5-seed ensemble std interface is checked by monkeypatching ``fit_predict_nn``
(no GPU in the fast gate).  The canon run itself (scripts/diag/hg_d4_20261220.py)
exercises the GPU re-fit and the judge books; A1/A2 verify it separately.
"""
from __future__ import annotations

import numpy as np
import pytest

from nn_robot.signal import hg_d4_policy as pol
from nn_robot.models import d3_ladder as d3


# ---------------------------------------------------------------------------
# frozen pre-reg constants
# ---------------------------------------------------------------------------

def test_policy_constants_frozen_pre_reg():
    """The policy parameters frozen in TRIALS (T-20261219-65) before D4 code."""
    assert pol.DELTA_GRID_BP == (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
    assert pol.UNCERT_T == 1.0
    assert pol.COOLDOWN_H == 4
    assert pol.MIN_VAL_TRADES == 10
    assert pol.TOP_K == 5
    assert pol._BP == 1e4                      # bp -> fraction


# ---------------------------------------------------------------------------
# apply_delta (L3 cost-aware gate)
# ---------------------------------------------------------------------------

def test_apply_delta_threshold():
    score = np.array([0.0000, 0.0002, 0.0004, -0.0006, np.nan, 0.0010])
    m = pol.apply_delta(score, delta_bp=4.0)    # 4 bp = 0.0004 in fraction
    assert m.tolist() == [False, False, True, True, False, True]


def test_apply_delta_zero_is_identity_finite():
    score = np.array([0.0, 0.0001, np.nan, 0.0005])
    m = pol.apply_delta(score, delta_bp=0.0)
    assert m.tolist() == [True, True, False, True]


# ---------------------------------------------------------------------------
# apply_uncertainty (L3 5-seed abstention)
# ---------------------------------------------------------------------------

def test_apply_uncertainty_effect_size():
    score = np.array([0.0010, -0.0020, 0.0005, np.nan])
    std = np.array([0.0020, 0.0010, 0.0010, 0.0010])
    m = pol.apply_uncertainty(score, std, t=1.0)
    # |0.0010| >= 1.0*0.0020? no; |-0.0020| >= 0.0010 yes; |0.0005|>=0.0010 no
    assert m.tolist() == [False, True, False, False]


def test_apply_uncertainty_disabled_for_no_ensemble():
    score = np.array([0.0001, 0.0005, np.nan])
    # L2: no ensemble -> t=0 or std=None disables the gate (any finite passes)
    assert pol.apply_uncertainty(score, None, t=1.0).tolist() == [True, True, False]
    assert pol.apply_uncertainty(score, np.array([9.0, 9.0, 9.0]),
                                 t=0.0).tolist() == [True, True, False]


def test_apply_uncertainty_nonfinite_std_abstains():
    score = np.array([0.0050, 0.0050])
    std = np.array([np.nan, 0.0010])
    m = pol.apply_uncertainty(score, std, t=1.0)
    assert m.tolist() == [False, True]          # unknown std -> abstain


# ---------------------------------------------------------------------------
# would_hold_topk / cooldown_mask (hysteresis)
# ---------------------------------------------------------------------------

def test_would_hold_topk_k_ge_cnt_marks_all():
    # row0: 4 finite, k=2 -> top-2 (by |s|: col3=9, col0=3); row1: 3 finite,
    # k=4 > cnt -> ALL finite marked (the judge would enter all <k candidates)
    s_abs = np.array([[3.0, 1.0, 2.0, 9.0],
                      [1.0, 2.0, 0.5, np.nan]])
    elig = np.isfinite(s_abs) & (s_abs > 0)
    out = pol.would_hold_topk(s_abs, elig, k=2)   # k=2 < 3 -> top-2 on row1 too
    assert out[0].tolist() == [True, False, False, True]
    # separate: k=4 > cnt=3 -> all eligible cells marked
    out2 = pol.would_hold_topk(s_abs, elig, k=4)
    assert out2[1].tolist() == [True, True, True, False]


def test_cooldown_resets_at_day_boundary():
    # 3 slots day0, 2 slots day1.  name A in top at s0, not at s1 (left).
    n, m = 5, 2
    in_top = np.zeros((n, m), dtype=bool)
    in_top[0, 0] = True
    in_top[1, 1] = True
    in_top[2, 1] = True
    in_top[3, 1] = True
    in_top[4, 1] = True
    day_idx = np.array([0, 0, 0, 1, 1])
    sup = pol.cooldown_mask(in_top, day_idx, cooldown_h=2)
    # A left between s0 and s1: cooldown suppresses s1..s2 (H=2), s3 (new day)
    # resets.  B stays in top -> never suppressed.
    assert not sup[0, 0]
    assert bool(sup[1, 0])
    assert bool(sup[2, 0])
    assert not sup[3, 0]               # new trading day -> cooldown reset
    assert not sup[:, 1].any()         # B: in top everywhere -> no suppression


def test_build_entry_masks_identity_matches_d3_row_to_matrices():
    """delta=0,T=0,cooldown=0 -> sides == sign(finite rows), s_abs == |score|,
    matching the D3 ``_row_to_matrices`` semantics (bridge invariant premise)."""
    n_rows, n_slots, n_cols = 6, 4, 3
    # a tiny synthetic index: rows map to (slot, name)
    sr = np.array([0, 1, 1, 2, 3, 3])
    nc = np.array([0, 1, 2, 0, 2, 1])
    idx = _fake_index(sr, nc)
    row_score = np.array([0.001, -0.002, np.nan, 0.004, 0.0005, -0.003])
    panel = _fake_panel(n_slots, n_cols)
    masks = pol.build_entry_masks(idx, panel, row_score, None,
                                  delta_bp=0.0, t=0.0, cooldown_h=0)
    fin = np.isfinite(row_score)
    expected_sides = np.zeros((n_slots, n_cols), dtype=int)
    expected_sides[sr[fin], nc[fin]] = np.sign(row_score[fin]).astype(int)
    expected_abs = np.full((n_slots, n_cols), np.nan)
    expected_abs[sr[fin], nc[fin]] = np.abs(row_score[fin])
    np.testing.assert_array_equal(masks["sides"], expected_sides)
    np.testing.assert_allclose(masks["s_abs"], expected_abs, equal_nan=True)


def test_build_entry_masks_delta_suppresses_weak_cells():
    sr, nc = np.array([0, 0]), np.array([0, 1])
    idx = _fake_index(sr, nc)
    row_score = np.array([0.0001, 0.0010])       # 1 bp and 10 bp
    panel = _fake_panel(2, 2)
    masks = pol.build_entry_masks(idx, panel, row_score, None,
                                  delta_bp=4.0, t=0.0, cooldown_h=0)
    assert masks["sides"][0, 0] == 0              # 1 bp < 4 bp -> suppressed
    assert masks["sides"][0, 1] == 1              # 10 bp >= 4 bp -> tradeable
    assert masks["s_abs"][0, 0] == pytest.approx(0.0001)   # abs intact (sides=0)


def test_build_entry_masks_val_only():
    sr, nc = np.array([0, 1, 2]), np.array([0, 0, 0])
    idx = _fake_index(sr, nc)
    panel = _fake_panel(3, 1)
    row_score = np.array([0.001, 0.002, 0.003])
    masks = pol.build_entry_masks(idx, panel, row_score, None,
                                  delta_bp=0.0, t=0.0, cooldown_h=0)
    val_slots = np.array([False, True, False])
    mv = pol.val_only(masks, val_slots)
    assert mv["sides"][1, 0] == 1
    assert mv["sides"][0, 0] == 0
    assert mv["sides"][2, 0] == 0


# ---------------------------------------------------------------------------
# fit_seed_ensemble return_std interface (no GPU: monkeypatched fit_predict_nn)
# ---------------------------------------------------------------------------

def test_fit_seed_ensemble_std_layout(monkeypatch):
    """return_std adds the ensemble std as the 2nd element; default path and
    keep_net_last layout stay unchanged (D3 canon untouched)."""
    calls = []

    def fake_fit_predict_nn(net_factory, X, WI, *, tr, va, pr, y, a, seed,
                            device, tmean, tstd, windowed, batch, keep_net):
        calls.append({"seed": seed, "keep_net": keep_net})
        p = np.full(len(pr), 100.0 + seed)         # deterministic per seed
        meta = {"seed": int(seed)}
        if keep_net:
            return p, meta, {"fake": "net"}
        return p, meta

    monkeypatch.setattr(d3, "fit_predict_nn", fake_fit_predict_nn)

    pr = np.arange(4)
    kw = dict(net_factory=d3.MlpNet, X=np.zeros((5, 2)), WI=None,
              tr=np.array([0]), va=np.array([1]), pr=pr, y=np.zeros(5),
              a=None, seeds=(7, 11), device="cuda", tmean=0.0, tstd=1.0,
              windowed=False)
    # default path (return_std=False, keep_net_last=False) -> (mean, metas)
    out0 = d3.fit_seed_ensemble(**kw)
    mean0, metas0 = out0
    np.testing.assert_allclose(mean0, np.full(4, (100 + 7 + 100 + 11) / 2))
    assert len(metas0) == 2

    # return_std=True, keep_net_last=False -> (mean, std, metas)
    out1 = d3.fit_seed_ensemble(**kw, return_std=True)
    mean1, std1, metas1 = out1
    np.testing.assert_allclose(mean1, mean0)
    # seed preds {107,111} -> population std = 2.0, var = 4
    np.testing.assert_allclose(std1, np.full(4, 2.0))

    # keep_net_last=True, return_std=True -> (mean, std, metas, net)
    out2 = d3.fit_seed_ensemble(**kw, return_std=True, keep_net_last=True)
    mean2, std2, metas2, net2 = out2
    np.testing.assert_allclose(mean2, mean0)
    assert net2 == {"fake": "net"}
    # last seed must be the one with keep_net=True
    assert calls[-1]["seed"] == 11 and calls[-1]["keep_net"] is True


# ---------------------------------------------------------------------------
# helpers for the synthetic fixtures
# ---------------------------------------------------------------------------

def _fake_index(sr: np.ndarray, nc: np.ndarray):
    import pandas as pd
    n = len(sr)
    return pd.DataFrame({
        "slot_row": sr,
        "name_col": nc,
        "split": np.array(["train"] * n),
        "day": np.array([0] * n),
    })


class _FakePanel:
    def __init__(self, n, m):
        self.n = n
        self.m = m
        self.day_idx = np.zeros(n, dtype=int)


def _fake_panel(n_slots: int, n_cols: int):
    return _FakePanel(n_slots, n_cols)
