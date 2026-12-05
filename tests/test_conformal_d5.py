"""Tests for ``nn_robot.models.conformal_d5`` (D5 split-conformal abstention).

Covers the thin D5-only composition helpers on top of ``tcn_v3``/``gbdt_v2``:
the chronological day split into the calibrator-fit and the (disjoint)
conformity subsets, the split-conformal quantile + abstention mask (reusing
``ensemble_v4.conformal_quantile``), and the judge-ready predictions frame with
the ``c_R_cash``/``p_seed_*``/``conformal_*`` columns + the abstain variant.

Synthetic only: no network, no tokens, no real store, no GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.ensemble_v4 import conformal_quantile
from nn_robot.models.conformal_d5 import (
    ConformalD5Config,
    conformal_abstain,
    conformal_day_split,
    predictions_abstain_variant,
    predictions_frame_d5,
)
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2


def _frame(n=200, n_days=20) -> pd.DataFrame:
    """Minimal dataset frame with a day column and a label-meta-free shape."""
    days = pd.bdate_range("2021-01-04", periods=n_days)
    day = np.repeat(days.to_numpy(), max(1, n // n_days))[:n]
    return pd.DataFrame({
        "contract_id": [f"C{i % 3}" for i in range(n)],
        "day": pd.to_datetime(day),
        "side": np.zeros(n, dtype=np.int64),
        "segment": np.where(np.arange(n) < int(n * 0.7), "train", "val"),
        "y": (np.arange(n) % 2),
        "r_multiple": np.full(n, 1.0),
        "c_R": np.full(n, 0.05),
        "c_R_cash": np.full(n, 0.03),
        "cluster": "F4",
    })


def test_conformal_day_split_chronological_disjoint():
    df = _frame()
    rows = np.arange(len(df))
    fit_idx, cal_idx = conformal_day_split(df, rows, np.ones(len(df), bool),
                                           0.5)
    assert len(fit_idx) > 0 and len(cal_idx) > 0
    # disjoint
    assert not set(fit_idx.tolist()) & set(cal_idx.tolist())
    assert sorted(fit_idx.tolist() + cal_idx.tolist()) == sorted(rows.tolist())
    # chronological: every cal day is after every fit day
    fit_days = pd.to_datetime(df.iloc[fit_idx]["day"]).dt.normalize()
    cal_days = pd.to_datetime(df.iloc[cal_idx]["day"]).dt.normalize()
    assert fit_days.max() < cal_days.min()


def test_conformal_day_split_filters_non_finite_rows():
    df = _frame()
    rows = np.arange(0, 100)          # only first 100 rows considered
    finite = np.ones(100, dtype=bool)
    finite[[2, 50]] = False           # two rows get no OOF -> excluded
    fit_idx, cal_idx = conformal_day_split(df, rows, finite, 0.5)
    all_used = set(fit_idx.tolist()) | set(cal_idx.tolist())
    assert all_used == set(rows[finite].tolist())
    assert 2 not in all_used and 50 not in all_used


def test_conformal_day_split_too_few():
    df = _frame(n=2, n_days=2)
    with pytest.raises(ValueError, match="too few finite OOF"):
        conformal_day_split(df, np.arange(2), np.ones(2, bool), 0.5)


def test_conformal_day_split_degenerate_frac():
    df = _frame(n=200, n_days=40)
    rows = np.arange(200)
    with pytest.raises(ValueError, match="degenerate|fit_frac"):
        conformal_day_split(df, rows, np.ones(200, bool), 0.999)


def test_conformal_abstain_matches_finite_sample_quantile():
    rng = np.random.default_rng(11)
    n_cal, n_all = 150, 600
    p = rng.uniform(0.02, 1.0, size=n_all)
    cal_rows = np.arange(n_cal)          # first n_cal rows = conformity subset
    q, scores, reject = conformal_abstain(p, cal_rows, alpha=0.10)
    exp_q = conformal_quantile(1.0 - p[cal_rows], 0.10)
    assert q == exp_q
    np.testing.assert_allclose(scores, 1.0 - p)
    # rejected = score > q; coverage on the conformity subset ~ 1-alpha
    np.testing.assert_array_equal(reject, (1.0 - p) > q)
    assert 0.85 <= (1.0 - reject[cal_rows].mean()) <= 1.0


def test_conformal_abstain_rejects_low_p_rows():
    # 12 high-p conformity rows (>=9 -> finite-sample quantile is not inf);
    # every remaining low-p row must be rejected, none of the high-p cal rows.
    p = np.array([0.99, 0.985, 0.98, 0.975, 0.97, 0.965, 0.96, 0.955,
                  0.95, 0.945, 0.94, 0.935,
                  0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    cal_rows = np.arange(12)
    q, scores, reject = conformal_abstain(p, cal_rows, alpha=0.10)
    np.testing.assert_allclose(q, 0.065)   # max score among the cal subset
    assert reject[0:12].tolist() == [False] * 12
    assert reject[12:].tolist() == [True] * 6
    np.testing.assert_allclose(scores, 1.0 - p)


def test_conformal_abstain_empty_cal_rejected():
    with pytest.raises(ValueError, match="calibration subset is empty"):
        conformal_abstain([0.5], [], 0.10)


def test_predictions_frame_d5_schema_and_c_r_cash():
    df = _frame()
    n = len(df)
    cfg = ConformalD5Config(enabled=True, alpha=0.10, fit_frac=0.5)
    cal_rows = np.arange(n // 2)
    p_raw = np.full(n, 0.5)
    p_cal = np.full(n, 0.55)
    p_std = np.full(n, 0.02)
    seeds = (7, 11)
    per_seed = [np.full(n, 0.49), np.full(n, 0.51)]
    q, score, reject = conformal_abstain(p_cal, cal_rows, 0.10)
    pred = predictions_frame_d5(
        df, cfg, p_raw=p_raw, p_calibrated=p_cal, p_std=p_std,
        per_seed=per_seed, seeds=seeds,
        conformal_score=score, conformal_reject=reject)
    # judge contract columns present
    for c in PREDICTIONS_SCHEMA_V2:
        assert c in pred.columns
    assert pred["p_std"].tolist() == [0.02] * n
    assert pred["p_seed_7"].tolist() == [0.49] * n
    assert pred["p_seed_11"].tolist() == [0.51] * n
    # c_R_cash per-row (the judge's EV basis, MED-1 A5 fix)
    assert "c_R_cash" in pred.columns
    assert pred["c_R_cash"].tolist() == [0.03] * n
    assert "conformal_score" in pred.columns
    assert "conformal_reject" in pred.columns
    assert pred["conformal_reject"].astype(bool).to_numpy().sum() == int(reject.sum())
    # deterministic column order
    assert pred.columns.tolist()[0] == "contract_id"


def test_predictions_frame_d5_requires_c_r_cash():
    df = _frame().drop(columns=["c_R_cash"])
    n = len(df)
    with pytest.raises(ValueError, match="c_R_cash missing"):
        predictions_frame_d5(df, None, p_raw=np.full(n, 0.5),
                             p_calibrated=np.full(n, 0.5), p_std=np.zeros(n),
                             per_seed=[np.full(n, 0.5)], seeds=[7])


def test_predictions_frame_d5_disabled_has_c_r_cash_no_conformal():
    df = _frame()
    n = len(df)
    pred = predictions_frame_d5(df, None, p_raw=np.full(n, 0.5),
                                p_calibrated=np.full(n, 0.5), p_std=np.zeros(n),
                                per_seed=[np.full(n, 0.5)], seeds=[7])
    assert "c_R_cash" in pred.columns
    assert "conformal_reject" not in pred.columns


def test_predictions_frame_d5_length_mismatch():
    df = _frame()
    with pytest.raises(ValueError, match="p_std length"):
        predictions_frame_d5(df, None, p_raw=np.full(len(df), 0.5),
                             p_calibrated=np.full(len(df), 0.5),
                             p_std=np.zeros(3), per_seed=[np.full(len(df), 0.5)],
                             seeds=[7])


def test_abstain_variant_masks_rejected_only():
    pred = pd.DataFrame({
        "p_raw": np.linspace(0.5, 0.9, 6),
        "p_seed_7": np.linspace(0.4, 0.95, 6),
        "p_seed_11": np.linspace(0.45, 0.9, 6),
    })
    rej = np.array([0, 1, 0, 1, 0, 0], dtype=bool)
    out = predictions_abstain_variant(pred, rej)
    # rejected rows: p_raw AND per-seed scores masked to 0.0 (finite, judge-valid)
    assert out["p_raw"].iloc[1] == 0.0
    assert out["p_raw"].iloc[3] == 0.0
    assert out["p_seed_7"].iloc[1] == 0.0
    assert out["p_seed_11"].iloc[3] == 0.0
    # kept rows are untouched
    np.testing.assert_allclose(out.loc[~rej, "p_raw"].to_numpy(),
                               pred.loc[~rej, "p_raw"].to_numpy())
    np.testing.assert_allclose(out.loc[~rej, "p_seed_7"].to_numpy(),
                               pred.loc[~rej, "p_seed_7"].to_numpy())
    assert (out["p_raw"] != 0.0).sum() == 4
    # no NaN / -inf anywhere (sklearn average_precision_score rejects them)
    assert np.isfinite(out[["p_raw", "p_seed_7", "p_seed_11"]].to_numpy()).all()


def test_abstain_variant_length_mismatch():
    pred = pd.DataFrame({"p_raw": [0.5, 0.6]})
    with pytest.raises(ValueError, match="align"):
        predictions_abstain_variant(pred, [True])
