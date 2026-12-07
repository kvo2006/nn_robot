"""Tests for src/nn_robot/models/race_side.py (PLAN-20261206b W2, T-20261206-09,
classifier-primary side selector, SpecAudit-amended contract).

Pure/synthetic — no parquet IO, no GPU (CPU device in any fitted test).  Locks:
MED-6 whitelist/ban assert, saw-score NaN protocol, M2 pinned coin + dL,
M3 accuracy-population counts, MED-7 economics, the custom MED-8 max-cell rule
null (determinism + no false rejection under no signal), the amended gate
assembly, feature assembly on long rows, and purged-WFCV fail-fast / oracle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.race_side import (
    C_WHITELIST,
    E_WHITELIST,
    FEATURE_WHITELIST,
    K_WHITELIST,
    SAW_COLUMN,
    SAW_SIGNED,
    X_WHITELIST,
    RaceConfig,
    assemble_features,
    check_whitelist,
    dl_bits,
    economic_summary,
    m3_counts,
    maxcell_rule_null,
    naive_accuracy,
    race_gate,
    race_wfcv,
    saw_score,
    train_majority_side,
)
from nn_robot.models.side_selector import SIDE_LONG, SIDE_SHORT

N_DAYS = 24          # >= 4 trading days so a 3-fold WFCV train window exists


def _dy_seq(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.random(N_DAYS * 4) < 0.52, 1.0, -1.0)


def _days() -> np.ndarray:
    # 4 rows per business day -> N_DAYS*4 = 96 rows, matching _dy_seq
    return np.repeat(pd.date_range("2024-01-01", periods=N_DAYS, freq="B"), 4)


# ---------------------------------------------------------------------------
# MED-6 whitelist / ban
# ---------------------------------------------------------------------------


def test_whitelist_is_36_plus_saw() -> None:
    assert len(C_WHITELIST) == 7
    assert len(K_WHITELIST) == 11
    assert len(X_WHITELIST) == 12
    assert len(E_WHITELIST) == 6
    assert len(FEATURE_WHITELIST) == 36
    assert len(set(FEATURE_WHITELIST)) == 36
    assert sorted(SAW_SIGNED) == ["ret_vol_corr_21", "x_vol_percentile_252"]
    assert "saw_score" == SAW_COLUMN


@pytest.mark.parametrize("bad", [
    "i", "y", "y_control", "t1_control", "barrier_control", "entry",
    "atr_pct", "horizon", "t1_ts", "side",
    "cR_x", "cOk_x", "tp_1.00_L", "sl_1.00_L", "vol_ratio",
    "q_rn_long", "o_iv_skew",
])
def test_check_whitelist_ban_list_raises(bad: str) -> None:
    cols = FEATURE_WHITELIST[:3] + [bad]
    with pytest.raises(ValueError, match="ban|whitelist|violates"):
        check_whitelist(cols)


def test_check_whitelist_passes_clean() -> None:
    out = check_whitelist(FEATURE_WHITELIST)
    assert out == FEATURE_WHITELIST


# ---------------------------------------------------------------------------
# Saw-score (W0.5 protocol)
# ---------------------------------------------------------------------------


def test_saw_score_null_on_any_nan_input() -> None:
    tr = pd.DataFrame({
        "ret_vol_corr_21": [1.0, 2.0, 3.0, 4.0],
        "x_vol_percentile_252": [0.1, 0.2, 0.3, 0.4],
    })
    va = pd.DataFrame({
        "ret_vol_corr_21": [2.0, np.nan, 3.5],
        "x_vol_percentile_252": [0.25, 0.5, np.nan],
    })
    tr_s, va_s = saw_score(tr, va)
    assert np.all(np.isfinite(tr_s)) and tr_s[1] > tr_s[0]   # strictly increasing ranks
    assert np.isnan(va_s[1]) and np.isnan(va_s[2])
    assert np.isfinite(va_s[0])
    # percentile in [0,1]
    assert 0.0 <= float(va_s[0]) <= 1.0


def test_saw_score_missing_signed_feature_raises() -> None:
    tr = pd.DataFrame({SAW_SIGNED[0]: [1.0]})
    va = pd.DataFrame({SAW_SIGNED[0]: [1.0]})
    with pytest.raises(ValueError):
        saw_score(tr, va)


# ---------------------------------------------------------------------------
# M2: pinned coin + naive + dL
# ---------------------------------------------------------------------------


def test_train_majority_side_pins_gt_half() -> None:
    dy = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
    assert train_majority_side(dy) == SIDE_LONG
    assert train_majority_side(-dy) == SIDE_SHORT


def test_train_majority_side_needs_nonzero() -> None:
    with pytest.raises(ValueError):
        train_majority_side([0.0, 0.0])


def test_naive_accuracy_and_pinned_side() -> None:
    dy = np.array([1.0, 1.0, -1.0, -1.0])
    nv = naive_accuracy(SIDE_LONG, dy)
    assert nv["pinned_side"] == SIDE_LONG
    assert nv["n"] == 4 and nv["n_correct"] == 2
    assert nv["accuracy"] == pytest.approx(0.5)


def test_dl_bits_binding_lift() -> None:
    ok = dl_bits(0.60, 0.5358, dL_target=0.05)
    assert ok["dL_ok"] is True
    bad = dl_bits(0.55, 0.5358, dL_target=0.05)
    assert bad["dL_ok"] is False
    with pytest.raises(ValueError):
        dl_bits(0.5, 0.0)


# ---------------------------------------------------------------------------
# M3 accuracy-population counts
# ---------------------------------------------------------------------------


def test_m3_counts_on_synthetic_val_population() -> None:
    n = 8
    seg = ["val"] * n
    dy = [1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    either = [True, True, True, True, False, False, False, False]
    chop = [False, False, False, False, False, True, True, False]
    none_ = [False, False, False, False, False, False, False, True]
    both = [False] * n
    # one train row must never leak into the count
    seg[0] = "train"
    c = m3_counts(day=_days()[:n], dy=dy, either=either, chop=chop, none_=none_,
                  both=both, seg=seg)
    assert c["n_T"] == 3                 # val rows with |dy|>0
    assert c["n_excl_neither"] == 3      # val chop(2)+none(1)
    assert c["n_excl_both"] == 0
    assert c["n_tie"] == 0 and c["n_cens"] == 0
    assert c["accuracy_denominator"] == 3


# ---------------------------------------------------------------------------
# MED-7 economics
# ---------------------------------------------------------------------------


def test_economic_summary_composed_probability() -> None:
    # 5 rows, 3 correct (acc 0.6); r_chosen = chosen-side payoff (+2 win / -1 lose)
    dy = np.array([1.0, 1.0, -1.0, -1.0, 1.0])
    dec = np.array([SIDE_SHORT, SIDE_LONG, SIDE_LONG, SIDE_SHORT, SIDE_LONG],
                   dtype=np.int64)
    r = np.array([-1.0, 2.0, -1.0, 2.0, 2.0])
    e = economic_summary(acc_model=0.6, decision=dec, dy=dy, r_chosen=r,
                         t_saw=0.8421, min_ev_constant=7.5)
    assert e["p_composed"] == pytest.approx(0.8421 * 0.6)
    assert e["u_prime"] == pytest.approx(0.6)
    assert e["e_r_win"] == pytest.approx(2.0)
    assert e["e_r_lose"] == pytest.approx(-1.0)
    assert e["ev_model_measured_R"] == pytest.approx(0.8)
    assert e["n_min_month"] == pytest.approx(7.5 / 0.8)
    assert set(e["slots"]) == {3, 6, 8}


# ---------------------------------------------------------------------------
# Amended gate assembly (race_gate)
# ---------------------------------------------------------------------------


def test_race_gate_oracle_passes_all_bits() -> None:
    days = _days()[:N_DAYS * 4]
    dy = _dy_seq()
    dec = np.where(dy == 1.0, SIDE_LONG, SIDE_SHORT)
    cfg = RaceConfig(n_boot=200, n_null_perm=99, wfcv_n_used_min=0,
                     wfcv_n_pass_min=0)
    g = race_gate(day=days, decision=dec, dy=dy, compute_naive=True,
                  pinned_side=SIDE_LONG, cfg=cfg)
    assert g["accuracy"] == pytest.approx(1.0)
    assert g["ci_lb"] > 0.50
    assert g["within_day_null_p"] < 0.05     # 100% beats any within-day shuffle
    assert g["dL"] >= 0.05                   # 1.0 vs pinned coin
    assert "acc_naive" in g and 0.5 <= g["acc_naive"] <= 0.55


def test_race_gate_coin_decision_gives_naive_level() -> None:
    days = _days()[:N_DAYS * 4]
    dy = _dy_seq(3)
    pinned = train_majority_side(dy)
    dec = np.full(len(dy), pinned, dtype=np.int64)
    cfg = RaceConfig(n_boot=200, n_null_perm=99)
    g = race_gate(day=days, decision=dec, dy=dy, compute_naive=True,
                  pinned_side=pinned, cfg=cfg)
    assert g["accuracy"] == pytest.approx(g["acc_naive"])
    assert g["dL"] == pytest.approx(0.0)
    assert g["dL_ok"] is False


def test_race_gate_requires_pinned_when_naive() -> None:
    with pytest.raises(ValueError):
        race_gate(day=_days()[:5], decision=[1, 1, 1, 1, 1], dy=[1.0] * 5,
                  compute_naive=True, pinned_side=None)


# ---------------------------------------------------------------------------
# Custom max-cell rule null (MED-8)
# ---------------------------------------------------------------------------


def _grid_frame(day: Sequence[Any]) -> pd.DataFrame:
    dy = _dy_seq()
    X = np.column_stack([
        dy.astype(float),                     # perfect predictor (monotone hi)
        np.random.default_rng(7).random(len(dy)),  # pure noise
    ])
    return pd.DataFrame({"day": day, "dy": dy, "f_oracle": X[:, 0],
                         "f_noise": X[:, 1]})


def test_maxcell_rule_null_oracle_detects_signal_and_is_deterministic() -> None:
    days = _days()[:N_DAYS * 4]
    fr = _grid_frame(days)
    dec = np.where(fr["dy"].to_numpy() == 1.0, SIDE_LONG, SIDE_SHORT)
    mask = np.ones(len(fr), dtype=bool)
    m1 = maxcell_rule_null(
        fr[["f_oracle", "f_noise"]].to_numpy(dtype=float), day=days,
        decision=dec, d_y=fr["dy"].to_numpy(dtype=float), dy_mask=mask,
        feature_names=["f_oracle", "f_noise"], min_cell_n=2, n_perm=49,
        seed=20261206, quantiles=(0.25, 0.5, 0.75))
    m2 = maxcell_rule_null(
        fr[["f_oracle", "f_noise"]].to_numpy(dtype=float), day=days,
        decision=dec, d_y=fr["dy"].to_numpy(dtype=float), dy_mask=mask,
        feature_names=["f_oracle", "f_noise"], min_cell_n=2, n_perm=49,
        seed=20261206, quantiles=(0.25, 0.5, 0.75))
    assert m1["observed"] >= 0.98
    assert m1["n_cells"] == 3 * 2 * 2
    assert m1["max_cell"].startswith("f_oracle:")
    assert m1["p"] == m2["p"] and m1["null_mean"] == m2["null_mean"]  # deterministic


def test_maxcell_rule_null_zero_signal_does_not_reject() -> None:
    days = _days()[:N_DAYS * 4]
    n = N_DAYS * 4
    rng = np.random.default_rng(11)
    X = rng.random((n, 3))
    dy = _dy_seq(5)
    dec = np.where(dy == 1.0, SIDE_LONG, SIDE_SHORT)
    m1 = maxcell_rule_null(X, day=days, decision=dec, d_y=dy,
                           dy_mask=np.ones(n, dtype=bool), min_cell_n=5,
                           n_perm=49, seed=20261206)
    assert 0.3 <= m1["observed"] <= 0.7        # noise-level max
    assert m1["p"] > 0.05                       # no false reject at 5%
    assert "n_cells" in m1


def test_maxcell_rule_null_empty_mask_raises() -> None:
    with pytest.raises(ValueError):
        maxcell_rule_null(np.zeros((3, 2)), day=_days()[:3],
                          decision=[1, 1, 1], d_y=[1.0, 1.0, -1.0],
                          dy_mask=np.zeros(3, dtype=bool))


# ---------------------------------------------------------------------------
# Feature assembly (MED-6) on F4 long rows
# ---------------------------------------------------------------------------


def test_assemble_features_joins_long_row_and_adds_saw() -> None:
    contracts = [f"Si{i}" for i in range(4)]
    days = pd.date_range("2024-01-01", periods=4, freq="B")
    pairs = pd.DataFrame({
        "contract_id": contracts, "day": days,
        "seg": ["train", "train", "val", "val"],
        "asset_L": ["Si"] * 4,
    })
    f4 = pd.concat([
        pd.DataFrame({
            "contract_id": contracts, "day": days, "side": 0,
            **{c: np.arange(4, dtype=float) for c in C_WHITELIST},
            "ret_vol_corr_21": [1.0, 2.0, 3.0, 4.0],
            "x_vol_percentile_252": [0.1, 0.2, 0.3, 0.4],
        }),
        pd.DataFrame({
            "contract_id": contracts, "day": days, "side": 1,
            **{c: np.arange(4, dtype=float) for c in C_WHITELIST},
            "ret_vol_corr_21": [1.0, 2.0, 3.0, 4.0],
            "x_vol_percentile_252": [0.1, 0.2, 0.3, 0.4],
        }),
    ], ignore_index=True)
    train_mask = pairs["seg"].to_numpy() == "train"
    feat, names = assemble_features(pairs, f4, C_WHITELIST, train_mask=train_mask)
    assert len(feat) == 4
    assert names == list(C_WHITELIST) + [SAW_COLUMN]
    assert not np.isnan(feat[SAW_COLUMN].iloc[0])
    assert feat[C_WHITELIST[0]].tolist() == [0.0, 1.0, 2.0, 3.0]


def test_assemble_features_ban_column_raises() -> None:
    pairs = pd.DataFrame({"contract_id": ["A"], "day": ["2024-01-01"],
                          "seg": ["train"], "asset_L": ["Si"]})
    f4 = pd.DataFrame({
        "contract_id": ["A"], "day": pd.to_datetime(["2024-01-01"]), "side": 0,
        "y_control": [1], **{c: [0.0] for c in C_WHITELIST},
    })
    with pytest.raises(ValueError):
        assemble_features(pairs, f4, C_WHITELIST + ["y_control"],
                          train_mask=np.array([True]))


def test_assemble_features_missing_f4_feature_raises() -> None:
    pairs = pd.DataFrame({"contract_id": ["A"], "day": ["2024-01-01"],
                          "seg": ["train"], "asset_L": ["Si"]})
    f4 = pd.DataFrame({"contract_id": ["A"],
                       "day": pd.to_datetime(["2024-01-01"]), "side": 0})
    with pytest.raises(ValueError, match="missing in F4"):
        assemble_features(pairs, f4, C_WHITELIST, train_mask=np.array([True]))


# ---------------------------------------------------------------------------
# Purged WFCV (MED-8 inheritance) — CPU, tiny geometry
# ---------------------------------------------------------------------------


def _train_wfcv_dataset(n_days: int = 60, feature: str = "f_sig") -> pd.DataFrame:
    days = pd.bdate_range("2023-01-02", periods=n_days)
    rows: list[dict] = []
    rng = np.random.default_rng(42)
    for i, d in enumerate(days):
        nrow = 3
        for k in range(nrow):
            y = 1.0 if (i % 3 == 0) else -1.0       # day-level pattern
            rows.append({
                "day": d, "t1_day": d + pd.Timedelta(days=3), "segment": "train",
                "d_y": y, feature: float(y) + 0.01 * rng.standard_normal(),
            })
    return pd.DataFrame(rows)


def test_race_wfcv_too_few_train_days_gate_fails() -> None:
    # too few trading days -> early folds unused -> summary cannot reach 4/5
    ds = _train_wfcv_dataset(n_days=4)
    cfg = RaceConfig(device="cpu", folds=3, purge_trading_days=1,
                     embargo_trading_days=1, min_train_fraction=0.30,
                     n_estimators=8, max_depth=2, wfcv_n_used_min=4,
                     wfcv_n_pass_min=4)
    w = race_wfcv(ds, cfg, ["f_sig"])
    assert w["summary"]["n_used"] < cfg.wfcv_n_used_min
    assert w["summary"]["gate_ok"] is False


def test_race_wfcv_oracle_high_accuracy_deterministic() -> None:
    ds = _train_wfcv_dataset(n_days=180)
    cfg = RaceConfig(device="cpu", folds=3, purge_trading_days=3,
                     embargo_trading_days=2, min_train_fraction=0.10,
                     n_estimators=10, max_depth=2, seed=7,
                     wfcv_n_used_min=1, wfcv_n_pass_min=1)
    w1 = race_wfcv(ds, cfg, ["f_sig"])
    w2 = race_wfcv(ds, cfg, ["f_sig"])
    assert w1["summary"]["n_used"] >= 1
    assert w1["summary"]["n_pass"] == w1["summary"]["n_used"]
    assert w1["summary"]["fold_accuracies"] == w2["summary"]["fold_accuracies"]
    oof1 = np.isfinite(w1["oof_p"])
    assert oof1.mean() > 0.5
    dec = np.where(w1["oof_p"][oof1] >= 0.5, SIDE_LONG, SIDE_SHORT)
    acc = float(((dec == SIDE_LONG) == (ds["d_y"].to_numpy(dtype=float)[oof1] == 1.0)).mean())
    assert acc > 0.8
