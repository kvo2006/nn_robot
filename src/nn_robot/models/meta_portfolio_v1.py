r"""W6 (PLAN-20261206 §6, T-20261206-06) — meta-labeling + EV-ranked portfolio + capacity.

Pre-registered in ``docs/experiments/TRIALS.md`` (W6 block, amended 2026-12-06
by SpecAudit **M1–M3** + 2 MEDs, frozen BEFORE any run). On a *selected*
population (frozen primary = W5 arm-B GBDT ``predictions_B.parquet``,
``p_raw >= q_train`` — the quantile chosen on train for ~15 trades/mo, applied
PIT to val) a secondary XGB GBDT ``P(y=1 | F4+SG)`` is fitted (purged WFCV 7 /
purge 7 / embargo 5, OOF probabilities), calibrated with **isotonic per 4
cluster-liquidity quartiles**, then a **split-conformal abstention α=0.10**
(split on the OOF) keeps only "confident win" rows. The val portfolio is ranked
by ``EV̂ = p̂·E[r|1] − (1−p̂)·|E[r|0]| − c_R_cash`` (E[r|·] from frozen
``r_multiple`` on the selected train) and filled under the **canonical judge**
(``scripts/eval_harness.py``, threshold protocol, ``--max-trades-per-month N``,
≤3 positions, ≤1 per family cluster, per-row holding from ``t1_ts``,
``c_R ≤ 0.10``) for ``N ∈ {8,13,20,30}``. **MED-1 (bridge):** the judge's
selection *is* the greedy filler (byte-identical by construction) — the
portfolio table is driven by ``judge_metrics`` with ``score_col="p_raw"``
(= ``EV̂``) and the same frame/limits as the canonical CLI, and the two are
asserted byte-equal per N.

Gate (T-20261206-06; M1–M3 as amended):
    tier-1 (ADR-0025 paper): EV_net ≥ +0.10R ∧ 95%-day-block CI EV ∌ 0 ∧
        DD p5 ≥ −3 % ∧ **n ≥ 100 (hard — M3)**; when n < 100 the power caveat
        is reported and tier-1 is FAIL regardless of EV.
    tier-2 (goal): **EV ≥ 7.5/N_realized  (M1: code value 7.5, not 0.75)**
        ⇔ hit ≥ (1 + 7.5/N_realized)/(1 + b_net), where **N_realized = the
        judge's realised trades/month on the selected portfolio (M2)**; the
        nominal N is only the rate cap / capacity envelope.
    other: meta > no-meta in ≥ 4/6 used WFCV folds, random same-N null
        (25 fixed seeds) p ≤ 0.05, stress ×1.5/×2, byte-determinism ×2.
**MED-3 (asymmetry):** ``n/base_rate`` of the selected population is reported
per segment (train/val) — the expected val-rate < train-rate asymmetry is
documented, not hidden.

Capacity for slots {3,4,6} is measured by ``scripts/dd_envelope.py`` (the caller
invokes its ``main`` for ``--max-positions`` in {3,4,6} and reads the p5 DD at
``p = p*(N)``; tier-2 requires p5 month ≥ −3 % there).

All functions in this module are **pure** (numpy/pandas/pydantic only at import;
xgboost/sklearn imported lazily); I/O lives in ``scripts/train_w6.py``. Test
(day > VAL_END ∪ segment == 'test') is dropped by the caller; here nothing
reads it by construction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from nn_robot.models.baselines import pr_auc
from nn_robot.models.gbdt_v2 import WfCvV2Config, wf_cv_folds_v2
from nn_robot.models.sig_v1 import SigJudgeConfig, SigWfConfig, SigXgbConfig, fit_xgb, predict_xgb

TRADING_DAYS_PER_MONTH = 21.0

#: On the frozen ADR-0020 econ map the control cell carries b_net = 1.569043;
#: the PLAN/amendment text (TRIALS W6 ¶7, goal_distance.py §0.1) quotes 1.585
#: and the worked 0.535@20 / 0.487@30 targets match ~1.569-1.585. The config
#: default follows the USER text (1.585); the econ-json value is recorded in
#: the report (discrepancy documented, configurable via ``gate.tier2_b_net``).
ECON_JSON_B_NET = 1.569043


# ---------------------------------------------------------------------------
# Config (pydantic, mirrors configs/train_w6.yaml)
# ---------------------------------------------------------------------------


class MetaInnerConfig(BaseModel):
    """The ``meta:`` block of configs/train_w6.yaml (TRIALS W6 ¶3–¶6)."""

    q_train_rate: float = 15.0           # target primary selection rate on train
    conformal_alpha: float = 0.10        # split-conformal abstention level
    n_cluster_quartiles: int = 4         # isotonic per liquidity quartile
    cluster_stat: str = "c_R"            # per-family liquidity proxy (median)
    ns: tuple[int, ...] = (8, 13, 20, 30)   # rate caps / capacity envelope
    max_positions: int = 3               # canonical portfolio slots
    capacity_slots: tuple[int, ...] = (3, 4, 6)  # measured via dd_envelope
    random_seeds: tuple[int, ...] = tuple(2026120600 + i for i in range(1, 26))  # 25
    cal_split_frac: float = 0.5          # conformal calibration split of the OOF


class MetaGateConfig(BaseModel):
    """W6 pre-registered gate thresholds (TRIALS W6 ¶7, amended M1–M3)."""

    ev_tier1_min: float = 0.10           # tier-1 EV_net >= +0.10R (ADR-0025)
    dd_p5_min: float = -3.0              # p5 monthly DD >= -3 %  (tier-1)
    n_min: int = 100                     # tier-1 n >= 100 (HARD — M3)
    tier2_ev_numerator: float = 7.5      # M1: EV >= 7.5/N_realized (NOT 0.75)
    tier2_b_net: float = 1.585           # PLAN text; econ-json 1.569043 reported
    wfcv_n_pass_min: int = 4             # meta > no-meta in >= 4/6 folds
    wfcv_n_used_min: int = 6
    null_p_max: float = 0.05             # random same-N null (25 seeds)
    stress_degradation_ok: bool = False  # True: only report stress (no gate bit)
    stress_x1_5_min: float = 0.0         # stress x1.5 EV gate threshold


class MetaConfig(BaseModel):
    """Whole ``train_w6:`` block of configs/train_w6.yaml."""

    model_config = ConfigDict(extra="ignore")   # YAML path keys are CLI-only

    val_end: str = "2025-09-26"          # test never read beyond this
    seed: int = 20261206
    xgb: SigXgbConfig = SigXgbConfig()
    walk_forward: SigWfConfig = SigWfConfig()
    judge: SigJudgeConfig = SigJudgeConfig()
    meta: MetaInnerConfig = MetaInnerConfig()
    gate: MetaGateConfig = MetaGateConfig()
    expect_f4_features: int = 160        # frozen F4 long-subset contract
    expect_sg_features: int = 27         # frozen SG contract
    primary_score_col: str = "p_raw"     # frozen primary ranking score
    null_seeds: tuple[int, ...] = ()     # W6 has no shuffled-SG null (empty);
                                         # ONLY keeps train_w5.synthetic_frame re-use


# ---------------------------------------------------------------------------
# Selection (primary threshold on train, PIT to val) -- TRIALS W6 ¶3
# ---------------------------------------------------------------------------


def primary_select_threshold(p_raw: Sequence[float], n_days: int,
                             rate: float) -> float:
    """``p_raw`` threshold selecting ≈ ``rate * n_days / 21`` rows (train PIT).

    Deterministic: the threshold is the ``target_n``-th largest ``p_raw``
    (``target_n = max(1, floor(rate * n_days / 21))``);
    ``selected = p_raw >= q``. Pure.
    """
    p = np.asarray(p_raw, dtype=float)
    n = len(p)
    if n == 0:
        raise ValueError("primary_select_threshold: empty p_raw")
    target = max(1, int(math.floor(float(rate) * int(n_days)
                                   / TRADING_DAYS_PER_MONTH)))
    if target >= n:
        return float(np.nanmin(p))
    order = np.sort(p)[::-1]
    return float(order[target - 1])


def select_primary(p_raw: Sequence[float], q: float) -> np.ndarray:
    """Boolean mask ``p_raw >= q`` (PIT: q was fixed on train only). Pure."""
    return np.asarray(p_raw, dtype=float) >= float(q)


def selected_masks(frame: pd.DataFrame, p_raw: Sequence[float],
                   q: float) -> dict[str, np.ndarray]:
    """Per-segment selection masks (train/val) from a single PIT threshold."""
    sel = select_primary(p_raw, q)
    seg = frame["segment"].astype(str).to_numpy()
    return {
        "train": sel & (seg == "train"),
        "val": sel & (seg == "val"),
    }


def selection_asymmetry(frame: pd.DataFrame, p_raw: Sequence[float],
                        q: float) -> dict[str, dict[str, Any]]:
    """**MED-3**: ``n / base_rate`` of the selected population per segment.

    Reports, for ``train`` and ``val``, the selected-population size and the
    mean ``y`` of the selected rows (base rate the meta/EV-portfolio sees),
    next to the segment totals. The expected val-rate < train-rate asymmetry
    is documented by the caller, not hidden. Pure.
    """
    masks = selected_masks(frame, p_raw, q)
    y = pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=np.int64)
    out: dict[str, dict[str, Any]] = {}
    for seg, m in masks.items():
        sub = frame.loc[m]
        y_sel = y[m]
        n_sel = int(m.sum())
        n_tot = int((frame["segment"].astype(str) == str(seg)).sum())
        out[str(seg)] = {
            "n_selected": n_sel,
            "n_total": n_tot,
            "selection_fraction": float(n_sel / n_tot) if n_tot else float("nan"),
            "base_rate_selected": float(np.mean(y_sel == 1)) if n_sel else float("nan"),
            "base_rate_all": float(np.mean(y[(frame["segment"].astype(str) == str(seg))] == 1))
            if n_tot else float("nan"),
            "n_days_selected": int(pd.to_datetime(sub["day"], errors="coerce").nunique())
            if n_sel else 0,
        }
    return out


# ---------------------------------------------------------------------------
# Cluster-liquidity quartiles (TRIALS W6 ¶4: isotonic per 4 groups)
# ---------------------------------------------------------------------------


def cluster_liquidity_quartiles(train_df: pd.DataFrame,
                                stat_col: str = "c_R",
                                n_groups: int = 4) -> dict[str, int]:
    """Map cluster -> liquidity quartile 0..n_groups-1 (0 = most liquid).

    Liquidity proxy = per-cluster **median** of ``stat_col`` over ``train_df``
    (lower ``c_R`` = more liquid). Clusters sorted ascending -> nearly equal
    cluster-count buckets. Pure, deterministic.
    """
    if not len(train_df):
        raise ValueError("cluster_liquidity_quartiles: empty train")
    med = train_df.groupby("cluster")[stat_col].median().sort_values()
    n = len(med)
    group_size = max(1, math.ceil(n / max(1, int(n_groups))))
    return {str(cl): min(int(i // group_size), max(1, int(n_groups)) - 1)
            for i, cl in enumerate(med.index)}


def quartile_of(cluster: str, qmap: Mapping[str, int], n_groups: int) -> int:
    """Quartile for a cluster; unknown cluster -> least-liquid group (fail-doc)."""
    return int(qmap.get(str(cluster), max(1, int(n_groups)) - 1))


# ---------------------------------------------------------------------------
# Meta + primary purged WFCV (TRIALS W6 ¶4: OOF probs; comparator = no-meta)
# ---------------------------------------------------------------------------


def meta_and_primary_wfcv(
    sel_train_df: pd.DataFrame,
    meta_feats: Sequence[str],
    primary_p: Sequence[float],
    xgb: SigXgbConfig,
    wf: SigWfConfig,
) -> dict[str, Any]:
    """Purged WFCV of the meta model on the selected train population.

    Uses the project purged expanding geometry (:func:`wf_cv_folds_v2`, needs
    ``day``/``segment``/``t1_day``/``y``; ``segment`` must be 'train' for every
    row so the walk-forward days are exactly the selected-train days). Returns
    ``oof_p`` (NaN for rows never evaluated) and per-fold ``pr_auc_meta`` plus
    ``pr_auc_no_meta`` -- the PR-AUC of the **frozen no-meta signal** (primary
    ``p_raw``) on the same eval rows. This comparator is the plan's "no-meta"
    (TRIALS W6 ¶5: the same plain-primary ranking); the primary is a
    final-fit-on-full-train artifact, so its train-side PR-AUC is
    in-sample/optimistic and the meta must still clear it -- a **conservative**
    gate. Fail-fast: used folds < ``require_used_folds``.
    """
    need = {"day", "segment", "t1_day", "y"}
    missing = need - set(sel_train_df.columns)
    if missing:
        raise ValueError(f"meta_and_primary_wfcv missing columns: {sorted(missing)}")
    if int((sel_train_df["segment"].astype(str) != "train").sum()):
        raise ValueError("selected-train frame contains non-train rows")
    wf_v2 = WfCvV2Config(
        folds=int(wf.folds),
        purge_trading_days=int(wf.purge_trading_days),
        embargo_trading_days=int(wf.embargo_trading_days),
        min_train_fraction=float(wf.min_train_fraction),
    )
    folds_geo = wf_cv_folds_v2(sel_train_df, wf_v2)
    oof = np.full(len(sel_train_df), np.nan, dtype=np.float64)
    y = pd.to_numeric(sel_train_df["y"], errors="coerce").to_numpy(dtype=np.int64)
    prim = np.asarray(primary_p, dtype=float)
    if len(prim) != len(sel_train_df):
        raise ValueError("primary_p length != selected-train rows")
    rows: list[dict[str, Any]] = []
    for tr_mask, ev_mask, info in folds_geo:
        row: dict[str, Any] = dict(info)
        if not info["used"] or int(ev_mask.sum()) == 0:
            row.update(pr_auc_meta=None, pr_auc_no_meta=None,
                       n_eval_rows=int(ev_mask.sum()), n_pos_eval=0, oof_rows=0)
            rows.append(row)
            continue
        tr_idx = np.flatnonzero(tr_mask)
        ev_idx = np.flatnonzero(ev_mask)
        model = fit_xgb(sel_train_df.iloc[tr_idx], xgb, list(meta_feats))
        p = predict_xgb(model, sel_train_df.iloc[ev_idx], list(meta_feats))
        oof[ev_idx] = p
        y_ev = y[ev_idx]
        n_pos = int((y_ev == 1).sum())
        row.update(
            n_eval_rows=int(len(ev_idx)), n_pos_eval=n_pos,
            pr_auc_meta=pr_auc(y_ev, p) if n_pos else None,
            pr_auc_no_meta=pr_auc(y_ev, prim[ev_idx]) if n_pos else None,
            oof_rows=int(len(ev_idx)),
        )
        rows.append(row)
    n_used = int(sum(1 for r in rows if r.get("used")))
    if n_used < int(wf.require_used_folds):
        raise RuntimeError(
            f"meta WFCV used {n_used} folds < require_used_folds "
            f"{wf.require_used_folds}; check min_train_fraction")
    return {"oof_p": oof, "folds": rows, "n_used": n_used}


def wfcv_meta_vs_primary_gate(folds: Sequence[Mapping[str, Any]],
                              gate: MetaGateConfig) -> dict[str, Any]:
    """Gate: meta > no-meta in >= ``wfcv_n_pass_min`` of the used folds."""
    n_used = 0
    n_pass = 0
    per: list[dict[str, Any]] = []
    for r in folds:
        used = bool(r.get("used"))
        gt: bool | None = None
        if (used and r.get("pr_auc_meta") is not None
                and r.get("pr_auc_no_meta") is not None):
            n_used += 1
            gt = float(r["pr_auc_meta"]) > float(r["pr_auc_no_meta"])
            n_pass += int(gt)
        per.append({
            "fold": int(r.get("fold", -1)), "used": used,
            "pr_auc_meta": r.get("pr_auc_meta"),
            "pr_auc_no_meta": r.get("pr_auc_no_meta"),
            "meta_gt_no_meta": gt,
            "n_eval_rows": r.get("n_eval_rows"),
        })
    ok = bool(n_used >= int(gate.wfcv_n_used_min)
              and n_pass >= int(gate.wfcv_n_pass_min))
    return {"n_used": n_used, "n_pass": n_pass,
            "n_used_min": int(gate.wfcv_n_used_min),
            "n_pass_min": int(gate.wfcv_n_pass_min), "ok": ok, "folds": per}


# ---------------------------------------------------------------------------
# Calibration (isotonic per cluster-liquidity quartile) + conformal abstention
# ---------------------------------------------------------------------------


def fit_isotonics_by_group(
    oof_y: Sequence[int], oof_p: Sequence[float],
    groups: Sequence[int], n_groups: int = 4,
) -> tuple[dict[int, Any], list[dict[str, Any]]]:
    """Per-quartile isotonic calibrators on OOF probabilities.

    A quartile group with < 2 positives falls back to the pooled isotonic fit
    (documented in ``info``); ``None`` calibrator means no data at all (caller
    must not apply it). Pure; sklearn imported lazily.
    """
    from sklearn.isotonic import IsotonicRegression

    y = np.asarray(oof_y, dtype=np.int64)
    p = np.asarray(oof_p, dtype=float)
    groups = np.asarray(groups, dtype=int)
    if len(y) != len(p) or len(p) != len(groups):
        raise ValueError("oof_y/oof_p/groups length mismatch")
    if len(p) and np.any(~np.isfinite(p)):
        raise ValueError("fit_isotonics_by_group: NaN OOF probs")
    pooled = (IsotonicRegression(out_of_bounds="clip", increasing=True)
              .fit(p, y) if len(p) else None)
    cals: dict[int, Any] = {}
    info: list[dict[str, Any]] = []
    for g in range(int(n_groups)):
        m = groups == g
        n = int(m.sum())
        n_pos = int((y[m] == 1).sum())
        if n == 0:
            cals[g] = None
            info.append({"group": g, "n": 0, "n_pos": 0, "method": "empty"})
            continue
        if n_pos >= 2:
            cals[g] = (IsotonicRegression(out_of_bounds="clip", increasing=True)
                       .fit(p[m], y[m]))
            info.append({"group": g, "n": n, "n_pos": n_pos, "method": "isotonic"})
        else:
            cals[g] = pooled
            info.append({"group": g, "n": n, "n_pos": n_pos,
                         "method": "pooled_fallback"})
    return cals, info


def apply_group_calibration(p: Sequence[float], groups: Sequence[int],
                            calibrators: Mapping[int, Any]) -> np.ndarray:
    """Apply the per-group calibrator (``None`` -> hard error). Pure."""
    p = np.asarray(p, dtype=float)
    groups = np.asarray(groups, dtype=int)
    out = np.full(len(p), np.nan)
    for g, cal in calibrators.items():
        m = groups == g
        if not m.any():
            continue
        if cal is None:
            raise ValueError(f"apply_group_calibration: no calibrator for group {g}")
        out[m] = np.asarray(cal.predict(p[m]), dtype=float)
    if np.any(~np.isfinite(out)):
        raise ValueError("apply_group_calibration left NaN calibrations")
    return out


def conformal_quantile(oof_p: Sequence[float], oof_y: Sequence[int],
                       *, alpha: float, split_frac: float = 0.5,
                       ) -> tuple[float, dict[str, Any]]:
    """Split-conformal quantile ``q̂`` from a deterministic first-split of the OOF.

    Classification-conformal (Sadinle/Wasserman style): score of the true label
    ``s = p̂`` when y=1 else ``1−p̂``; nonconformity ``r = 1 − s`` on the
    calibration split (first ``round(n·split_frac)`` OOF rows, no shuffling);
    ``q̂ = r_{(k)}`` with ``k = ceil((n_cal+1)·(1−α))``. Pure.
    """
    p = np.asarray(oof_p, dtype=float)
    y = np.asarray(oof_y, dtype=np.int64)
    n = len(p)
    if n < 2:
        raise ValueError("conformal_quantile needs >= 2 OOF rows")
    n_cal = max(1, int(round(n * float(split_frac))))
    if n_cal > n:
        n_cal = n
    cp = p[:n_cal]
    cy = y[:n_cal]
    s = np.where(cy == 1, cp, 1.0 - cp)
    r = np.sort(1.0 - s)
    k = min(n_cal, int(math.ceil((n_cal + 1) * (1.0 - float(alpha)))))
    q = float(r[k - 1])
    return q, {"alpha": float(alpha), "n_total": int(n), "n_cal": int(n_cal),
               "k": int(k), "split_frac": float(split_frac)}


def conformal_confident_win(p_cal: Sequence[float], qhat: float) -> np.ndarray:
    """True where the conformal set is exactly ``{1}`` (confident win).

    Set = {1} iff ``p̂ ≥ 1−q̂`` and ``1−p̂ < 1−q̂`` (the second is ``p̂ > q̂``);
    both conditions required so ambiguous ``{0,1}`` rows are abstained. Pure.
    """
    p = np.asarray(p_cal, dtype=float)
    return (p >= 1.0 - float(qhat)) & (p > float(qhat))


def conformal_set_counts(p_cal: Sequence[float], qhat: float) -> dict[str, int]:
    """Diagnostic: empirical distribution of the conformal prediction sets."""
    p = np.asarray(p_cal, dtype=float)
    q = float(qhat)
    win = (p >= 1.0 - q) & (p > q)
    loss = ((1.0 - p) >= 1.0 - q) & (p <= q)
    empty = (p < 1.0 - q) & ((1.0 - p) < 1.0 - q)
    ambig = ~(win | loss | empty)
    return {
        "n_confident_win": int(win.sum()),
        "n_confident_loss": int(loss.sum()),
        "n_empty": int(empty.sum()),
        "n_ambiguous": int(ambig.sum()),
        "n_total": int(len(p)),
    }


# ---------------------------------------------------------------------------
# EV ranking score (TRIALS W6 ¶5) + judge-ready frame (MED-1 bridge)
# ---------------------------------------------------------------------------


def ev_statistics_from_train(sel_train_df: pd.DataFrame) -> dict[str, Any]:
    """``E[r|1]`` / ``E[r|0]`` (+ counts) from frozen train ``r_multiple``."""
    y = pd.to_numeric(sel_train_df["y"], errors="coerce").to_numpy(dtype=np.int64)
    r = pd.to_numeric(sel_train_df["r_multiple"], errors="coerce").to_numpy(dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    out = {
        "e_win": float(np.mean(r[y == 1])) if n_pos else float("nan"),
        "e_loss": float(np.mean(r[y == 0])) if n_neg else float("nan"),
        "n_pos": n_pos, "n_neg": n_neg,
    }
    if n_pos and n_neg:
        out["break_even_p"] = float(
            abs(out["e_loss"]) / (out["e_win"] + abs(out["e_loss"])))
    return out


def compute_ev(p_cal: Sequence[float], c_r_cash: Sequence[float],
               e_win: float, e_loss: float) -> np.ndarray:
    """``EV̂ = p̂·E[r|1] − (1−p̂)·|E[r|0]| − c_R_cash`` (TRIALS W6 ¶5). Pure."""
    p = np.asarray(p_cal, dtype=float)
    c = np.asarray(c_r_cash, dtype=float)
    if len(p) != len(c):
        raise ValueError("p_cal/c_r_cash length mismatch")
    return p * float(e_win) - (1.0 - p) * abs(float(e_loss)) - c


def _dt_ns(series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def w6_judge_frame(frame: pd.DataFrame, p_raw_ev: Sequence[float],
                   p_calibrated: Sequence[float],
                   *,
                   holding_ts_col: str = "t1_ts",
                   ) -> pd.DataFrame:
    """Judge-ready predictions frame (canonical ``PREDICTIONS_SCHEMA_V2`` + extras).

    **MED-1 bridge:** the meta ranking score is ``EV̂`` — an unbounded money
    value, not a probability — so it lives in ``p_raw`` (any finite float),
    while ``p_calibrated`` keeps the calibrated meta probability (in [0, 1])
    so the canonical ``validate_predictions`` contract passes and the CLI
    ``--score p_raw`` selection is **byte-identical** to the in-process
    ``judge_metrics`` over the same frame. ``day``/``t1_ts`` are normalized to
    tz-naive ``datetime64[ns]`` at the single choke point (the numpy-2
    ``_union_day_rank`` ns contract). Pure.
    """
    need = {"contract_id", "day", "segment", "y", "r_multiple", "c_R",
            "c_R_cash", "cluster", holding_ts_col}
    missing = need - set(frame.columns)
    if missing:
        raise ValueError(f"w6_judge_frame frame missing: {sorted(missing)}")
    p0 = pd.to_numeric(pd.Series(p_raw_ev), errors="coerce").to_numpy(dtype=float)
    pc = pd.to_numeric(pd.Series(p_calibrated), errors="coerce").to_numpy(dtype=float)
    if len(p0) != len(frame) or len(pc) != len(frame):
        raise ValueError("p_raw/p_calibrated length != frame rows")
    if np.any(~np.isfinite(p0)) or np.any(~np.isfinite(pc)):
        raise ValueError("p_raw and p_calibrated must be finite for every row")
    if np.any(pc < 0.0) or np.any(pc > 1.0):
        raise ValueError("p_calibrated must lie in [0, 1] (judge contract)")
    out = pd.DataFrame({
        "contract_id": frame["contract_id"].astype(str),
        "day": _dt_ns(frame["day"]),
        "segment": frame["segment"].astype(str),
        "p_calibrated": pc.copy(),
        "p_raw": p0.copy(),
        "y": pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=np.int64),
        "r_multiple": pd.to_numeric(frame["r_multiple"], errors="coerce").to_numpy(dtype=float),
        "c_R": pd.to_numeric(frame["c_R"], errors="coerce").to_numpy(dtype=float),
        "cluster": frame["cluster"].astype(str),
        holding_ts_col: _dt_ns(frame[holding_ts_col]),
        "c_R_cash": pd.to_numeric(frame["c_R_cash"], errors="coerce").to_numpy(dtype=float),
    })
    cols = ["contract_id", "day", "segment", "p_calibrated", "p_raw",
            "y", "r_multiple", "c_R", "cluster", holding_ts_col, "c_R_cash"]
    return out[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Random same-N null (TRIALS W6 ¶5 'random-выбор того же N среди cost-ok', 25 seeds)
# ---------------------------------------------------------------------------


def random_null_ev(meta_cands: pd.DataFrame, n_pick: int,
                   seeds: Sequence[int], *, seed_offset: int = 0,
                   y_col: str = "y", r_multiple_col: str = "r_multiple",
                   c_r_cash_col: str = "c_R_cash") -> dict[str, Any]:
    """``K`` seeded uniform picks of ``n_pick`` rows from the meta candidate pool.

    Same methodology as the judge's intrinsic ``random@rate`` control (uniform
    pick of the achieved count from the cost-ok pool) but on **EV** and with the
    pre-registered **25 seeds**; each seed returns the mean per-trade ``r_net =
    r_multiple − c_R_cash`` and precision of the picked rows. Pure/deterministic.
    """
    if len(meta_cands) == 0:
        raise ValueError("random_null_ev: empty meta candidate pool")
    y = pd.to_numeric(meta_cands[y_col], errors="coerce").to_numpy(dtype=np.int64)
    r = pd.to_numeric(meta_cands[r_multiple_col], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(meta_cands[c_r_cash_col], errors="coerce").to_numpy(dtype=float)
    r_net = r - np.where(np.isfinite(c), c, 0.0)
    n = min(int(n_pick), len(meta_cands))
    evs: list[float] = []
    precs: list[float] = []
    for s in seeds:
        rng = np.random.default_rng(int(s) + int(seed_offset) * 1000003)
        pick = rng.choice(len(meta_cands), size=n, replace=False)
        evs.append(float(np.mean(r_net[pick])))
        precs.append(float(np.mean(y[pick])))
    return {
        "n_seeds": int(len(evs)),
        "n_pick": int(n),
        "mean_ev": float(np.mean(evs)),
        "std_ev": float(np.std(evs)),
        "p97_5_ev": float(np.percentile(evs, 97.5)),
        "mean_precision": float(np.mean(precs)),
        "evs": [round(float(x), 6) for x in evs],
    }


def null_p_metric(ev_meta: float, evs: Sequence[float]) -> dict[str, Any]:
    """``(1 + #{seed EV >= meta EV}) / (K+1)`` (W5 convention)."""
    arr = [float(x) for x in evs if np.isfinite(float(x))]
    if not arr:
        raise ValueError("null_p_metric: no finite null EVs")
    n_ge = int(sum(1.0 for x in arr if x >= float(ev_meta)))
    return {"K": len(arr), "n_ge": n_ge, "p": (1.0 + n_ge) / (len(arr) + 1.0)}


# ---------------------------------------------------------------------------
# Gate assembly (TRIALS W6 ¶7, amended M1–M3)
# ---------------------------------------------------------------------------


def tier2_ev_target(n_realized: float, numerator: float = 7.5) -> float:
    """``EV >= 7.5/N_realized`` (**M1**: code value 7.5, not 0.75). Pure."""
    if not np.isfinite(float(n_realized)) or float(n_realized) <= 0.0:
        raise ValueError(f"tier2_ev_target: N_realized must be > 0, got {n_realized!r}")
    return float(numerator) / float(n_realized)


def tier2_hit_target(n_realized: float, b_net: float,
                     numerator: float = 7.5) -> float:
    """``hit >= (1 + 7.5/N_realized)/(1 + b_net)`` (M1⇔tier-2, M2 realized)."""
    return float((1.0 + tier2_ev_target(n_realized, numerator)) / (1.0 + float(b_net)))


def tier1_checks(metrics: Mapping[str, Any], gate: MetaGateConfig) -> dict[str, Any]:
    """tier-1 (ADR-0025 paper). **M3**: ``n >= 100`` is hard -- never softened;
    below it the verdict is reported at the actual ``n`` with the documented
    power caveat and tier-1 is FAIL even at ``EV_net >= +0.10R``."""
    ev_net = float(metrics.get("ev_net", float("nan")))
    ev_ci = metrics.get("ev_ci_95")
    dd = metrics.get("monthly_dd_p5_pct", float("nan"))
    n = int(metrics.get("n", 0))
    ev_ge = bool(np.isfinite(ev_net) and ev_net >= float(gate.ev_tier1_min))
    ev_ci_excl = bool(isinstance(ev_ci, (list, tuple)) and len(ev_ci) == 2
                      and (float(ev_ci[0]) > 0.0 or float(ev_ci[1]) < 0.0))
    dd_ok = bool(np.isfinite(dd) and dd >= float(gate.dd_p5_min))
    n_ok = bool(n >= int(gate.n_min))
    return {
        "ev_net": ev_net, "ev_ci_95": (list(ev_ci) if ev_ci else None),
        "monthly_dd_p5_pct": dd, "n": n,
        "n_min": int(gate.n_min),
        "ev_ge_0_10": ev_ge,
        "ev_ci_excl_0": ev_ci_excl,
        "dd_p5_ge_minus3": dd_ok,
        "n_ge_100": n_ok,
        "power_caveat": not n_ok,
        "pass": bool(ev_ge and ev_ci_excl and dd_ok and n_ok),
    }


def tier2_checks(metrics: Mapping[str, Any], n_realized: float,
                 gate: MetaGateConfig) -> dict[str, Any]:
    """tier-2 (goal) -- evaluated at the REALIZED rate ``N_realized`` (M2)."""
    ev_net = float(metrics.get("ev_net", float("nan")))
    precision = float(metrics.get("precision", float("nan")))
    ev_t = tier2_ev_target(n_realized, gate.tier2_ev_numerator)
    hit_t = tier2_hit_target(n_realized, gate.tier2_b_net, gate.tier2_ev_numerator)
    return {
        "N_nominal": int(metrics.get("n_nominal", 0)),
        "N_realized": float(n_realized),
        "ev_target": ev_t,
        "hit_target": hit_t,
        "b_net": float(gate.tier2_b_net),
        "ev_ok": bool(np.isfinite(ev_net) and ev_net >= ev_t),
        "hit_ok": bool(np.isfinite(precision) and precision >= hit_t),
        "pass": bool(np.isfinite(ev_net) and ev_net >= ev_t
                     and np.isfinite(precision) and precision >= hit_t),
    }


# ---------------------------------------------------------------------------
# Portfolio table (judge-driven; MED-1 byte-identity with the CLI)
# ---------------------------------------------------------------------------


def _judge_n(judge_module, frame: pd.DataFrame, *, score_col: str,
             max_positions: int, cost_r_max: float, holding: int,
             holding_ts_col: str, max_rate: float) -> dict[str, Any]:
    """One judge run (in-process canonical ``judge_metrics``), metrics only.

    The bootstrap geometry uses the **module defaults** (``BOOT_B``/``BOOT_SEED``)
    -- the CLI has no flags for them, so this is the only way the in-process
    result is byte-identical to the canonical ``eval_harness.py`` invocation
    (**MED-1**).
    """
    n_boot = int(getattr(judge_module, "BOOT_B", 2000))
    boot_seed = int(getattr(judge_module, "BOOT_SEED", 20261205))
    m = judge_module.judge_metrics(
        frame, selectivity=0.025, cost_r_max=float(cost_r_max),
        holding=int(holding), max_positions=int(max_positions),
        score_col=str(score_col), protocol="threshold",
        max_rate=float(max_rate), holding_ts_col=holding_ts_col,
        n_boot=n_boot, boot_seed=boot_seed,
    )
    return m


def portfolio_table(
    judge_module,
    val_full: pd.DataFrame,       # judge-ready frame, full val (base always_long)
    meta_val: pd.DataFrame,       # judge-ready frame, meta candidates (EV̂ score)
    no_meta_val: pd.DataFrame,    # judge-ready frame, no-meta candidates (p_primary)
    meta_cands_df: pd.DataFrame,  # meta candidate pool (EV̂/ev row stats for null)
    *,
    ns: Sequence[int],
    max_positions: int,
    cost_r_max: float,
    holding: int,
    holding_ts_col: str,
    gate: MetaGateConfig,
    inner: MetaInnerConfig,
    base: float,
) -> dict[str, Any]:
    """Judge-driven portfolio table for ``N ∈ ns``.

    ``meta_val`` / ``no_meta_val`` are already ``w6_judge_frame``-shaped (EV̂ in
    ``p_raw``, p_calibrated in [0,1]). For every N the judge runs with
    ``max_rate=N`` (threshold). Per N: meta/no-meta metrics (precision, EV_net,
    realized rate, day-block CI, wilson, auc_pr), lifts ``L = prec/base`` and
    ΔL(meta−no-meta), the 25-seed random null on the meta EV, tier-1/tier-2
    gates (M1–M3), and stress ×1.5/×2 on the meta selection. Deterministic.
    """
    table: dict[str, Any] = {}
    base = float(base)
    if not np.isfinite(base) or base <= 0.0:
        raise ValueError(f"portfolio_table: base must be finite > 0, got {base!r}")
    # always_long base on the full val segment (one judgment)
    n_boot = int(getattr(judge_module, "BOOT_B", 2000))
    boot_seed = int(getattr(judge_module, "BOOT_SEED", 20261205))
    base_m = judge_module.judge_metrics(
        val_full, selectivity=0.025, cost_r_max=float(cost_r_max),
        holding=int(holding), max_positions=int(max_positions),
        score_col="p_raw", protocol="threshold", max_rate=10.0,
        holding_ts_col=holding_ts_col, n_boot=n_boot, boot_seed=boot_seed)
    al = base_m.get("always_long") or {}
    base_recomputed = float(al.get("precision", float("nan")))
    if not np.isfinite(base_recomputed) or not np.isclose(base_recomputed, base,
                                                          rtol=1e-9, atol=1e-12):
        raise AssertionError(
            f"always_long base {base_recomputed:.9g} != passed base {base:.9g} "
            "(judge frame drift)")

    for N in ns:
        m_meta = _judge_n(judge_module, meta_val, score_col="p_raw",
                          max_positions=max_positions, cost_r_max=cost_r_max,
                          holding=holding, holding_ts_col=holding_ts_col,
                          max_rate=float(N))
        m_nm = _judge_n(judge_module, no_meta_val, score_col="p_raw",
                        max_positions=max_positions, cost_r_max=cost_r_max,
                        holding=holding, holding_ts_col=holding_ts_col,
                        max_rate=float(N))
        prec_m = _f(m_meta["precision"]); prec_nm = _f(m_nm["precision"])
        n_sel = int(m_meta["n_selected"])
        n_realized = _f(m_meta["rate_per_month"])

        # per-N monthly p5 DD on the actual selected trades (net, 0.4% risk)
        mdd = _monthly_p5_pct(m_meta.get("selected"))

        meta_row = _metric_slice(m_meta, n_nominal=int(N),
                                 monthly_dd_p5_pct=mdd)
        nm_row = _metric_slice(m_nm, n_nominal=int(N),
                               monthly_dd_p5_pct=float("nan"))

        # random same-N null (25 seeds) on the meta candidate pool
        nul = random_null_ev(meta_cands_df, n_pick=n_sel,
                             seeds=inner.random_seeds, seed_offset=int(N))
        np_ = null_p_metric(_f(meta_row["ev_net"]), nul["evs"])

        t1 = tier1_checks(meta_row, gate)
        t2 = tier2_checks(meta_row, n_realized, gate)

        # stress ×1.5 / ×2 on the meta selection (same judge frame, scaled costs)
        stress: dict[str, dict[str, float]] = {}
        st_frame = meta_val.copy()
        for mult in (1.5, 2.0):
            tmp = st_frame.copy()
            tmp["c_R"] = tmp["c_R"].to_numpy(dtype=float) * float(mult)
            tmp["c_R_cash"] = tmp["c_R_cash"].to_numpy(dtype=float) * float(mult)
            mm = _judge_n(judge_module, tmp, score_col="p_raw",
                          max_positions=max_positions, cost_r_max=cost_r_max,
                          holding=holding, holding_ts_col=holding_ts_col,
                          max_rate=float(N))
            stress[f"x{mult:g}"] = {
                "ev_net": _f(mm["ev_net"]),
                "n_selected": int(mm["n_selected"]),
                "rate_per_month": _f(mm["rate_per_month"]),
            }

        l_meta = prec_m / base if np.isfinite(prec_m) else float("nan")
        l_nm = prec_nm / base if np.isfinite(prec_nm) else float("nan")
        tier_pass = bool(t1.get("pass") or t2.get("pass"))
        stress_ok = bool(stress.get("x1.5", {}).get("ev_net", float("-inf"))
                         >= float(gate.stress_x1_5_min))
        table[str(N)] = {
            "N_nominal": int(N),
            "meta": meta_row,
            "no_meta": nm_row,
            "base_always_long": base,
            "L_meta": l_meta,
            "L_no_meta": l_nm,
            "delta_lift_meta_minus_no_meta": (l_meta - l_nm
                                              if np.isfinite(l_meta - l_nm)
                                              else float("nan")),
            "random_null": nul,
            "null_p": float(np_["p"]),
            "null_K": int(np_["K"]),
            "null_n_ge": int(np_["n_ge"]),
            "tier1": t1,
            "tier2": t2,
            "stress": stress,
            "stress_x1_5_ok": stress_ok,
            "tier_pass": tier_pass,
            "pass": bool(tier_pass and stress_ok),
        }
    return table


def _f(v) -> float:
    return float(v) if v is not None and v == v else float("nan")


def _metric_slice(m: Mapping[str, Any], *, n_nominal: int,
                  monthly_dd_p5_pct: float) -> dict[str, Any]:
    return {
        "n_nominal": int(n_nominal),
        "n": int(m["n_selected"]),
        "n_days_in_segment": int(m["n_days"]),
        "rate_per_month": _f(m["rate_per_month"]),
        "precision": _f(m["precision"]),
        "wilson_lb_95": m.get("wilson_lb_95"),
        "precision_ci_95": list(m["precision_ci_95"]) if m.get("precision_ci_95") else None,
        "ev_net": _f(m["ev_net"]),
        "ev_basis": m.get("ev_basis"),
        "ev_ci_95": list(m["ev_ci_95"]) if m.get("ev_ci_95") else None,
        "auc_pr": _f(m["auc_pr"]),
        "auc_pr_calibrated": _f(m["auc_pr_calibrated"]),
        "monthly_dd_p5_pct": float(monthly_dd_p5_pct) if np.isfinite(float(monthly_dd_p5_pct)) else None,
        "n_hits": int(m["n_hits"]),
        "always_long": {k: v for k, v in (m.get("always_long") or {}).items()},
        "random": {k: (v if k != "seeds" else len(v))
                   for k, v in (m.get("random") or {}).items()},
    }


def _selected_from(m: Mapping[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """The judge's selected rows re-attached for a monthly p5 DD computation."""
    sel = m.get("selected")
    if sel is None or not isinstance(sel, pd.DataFrame) or not len(sel):
        return sel if isinstance(sel, pd.DataFrame) else pd.DataFrame()
    return sel


def _monthly_p5_pct(sel: pd.DataFrame) -> float:
    """p5 monthly PnL % over the selected trades (net, 0.4% risk)."""
    if sel is None or not isinstance(sel, pd.DataFrame) or not len(sel):
        return float("nan")
    ev_col = "c_R_cash" if "c_R_cash" in sel.columns else "c_R"
    c = pd.to_numeric(sel[ev_col], errors="coerce").to_numpy(dtype=float)
    r = pd.to_numeric(sel["r_multiple"], errors="coerce").to_numpy(dtype=float)
    r_net = r - np.where(np.isfinite(c), c, 0.0)
    pidx = pd.PeriodIndex(pd.to_datetime(sel["day"], errors="coerce"), freq="M")
    codes = (pidx.asi8 - int(pidx.asi8.min())).astype(np.int64)
    sums = np.bincount(codes, weights=r_net, minlength=int(codes.max()) + 1)
    pnl = 0.004 * 100.0 * sums
    return float(np.percentile(pnl, 5.0))


def gate_controls(portfolio: Mapping[str, Any],
                  wfcv: Mapping[str, Any], gate: MetaGateConfig) -> dict[str, Any]:
    """Aggregate the cross-N controls (WFCV / null / stress) and overall verdict.

    ``controls_ok = wfcv_ok ∧ null_ok`` (null = max over N of the random-null p);
    per-N ``stress_x1_5_ok`` is reported. Overall ``pass = any(tier1 or tier2
    over N) ∧ controls_ok``.
    """
    wfcv_ok = bool(wfcv.get("ok"))
    null_ps = {str(N): float(row["null_p"]) for N, row in portfolio.items()}
    null_max = max(null_ps.values()) if null_ps else float("nan")
    null_ok = bool(np.isfinite(null_max) and null_max <= float(gate.null_p_max))
    any_pass = False
    reasons: list[str] = []
    for N, row in portfolio.items():
        if bool(row.get("pass")):
            any_pass = True
        if not bool(row.get("stress_x1_5_ok")):
            reasons.append(f"N{N} stress x1.5 EV<0")
    if not any_pass:
        reasons.append("no N reaches tier-1/tier-2 with stress x1.5 >= 0")
    if not wfcv_ok:
        reasons.append(f"wfcv {wfcv.get('n_pass')}/{wfcv.get('n_used')}")
    if not null_ok:
        reasons.append(f"null max p {null_max:.3f} > {gate.null_p_max}")
    return {
        "wfcv": {k: wfcv[k] for k in ("n_used", "n_pass", "n_used_min",
                                      "n_pass_min", "ok")},
        "wfcv_ok": wfcv_ok,
        "null_p_max": float(gate.null_p_max),
        "null_p_max_over_n": float(null_max),
        "null_ok": null_ok,
        "controls_ok": bool(wfcv_ok and null_ok),
        "pass": bool(any_pass and wfcv_ok and null_ok),
        "reasons": reasons,
    }


__all__ = [
    "TRADING_DAYS_PER_MONTH",
    "ECON_JSON_B_NET",
    "MetaInnerConfig", "MetaGateConfig", "MetaConfig",
    "primary_select_threshold", "select_primary", "selected_masks",
    "selection_asymmetry",
    "cluster_liquidity_quartiles", "quartile_of",
    "meta_and_primary_wfcv", "wfcv_meta_vs_primary_gate",
    "fit_isotonics_by_group", "apply_group_calibration",
    "conformal_quantile", "conformal_confident_win", "conformal_set_counts",
    "ev_statistics_from_train", "compute_ev", "w6_judge_frame",
    "random_null_ev", "null_p_metric",
    "tier2_ev_target", "tier2_hit_target", "tier1_checks", "tier2_checks",
    "portfolio_table", "gate_controls",
]
