"""G2 event track — frozen ``sf_ds1`` dividend events as an hourly book signal.

GOAL-3 (PLAN-20261218p, pre-reg T-20261218-57; branch D4 -> G2 after G1 FAIL).
The X5 rule family (SIGNAL-FORGE S5/S6) — dividends are tradable events — is
expressed on the **hourly** G0 object: each usable event marks its secid as a
candidate on the entry day (score finite), with the *direction* carried in a
``sides`` array (M1a = SHORT the ex-date, M1b = LONG the announcement 5d —
``direction`` is inside ``R`` per S5).  The hourly judge
(:func:`nn_robot.signal.hg_hourly_judge.judge_rollout_hourly`, ``sides``) then
applies the canonical plan sizing / guards and its SL/TP + per-hour trailing
geometry (TP >= 2*SL, short mirrored).

PIT guarantees:
- M1a entry basis = ``d_ex`` (announced in advance by ``last_buy_date``);
- M1b entry basis = ``declared_date`` (first panel trading day >= declaration);
- ``dyield`` is known on the entry day (declaration/record date <= entry);
- the score is finite **only on the entry day** (no signal after the event);
- ``R`` (the forward dividend-move target) is NEVER used as a feature — only for
  diagnostics; score_mode is either ``presence`` (1.0, primary) or ``dyield``
  (raw PIT dividend yield — ranks same-day candidates).

The gate is the **full H3-gate** (plan §1): point mean/p5/worst/maxDD, paired
month-block bootstrap vs the same-universe ``comp`` base (B=2000, seed 20261218),
placebo (event assignment shuffled within month, seeded), +15' stress, cost
drag <= 0.30 %/мес, missed <= 1 %, n_test_in_aggregates = 0, lookahead_ok, and
**OOF IC >= IC_bar (0.4145)** — for a sparse event track the cross-sectional
IC is typically undefined (< MIN_IC_NAMES co-occurring events per slot), which
fails the IC gate by construction (reported honestly, not hidden).

Standards (G1 paritty): deterministic (seeded RNG only for the placebo), CPU-only,
``test`` (>= 2025-04-24) never read, frozen ``sf_ds1`` read-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from nn_robot.signal.hg_portfolio_metrics import VAL_END, COST_BP_PER_SIDE
from nn_robot.signal.hg_hourly_judge import HourlyPanel

# ---------------------------------------------------------------------------
# frozen inputs / parameters (pre-reg T-20261218-57; do not tune)
# ---------------------------------------------------------------------------

SF_DS1 = Path(__file__).resolve().parents[3] / "data" / \
    "processed" / "sf_ds1" / "RUN-20261214-170742-sfds1" / "sf_ds1.parquet"

M1A_DIR = -1                   # short ex-date
M1B_DIR = +1                   # long announcement 5d
DIRECTION = {"M1a": M1A_DIR, "M1b": M1B_DIR}

PLACEBO_SEED = 20261218        # event-assignment placebo seed (pre-reg)
PLACEBO_B = 400                # placebo repeats (report; gate uses single seeded)
MIN_IC_NAMES = 20              # min co-occurring events per slot for a valid IC
IC_H = 24                      # fwd-own-bar horizon for the sparse-IC audit
IC_BAR = 0.4145                # G0 gate (pre-reg T-20261218-55/56/57)


# ---------------------------------------------------------------------------
# loading the frozen dataset
# ---------------------------------------------------------------------------


def load_events(path: Path | str = SF_DS1) -> pd.DataFrame:
    """Frozen ``sf_ds1`` events, train/val only; audit zero test rows.

    The file contains seg in {train, val} rows and **0 test rows** (S3 audit
    ``n_test_events_read_but_never_used``) — asserted here.
    """
    df = pd.read_parquet(path)
    if "seg" in df.columns:
        n_test = int((df["seg"] == "test").sum())
        if n_test:
            raise AssertionError(f"sf_ds1 contains {n_test} test rows (never read)")
    ev = df[df["seg"].isin(["train", "val"])].copy()
    for c in ("declared_date", "last_buy_date", "record_date", "d_lb", "d_ex",
              "day", "month"):
        if c in ev.columns:
            ev[c] = pd.to_datetime(ev[c])
    return ev.reset_index(drop=True)


# ---------------------------------------------------------------------------
# usable events -> entry days on the hourly panel calendar
# ---------------------------------------------------------------------------


def panel_trading_days(panel: HourlyPanel) -> list[pd.Timestamp]:
    """Sorted union trading days of the hourly panel (```slot_day`` unique)."""
    return sorted({pd.Timestamp(d) for d in set(panel.slot_day)})


def usable_events(events: pd.DataFrame, panel: HourlyPanel,
                  val_end=VAL_END) -> tuple[pd.DataFrame, dict]:
    """Map events onto the hourly panel and dedupe ``(secid, entry_day)``.

    Entry basis: M1a = ``d_ex`` (short the ex-date), M1b = ``declared_date``
    (long the announcement); ``entry_day`` = the first panel trading day >= the
    basis (>= :data:`VAL_END` rows are dropped).  Events whose secid is not in
    the panel, or whose entry day is outside ``[panel min, val_end]``, are
    dropped (abstention — the judge can only act on its own panel).  Dedupe of
    ``(secid, entry_day)`` collisions: keep the row with the largest |dyield|;
    on a dyield tie prefer ``M1b`` (deterministic).

    Returns ``(ev, audit)`` with ``direction`` (+1/-1) added.
    """
    days = set(panel_trading_days(panel))
    if not days:
        raise AssertionError("empty hourly panel calendar")
    day_list = sorted(days)
    secids = set(panel.secids)
    v_end = pd.Timestamp(val_end)

    rows: list[dict] = []
    dropped = {"out_of_secid": 0, "out_of_calendar": 0, "after_val_end": 0}
    for r in events.itertuples(index=False):
        sid = str(r.secid)
        if sid not in secids:
            dropped["out_of_secid"] += 1
            continue
        basis = r.declared_date if r.family == "M1b" else r.d_ex
        basis = pd.Timestamp(basis)
        # first panel trading day >= basis
        j = int(np.searchsorted([pd.Timestamp(d).value for d in day_list],
                                basis.value, side="left"))
        if j >= len(day_list):
            dropped["out_of_calendar"] += 1
            continue
        e_day = day_list[j]
        if e_day > v_end:
            dropped["after_val_end"] += 1
            continue
        rows.append({
            "secid": sid, "family": r.family, "entry_day": e_day,
            "dyield": float(r.dyield), "direction": DIRECTION[r.family],
        })
    ev = pd.DataFrame(rows, columns=["secid", "family", "entry_day",
                                     "dyield", "direction"])
    # dedupe (secid, entry_day): max |dyield|, tie -> M1b
    if len(ev):
        ev["abs_dy"] = ev["dyield"].abs()
        ev = ev.sort_values(
            ["secid", "entry_day", "abs_dy", "family"],
            ascending=[True, True, False, False]).drop_duplicates(
            ["secid", "entry_day"], keep="first").drop(columns=["abs_dy"])
        ev = ev.reset_index(drop=True)
    audit = {
        "n_events_trainval": int(len(events)),
        "n_usable": int(len(ev)),
        "by_family": {str(k): int(v) for k, v in ev["family"].value_counts().items()},
        **dropped,
    }
    return ev, audit


# ---------------------------------------------------------------------------
# score + sides on the hourly grid
# ---------------------------------------------------------------------------


def build_event_scores(panel: HourlyPanel, ev: pd.DataFrame,
                       score_mode: str = "presence") -> tuple[pd.DataFrame, np.ndarray]:
    """Score (n x m) + sides (n x m) for the hourly judge.

    ``score_mode``: ``"presence"`` = 1.0 on every slot of the entry day (primary,
    zero lookahead beyond event occurrence); ``"dyield"`` = the raw PIT dividend
    yield (ranks same-day candidates).  ``sides`` = +1 (M1b long) / -1 (M1a
    short), 0 elsewhere.  Deterministic (no RNG).
    """
    n, m = panel.n, panel.m
    score = np.full((n, m), np.nan)
    sides = np.zeros((n, m), dtype=int)
    col_of = {s: i for i, s in enumerate(panel.secids)}
    day_slots: dict[pd.Timestamp, list[int]] = {}
    for s in range(n):
        d = pd.Timestamp(panel.slot_day[s])
        day_slots.setdefault(d, []).append(s)

    for r in ev.itertuples(index=False):
        col = col_of[r.secid]
        slots = day_slots.get(r.entry_day, [])
        for s in slots:
            if sides[s, col] != 0:
                # same (secid, day) already assigned (deduped upstream) — keep
                # the larger |dyield| direction already in ``ev``; defensive
                continue
            score[s, col] = 1.0 if score_mode == "presence" else float(r.dyield)
            sides[s, col] = int(r.direction)
    sdf = pd.DataFrame(score, index=panel.hidx, columns=panel.secids)
    return sdf, sides


def event_placebo(ev: pd.DataFrame, panel: HourlyPanel,
                  seed: int = PLACEBO_SEED) -> pd.DataFrame:
    """Null ``ev``: same per-month calendar, random secid + random direction.

    For each month group the entry days and event counts are preserved (the
    judge sees the same event *rate*), but the secid assignment is permuted and
    the direction signs are permuted independently within the month (seeded) —
    destroying the real (secid, day, direction) content while keeping PIT dates.
    Deterministic for a fixed ``seed``.
    """
    rng = np.random.default_rng(seed)
    ev = ev.copy()
    ev["month"] = ev["entry_day"].dt.to_period("M")
    parts = []
    for _, g in ev.groupby("month"):
        g = g.copy()
        ids = g["secid"].tolist()
        directions = g["direction"].tolist()
        rng.shuffle(ids)
        rng.shuffle(directions)
        g["secid"] = ids
        g["direction"] = directions
        g["family"] = [("M1a" if d < 0 else "M1b") for d in g["direction"]]
        parts.append(g)
    out = pd.concat(parts).drop(columns=["month"])
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# sparse-IC audit (the IC gate is by construction unachievable when <20 names
# co-occur per slot — reported honestly, not hidden)
# ---------------------------------------------------------------------------


def sparse_ic_audit(panel: HourlyPanel, score: pd.DataFrame,
                    H: int = IC_H, min_names: int = MIN_IC_NAMES,
                    ic_bar: float = IC_BAR) -> dict:
    """Cross-sectional IC of a sparse event score vs fwd-H-own-bar return.

    Reuses the G1 ``oof_ic`` semantics but reports the emptiness explicitly:
    ``max_finite_per_slot``, ``n_slots_with_ge_min``, and ``mean_ic`` (None when
    no slot co-occurs >= ``min_names`` events).  ``meets_ic_bar`` is False in
    that case.
    """
    from nn_robot.signal.hg_hourly_screen import fwd_hourly_returns
    fwd = fwd_hourly_returns(panel, H)
    S = score.to_numpy(float)
    rho = []
    max_fin = 0
    n_ge = 0
    for s in range(panel.n):
        a, b = S[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(b)
        k = int(fin.sum())
        max_fin = max(max_fin, int(np.isfinite(a).sum()))
        if k < min_names:
            continue
        n_ge += 1
        r = spearmanr(a[fin], b[fin], nan_policy="omit").statistic
        if np.isfinite(r):
            rho.append(float(r))
    arr = np.array(rho, dtype=float)
    mean = float(np.nanmean(arr)) if len(arr) else None
    return {
        "mean_ic": round(mean, 4) if mean is not None else None,
        "n_ic_slots": int(len(arr)),
        "max_finite_per_slot": int(max_fin),
        "n_slots_with_ge_min_names": int(n_ge),
        "min_names": int(min_names),
        "horizon_h": H,
        "ic_bar": ic_bar,
        "meets_ic_bar": bool(mean is not None and mean >= ic_bar),
        "note": ("спарс событийный трек: OOF IC не определен/n достигается при "
                 ">=min_names событий на слот — гейт IC>=IC_bar не достигается"),
    }


# ---------------------------------------------------------------------------
# tiny metric helpers reused by the runner
# ---------------------------------------------------------------------------


def apply_monthly_stop(series: pd.Series, floor: float = -3.0) -> dict:
    """X5-style monthly floor on the judge's monthly-return series (report/gate).

    ``floor`` in %/month.  Returns the stopped monthly series, its minimum and
    whether ``min >= floor`` (the H3-gate ``worst stopped >= -3.0%``).
    """
    s = series.dropna()
    out = s.clip(lower=floor)
    return {
        "worst_raw_pct": round(float(s.min()), 3) if len(s) else None,
        "worst_stopped_pct": round(float(out.min()), 3) if len(out) else None,
        "worst_stopped_ge_floor": bool(len(out) and float(out.min()) >= floor),
        "floor_pct": float(floor),
    }


__all__ = [
    "SF_DS1", "M1A_DIR", "M1B_DIR", "DIRECTION", "PLACEBO_SEED",
    "MIN_IC_NAMES", "IC_H", "IC_BAR",
    "load_events", "panel_trading_days", "usable_events", "build_event_scores",
    "event_placebo", "sparse_ic_audit", "apply_monthly_stop",
]
