"""Continuous first-passage (touch-grid) engine (PLAN-20261205, P1).

For every ``(front secid, trading day, side)`` decision row of the **full**
front calendar -- not only the H=30 survivors, so H != 30 cells carry no
survivorship bias -- the engine computes, once per row over a fixed max
horizon ``HMAX``:

* ``T_profit[k_tp]`` -- day index (1-based) of the first touch of the TP
  barrier ``entry * (1 + side * k_tp * atr_pct)``, or ``HMAX + 1`` when the
  barrier is never touched within the row's available horizon;
* ``T_loss[k_sl]`` -- the same for the SL barrier
  ``entry * (1 - side * k_sl * atr_pct)``.

A geometry ``(k_sl, k_tp, H)`` then reads the two touch arrays, applies its
own **per-H roll/expiry admission mask** (window ``[D, D + H]``,
``_span_reason`` from ``labels_v2`` -- the exact canonical labeler row set),
and yields the label ``y = (T_profit <= H) & (T_profit < T_loss)``.  SL wins
on a simultaneous touch (ADR-0002); ``H+1`` is the "not touched" sentinel, so
timeouts are emitted correctly (``y=0``, ``barrier='time'``).

Everything is pure/deterministic (no RNG, no network, no absolute paths) and
reuses ``labels_v2`` helpers so the control combo (1.0, 1.65, 30) reproduces
the frozen labels bit-for-bit (25 880/25 880, base 0.37218).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.labels import atr_wilder
from nn_robot.data.labels_v2 import (
    LabelsV2Config,
    _build_front_index,
    _is_front_day,
    _normalize_daily,
    _span_reason,
)
from nn_robot.backtest.costs import (
    attach_costs_to_labels,
    CostModel,
    CostsConfig,
)

# --- Grids (PLAN-20261205 §2.3): user-fixed level lists --------------------
KSL_LEVELS: tuple[float, ...] = (
    0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0,
)
KTP_LEVELS: tuple[float, ...] = (
    0.5, 0.75, 1.0, 1.25, 1.5, 1.65, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0,
)
H_LEVELS: tuple[int, ...] = (5, 10, 20, 30, 45, 60)
HMAX_DEFAULT = 60

# Days are decided at the decision-day close window; segments are the frozen
# time-based boundaries (labels_v2 day-axis split, train/val/test 70/15/15).
SEG_TRAIN_BOUND = pd.Timestamp("2024-07-26")
SEG_VAL_BOUND = pd.Timestamp("2025-09-26")

# Control combo (TRIALS T-20261205-05): must reproduce frozen labels exactly.
CONTROL_K_SL = 1.0
CONTROL_K_TP = 1.65
CONTROL_H = 30

MAX_COST_R = 0.10            # engine c_R filter (ADR-0018)
POSITION_CAP = 3             # risk limit: <= 3 concurrent positions
TRADING_DAYS_PER_MONTH = 21.0

# Per-level touch array width; everything stores touches as int16.
TOUCH_DTYPE = np.int16


def _lvl_col(prefix: str, level: float) -> str:
    """Column name for a grid level: ``tp_1.65`` / ``sl_1.00`` / ``adm_30``."""
    return f"{prefix}_{level:.2f}" if isinstance(level, float) else f"{prefix}_{int(level)}"


def _window_cum(
    highs: np.ndarray, lows: np.ndarray, pos: np.ndarray, hmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row window running extremes.

    ``pos`` = bar index of each row's decision day ``D``; for every row and
    every j = 0..hmax-1 the bar ``D+1+j`` is taken (columns beyond the bar
    count are NaN). Returns:

    * ``cum_hi`` (K, hmax) -- running max of highs over D+1..D+j;
    * ``cum_lo`` (K, hmax) -- running min of lows over D+1..D+j;
    * ``horizon`` (K,) -- number of available bars per row (``<= hmax``).
    """
    n = len(highs)
    grid = np.arange(hmax)[None, :]
    jidx = pos[:, None] + 1 + grid
    valid = jidx < n
    jc = np.where(valid, jidx, max(n - 1, 0))
    hi_win = np.where(valid, highs[jc], np.nan)
    lo_win = np.where(valid, lows[jc], np.nan)
    cum_hi = np.fmax.accumulate(hi_win, axis=1)
    cum_lo = np.fmin.accumulate(lo_win, axis=1)
    return cum_hi, cum_lo, valid.sum(axis=1)


def _first_touch(mask: np.ndarray, hmax: int) -> np.ndarray:
    """1-based first-touch day per row, or ``hmax+1`` when never touched."""
    any_hit = mask.any(axis=1)
    idx = np.argmax(mask, axis=1)
    return np.where(any_hit, idx + 1, hmax + 1).astype(TOUCH_DTYPE)


def _segment_of(day: Any) -> str:
    d = pd.Timestamp(day).normalize()
    if d <= SEG_TRAIN_BOUND:
        return "train"
    if d <= SEG_VAL_BOUND:
        return "val"
    return "test"


def _segment_array(days: pd.Series) -> np.ndarray:
    arr = np.empty(len(days), dtype=object)
    d = pd.to_datetime(days).dt.normalize()
    arr[:] = "test"
    arr[d <= SEG_TRAIN_BOUND] = "train"
    arr[(d > SEG_TRAIN_BOUND) & (d <= SEG_VAL_BOUND)] = "val"
    return arr


def build_pool(
    front: pd.DataFrame,
    lake: Mapping[str, pd.DataFrame],
    *,
    cfg: LabelsV2Config,
    ksl: Sequence[float] = KSL_LEVELS,
    ktp: Sequence[float] = KTP_LEVELS,
    hlevels: Sequence[int] = H_LEVELS,
    hmax: int = HMAX_DEFAULT,
    cost_model: CostModel | None = None,
) -> pd.DataFrame:
    """Build the full decision pool + per-level touch arrays + admissions.

    Population (PLAN-20261205 §2.1): every non-gap front ``(secid, day)`` row
    of the front calendar, duplicated for both sides = 57 538 rows.  Per-contract
    PIT bars give ``entry`` (next open + side slippage) and ``atr_pct``
    (strictly <= D-1); rows whose max-horizon window falls off the bar table
    are kept with a shorter ``horizon`` and admitted per-H later.

    Output columns on ``pool``:
      keys      ``contract_id, day, side, asset, segment, i, horizon``
      levels    ``tp_<k_tp:0.2f>`` (12), ``sl_<k_sl:0.2f>`` (8) int16 touches
      admission ``adm_<H>`` (6) int8 masks (per-H roll/expiry exclusion)
      costs     ``cR_<k_sl:0.2f>``/``cOk_<k_sl:0.2f>`` (8+8), ADR-0018 margin
      labels    ``y``/``barrier``/``t1_k`` for the frozen control combo
                (CONTROL_K_SL/CONTROL_K_TP/CONTROL_H) as ground-truth c/o

    Deterministic (sorted secids, fixed numeric pipeline); no RNG.
    """
    fr = pd.DataFrame(front)
    fr = fr.dropna(subset=["secid"]).copy()
    fr["day"] = pd.to_datetime(fr["day"], errors="coerce").dt.normalize()
    fr = fr.drop_duplicates(subset=["secid", "day"], keep="first").reset_index(drop=True)

    sec2asset = {
        str(s): str(a)
        for s, a in zip(fr["secid"], fr["asset"])
        if pd.notna(s) and pd.notna(a)
    }
    family_front: dict[str, pd.DataFrame] = {
        a: g for a, g in fr.groupby("asset", sort=False)
    }

    entry_slip = float(cfg.entry_slippage_bps) / 1e4
    records: list[dict[str, Any]] = []
    row_arrays: dict[str, list[np.ndarray]] = {_lvl_col("tp", k): [] for k in ktp}
    row_arrays.update({_lvl_col("sl", k): [] for k in ksl})
    row_arrays.update({_lvl_col("adm", h): [] for h in hlevels})
    row_arrays["entry"] = []
    row_arrays["atr_pct"] = []
    row_arrays["y_control"] = []
    row_arrays["barrier_control"] = []
    row_arrays["t1_control"] = []
    row_arrays["horizon"] = []

    for cid in sorted(set(fr["secid"].astype(str))):
        if cid not in lake:
            continue
        asset = sec2asset.get(cid)
        fam = family_front.get(asset) if asset is not None else None
        front_index = _build_front_index(fam, cid, cfg.roll_days_before_expiry)
        bars = _normalize_daily(lake[cid]).reset_index(drop=True)
        n = len(bars)
        if n < 2:
            continue
        days = bars["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        opens = bars["OPEN"].to_numpy(dtype=float)
        highs = bars["HIGH"].to_numpy(dtype=float)
        lows = bars["LOW"].to_numpy(dtype=float)
        atr = atr_wilder(bars, cfg.atr_period)
        atr_map: dict[np.datetime64, float] = {}
        if len(atr):
            atr_map = {
                t: float(v)
                for t, v in zip(
                    atr.index.to_numpy(dtype="datetime64[ns]"),
                    atr["atr_pct"].to_numpy(dtype=float),
                )
            }
        rows = fr[fr["secid"].astype(str) == cid]
        if not len(rows):
            continue
        rdays = pd.to_datetime(rows["day"]).dt.normalize()
        pos = pd.Index(days).get_indexer(rdays.to_numpy())

        # --- decision rows (front-day def == canonical labeler) with PIT atr.
        # Window feasibility is applied per-H (adm_<h>), NOT globally: the
        # frozen control (H=30) admits rows whose 30-bar window fits even when
        # the full HMAX=60 window runs off the end of the bar table. The only
        # global requirement is a previous bar (PIT atr) and a next open bar
        # (entry = open[D+1]); any H>=1 cell needs pos+h<=n-1 => pos<=n-2.
        keep = np.isfinite(pos) & (pos >= 1) & (pos + 1 <= n - 1)
        isf = np.zeros(len(rows), dtype=bool)
        for r in range(len(rows)):
            isf[r] = bool(_is_front_day(front_index, rdays.iloc[r]))
        keep = keep & isf
        idx = np.arange(len(rows))[keep]
        if not len(idx):
            continue
        ppos = pos[idx]
        atr_vals = np.array([
            atr_map.get(days[(int(pp) - 1)], np.nan) for pp in ppos
        ], dtype=float)
        ok_atr = np.isfinite(atr_vals)
        idx = idx[ok_atr]
        if not len(idx):
            continue
        ppos = ppos[ok_atr]
        atr_vals = atr_vals[ok_atr]

        cum_hi, cum_lo, horizon = _window_cum(highs, lows, ppos, hmax)
        for side in (1, -1):
            entry = opens[ppos + 1] * (1.0 + side * entry_slip)
            # touch masks per level (long: TP on high, SL on low; short mirrored)
            for ktp_i, k in enumerate(ktp):
                tp = entry * (1.0 + side * k * atr_vals)
                m = cum_hi >= tp[:, None] if side == 1 else cum_lo <= tp[:, None]
                row_arrays[_lvl_col("tp", k)].append(
                    _first_touch(m, hmax))
            for ksl_i, k in enumerate(ksl):
                sl = entry * (1.0 - side * k * atr_vals)
                m = cum_lo <= sl[:, None] if side == 1 else cum_hi >= sl[:, None]
                row_arrays[_lvl_col("sl", k)].append(
                    _first_touch(m, hmax))
            # per-H admission: window bar availability + span reason over [D, D+H]
            for h in hlevels:
                ok_h = ppos + h <= n - 1
                span_ok = np.zeros(len(ppos), dtype=bool)
                for r in range(len(ppos)):
                    if not ok_h[r]:
                        continue
                    span_ok[r] = (
                        _span_reason(
                            front_index, None, days[int(ppos[r])],
                            days[int(ppos[r]) + int(h)],
                        ) is None
                    )
                row_arrays[_lvl_col("adm", h)].append(
                    (ok_h & span_ok).astype(np.int8))
            # control label (frozen geometry 1.0/1.65/30), for cross-check only
            y_c, bar_c, t1_c = label_for_array(
                row_arrays[_lvl_col("tp", CONTROL_K_TP)][-1],
                row_arrays[_lvl_col("sl", CONTROL_K_SL)][-1],
                CONTROL_H,
            )
            row_arrays["y_control"].append(y_c)
            row_arrays["barrier_control"].append(bar_c)
            row_arrays["t1_control"].append(t1_c)
            row_arrays["entry"].append(entry)
            row_arrays["atr_pct"].append(atr_vals)
            row_arrays["horizon"].append(horizon)
            for r in idx:
                records.append({
                    "contract_id": cid,
                    "day": rdays.iloc[r],
                    "side": int(side),
                    "asset": asset,
                    "segment": _segment_of(rdays.iloc[r]),
                })

    if not records:
        raise ValueError("build_pool: empty pool (no contracts with lake data)")

    pool = pd.DataFrame(records)
    concat = {k: (np.concatenate(v) if v else np.array([], dtype=np.int8))
              for k, v in row_arrays.items()}
    n = len(pool)
    for k, arr in concat.items():
        pool[k] = arr[:n]
    pool["i"] = np.arange(n, dtype=np.int64)  # informational row id

    # --- costs per k_sl level via the canonical source (ADR-0018, margin) ---
    cm = cost_model if cost_model is not None else CostModel(CostsConfig.from_yaml())
    families, go_ratios = load_family_costs()
    for ksl_i, k in enumerate(ksl):
        sl = pool["entry"].to_numpy(float) * (
            1.0 - pool["side"].to_numpy(float) * k * pool["atr_pct"].to_numpy(float))
        sub = pool[["contract_id", "entry"]].copy()
        sub["sl"] = sl
        c = attach_costs_to_labels(sub, sec2asset, families, go_ratios, cm)
        pool[f"cR_{k:.2f}"] = c["c_R"].to_numpy(dtype=float)
        pool[f"cOk_{k:.2f}"] = c["cost_ok"].to_numpy(dtype=bool)
    return pool.reset_index(drop=True)


def label_for_array(
    tp_touch: np.ndarray, sl_touch: np.ndarray, h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label arrays from precomputed per-row touch arrays for one combo.

    ``tp_touch``/``sl_touch`` are the raw (pre-clip) touch day arrays
    (1-based, sentinel = HMAX+1).  SL-first on a simultaneous touch (ADR-0002),
    ``H+1`` sentinel => timeout.  Returns ``(y int8, barrier object[str],
    t1_k int16)`` where ``t1_k`` = the barrier day (timeout -> H).
    """
    tp_h = np.minimum(tp_touch, h + 1)
    sl_h = np.minimum(sl_touch, h + 1)
    y = ((tp_h <= h) & (tp_h < sl_h)).astype(np.int8)
    t1 = np.minimum(np.minimum(tp_h, sl_h), h).astype(TOUCH_DTYPE)
    barrier = np.where(y == 1, "tp", np.where(sl_h <= h, "sl", "time"))
    return y, barrier, t1


def load_family_costs() -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """``(asset -> (mpp, fee), asset -> go_ratio)`` from contract_families.yaml."""
    import yaml

    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    raw = yaml.safe_load((root / "configs" / "contract_families.yaml").read_text(
        encoding="utf-8"))["families"]
    families: dict[str, tuple[float, float]] = {}
    go: dict[str, float] = {}
    for asset, v in raw.items():
        families[str(asset)] = (float(v["mpp"]), float(v["fee"]))
        if "go_ratio" in v and v["go_ratio"] is not None:
            go[str(asset)] = float(v["go_ratio"])
    return families, go


def pool_cost_ok(pool: pd.DataFrame, k_sl: float) -> np.ndarray:
    """cost-ok mask for one k_sl level (c_R <= MAX_COST_R, ADR-0018)."""
    col = f"cOk_{k_sl:.2f}"
    if col not in pool.columns:
        raise ValueError(f"pool has no cost column {col!r}")
    return pool[col].to_numpy(dtype=bool)


def day_block_ci(
    days: Any,
    values: Any,
    *,
    n_boot: int = 2000,
    seed: int = 20261205,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Day-block bootstrap percentile CI for the mean of ``values``.

    Block = all observations of one ``day``; blocks are resampled iid with
    replacement (``n_boot`` draws, fixed ``seed`` for byte-determinism).  The
    resampled mean is ``sum(day_totals[sampled]) / sum(day_counts[sampled])``
    -- fully vectorised over the bootstrap axis.  Returns the
    ``[100*alpha/2, 100*(1-alpha/2)]`` percentile interval, or ``None`` when
    there are fewer than 2 unique days (no power).  Pure.
    """
    n_boot, seed, alpha = int(n_boot), int(seed), float(alpha)
    parsed = pd.to_datetime(days, errors="coerce")
    if isinstance(parsed, pd.DatetimeIndex):
        parsed = pd.Series(parsed)
    days = parsed.dt.normalize().to_numpy()
    vals = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    finite = np.isfinite(days) & np.isfinite(vals)
    if len(finite) == 0:
        return None
    d, v = days[finite], vals[finite]
    if len(d) < 2:
        return None
    uniq, inv = np.unique(d.astype("datetime64[D]"), return_inverse=True)
    if int(len(uniq)) < 2:
        return None
    day_totals = np.bincount(inv, weights=v).astype(float)
    day_counts = np.bincount(inv).astype(float)
    ok = day_counts > 0
    day_totals, day_counts = day_totals[ok], day_counts[ok]
    n_days = int(len(day_totals))
    if n_days < 2:
        return None
    rng = np.random.default_rng(seed)
    # (n_boot, n_days) day indices; vectorised mean over all rows of sampled days
    draws = rng.integers(0, n_days, size=(n_boot, n_days))
    tot = day_totals[draws].sum(axis=1)
    cnt = day_counts[draws].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = tot / cnt
    means = means[np.isfinite(means)]
    if len(means) == 0:
        return None
    return (float(np.percentile(means, 100.0 * alpha / 2.0)),
            float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0))))


def admit(pool: pd.DataFrame, h: int) -> np.ndarray:
    """Per-H admission mask (roll/expiry window + bar availability)."""
    col = f"adm_{h}"
    if col not in pool.columns:
        raise ValueError(f"pool has no admission column {col!r}")
    return pool[col].to_numpy(dtype=bool)


def label_for_pool(
    pool: pd.DataFrame, *, k_sl: float, k_tp: float, h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """label_for_array against ``pool`` touch columns for one combo."""
    tp_col, sl_col = _lvl_col("tp", k_tp), _lvl_col("sl", k_sl)
    for col in (tp_col, sl_col):
        if col not in pool.columns:
            raise ValueError(f"pool has no column {col!r}")
    return label_for_array(
        pool[tp_col].to_numpy(dtype=TOUCH_DTYPE),
        pool[sl_col].to_numpy(dtype=TOUCH_DTYPE),
        h,
    )
