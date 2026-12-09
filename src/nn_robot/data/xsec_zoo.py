"""F1 zoo-of-components module (PLAN-20261209f, wave F1, ``wip/ic-first``).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261209-02 -- the list of
11 signals and their *embedded signs* are FIXED before any run (mechanism, not
fitting).  Every signal is a wide ``[day x secid]`` frame aligned to the
frozen share panel; a positive net IR_c (direct monthly-sum count) means the
named mechanism works.  ``lowturn`` is already registered in the ledger as
component #1 (measured reference) and is NOT rebuilt here.

Signals (all per-secid ``zscore(window=20, min_periods=12)``, the canonical
lowturn convention; sd==0 -> NaN):
    1  amihud   = +z(|ret_d| / value_rub)            (value>0 else NaN)
    2  rev_5    = -z(ret5)
    3  rev_1_oc = -z((close-open)/(high-low))        (high<=low -> NaN)
    4  maxret_20= -z(max 20d daily return)           (lottery short)
    5  mom_12_1 = +z(close.shift(21)/close.shift(252)-1)
    6  mom_3_1  = +z(close.shift(21)/close.shift(63)-1)
    7  low_vol  = -z(std 20d daily return)
    8  res_mom  = +z(mom_12_1 - beta * mkt_12_1), beta = rolling cov/var 252d
                  vs the cross-sectional median market (PIT <= D-1 via
                  ``_rate_beta_series``, which already shifts by one day --
                  NO double shift), mkt_12_1 = daily median of mom_12_1
    9  month_end= we_d * z(ret5), we_d = last 3 trading days of a month
    10 div_yield= +z(trailing-252d sum of dividend_net by declared_date in
                  (D-252, D] / close_D)              (PIT: declared_date<=D)
    11 ex_date  = -z(close_D/close_ref - 1) over D in [last_buy_date-1,
                  last_buy_date+10] and declared_date<=D (last event by
                  last_buy_date wins on overlap); close_ref = close on the
                  last trading day <= last_buy_date-1

Dividend store (read-only, produced by a sibling agent): a parquet with
columns ``secid, dividend_net, declared_date, last_buy_date``
(``declared_date``/``last_buy_date`` datetime64[ns]).  ``div_df=None`` ->
signals 10/11 are all-NaN wide frames (no error) -- the smoke path.

Guarantees (mirror S0/ledger): pure, deterministic, no RNG, no network;
``test`` rows never enter a statistic (only ``train``/``val`` keys are ever
produced; the CLI carries the audit bit from the judge frames).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.xsec_eval import (DEFAULT_HOLD, DEFAULT_PANEL,
                                     MIN_NAMES_FOR_STAT, MIN_NAMES_PER_DAY,
                                     SIDE_FRAC, XsecJudgeConfig, build_book,
                                     build_judge_frames, evaluate_signal,
                                     load_panel, wide)
from nn_robot.data.xsec_families import (_rate_beta_series, month_end_flags,
                                         zscore)
from nn_robot.data.xsec_ledger import (budget_audit, component_corr,
                                       daily_ic_series, ir_p, monthly_ladder)

# --- registered construction knobs (pre-reg T-20261209-02) ------------------
ZOO_WINDOW, ZOO_MIN_PERIODS = 20, 12      # all z-scores (canonical lowturn)
RES_MOM_WINDOW, RES_MOM_MIN = 252, 126    # res_mom beta window / min pairs
DIV_TRAIL_DAYS = 252                      # div_yield trailing lookback (trading days)
EX_DAYS_BEFORE = 1                        # ex_date window: [lbd-1, lbd+EX_WINDOW]
EX_DAYS_AFTER = 10
# --- CPCV (zoo_cpcv) defaults ------------------------------------------------
CPCV_K = 6
CPCV_PURGE = 11                           # day-window purge (as split.py)
CPCV_EMBARGO = 5                          # day-window embargo (as split.py)
CPCV_COST = 0.0007                        # 7 bp one-way ladder basis
# --- gate / verdict (PLAN §5 F1 + §8) ----------------------------------------
GATE_NET_IR = 0.10        # net IR_c >= +0.10 in BOTH train and val (primary tier, 7bp)
VERDICT_F2 = 0.50         # IR_p >= 0.50 -> "F2"
VERDICT_F2_R1R4 = 0.40    # [0.40, 0.50) -> "F2 w/ R1+R4"; below -> insufficient
RHO_BAR_GATE = 0.15       # reported target for rho_bar (informational in gate)
AVG_IR_GATE = 0.25        # reported target for average net IR selected

SIGNAL_NAMES: tuple[str, ...] = ("amihud", "rev_5", "rev_1_oc", "maxret_20",
                                 "mom_12_1", "mom_3_1", "low_vol", "res_mom",
                                 "month_end", "div_yield", "ex_date")

SIGNAL_META: dict[str, dict[str, str]] = {
    "amihud": {"mechanism": "премия за неликвидность: +z20(|ret_d|/value_rub)",
               "horizon": "F (1-5 d)", "venue": "акции MOEX TQBR",
               "expected_sign": "+", "fam": "ликвидность"},
    "rev_5": {"mechanism": "короткосрочный реверс: -z20(ret5)",
              "horizon": "F (1-5 d)", "venue": "акции MOEX TQBR",
              "expected_sign": "-", "fam": "ценообразование"},
    "rev_1_oc": {"mechanism": "интрадей-реверс: -z20((close-open)/(high-low))",
                 "horizon": "F (1-5 d)", "venue": "акции MOEX TQBR",
                 "expected_sign": "-", "fam": "ценообразование"},
    "maxret_20": {"mechanism": "шорт лотерейных MAX: -z20(max 20d ret)",
                  "horizon": "S", "venue": "акции MOEX TQBR",
                  "expected_sign": "-", "fam": "лотерея"},
    "mom_12_1": {"mechanism": "моментум 12-1: +z20(close.shift(21)/close.shift(252)-1)",
                 "horizon": "S", "venue": "акции MOEX TQBR",
                 "expected_sign": "+", "fam": "моментум"},
    "mom_3_1": {"mechanism": "моментум 3-1: +z20(close.shift(21)/close.shift(63)-1)",
                "horizon": "S", "venue": "акции MOEX TQBR",
                "expected_sign": "+", "fam": "моментум"},
    "low_vol": {"mechanism": "премия за низкую волатильность: -z20(sd20 ret)",
                "horizon": "S", "venue": "акции MOEX TQBR",
                "expected_sign": "-", "fam": "волатильность"},
    "res_mom": {"mechanism": "residual momentum: +z20(12-1 ret - beta*mkt_12_1)",
                "horizon": "S", "venue": "акции MOEX TQBR",
                "expected_sign": "+", "fam": "моментум"},
    "month_end": {"mechanism": "month-end календарь: we_d*z20(ret5)",
                  "horizon": "F (1-5 d)", "venue": "акции MOEX TQBR",
                  "expected_sign": "-", "fam": "календарь"},
    "div_yield": {"mechanism": "дивидендная доходность: +z20(div12m/close)",
                  "horizon": "S", "venue": "акции MOEX TQBR (div store)",
                  "expected_sign": "+", "fam": "дивиденды"},
    "ex_date": {"mechanism": "дельта вокруг ex-date: -z20(close/close_ref-1)",
                "horizon": "S", "venue": "акции MOEX TQBR (div store)",
                "expected_sign": "-", "fam": "дивиденды"},
}


# ---------------------------------------------------------------------------
# panel frames (judge frames + the ``open`` wide the zoo needs)
# ---------------------------------------------------------------------------
def zoo_frames(panel_path: Any = DEFAULT_PANEL,
               cfg: XsecJudgeConfig | None = None) -> dict[str, Any]:
    """Judge frames (``build_judge_frames``) + the wide ``open`` frame.

    The judge does not export ``open``; the zoo's ``rev_1_oc`` needs it, so
    the panel is read a second time (read-only, cheap).  All other keys are
    exactly the judge frames (close/value/high/low/liquid20/excluded/el/
    active/r_next/months/seg/mkt/n_test_days).
    """
    frames = build_judge_frames(panel_path, cfg)
    df = load_panel(panel_path)
    frames["open"] = wide(df, "open")
    return frames


# ---------------------------------------------------------------------------
# dividend store plumbing (read-only; missing store -> all-NaN signals)
# ---------------------------------------------------------------------------
def normalize_div_df(div_df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Validate/normalize the dividend store schema, or None if unusable."""
    if div_df is None:
        return None
    df = pd.DataFrame(div_df)
    need = {"secid", "dividend_net", "declared_date", "last_buy_date"}
    if not need.issubset(df.columns):
        raise ValueError(
            f"div_df must carry columns {sorted(need)}, got {sorted(df.columns)}")
    if len(df) == 0:
        return None
    df = df.copy()
    df["declared_date"] = pd.to_datetime(df["declared_date"],
                                         errors="raise").dt.normalize()
    df["last_buy_date"] = pd.to_datetime(df["last_buy_date"],
                                         errors="raise").dt.normalize()
    df["dividend_net"] = df["dividend_net"].astype(float)
    df["secid"] = df["secid"].astype(str)
    return df.sort_values(["secid", "last_buy_date", "declared_date"],
                          kind="mergesort").reset_index(drop=True)


def _place_dividends(close: pd.DataFrame,
                     div_df: pd.DataFrame | None) -> pd.DataFrame:
    """Wide ``[day x secid]`` of dividend net placed at its PIT day.

    Each event's net is added at the last trading day ``<= declared_date``
    (the day the announcement is first usable), so a trailing rolling sum
    ending at day D counts exactly events with ``declared_date in (D-252, D]``.
    """
    idx = close.index
    out = pd.DataFrame(0.0, index=idx, columns=close.columns)
    if div_df is None or len(div_df) == 0:
        return out
    idx_arr = idx.to_numpy(dtype="datetime64[ns]")
    for secid, g in div_df.groupby("secid"):
        if secid not in close.columns:
            continue
        arr = np.zeros(len(idx))
        for declared, net in zip(g["declared_date"].to_numpy(dtype="datetime64[ns]"),
                                 g["dividend_net"].to_numpy(float)):
            if not np.isfinite(net):
                continue
            j = int(np.searchsorted(idx_arr, declared, side="right")) - 1
            if j >= 0:
                arr[j] += float(net)
        out[secid] = arr
    return out


def _ex_date_raw(close: pd.DataFrame,
                 div_df: pd.DataFrame | None) -> pd.DataFrame:
    """Wide raw ``close_D/close_ref - 1`` active only in ex-date windows.

    For each event: active for trading days D in [last_buy_date-1,
    last_buy_date+EX_DAYS_AFTER] with ``declared_date <= D``; close_ref =
    close on the last trading day <= last_buy_date-1.  On overlap the event
    with the LATEST last_buy_date wins (events iterated ascending by
    last_buy_date so later writes override).  Off-window -> NaN.
    """
    idx = close.index
    out = pd.DataFrame(np.nan, index=idx, columns=close.columns)
    if div_df is None or len(div_df) == 0:
        return out
    idx_arr = idx.to_numpy(dtype="datetime64[ns]")
    t1 = np.timedelta64(1, "D")
    for secid, g in div_df.groupby("secid"):
        if secid not in close.columns:
            continue
        col = close[secid].to_numpy(float)
        arr = np.full(len(idx), np.nan)
        for declared, lbd in zip(g["declared_date"].to_numpy(dtype="datetime64[ns]"),
                                 g["last_buy_date"].to_numpy(dtype="datetime64[ns]")):
            if lbd < idx_arr[0] or lbd > idx_arr[-1]:
                continue
            lo_d = lbd - t1                       # last_buy_date - 1
            hi_d = lbd + np.timedelta64(EX_DAYS_AFTER, "D")
            ref_pos = int(np.searchsorted(idx_arr, lo_d, side="right")) - 1
            if ref_pos < 0:
                continue
            ref = col[ref_pos]
            if not np.isfinite(ref) or ref <= 0:
                continue
            lo = int(np.searchsorted(idx_arr, lo_d, side="left"))
            hi = int(np.searchsorted(idx_arr, hi_d, side="right"))
            for p in range(max(0, lo), min(len(idx), hi)):
                if idx_arr[p] < declared:         # PIT: declared_date <= D
                    continue
                v = col[p]
                if np.isfinite(v) and v > 0:
                    arr[p] = float(v / ref - 1.0)
        out[secid] = arr
    return out


# ---------------------------------------------------------------------------
# the zoo itself
# ---------------------------------------------------------------------------
def zoo_signals(frames: dict[str, Any],
                div_df: pd.DataFrame | None = None,
                ) -> dict[str, pd.DataFrame]:
    """Build the 11-signal zoo as wide ``[day x secid]`` frames.

    ``frames`` must carry ``close/value/high/low/open`` (see :func:`zoo_frames`).
    ``div_df`` is optional read-only store; when None, ``div_yield``/``ex_date``
    are all-NaN wide frames (smoke path).  Sign are embedded so that a
    positive net IR_c means the named mechanism works (pre-reg T-20261209-02).
    """
    close = frames["close"]
    value = frames["value"]
    high, low, opn = frames["high"], frames["low"], frames["open"]
    ret_d = close.pct_change(fill_method=None)
    zk = dict(window=ZOO_WINDOW, min_periods=ZOO_MIN_PERIODS)
    sig: dict[str, pd.DataFrame] = {}

    # 1 amihud: liquidity premium (high |ret|/value -> expected higher ret)
    x = ret_d.abs() / value.where(value > 0)
    sig["amihud"] = zscore(x, **zk)

    # 2 rev_5: short-term reversal
    ret5 = close.pct_change(5, fill_method=None)
    sig["rev_5"] = -zscore(ret5, **zk)

    # 3 rev_1_oc: intraday reversal (high<=low -> NaN)
    rng = high - low
    oc = (close - opn) / rng.where(rng > 0)
    sig["rev_1_oc"] = -zscore(oc, **zk)

    # 4 maxret_20: lottery short (high max-20d ret -> low expected ret)
    max20 = ret_d.rolling(20, min_periods=12).max()
    sig["maxret_20"] = -zscore(max20, **zk)

    # 5/6 momentum 12-1 and 3-1
    mom_12_1 = close.shift(21) / close.shift(252) - 1.0
    sig["mom_12_1"] = zscore(mom_12_1, **zk)
    sig["mom_3_1"] = zscore(close.shift(21) / close.shift(63) - 1.0, **zk)

    # 7 low_vol: low-volatility premium
    v20 = ret_d.rolling(20, min_periods=12).std(ddof=0)
    sig["low_vol"] = -zscore(v20, **zk)

    # 8 res_mom: residual momentum vs the cross-sectional median market
    mkt_ret = ret_d.median(axis=1)
    mkt_12_1 = mom_12_1.median(axis=1)
    beta = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for secid in close.columns:
        b = _rate_beta_series(ret_d[secid], mkt_ret, RES_MOM_WINDOW, RES_MOM_MIN)
        beta[secid] = b.reindex(close.index).to_numpy()
    # _rate_beta_series already shifts by one day (PIT <= D-1) -- see docstring
    alpha = mom_12_1 - beta.mul(mkt_12_1, axis=0)
    sig["res_mom"] = zscore(alpha, **zk)

    # 9 month_end: calendar interaction (off-event -> NaN)
    we = (month_end_flags(close.index) == 1).to_numpy()
    we_wide = pd.DataFrame(np.repeat(we[:, None], close.shape[1], axis=1),
                           index=close.index, columns=close.columns)
    sig["month_end"] = zscore(ret5, **zk).where(we_wide)

    # 10/11 dividends (optional store)
    divd = normalize_div_df(div_df)
    if divd is not None:
        placed = _place_dividends(close, divd)
        trail = placed.rolling(DIV_TRAIL_DAYS, min_periods=1).sum()
        yraw = trail / close.where(close > 0)
        sig["div_yield"] = zscore(yraw, **zk)
        sig["ex_date"] = -zscore(_ex_date_raw(close, divd), **zk)
    else:
        nan = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        sig["div_yield"] = nan
        sig["ex_date"] = nan
    return sig


# ---------------------------------------------------------------------------
# universes (breadth tiers)
# ---------------------------------------------------------------------------
def universes(frames: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Three breadth tiers, ``el``/``active`` by the judge convention.

    ``liquid`` = liquid20 & ~excluded (the canonical/primary tier); ``nonexc``
    = ~excluded (all non-excluded names, incl. illiquid); ``all`` = everything
    (active always True -- the panel always has >= 40 names).  ``active`` is a
    day-indexed boolean Series, ``el`` a bool DataFrame ``[day x secid]``.
    """
    close = frames["close"]
    liq = frames["liquid20"]
    exc = frames["excluded"]
    el_liquid = liq & ~exc
    el_nonexc = ~exc
    all_true = pd.DataFrame(True, index=close.index, columns=close.columns)
    return {
        "liquid": {"el": el_liquid,
                   "active": (el_liquid.sum(axis=1) >= MIN_NAMES_PER_DAY)},
        "nonexc": {"el": el_nonexc,
                   "active": (el_nonexc.sum(axis=1) >= MIN_NAMES_PER_DAY)},
        "all": {"el": all_true,
                "active": pd.Series(True, index=close.index)},
    }


# ---------------------------------------------------------------------------
# CPCV (stability across contiguous train folds)
# ---------------------------------------------------------------------------
def zoo_cpcv(signal: pd.DataFrame, frames: dict[str, Any],
             tier: dict[str, Any],
             K: int = CPCV_K, purge: int = CPCV_PURGE,
             embargo: int = CPCV_EMBARGO, cost: float = CPCV_COST,
             hold: int = DEFAULT_HOLD, min_names: int = MIN_NAMES_FOR_STAT,
             ) -> dict[str, Any]:
    """Contiguous-fold cross-validation of a signal's net IR (train only).

    Scheme (documented; day-axis, mirroring ``split.py`` day-window purge
    /embargo):
      1. ``axis`` = active train days ``(seg == 'train') & tier['active']``;
         split into ``K`` contiguous non-overlapping folds by position
         ``edges[k] = round(N*k/K)``.
      2. held-out fold k = ``axis[edges[k]:edges[k+1]]``; its **net IR** is
         the direct monthly-sum ladder (7 bp default) on that mask -- the
         fold metric.
      3. purge/embargo buffers are applied to the *complementary* training
         days (documented only, no model is fitted here): the ``purge``
         active-train days immediately BEFORE the fold start are dropped from
         the complementary set (their next-day/holding P&L overlaps the fold)
         and the ``embargo`` active-train days immediately AFTER the fold end
         are also dropped (the split convention: a window of unusable days at
         the boundary of every eval block).
      4. stability: ``stability_ok = n_positive >= 4`` where positive = fold
         net IR > 0.

    Returns ``{K, purge, embargo, cost, folds:[{k,start,end,n_days,n_train,
    net_ir,rank_ic}], mean_net_ir, n_positive, stability_ok}``.  ``test`` days
    never enter (the axis is train-active only).  Deterministic.
    """
    if K < 2:
        raise ValueError(f"zoo_cpcv needs K >= 2, got {K}")
    if purge < 0 or embargo < 0:
        raise ValueError(f"purge/embargo must be >= 0, got {purge}/{embargo}")
    seg = frames["seg"]
    active_base = tier["active"]
    el = tier["el"]
    close_idx = frames["close"].index
    axis = close_idx[(seg == "train") & active_base].to_numpy()
    N = len(axis)
    if N == 0:
        raise ValueError("zoo_cpcv: no active train days")
    edges = [int(round(N * k / K)) for k in range(K + 1)]
    if len(set(edges)) < K + 1:
        edges = [int(N * k // K) for k in range(K + 1)]
    bp_cost = cost * 1e4
    folds: list[dict[str, Any]] = []

    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        fold_days = axis[lo:hi]
        fold_ts = pd.DatetimeIndex(fold_days)
        active_fold = pd.Series(False, index=close_idx)
        active_fold.loc[fold_ts] = True
        book = build_book(signal, el, active_fold, hold=hold, side=SIDE_FRAC)
        turn = (book - book.shift(1)).abs().sum(axis=1)
        gross = (book * frames["r_next"]).sum(axis=1)
        ladder = monthly_ladder(gross, turn, frames["months"], active_fold,
                                [bp_cost])
        judge = evaluate_signal(signal, frames["r_next"], el, active_fold,
                                seg, frames["months"], frames["mkt"],
                                cost=cost, hold=hold,
                                min_names_for_stat=min_names, book=book)
        # complementary train days with purge/embargo buffers (transparency)
        all_pos = np.arange(N)
        held = np.arange(lo, hi)
        purge_pos = np.arange(max(0, lo - purge), lo)
        emb_pos = np.arange(hi, min(N, hi + embargo))
        drop = np.concatenate([held, purge_pos, emb_pos])
        keep = np.setdiff1d(all_pos, drop)
        folds.append({
            "k": int(k),
            "start": str(fold_ts[0].date()),
            "end": str(fold_ts[-1].date()),
            "n_days": int(len(fold_days)),
            "n_train": int(len(keep)),
            "net_ir": ladder["costs"][f"{bp_cost:g}bp"]["net_IR_mo"],
            "rank_ic": (judge.get("train", {}).get("rank_ic")
                        if "train" in judge else None),
        })

    net_irs = [f["net_ir"] for f in folds if f["net_ir"] is not None]
    mean_net = float(np.mean(net_irs)) if net_irs else None
    n_pos = int(sum(1 for v in net_irs if v > 0))
    return {
        "K": int(K), "purge": int(purge), "embargo": int(embargo),
        "cost": cost,
        "folds": folds,
        "mean_net_ir": round(mean_net, 4) if mean_net is not None else None,
        "n_positive": n_pos,
        "stability_ok": bool(n_pos >= 4),
    }


# ---------------------------------------------------------------------------
# yearly net IR (per calendar year from direct monthly sums)
# ---------------------------------------------------------------------------
def yearly_net_ir(gross: pd.Series, turn: pd.Series, months: pd.Series,
                  mask: pd.Series, cost_bp: float) -> dict[str, Any]:
    """Per-calendar-year net IR from direct monthly sums at ``cost_bp``.

    Same direct monthly-sum convention as :func:`monthly_ladder`: net monthly
    sums grouped by calendar year; ``net_IR = mean/std(ddof=1)`` per year
    (None when < 2 months in the year).  ``test`` never enters (caller masks).
    """
    m = mask.reindex(gross.index).fillna(False).astype(bool)
    g = gross[m]
    t = turn[m]
    mm = months.reindex(g.index)
    g_mo = g.groupby(mm).sum()
    t_mo = t.groupby(mm).sum()
    net_mo = g_mo - (cost_bp / 1e4) * t_mo
    out: dict[str, Any] = {}
    for y, s in net_mo.groupby(net_mo.index.year):
        sd = float(s.std(ddof=1))
        out[str(int(y))] = {
            "months": int(len(s)),
            "net_pct_mo": round(100 * float(s.mean()), 4),
            "net_IR_mo": (round(float(s.mean()) / sd, 4)
                          if len(s) >= 2 and sd > 0 else None),
        }
    return out


# ---------------------------------------------------------------------------
# gate / projection / verdict (pure, testable)
# ---------------------------------------------------------------------------
def select_components(net_ir: Mapping[str, dict[str, Any]],
                      threshold: float = GATE_NET_IR) -> list[str]:
    """Gate selection: net IR_c >= ``threshold`` in BOTH segments.

    ``net_ir`` maps signal -> ``{"net_ir_train": float|None,
    "net_ir_val": float|None}`` (primary tier, cost-bp direct count).  All
    signals are designed with an embedded positive-expected sign, so a strong
    positive value means the mechanism works and the sign is *not* flipped.
    """
    out: list[str] = []
    for name in sorted(net_ir):
        tr = net_ir[name].get("net_ir_train")
        va = net_ir[name].get("net_ir_val")
        if (tr is not None and va is not None
                and float(tr) >= threshold and float(va) >= threshold):
            out.append(name)
    return out


def project_ir_p(net_ir: Mapping[str, dict[str, Any]], selected: Sequence[str],
                 rho_bar: float | None) -> dict[str, Any]:
    """Average IR_c -> IR_p(avg, n, rho_bar) for train and val.

    The value used for the gate is ``min(ir_p_train, ir_p_val)`` (worst of
    the two segments -- the plan's gate is on BOTH segments).
    """
    train = [float(net_ir[n]["net_ir_train"]) for n in selected]
    val = [float(net_ir[n]["net_ir_val"]) for n in selected]
    n = len(selected)
    avg_tr = float(np.mean(train)) if train else None
    avg_va = float(np.mean(val)) if val else None
    rho = rho_bar if (rho_bar is not None and np.isfinite(rho_bar)) else 0.0
    ir_tr = ir_p(avg_tr, n, rho) if avg_tr is not None else None
    ir_va = ir_p(avg_va, n, rho) if avg_va is not None else None
    used = None
    if ir_tr is not None and ir_va is not None:
        used = float(min(ir_tr, ir_va))
    return {"n": n, "avg_net_ir_train": avg_tr, "avg_net_ir_val": avg_va,
            "rho_bar_used": rho, "ir_p_train": ir_tr, "ir_p_val": ir_va,
            "ir_p_used_min": used}


def zoo_verdict(ir_p_min: float | None) -> str:
    """PLAN §8 verdict by the projected IR_p (worst segment)."""
    if ir_p_min is None:
        return "zoo insufficient, R4 main"
    if ir_p_min >= VERDICT_F2:
        return "F2"
    if ir_p_min >= VERDICT_F2_R1R4:
        return "F2 w/ R1+R4"
    return "zoo insufficient, R4 main"


# ---------------------------------------------------------------------------
# dividend coverage notes (report helper)
# ---------------------------------------------------------------------------
def dividend_coverage(div_df: pd.DataFrame | None,
                      close_cols: Sequence[Any]) -> dict[str, Any]:
    """Coverage of the dividend store vs the panel columns (informational)."""
    if div_df is None:
        return {"has_store": False}
    d = normalize_div_df(div_df)
    cols = {str(c) for c in close_cols}
    per = d.groupby("secid")["dividend_net"].count()
    matched = {str(s) for s in per.index} & cols
    ge3 = [s for s in matched if int(per.loc[s]) >= 3]
    return {
        "has_store": True,
        "n_events_total": int(len(d)),
        "n_secids": int(d["secid"].nunique()),
        "n_matched": len(matched),
        "n_ge3_events": len(ge3),
        "matched_secids": sorted(matched),
    }
