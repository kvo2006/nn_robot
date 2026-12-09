"""S0 judge (измерительный прибор) for the IC-first cycle (PLAN-20261208e).

The judge turns the frozen cross-sectional share panel into the *quadruple* of
numbers the S1/S2 component factory consumes, for ``train`` and ``val`` only
(the ``test`` segment is a hard-masked non-read until S5, RULES §3):

    1. rank-IC (Spearman of signal-rank vs next-day return-rank, per active
       day, n_names >= MIN_NAMES_FOR_STAT) + t-stat + per-year sign (+t);
    2. monotonicity: 10-decile fwd-return profile averaged **by day**
       (equal weight per day, nanmean), then Spearman(profile, decile index);
    3. gross profit on tradable days (bp/day) + turnover/day;
    4. profit separately on market-down vs market-up days (anti-"bet on
       market": a real cross-section signal must not just short the market);
    5. net-Sharpe and net %/month at the measured turnover, cost = 7 bp/side.

This module is a pure refactor of the *canonical* recipe
``scripts/xsec_eval_baseline.py`` -> ``reports/xsec-s0-baseline.json`` (the
owner's committed measurement, PROMPT §S0).  The 12 conventions are fixed in
that script ("ЭТОТ СКРИПТ И ЕСТЬ РЕЦЕПТ"); this module reproduces them 1-1 and
adds only the judge bits the recipe omits (by-year IC sign, byte-diff vs the
baseline report, anti-test verdict).  Any deviation would show up as a PASS↔FAIL
in :func:`diff_vs_baseline` and must be resolved before a component is
registered.

Hard requirements enforced here (PROMPT §S0 "5 обязательных тестов судьи"):
  * IC == ``scipy.stats.spearmanr`` (per-day, 1e-12);
  * daily day-mask built via numpy broadcast ``el & active[:, None]``, never
    ``df & series`` (which silently broadcasts a 1-D day Series onto the
    secid columns and yields an all-False mask);
  * monotonicity by-days != by-all-obs (different aggregation -> different
    statistic; the "by all observations" version is a known over-smooth);
  * ``excluded``-windows flow into the book -> counted in turnover;
  * P&L is computed from ``close.pct_change(fill_method=None).shift(-1)``
    only -- never from ``fwd_ret_*`` (censored on ``bad_event`` days).

Pure + deterministic: no RNG, no network, no writes.  The CLI owns I/O.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import spearmanr

# --- canonical judge knobs (mirror scripts/xsec_eval_baseline.py) -------------
DEFAULT_PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DEFAULT_XSEC_EVAL_YAML = "configs/xsec_eval.yaml"
DEFAULT_BASELINE_REPORT = "reports/xsec-s0-baseline.json"
DEFAULT_HOLD = 5
DEFAULT_COST_ONE_WAY = 0.0007            # 7 bp per side (5 fee + 1-3 half-spread)
TRAIN_END = pd.Timestamp("2023-09-12")   # informational: last train day; slicing is by `segment`
MIN_NAMES_PER_DAY = 40                   # active-day gate: >= 40 eligible names
MIN_NAMES_FOR_STAT = 20                  # IC / decile keep a day if >= 20 names
SIDE_FRAC = 0.20                         # quintile book: long rank>0.8, short rank<=0.2
VALUE_WINDOW, VALUE_MIN_PERIODS = 20, 12 # lowturn z-window (trading days)
RANGE_WINDOW, RANGE_MIN_PERIODS = 21, 15 # lowrange anti-test window

# --- S2a knobs (PLAN-20261208e S2a / PROM-§S2a, pre-reg T-20261208-12) ---------
EWMA_SPANS = (3, 4, 5)                # EWMA-сглаживание сигнала (3-5 дней)
BUFFER_HOLDS = (10, 15)               # hold (транши) для буферной книги
BUFFER_EXIT_LOW = 0.25                # long exit / short-hold-низ (0.25)
BUFFER_EXIT_HIGH = 0.75               # short exit / long-hold-верх (0.75)
S2A_TURN_DAY_MAX = 0.10               # done_when: оборот <= 0.10/день
S2A_NETSH_MO_MIN = 0.25               # done_when: net-Sharpe >= 0.25

# tolerance vs the canonical baseline (PROMPT §S0: жёстко, recipe identical)
TOL_IC = 0.0005
TOL_SHARPE = 0.005
TOL_TURN = 0.002
TOL_OTHER = 0.01                          # informational (not a hard gate)

# acceptance numbers (canon: scripts/xsec_eval_baseline.py -> report)
ACCEPTANCE_LOWTURN: dict[str, dict[str, Any]] = {
    "train": {"rank_ic": 0.0241, "rank_ic_t": 3.86, "monotonicity": 0.333,
              "gross_bps_day": 3.25, "turnover_day": 0.3159,
              "net_sharpe_mo": 0.110, "net_mean_pct_mo": 0.183},
    "val": {"rank_ic": 0.0341, "rank_ic_t": 4.23, "monotonicity": 0.527,
            "gross_bps_day": 3.38, "turnover_day": 0.3055,
            "net_sharpe_mo": 0.144, "net_mean_pct_mo": 0.245},
}


class XsecJudgeConfig(BaseModel):
    """S0 judge config (``configs/xsec_eval.yaml``, section ``xsec_eval``).

XsecJudgeConfig default for `train_end` is informational only -> 2023-09-12
    (actual last train day of the frozen panel; slicing is by `segment`, so
    this field never changes numbers).

    Paths are used only by the CLI; the pure module reads the numeric knobs.
    Defaults mirror the committed config so a bare :class:`XsecJudgeConfig` is
    a valid test config.
    """

    panel: str = DEFAULT_PANEL
    baseline_report: str = DEFAULT_BASELINE_REPORT
    hold: int = Field(default=DEFAULT_HOLD, ge=1)
    cost_one_way: float = Field(default=DEFAULT_COST_ONE_WAY, gt=0.0)
    train_end: str = "2023-09-12"
    min_names_per_day: int = Field(default=MIN_NAMES_PER_DAY, ge=2)
    min_names_for_stat: int = Field(default=MIN_NAMES_FOR_STAT, ge=2)
    side_frac: float = Field(default=SIDE_FRAC, gt=0.0, lt=0.5)
    value_window: int = Field(default=VALUE_WINDOW, ge=2)
    value_min_periods: int = Field(default=VALUE_MIN_PERIODS, ge=1)
    range_window: int = Field(default=RANGE_WINDOW, ge=2)
    range_min_periods: int = Field(default=RANGE_MIN_PERIODS, ge=1)
    signals: list[str] = Field(default_factory=lambda: ["lowturn", "lowrange"])
    tolerance: dict[str, float] = Field(
        default_factory=lambda: {"rank_ic": TOL_IC,
                                 "net_sharpe_mo": TOL_SHARPE,
                                 "turnover_day": TOL_TURN})

    @classmethod
    def from_yaml(cls, path: Any = None) -> "XsecJudgeConfig":
        """Load the ``xsec_eval`` section of ``configs/xsec_eval.yaml``."""
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_XSEC_EVAL_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "xsec_eval" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'xsec_eval' key")
        return cls.model_validate(raw["xsec_eval"])


# ---------------------------------------------------------------------------
# panel -> wide helpers (conventions 1..12 of the canonical recipe)
# ---------------------------------------------------------------------------
def load_panel(path: Any) -> pd.DataFrame:
    """Read the frozen panel and normalize ``day`` to date (no tz)."""
    df = pd.read_parquet(path)
    df["day"] = pd.to_datetime(df["day"]).dt.normalize()
    return df


def wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Long ``(secid, day)`` -> wide ``[day x secid]`` frame (float, sorted)."""
    w = df.pivot(index="day", columns="secid", values=col)
    return w.sort_index().sort_index(axis=1).astype(float)


def next_return(close: pd.DataFrame) -> pd.DataFrame:
    """``r_next = close.pct_change(fill_method=None).shift(-1)`` (convention 2).

    Mandatory test 5: the judge's P&L must use *this* series, never the
    ``fwd_ret_*`` panel columns (censored to NaN on ``bad_event`` days).
    """
    return close.pct_change(fill_method=None).shift(-1)


def lowturn_signal(value: pd.DataFrame,
                   window: int = VALUE_WINDOW,
                   min_periods: int = VALUE_MIN_PERIODS) -> pd.DataFrame:
    """``lowturn = -z20`` of ``x = ln(value)`` (value>0 else NaN)."""
    x = np.log(value.where(value > 0))
    mu = x.rolling(window, min_periods=min_periods).mean()
    sd = x.rolling(window, min_periods=min_periods).std(ddof=0)
    return -(x - mu) / sd.replace(0.0, np.nan)


def lowrange_signal(high: pd.DataFrame, low: pd.DataFrame,
                    window: int = RANGE_WINDOW,
                    min_periods: int = RANGE_MIN_PERIODS) -> pd.DataFrame:
    """Anti-test signal: negative (smoothed) Parkinson volatility.

    ``lowrange = -sqrt( mean(ln(high/low)^2, 21) / (4 ln 2) )`` -- a "low
    range" bet.  A judge is only trustworthy if it shows this IS a
    market-down bet (train monotonicity ~ -0.78 and a down/up day flip).
    """
    rng = (np.log(high / low) ** 2).rolling(window,
                                            min_periods=min_periods).mean()
    return -np.sqrt(rng / (4.0 * np.log(2.0)))


def day_mask(el: pd.DataFrame, active: pd.Series) -> np.ndarray:
    """2-D bool mask ``el & active[:, None]`` via *numpy* broadcast.

    Mandatory test 2: never write ``el & active`` -- pandas broadcasts the
    1-D day Series onto the secid columns (union join against the day names)
    and silently produces an all-False mask.
    """
    return el.to_numpy(dtype=bool) & np.asarray(active, dtype=bool)[:, None]


def build_book(signal: pd.DataFrame, el: pd.DataFrame, active: pd.Series,
               hold: int = DEFAULT_HOLD, side: float = SIDE_FRAC) -> pd.DataFrame:
    """Quintile long/short book (gross 1.0 = 0.5/0.5 legs), H-day tranches.

    Conventions 5-7: rank(pct=True) inside the day over ``el``; long
    rank>1-side, short rank<=side; each leg normalized to 0.5 *before* the
    active-day mask; weights 0 on inactive days; tranches = rolling-mean(H)
    over *active* days only, reindexed to the full calendar with 0-fill.
    """
    rank = signal.where(el).rank(axis=1, pct=True, na_option="keep")
    lw = (rank > 1.0 - side).astype(float)
    sw = (rank <= side).astype(float)
    lw = lw.div(lw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    sw = sw.div(sw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    keep = np.repeat(active.to_numpy()[:, None], lw.shape[1], axis=1)
    lw = lw.where(keep, 0.0)
    sw = sw.where(keep, 0.0)
    wl = lw[active].rolling(hold, min_periods=1).mean().reindex(lw.index).fillna(0.0)
    ws = sw[active].rolling(hold, min_periods=1).mean().reindex(sw.index).fillna(0.0)
    return wl - ws


def ewma_smooth(signal: pd.DataFrame, span: int,
                min_periods: int = 2) -> pd.DataFrame:
    """Per-secid EWMA smoothing of a wide ``[day x secid]`` signal (S2a).

    ``ewm(span, adjust=False, ignore_na=True)`` -- past-only weights, NaN gaps
    ignored (a missing day does not poison the window), ``min_periods`` guards
    the warm-up.  Purely causal: row ``t`` depends only on rows ``<= t`` (this
    is covered by ``test_rank_buffer_causal_no_lookahead``-style tests; see
    also the judge spec in ``docs/architecture/xsec-eval.md``).  The S2a
    pre-registration fixes ``span`` in {3,4,5} (T-20261208-12).
    """
    if span < 1:
        raise ValueError(f"ewma span must be >= 1, got {span}")
    if min_periods < 1:
        raise ValueError(f"ewma min_periods must be >= 1, got {min_periods}")
    return signal.ewm(span=span, adjust=False, min_periods=min_periods,
                      ignore_na=True).mean()


def _buffer_indicators(r: np.ndarray, m: np.ndarray,
                       side: float, exit_low: float, exit_high: float,
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Hysteresis long/short indicator matrices (per-secid state machine).

    ``r``   : day-rank matrix (pct within day, NaN where no valid rank);
    ``m``   : eligible-day mask (bool, same shape);
    ``side``/``exit_low``/``exit_high``: entry/hold/exit thresholds
              (long enter rank > 1-side, hold >= exit_low, exit < exit_low;
               short enter rank <= side, hold <= exit_high, exit > exit_high).

    State is updated only on eligible days with a finite rank and is purely
    causal (row ``t`` depends only on rows ``<= t``); on ineligible or
    NaN-signal days the weight is 0 while membership is preserved (freeze).
    """
    lw = np.zeros(r.shape, dtype=float)
    sw = np.zeros(r.shape, dtype=float)
    for j in range(r.shape[1]):
        long_state, short_state = False, False
        for i in range(r.shape[0]):
            if not m[i, j]:
                continue
            v = r[i, j]
            if np.isnan(v):
                continue
            if long_state:
                if v < exit_low:
                    long_state = False
            elif v > 1.0 - side:
                long_state = True
            if short_state:
                if v > exit_high:
                    short_state = False
            elif v < side:
                short_state = True
            lw[i, j] = 1.0 if long_state else 0.0
            sw[i, j] = 1.0 if short_state else 0.0
    return lw, sw


def rank_buffer_book(signal: pd.DataFrame, el: pd.DataFrame,
                     active: pd.Series, hold: int = DEFAULT_HOLD,
                     side: float = SIDE_FRAC,
                     exit_low: float = BUFFER_EXIT_LOW,
                     exit_high: float = BUFFER_EXIT_HIGH) -> pd.DataFrame:
    """Hysteresis (dead-band) long/short book, S2a "ранговый буфер".

    Conventions 5-7 of the canonical recipe are preserved -- rank(pct=True)
    inside the day over ``el``, each leg normalized to 0.5 *before* the
    active-day mask, H-day tranches ``rolling(hold, min_periods=1)`` over
    *active* days reindexed with 0-fill -- but the *selection* is a per-secid
    state machine (:func:`_buffer_indicators`) instead of a fresh quintile cut
    every day:

      * long:  enter when rank > 1-side (0.8); hold while rank >= exit_low
               (0.25); exit when rank < exit_low;
      * short: enter when rank <= side (0.2); hold while rank <= exit_high
               (0.75); exit when rank > exit_high.

    The persistence is what cuts turnover vs :func:`build_book`; gross/spread
    and net come from the same ``book * r_next`` path in :func:`evaluate_signal`.
    """
    rank = signal.where(el).rank(axis=1, pct=True, na_option="keep")
    lw_np, sw_np = _buffer_indicators(rank.to_numpy(float), el.to_numpy(bool),
                                      side, exit_low, exit_high)
    lw = pd.DataFrame(lw_np, index=rank.index, columns=rank.columns)
    sw = pd.DataFrame(sw_np, index=rank.index, columns=rank.columns)
    lw = lw.div(lw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    sw = sw.div(sw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    keep = np.repeat(active.to_numpy()[:, None], lw.shape[1], axis=1)
    lw = lw.where(keep, 0.0)
    sw = sw.where(keep, 0.0)
    wl = lw[active].rolling(hold, min_periods=1).mean().reindex(lw.index).fillna(0.0)
    ws = sw[active].rolling(hold, min_periods=1).mean().reindex(sw.index).fillna(0.0)
    return wl - ws


def _mask_frame(mask: np.ndarray, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    """Wrap a 2-D numpy day-mask as a DataFrame aligned to ``signal/r_next``."""
    return pd.DataFrame(mask, index=index, columns=columns)


def daily_ic(signal: pd.DataFrame, r_next: pd.DataFrame,
             mask: np.ndarray, min_names: int = MIN_NAMES_FOR_STAT) -> pd.Series:
    """Per-day Spearman(signal-rank, next-return-rank) over the numpy day mask.

    Matches ``scipy.stats.spearmanr`` per day at 1e-12 (mandatory test 1):
    Pearson on pct-ranks of the *valid* subset == Spearman.
    """
    msk = _mask_frame(mask, signal.index, signal.columns)
    a = signal.where(msk).rank(axis=1, pct=True, na_option="keep").to_numpy(float)
    b = r_next.where(msk).rank(axis=1, pct=True, na_option="keep").to_numpy(float)
    m = ~(np.isnan(a) | np.isnan(b))
    n = np.maximum(m.sum(axis=1).astype(float), 1.0)
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    da = np.where(m, a0 - a0.sum(axis=1)[:, None] / n[:, None], 0.0)
    db = np.where(m, b0 - b0.sum(axis=1)[:, None] / n[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (da * db).sum(axis=1) / np.sqrt((da ** 2).sum(axis=1)
                                             * (db ** 2).sum(axis=1))
    ok = (m.sum(axis=1) >= min_names) & np.isfinite(ic)
    return pd.Series(np.where(ok, ic, np.nan), index=signal.index)


_DECILE_EDGES = [(k / 10.0, (k + 1) / 10.0) for k in range(10)]


def decile_profile(signal: pd.DataFrame, r_next: pd.DataFrame, mask: np.ndarray,
                   min_names: int = MIN_NAMES_FOR_STAT) -> np.ndarray:
    """10-decile fwd-return profile, **by day** (equal day weight via nanmean).

    Decile k holds the mean next-day return of names whose day-rank falls in
    (k/10, (k+1)/10]; a day is skipped if fewer than ``min_names`` valid
    cells.  The profile is averaged over days with ``np.nanmean`` (equal
    weight per day), tested by :func:`monotonicity_by_days`.
    """
    msk = _mask_frame(mask, signal.index, signal.columns)
    rank = signal.where(msk).rank(axis=1, pct=True,
                                  na_option="keep").to_numpy(float)
    fwd = r_next.to_numpy(float)
    rows = []
    for i in range(rank.shape[0]):
        ok = mask[i] & np.isfinite(rank[i]) & np.isfinite(fwd[i])
        if int(ok.sum()) < min_names:
            rows.append([np.nan] * 10)
            continue
        rr, ff = rank[i][ok], fwd[i][ok]
        rows.append([ff[(rr > lo) & (rr <= hi)].mean() for lo, hi in _DECILE_EDGES])
    return np.nanmean(np.array(rows, dtype=float), axis=0)


def monotonicity_by_days(profile: np.ndarray) -> float:
    """Spearman(profile, decile-index) (convention 11)."""
    return float(spearmanr(np.arange(len(profile)), profile).statistic)


def monotonicity_by_all_obs(signal: pd.DataFrame, r_next: pd.DataFrame,
                            mask: np.ndarray) -> float:
    """Pooled (weighted-by-names) monotonicity -- must DIFFER from by-days.

    Mandatory test 3: the by-day version equal-weights each day
    (:func:`monotonicity_by_days`); the pooled version weights each day by its
    number of names, so a day with many names dominates.  Different
    aggregations -> different statistics (on the frozen panel they differ).
    """
    msk = _mask_frame(mask, signal.index, signal.columns)
    rank = signal.where(msk).rank(axis=1, pct=True,
                                  na_option="keep").to_numpy(float)
    fwd = r_next.to_numpy(float)
    ok_all = np.isfinite(rank) & np.isfinite(fwd)
    if int(ok_all.sum()) < MIN_NAMES_FOR_STAT:
        return float("nan")
    rr_all = np.concatenate([rank[i][ok_all[i]] for i in range(rank.shape[0])])
    ff_all = np.concatenate([fwd[i][ok_all[i]] for i in range(rank.shape[0])])
    dec = np.clip(np.floor(rr_all * 10).astype(int), 0, 9)
    prof = np.array([ff_all[dec == k].mean() for k in range(10)])
    return float(spearmanr(np.arange(10), prof).statistic)


def _segment_stats(gross: pd.Series, turn: pd.Series, net: pd.Series,
                   months: pd.Series, mask: pd.Series,
                   cost: float) -> dict[str, Any]:
    """Monthly net stats + daily gross/turnover for one segment (conv 7-10).

    Degenerate case: a segment with < 2 months returns only ``{"months": n}``
    (no net/gross keys) -- matching the canonical recipe; consumers must guard
    on the presence of ``net_sharpe_mo``.  Real train/val have 45/20 months.
    """
    net_seg = net[mask]
    m = net_seg.groupby(months.reindex(net_seg.index)).sum()
    if len(m) < 2:
        return {"months": int(len(m))}
    sd = float(m.std(ddof=1))
    return {
        "months": int(len(m)),
        "net_mean_pct_mo": round(100 * float(m.mean()), 3),
        "net_sharpe_mo": round(float(m.mean()) / sd, 3) if sd > 0 else None,
        "net_pct_mo_plain": [round(100 * float(v), 3) for v in m.to_numpy()],
        "month_labels": [str(p) for p in m.index],
        "gross_bps_day": round(1e4 * float(gross[mask].mean()), 2),
        "turnover_day": round(float(turn[mask].mean()), 4),
        "cost_drag_pct_mo": round(100 * cost * float(turn[mask].mean()) * 21.0, 3),
    }


def evaluate_signal(signal: pd.DataFrame, r_next: pd.DataFrame,
                    el: pd.DataFrame, active: pd.Series,
                    seg: pd.Series, months: pd.Series, mkt: pd.Series,
                    cost: float = DEFAULT_COST_ONE_WAY,
                    hold: int = DEFAULT_HOLD,
                    min_names_for_stat: int = MIN_NAMES_FOR_STAT,
                    book: pd.DataFrame | None = None,
                    ) -> dict[str, dict[str, Any]]:
    """Judge a signal for ``train`` and ``val`` (test never produced).

    Returns the same structure as ``reports/xsec-s0-baseline.json`` per
    signal, extended with ``rank_ic_by_year`` and ``monotonicity_pooled``.
    Only the ``train``/``val`` keys are ever present -- ``test`` days enter
    no statistic.

    ``book`` (optional, S2a): a caller-supplied book (e.g. the hysteresis
    :func:`rank_buffer_book`); when omitted the canonical quintile
    :func:`build_book` is used (identical to the S0 behaviour).  The judge
    keeps the *signal* for IC/monotonicity and uses ``book`` only for
    gross/turnover/net/down-up -- exactly what the S2a wave needs.
    """
    if book is None:
        book = build_book(signal, el, active, hold=hold, side=SIDE_FRAC)
    turn = (book - book.shift(1)).abs().sum(axis=1)
    gross = (book * r_next).sum(axis=1)
    net = gross - cost * turn
    out: dict[str, dict[str, Any]] = {}
    for segment in ("train", "val"):
        m = ((seg == segment) & active)
        if m.sum() == 0:
            continue
        st = _segment_stats(gross, turn, net, months, m, cost)
        mask = day_mask(el, m)
        ic = daily_ic(signal, r_next, mask, min_names=min_names_for_stat).dropna()
        st["rank_ic"] = round(float(ic.mean()), 4)
        n = int(len(ic))
        st["rank_ic_t"] = (round(float(ic.mean()
                                       / (ic.std(ddof=1) / np.sqrt(n))), 2)
                           if n > 1 and ic.std(ddof=1) > 0 else None)
        st["rank_ic_days"] = n
        yict: dict[str, dict[str, Any]] = {}
        for year, ys in ic.groupby(ic.index.year):
            yy = int(year)
            if len(ys) > 1 and ys.std(ddof=1) > 0:
                yict[yy] = {"ic": round(float(ys.mean()), 4),
                            "t": round(float(ys.mean()
                                             / (ys.std(ddof=1)
                                                / np.sqrt(len(ys)))), 2),
                            "days": int(len(ys))}
            else:
                yict[yy] = {"ic": round(float(ys.mean()), 4), "t": None,
                            "days": int(len(ys))}
        st["rank_ic_by_year"] = yict
        prof = decile_profile(signal, r_next, mask, min_names=min_names_for_stat)
        st["monotonicity"] = round(monotonicity_by_days(prof), 3)
        st["decile_profile_bps"] = [round(1e4 * float(v), 1) for v in prof]
        st["monotonicity_pooled"] = round(
            monotonicity_by_all_obs(signal, r_next, mask), 3)
        down = m & (mkt < 0)
        st["pnl_bps_down"] = round(1e4 * float(gross[down].mean()), 2)
        st["pnl_bps_up"] = round(1e4 * float(gross[m & ~(mkt < 0)].mean()), 2)
        out[segment] = st
    return out


def build_judge_frames(panel_path: Any = DEFAULT_PANEL,
                       cfg: XsecJudgeConfig | None = None) -> dict[str, Any]:
    """Load the panel and build the shared judge inputs (wide frames).

    ``test`` rows are read from disk by pandas but never enter any statistic:
    :func:`evaluate_signal` produces only ``train``/``val`` keys, and the
    report records ``n_test_days_read_but_never_used`` as an audit bit.
    """
    cfg = cfg or XsecJudgeConfig()
    df = load_panel(panel_path)
    close = wide(df, "close")
    value = wide(df, "value")
    high, low = wide(df, "high"), wide(df, "low")
    liq = wide(df, "liquid20").astype(bool)
    exc = wide(df, "excluded").astype(bool)
    seg = df.groupby("day")["segment"].first()
    el = liq & ~exc
    active = el.sum(axis=1) >= cfg.min_names_per_day
    r_next = next_return(close)
    months = pd.Series(close.index, index=close.index).dt.to_period("M")
    mkt = r_next.where(el).median(axis=1)
    return {"close": close, "value": value, "high": high, "low": low,
            "liquid20": liq, "excluded": exc, "el": el, "active": active,
            "r_next": r_next, "months": months, "seg": seg, "mkt": mkt,
            "n_test_days": int((seg == "test").sum())}


def judge_report(cfg: XsecJudgeConfig, frames: dict[str, Any],
                 signals: dict[str, pd.DataFrame] | None = None,
                 ) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    """Run the judge for the configured signals over train+val.

    Returns ``(meta, results)``; ``meta`` carries the header (panel/hold/
    cost/train_end/test-audit-bit), ``results[signal][seg]`` the segment
    dicts from :func:`evaluate_signal`.
    """
    if signals is None:
        signals = {"lowturn": lowturn_signal(frames["value"], cfg.value_window,
                                             cfg.value_min_periods),
                   "lowrange": lowrange_signal(frames["high"], frames["low"],
                                               cfg.range_window,
                                               cfg.range_min_periods)}
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for name, sig in signals.items():
        results[name] = evaluate_signal(
            sig, frames["r_next"], frames["el"], frames["active"],
            frames["seg"], frames["months"], frames["mkt"],
            cost=cfg.cost_one_way, hold=cfg.hold,
            min_names_for_stat=cfg.min_names_for_stat)
    meta = {"panel": cfg.panel, "hold": cfg.hold,
            "cost_one_way": cfg.cost_one_way, "train_end": cfg.train_end,
            "n_test_days_read_but_never_used": int(frames["n_test_days"])}
    return meta, results


# ---------------------------------------------------------------------------
# baseline verification + anti-test verdicts (CLI-only helpers)
# ---------------------------------------------------------------------------
def diff_vs_baseline(results: dict[str, dict[str, dict[str, Any]]],
                     baseline: dict[str, Any],
                     tol: dict[str, float] | None = None,
                     ) -> tuple[dict[str, dict[str, dict[str, Any]]], bool]:
    """Per-signal/per-segment diff vs the canonical baseline report.

    Returns ``(diffs, all_pass)``; ``all_pass`` requires the hard tolerances
    (rank_ic / turnover_day / net_sharpe_mo) to hold for *lowturn* in both
    segments (the base the rest of the cycle is built on).  Remaining
    metrics and the lowrange diagonal are informational.
    """
    tol = tol or {"rank_ic": TOL_IC, "net_sharpe_mo": TOL_SHARPE,
                  "turnover_day": TOL_TURN}
    diffs: dict[str, dict[str, dict[str, Any]]] = {}
    all_pass = True
    for name, per_seg in results.items():
        base_sig = baseline.get("signals", {}).get(name, {})
        diffs[name] = {}
        for seg, st in per_seg.items():
            base = base_sig.get(seg, {})
            d: dict[str, Any] = {}
            for k in ("rank_ic", "rank_ic_t", "monotonicity", "gross_bps_day",
                      "turnover_day", "net_sharpe_mo", "net_mean_pct_mo",
                      "pnl_bps_down", "pnl_bps_up"):
                b, v = base.get(k), st.get(k)
                d[k] = None if (b is None or v is None) else round(float(v) - float(b), 6)
            d["net_pct_mo_plain_equal"] = bool(
                base.get("net_pct_mo_plain") == st.get("net_pct_mo_plain"))
            d["month_labels_equal"] = bool(
                base.get("month_labels") == st.get("month_labels"))
            diffs[name][seg] = d
            if name == "lowturn":
                for k, thr in tol.items():
                    if k in st and k in base and st[k] is not None and base[k] is not None:
                        if abs(float(st[k]) - float(base[k])) > thr:
                            all_pass = False
    return diffs, all_pass


def anti_test(results: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Anti-test for the ``lowrange`` signal (a market-down bet).

    The judge is only trustworthy if ``lowrange`` shows "bet on market fall":
    train monotonicity strongly negative (~ -0.78) and down-day profit
    positive while up-day profit negative (flip).
    """
    lr = results.get("lowrange", {})
    seg = lr.get("train", {})
    mono = seg.get("monotonicity")
    down = seg.get("pnl_bps_down")
    up = seg.get("pnl_bps_up")
    ok_mono = mono is not None and mono < -0.5
    ok_flip = (down is not None and up is not None and down > 0.0 and up < 0.0)
    return {"lowrange_train_monotonicity": mono,
            "lowrange_train_pnl_down_bps": down,
            "lowrange_train_pnl_up_bps": up,
            "mono_negative": bool(ok_mono),
            "down_up_flip": bool(ok_flip),
            "pass": bool(ok_mono and ok_flip)}
