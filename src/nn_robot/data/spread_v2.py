"""W2 (PLAN-20261205 S3 / T-20261205-12): daily triple-barrier labels on the
front/next calendar spread ``SP/v1``.

This is the first label space in the project built NOT on the absolute path of
a contract but on the **front/next spread** (relative value / carry):

* On each completed trading day ``D`` the family's contracts are ranked by
  ``(OPENPOSITION desc, SECID asc)`` read at ``D`` -- the exact law of
  ``features_v4.family_curve_frame`` (reused verbatim). Rank 0 = front,
  rank 1 = next; that SECID pair ``(front_D, next_D)`` is the pair held by a
  decision made at ``D``.
* The spread path for the window then follows the **actual** SECIDs of the
  pair fixed at ``D`` (no re-ranking inside the window): ``spread_t =
  ln(P_front_t) - ln(P_next_t)``, well-defined on every day both legs have a
  valid close ``> 0``. If a leg expires / disappears / the data ends, the
  position is forced closed at the last observable spread (barrier
  ``"expiry"``) - the spread window is naturally bounded by the pair's life.
* The **PIT ATR is pair-conditional**: Wilder-14 over ``|Delta spread|`` of
  the *same* ``(front, next)`` SECID pair's history (both contracts overlap
  for months before the front expires, so the warm-up is almost always
  available). ``atr`` used by a decision at day ``i`` is computed from spread
  deltas **strictly before day ``i``** -- the ``labels_v2 <= D-1`` convention
  (a decision at ``D`` never reads ``D``'s own close; entry fills at the
  ``D+1`` open).

Method conventions (documented, see also :data:`SL_FIRST`):
    * **Close-resolution barrier**: there is no intraday high/low of the
      spread -- it is only observable at leg closes. Barrier touch is
      evaluated at **daily closes**; this is a documented conservatism
      (a true first-passage engine over intraday legs would touch more
      often, in both directions).
    * Entry at the **open of ``D+1``** with the labels_v2 entry slippage
      (``entry_slippage_bps``=2) applied per leg (buy leg ``open*(1+s)``,
      sell leg ``open*(1-s)``); ``r_multiple`` is computed on the barrier
      value on a touch (identical to ``labels_v2``: fill = tp/sl) and on the
      last observed close for a timeout / forced-leg-expiry close.
    * Barriers ``SL = entry - side*k_sl*atr``, ``TP = entry + side*k_tp*atr``
      in **absolute spread units** (``atr`` of a log-ratio, not %-of-price -
      the spread can be negative); geometry ``k_sl=1.0, k_tp=1.65, H=30``
      (ADR-0020).
    * ``y=1`` iff TP is touched before SL; SL-first on any tie (ADR-0002
      convention; with a scalar close the branches are mutually exclusive so
      the tie is a formal convention).
    * **Two-leg costs** via an exact mirror of ``CostModel.breakdown``
      (ADR-0018, commission basis ``margin`` = ГО): each leg pays its own
      round-trip commission+exchange and round-trip slippage; the portfolio
      SL distance is the sum ``k_sl*atr*notional_f + k_sl*atr*notional_next``
      (each leg's notional fully exposed to the spread move - **GO netting is
      NOT assumed**, conservative). ``c_R = (cash+slip)/sl_total``,
      ``c_R_cash = cash/sl_total``, ``cost_ok = c_R <= max_cost_r (0.10)``.

Deterministic: no RNG (the only RNG is the optional reporting day-block
bootstrap CI with a fixed seed); rerun with identical inputs is
byte-identical. Pure module: no I/O, no absolute paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.labels_v2 import LabelsV2Config

# Exact output schema (SP/v1). ``segment`` is attached by the driver (day-axis
# boundary, test excluded); costs (``c_R``/``c_R_cash``/``cost_ok``) by the
# two-leg cost helper.
SPREAD_LABELS_COLUMNS: list[str] = [
    "day", "asset", "side", "front_secid", "next_secid",
    "entry_spread", "sl", "tp", "y", "barrier", "fill_spread",
    "r_multiple", "atr_spread", "t1_days",
    "entry_front", "entry_next",
    "k_sl", "k_tp", "h",
]

# SL conservatively preferred on a simultaneous touch (ADR-0002 convention).
SL_FIRST = True
# Floor for the spread ATR (absolute, log-ratio units): below it the spread has
# no measurable conditional volatility and the barriers collapse onto entry
# (denom ~ 1e-17 -> non-meaningful r_multiple). Typical spread ATR is ~1e-3..1e-1.
ATR_MIN = 1e-9


@dataclass(frozen=True)
class FamilySpreadInputs:
    """Per-family spread input data over a shared trading-day axis.

    ``f_idx[i]/n_idx[i]`` are indices into ``secids`` of the front/next pair
    ranked by OPENPOSITION at day ``i`` (``-1`` where no pair); ``pair_spread``
    / ``pair_atr`` map a ``(fi, ni)`` pair to its own per-day log spread and
    PIT Wilder-ATR arrays aligned to ``days``. ``close_wide/open_wide/oi_wide``
    are (n_days x n_sec) matrices over the family's contracts (used for entry
    opens and entry-price / notional computations). ``decision_ok[i]`` marks the
    days that are legitimate decision days (the per-asset front-calendar days
    when an explicit day axis was given; otherwise every day).
    """

    days: np.ndarray
    secids: list[str]
    f_idx: np.ndarray
    n_idx: np.ndarray
    close_wide: np.ndarray
    open_wide: np.ndarray
    oi_wide: np.ndarray
    pair_spread: dict[tuple[int, int], np.ndarray]
    pair_atr: dict[tuple[int, int], np.ndarray]
    decision_ok: np.ndarray

    def pair_of(self, i: int) -> tuple[int, int] | None:
        f, n = int(self.f_idx[i]), int(self.n_idx[i])
        if f < 0 or n < 0:
            return None
        return (f, n)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def normalize_family_frames(
    frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Coerce each family contract frame to completion-safe numerics.

    Keeps rows with a finite non-zero CLOSE and finite OPENPOSITION only where
    present (the spread needs both a price and an OI for ranking); drops NaN
    TRADEDATE / duplicate dates, sorts by date. Returns normalised frames keyed
    by SECID. Pure and deterministic.
    """
    out: dict[str, pd.DataFrame] = {}
    for sid, df in (frames or {}).items():
        if df is None or not len(df):
            continue
        d = df.copy()
        d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"], errors="coerce").dt.normalize()
        for col in ("OPEN", "HIGH", "LOW", "CLOSE", "OPENPOSITION"):
            if col not in d.columns:
                d[col] = np.nan
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=["TRADEDATE", "CLOSE"])
        d = d[d["CLOSE"] != 0]
        d = d.drop_duplicates(subset=["TRADEDATE"])
        out[str(sid)] = d.sort_values("TRADEDATE").reset_index(drop=True)
    return out


def build_family_spread_inputs(
    frames: Mapping[str, pd.DataFrame],
    *,
    days: Sequence[Any] | None = None,
    atr_period: int = 14,
) -> FamilySpreadInputs:
    """Build the rank/pair/spread/ATR structure for one family.

    ``frames`` -- per-SECID normalised daily frames (see
    :func:`normalize_family_frames`); ``days`` -- optional explicit day axis
    (the per-asset front-calendar days); defaults to the union of all leg
    TRADEDATEs (features_v4 convention). ``atr_period`` -- Wilder period of
    the spread ATR (config ``atr_period``=14).

    Rank law (verbatim features_v4): per day ``argsort(-OPENPOSITION,
    kind='stable')`` -> OI ties broken by SECID ascending; row ``i`` front =
    rank 0, next = rank 1. A day without a finite OI in either leg yields
    ``f_idx/n_idx = -1`` (no decision). Per distinct ``(front, next)`` pair the
    log spread and its PIT Wilder ATR are precomputed over the full axis.
    """
    period = int(atr_period)
    norm = normalize_family_frames(frames)
    if not norm:
        days_arr = _to_days(days) if days is not None else np.array([], dtype="datetime64[ns]")
        return FamilySpreadInputs(
            days=days_arr, secids=[], f_idx=np.array([], dtype=np.int64),
            n_idx=np.array([], dtype=np.int64),
            close_wide=np.zeros((len(days_arr), 0)),
            open_wide=np.zeros((len(days_arr), 0)),
            oi_wide=np.zeros((len(days_arr), 0)),
            pair_spread={}, pair_atr={},
            decision_ok=np.ones(len(days_arr), dtype=bool))

    secids = sorted(norm)
    if days is not None:
        # Union of the per-asset front-calendar axis and every family contract
        # date: contracts (especially the next leg) keep trading on days outside
        # the front axis, and the spread window must stay observable there.
        # Decisions are restricted to the front-calendar days via decision_ok.
        front = _to_days(days)
        contract_days = np.sort(np.unique(np.concatenate([
            norm[s]["TRADEDATE"].astype("datetime64[ns]").to_numpy()
            for s in secids])))
        days_arr = np.sort(np.unique(np.concatenate([front, contract_days])))
        decision_ok = np.isin(days_arr, front)
    else:
        days_arr = np.sort(np.unique(np.concatenate([
            norm[s]["TRADEDATE"].astype("datetime64[ns]").to_numpy()
            for s in secids])))
        decision_ok = np.ones(len(days_arr), dtype=bool)
    n_days = len(days_arr)
    n_sec = len(secids)

    close_wide = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    open_wide = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    oi_wide = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    for j, sid in enumerate(secids):
        dts = norm[sid]["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(days_arr, dts, side="left")
        close_wide[pos, j] = norm[sid]["CLOSE"].to_numpy(dtype=np.float64)
        open_wide[pos, j] = norm[sid]["OPEN"].to_numpy(dtype=np.float64)
        oi_wide[pos, j] = norm[sid]["OPENPOSITION"].to_numpy(dtype=np.float64)

    with np.errstate(invalid="ignore"):
        order = np.argsort(-oi_wide, axis=1, kind="stable")
    rows = np.arange(n_days)
    f_idx = np.full(n_days, -1, dtype=np.int64)
    n_idx = np.full(n_days, -1, dtype=np.int64)
    if n_sec >= 2:
        f_idx = order[:, 0].astype(np.int64)
        n_idx = order[:, 1].astype(np.int64)
        f_oi = oi_wide[rows, order[:, 0]]
        n_oi = oi_wide[rows, order[:, 1]]
        f_idx = np.where(np.isfinite(f_oi), f_idx, -1)
        n_idx = np.where(np.isfinite(n_oi), n_idx, -1)

    # Per-pair spread + PIT ATR series over the full axis.
    pair_spread: dict[tuple[int, int], np.ndarray] = {}
    pair_atr: dict[tuple[int, int], np.ndarray] = {}
    seen: set[tuple[int, int]] = set()
    for i in range(n_days):
        f, n = int(f_idx[i]), int(n_idx[i])
        if f < 0 or n < 0:
            continue
        key = (f, n)
        if key in seen:
            continue
        seen.add(key)
        cf = close_wide[:, f]
        cn = close_wide[:, n]
        with np.errstate(divide="ignore", invalid="ignore"):
            sp = np.where((cf > 0) & (cn > 0), np.log(cf / cn), np.nan)
        sp = sp.astype(np.float64)
        pair_spread[key] = sp
        pair_atr[key] = _pair_atr(sp, period)

    return FamilySpreadInputs(
        days=days_arr, secids=secids, f_idx=f_idx, n_idx=n_idx,
        close_wide=close_wide, open_wide=open_wide, oi_wide=oi_wide,
        pair_spread=pair_spread, pair_atr=pair_atr,
        decision_ok=decision_ok)


def _to_days(days: Sequence[Any]) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(list(days))).normalize().to_numpy(
        dtype="datetime64[ns]").astype("datetime64[ns]")


def _wilder_rma_seeded(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA over ``values``: ``out[t]`` = RMA of ``values[: t+1]``.

    Seeded by the mean of the first ``period`` absolute values
    (``out[period-1]`` finite), then ``out[t] = (out[t-1]*(period-1)+|v_t|)/period``.
    Mirrors ``labels._wilder_rma``; NaN before ``period`` values.
    """
    period = int(period)
    out = np.full(len(values), np.nan, dtype=float)
    if len(values) < period:
        return out
    out[period - 1] = float(np.mean(np.abs(values[:period])))
    for t in range(period, len(values)):
        out[t] = (out[t - 1] * (period - 1) + abs(float(values[t]))) / period
    return out


def _pair_atr(spread: np.ndarray, period: int) -> np.ndarray:
    """PIT Wilder-``period`` ATR of the spread of a fixed SECID pair.

    ``atr[i]`` is the ATR value a *decision made at day ``i``* is allowed to
    use: it is recomputed from spread deltas **strictly before day ``i``**
    (labels_v2 convention ``<= D-1`` -- a decision at ``D`` never reads ``D``'s
    own close; entry fills at the ``D+1`` open). NaN gaps do not distort the
    value. Returns an array aligned to ``spread``; NaN before the pair has
    ``period+1`` earlier observed spreads.
    """
    period = int(period)
    n = len(spread)
    out = np.full(n, np.nan, dtype=float)
    idx = np.flatnonzero(np.isfinite(spread))
    if len(idx) < period + 1:
        return out
    deltas = np.abs(np.diff(spread[idx]))
    rma = _wilder_rma_seeded(deltas, period)
    # incl[idx[k+1]] = RMA over deltas[:k+1] (k >= period-1) -- i.e. spread
    # values up to and INCLUDING day idx[k+1]'s own move.
    incl = np.full(n, np.nan, dtype=float)
    for k in range(period - 1, len(deltas)):
        incl[int(idx[k + 1])] = rma[k]
    # as-of-previous-day: at day j use the last incl at a spread day < j
    # (decision at j never sees j's own close).
    prev = np.searchsorted(idx, np.arange(n), side="left") - 1
    prev_idx = np.maximum(prev, 0)
    finite = (prev >= period) & np.isfinite(incl[idx[prev_idx]])
    out = np.where(finite, incl[idx[prev_idx]], np.nan)
    return out


def label_family_spread(
    inp: FamilySpreadInputs,
    config: LabelsV2Config,
    *,
    side: int,
    asset: str,
) -> pd.DataFrame:
    """Triple-barrier label every decision day of a family spread axis.

    A decision at day ``i`` requires: day ``i`` is a legitimate decision day
    (``decision_ok`` -- the per-asset front-calendar days when an explicit day
    axis was given), a pair (front/next ranked that day), a finite pair spread
    at ``i`` AND a finite PIT pair-ATR as of ``i``
    (computed from spreads strictly before ``i``), and a valid entry at the
    open of ``i+1`` (both legs' opens strictly positive and an observable
    spread at ``i+1``'s close). The window ``[i+1, i+H]`` follows the **fixed**
    pair; the first day without a finite spread forces a close at the last
    observable spread (barrier ``expiry``). Returns rows with the pre-cost
    schema :data:`SPREAD_LABELS_COLUMNS` (plus ``segment``/costs attached by
    the caller). Deterministic.
    """
    if int(side) not in (1, -1):
        raise ValueError(f"side must be +1 or -1, got {side!r}")
    h = int(config.h_trading_days)
    k_sl = float(config.k_sl)
    k_tp = float(config.k_tp)
    if h < 1 or k_sl <= 0 or k_tp <= 0:
        raise ValueError("h>=1, k_sl>0, k_tp>0 required")
    entry_slip = float(config.entry_slippage_bps) / 1e4

    n = len(inp.days)
    days = inp.days
    records: list[dict[str, Any]] = []
    for i in range(n):
        if not inp.decision_ok[i]:
            continue  # only the per-asset front-calendar days are decisions
        pair = inp.pair_of(i)
        if pair is None:
            continue
        sp = inp.pair_spread.get(pair)
        atr = inp.pair_atr.get(pair)
        if sp is None or atr is None:
            continue
        if not (np.isfinite(sp[i]) and np.isfinite(atr[i])):
            continue  # no observed spread at D / ATR warm-up (pair history too short)
        if float(atr[i]) <= ATR_MIN:
            continue  # effectively zero conditional spread vol -> no tradeable range
        if i + 1 >= n:
            continue
        f, nn = pair
        of = inp.open_wide[i + 1, f]
        on = inp.open_wide[i + 1, nn]
        if not (np.isfinite(of) and float(of) > 0
                and np.isfinite(on) and float(on) > 0):
            continue  # no entry open on D+1
        if not np.isfinite(sp[i + 1]):
            continue  # no observable close on the entry day -> position never prices
        # effective leg prices with entry slippage (mirror labels_v2):
        #   long spread = buy front, sell next; short spread = sell front, buy next.
        if side == 1:
            ef = float(of) * (1.0 + entry_slip)
            en = float(on) * (1.0 - entry_slip)
        else:
            ef = float(of) * (1.0 - entry_slip)
            en = float(on) * (1.0 + entry_slip)
        entry = float(np.log(ef / en))
        a = float(atr[i])
        sl = entry - side * k_sl * a
        tp = entry + side * k_tp * a

        hit_j: int | None = None
        barrier = "time"
        fill: float | None = None
        y = 0
        window_end = min(i + h, n - 1)
        for j in range(i + 1, window_end + 1):
            s = float(sp[j])
            if not np.isfinite(s):
                # leg missing (expired / suspended / end of data): forced close
                # at the last observable spread (j-1 >= i+1 guaranteed above).
                fill = float(sp[j - 1])
                barrier = "expiry"
                y = 0
                hit_j = j - 1
                break
            m = side * (s - entry)
            if m >= k_tp * a:
                fill, barrier, y, hit_j = tp, "tp", 1, j
                break
            if m <= -k_sl * a:
                fill, barrier, y, hit_j = sl, "sl", 0, j
                break
        if hit_j is None:
            fill = float(sp[window_end])
            barrier = "time"
            y = 0
            hit_j = window_end

        denom = abs(entry - sl)
        r_multiple = side * (fill - entry) / denom if denom > 0.0 else np.nan
        records.append({
            "day": pd.Timestamp(days[i]).normalize(),
            "asset": str(asset),
            "side": int(side),
            "front_secid": inp.secids[f],
            "next_secid": inp.secids[nn],
            "entry_spread": entry, "sl": sl, "tp": tp,
            "y": int(y), "barrier": barrier, "fill_spread": fill,
            "r_multiple": r_multiple, "atr_spread": a,
            "t1_days": int(hit_j - i),
            "entry_front": ef, "entry_next": en,
            "k_sl": k_sl, "k_tp": k_tp, "h": h,
        })
    return _build_spread_frame(records)


def attach_two_leg_costs(
    labels: pd.DataFrame,
    *,
    mpp: float, fee: float, go_ratio: float,
    tier_pct: float, slip_bps: float, max_cost_r: float,
    commission_basis: str = "margin",
) -> pd.DataFrame:
    """Vectorised two-leg cost attachment (exact mirror of
    ``CostModel.breakdown`` with ``contracts=1``, ``additional_list=False``,
    tier-1 turnover, margin basis ADR-0018).

    Per leg ``L`` (both legs share the family constants):
        ``notional_L = entry_L * mpp`` (RUB),
        ``sl_dist_L  = k_sl * atr_spread * notional_L`` (each leg's notional
        fully exposed to the spread SL move -- conservative, **no GO netting**),
        ``base_L = notional_L * go_ratio`` (commission from ГО),
        ``cash_L = 2*(base_L*tier_pct + fee)`` (round trip commission+exchange),
        ``slip_L = notional_L * slip_bps / 1e4`` (round-trip slippage),
    and the portfolio ratios are the summed amounts over the two legs:
        ``c_R = (cash_f + cash_n + slip_f + slip_n) / (sl_f + sl_n)``,
        ``c_R_cash = (cash_f + cash_n) / (sl_f + sl_n)``,
        ``cost_ok = c_R <= max_cost_r``.
    Requires columns ``entry_front/entry_next/atr_spread/k_sl``. Pure and
    deterministic; ``commission_basis`` must be ``"margin"``.
    """
    if commission_basis != "margin":
        raise ValueError(
            f"two-leg spread costs require commission_basis='margin', "
            f"got {commission_basis!r}")
    if not len(labels):
        return labels.copy()
    out = labels.copy()
    k_sl = pd.to_numeric(out["k_sl"], errors="coerce").to_numpy(dtype=float)
    atr = pd.to_numeric(out["atr_spread"], errors="coerce").to_numpy(dtype=float)

    def _leg(entry_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        entry = pd.to_numeric(out[entry_col], errors="coerce").to_numpy(dtype=float)
        notional = entry * float(mpp)
        sl_dist = k_sl * atr * np.maximum(notional, 1e-18)
        base = notional * float(go_ratio)
        cash = 2.0 * (base * float(tier_pct) + float(fee))
        slip = notional * float(slip_bps) / 1e4
        return notional, cash, slip, sl_dist

    nf, cash_f, slip_f, slf = _leg("entry_front")
    nn_, cash_n, slip_n, sln = _leg("entry_next")
    sl_total = slf + sln
    c_r = (cash_f + cash_n + slip_f + slip_n) / sl_total
    c_cash = (cash_f + cash_n) / sl_total
    valid = (np.isfinite(c_r) & np.isfinite(c_cash) & (sl_total > 0)
             & (nf > 0) & (nn_ > 0) & np.isfinite(nf) & np.isfinite(nn_))
    c_r = np.where(valid, c_r, np.nan)
    c_cash = np.where(valid, c_cash, np.nan)
    out["c_R"] = c_r
    out["c_R_cash"] = c_cash
    out["cost_ok"] = valid & (c_r <= float(max_cost_r))
    return out


def _build_spread_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble the pre-cost label frame with fixed dtypes (deterministic)."""
    out = pd.DataFrame(records, columns=SPREAD_LABELS_COLUMNS)
    if len(out):
        out["day"] = pd.to_datetime(out["day"]).dt.normalize()
        out["side"] = out["side"].astype("int8")
        out["y"] = out["y"].astype("int8")
        out["t1_days"] = out["t1_days"].astype("int64")
        out["h"] = out["h"].astype("int64")
        out["barrier"] = out["barrier"].astype("string")
        for col in ("entry_spread", "sl", "tp", "fill_spread", "r_multiple",
                    "atr_spread", "entry_front", "entry_next", "k_sl", "k_tp"):
            out[col] = out[col].astype("float64")
        for col in ("asset", "front_secid", "next_secid"):
            out[col] = out[col].astype("string")
    return out


__all__ = [
    "SPREAD_LABELS_COLUMNS", "SL_FIRST",
    "FamilySpreadInputs",
    "normalize_family_frames", "build_family_spread_inputs",
    "label_family_spread", "attach_two_leg_costs",
]
