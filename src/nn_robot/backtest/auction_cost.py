"""F1 forced-flow: auction cost-model for mechanism M1 (dividend ex-date short).

PLAN-20261211i §1 / §6-F1 (ADR-0032); TRIALS T-20261211-21 pre-registered.

The execution of M1 is modelled through **auction prints** (09:59 MSK opening
auction entry, 18:45 MSK closing auction exit) with a per-event cost scheme
identical to E1 (``attach_costs``: ``2 * 0.05 % + 2 * Roll-PIT half-spread``,
NOT a single constant 0.2133σ) — otherwise the comparison against the E1 canon
is invalid.

Footprint (verbatim TRIALS T-20261211-21):
  * events M1 = canonical E1 ``events.compute_events`` (frozen
    ``configs/events.yaml``; the ``seg in {train,val}`` mask is applied BEFORE
    any aggregation, as E1);
  * footprint = dedup ``(secid, d_ex)`` (co-clearing dividends = one position
    per ex-date), ``dyield`` summed within the group, first-row ordering kept,
    ``q`` re-assigned on the deduplicated masked set
    (``qcut(5, duplicates="drop")``).

Trade (short M1 on the ex-date day ``d_ex``):
  * entry — opening-auction print bar ``m=599`` (09:59 MSK); priced at ``close``
    when ``high == low`` (single print) AND ``value > 0``; otherwise
    ``auc_ok=False`` (continuous day -> not a position);
  * exit  — closing-auction print bar ``m=1125`` (18:45 MSK); the same
    single-print requirement;
  * ``ret_print = exit_close / entry_close - 1``; ``R = -ret_print / sigma20``.

Costs (E1-identical per-event):
  * ``h_frac`` = PIT Roll half-spread of the frozen 1m lake over the previous
    trading days of the name (< ``d_ex``), ``read_pit_h_by_day``;
  * ``cost_frac = 2*commission + 2*h_frac``; ``cost_R = cost_frac / sigma20``;
    ``net_R = R - cost_R``; events without ``h`` (``h_na`` / no 1m) are
    ``cost_na``, excluded from the Q5 gate, counted as ``n_cost_na``.

Capacity (§1 verbatim): notional = ``notional_factor*E`` = 0.228·E (SL bulk
inverted from the measured ``cost_R`` 0.2133 at 37.5 bp); participation ≤5 % of
the auction volume -> the auction volume (rubles) must be ≥ ``4.56*E``;
conservatively the gate uses the **min of the two prints** (both legs at full
size): ``pass_capacity = auc_ok AND min(value_599, value_1125) >= notional/0.05``.

Gate F1 (fixed before any run; on the masked train/val footprint, fail-closed):
  * ``cost_bit``  — on ``Q5 AND pass_capacity``: ``median(cost_R) <= 0.08σ`` AND
    ``p90(cost_R) <= 0.08σ``;
  * ``rate_bit``  — events ``pass_capacity`` (whole footprint, not only Q5)
    >= 6/мес (months = unique (year, month) of ``d_ex``; the last partial month
    of participation counts as is);
  * ``PASS == cost_bit AND rate_bit``.

Kill rules (primary in the report):
  * ``kill_1`` — ``mean(cost_R)`` on Q5∧capacity > 0.10σ (M1 does not scale);
  * ``kill_2`` — ``pass_capacity`` < 3/мес (auction path closed by number;
    M1 goes continuous with ``cost_R`` 0.21σ and does not enter the book).

Audit/determinism (as E1/F6): test rows are read as an exclusion mask only
(``n_test_events_read_but_never_used``, ``test_events_in_aggregates=0``
structurally); there is NO RNG in the stats (the only RNG is the seeded E0
canonical report, which is not part of the F1 payload); ``payload_sha256``
excludes ``run_id/git_sha/generated_utc`` — a rerun is byte-identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.event_baseline import attach_halves, attach_prices, day_ordinals
from nn_robot.data.events import EventsConfig, audit_bits, compute_events, load_panel
from nn_robot.data.transport import PROJECT_ROOT

LEDGER_VERSION = "ff-F1-v1"

# 1m lake columns consumed by the auction-print reader (``value`` = rubles).
_AUCTION_READ_COLS = ("begin", "open", "high", "low", "close", "volume", "value")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class AuctionCostConfig(BaseModel):
    """F1 auction cost-model config (``configs/auction_cost.yaml``, section
    ``auction_cost``).  Paths are project-root relative (RULES §5)."""

    events_config: str = "configs/events.yaml"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    shares_candles_root: str = (
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")

    entry_m: int = Field(default=599, ge=0, le=1440)        # 09:59 MSK open-print
    exit_m: int = Field(default=1125, ge=0, le=1440)        # 18:45 MSK close-print

    # E1-identical cost scheme (not a single constant)
    commission_pct_side: float = Field(default=0.0005, gt=0.0, lt=1.0)
    roll_window_days: int = Field(default=20, ge=2)
    roll_min_valid: int = Field(default=5, ge=1)

    # capacity (§1)
    equity_e: float = Field(default=250_000.0, gt=0.0)
    notional_factor: float = Field(default=0.228, gt=0.0, lt=1.0)
    participation_max: float = Field(default=0.05, gt=0.0, lt=1.0)

    # gate / kill (fixed before any run)
    n_quintiles: int = Field(default=5, ge=2)
    cost_gate_sigma: float = Field(default=0.08, gt=0.0)    # median & p90 bound
    rate_gate_per_month: float = Field(default=6.0, gt=0.0)
    kill_1_sigma: float = Field(default=0.10, gt=0.0)
    kill_2_per_month: float = Field(default=3.0, gt=0.0)

    # report-only
    budget_sigma: float = Field(default=0.069, gt=0.0)
    ladder_bp: tuple[int, ...] = (3, 5, 7, 10)              # round-trip bp
    ladder_sigma_pct: tuple[float, ...] = (1.5, 2.0, 3.0)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "AuctionCostConfig":
        if path is None:
            return cls()
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if "auction_cost" in raw:
            raw = raw["auction_cost"]
        return cls.model_validate(raw)


def capacity_threshold(cfg: AuctionCostConfig) -> float:
    """Min auction volume (rubles) for full-size participation: ``0.228*E/0.05``
    = 4.56·E (E=250 000 -> 1 140 000 ₽)."""
    return (cfg.notional_factor * cfg.equity_e) / cfg.participation_max


def trade_notional(cfg: AuctionCostConfig) -> float:
    """Trade notional in rubles: ``notional_factor * E`` (0.228·E)."""
    return cfg.notional_factor * cfg.equity_e


# ---------------------------------------------------------------------------
# Auction prints (09:59 / 18:45 MSK single prints)
# ---------------------------------------------------------------------------
def print_is_valid(bar: dict | None) -> bool:
    """True when ``bar`` is an auction single print: ``high == low`` AND
    ``value > 0`` (price = close).  Defensive guards: finite close > 0.
    """
    if bar is None:
        return False
    close = bar.get("close")
    high = bar.get("high")
    low = bar.get("low")
    value = bar.get("value")
    if not np.isfinite(close) or not np.isfinite(high) or not np.isfinite(low):
        return False
    if value is None or not np.isfinite(value) or value <= 0:
        return False
    return bool(high == low) and bool(close > 0)


def read_auction_prints(shares_root: Path | str, secid: str, *,
                        entry_m: int, exit_m: int) -> dict[int, dict] | None:
    """Per-{MSK-day-ordinal} entry/exit auction bars for a secid.

    Reads the frozen 1m lake ``shares_root/<secid>/1m.parquet`` (read-only),
    expands to MSK minutes exactly like ``ff_mechanisms.load_shares_day``
    (``tz_convert("Europe/Moscow")`` — NO fixed offset; ``m = hour*60+minute``),
    keeps rows with ``m in {entry_m, exit_m}``, last row per ``(day, m)``
    (later-wins) and collapses to

        {day_ordinal: {"entry": bar|None, "exit": bar|None}}

    where ``bar = {"close", "high", "low", "value", "volume"}``.

    Returns ``None`` when the file is missing/unreadable (a name gap like E1's
    ``read_pit_h_by_day``).
    """
    p = Path(shares_root) / secid / "1m.parquet"
    if not p.exists():
        return None
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(p)
    except Exception:  # noqa: BLE001 - a name's broken lake is an auction gap
        return None
    available = t.column_names
    if not {"begin", "high", "low", "close"} <= set(available):
        return None
    begin = pd.to_datetime(t.column("begin").to_pandas())
    high = t.column("high").to_pandas().to_numpy(dtype=float)
    low = t.column("low").to_pandas().to_numpy(dtype=float)
    close = t.column("close").to_pandas().to_numpy(dtype=float)
    volume = t.column("volume").to_pandas().to_numpy(dtype=float)
    if "value" in available:
        value = t.column("value").to_pandas().to_numpy(dtype=float)
    else:
        value = np.zeros(t.num_rows, dtype=float)  # capacity fails by value
    del t

    msk = pd.to_datetime(begin, utc=True).dt.tz_convert("Europe/Moscow")
    day = msk.dt.tz_localize(None).dt.normalize()
    m = (msk.dt.hour * 60 + msk.dt.minute).to_numpy(dtype=np.int64)
    d_ord = day_ordinals(pd.Series(day.to_numpy()))

    df = pd.DataFrame({
        "d_ord": d_ord, "m": m,
        "high": high, "low": low, "close": close,
        "volume": volume, "value": value,
        "_pos": np.arange(len(begin)),
    })
    df = df[df["m"].isin([entry_m, exit_m])].copy()
    # later-wins: keep the last (max _pos) bar per (day, m)
    df = df.sort_values("_pos").drop_duplicates(
        subset=["d_ord", "m"], keep="last")

    out: dict[int, dict] = {}
    for row in df.itertuples(index=False):
        rec = out.setdefault(int(row.d_ord), {"entry": None, "exit": None})
        tag = "entry" if row.m == entry_m else "exit"
        rec[tag] = {
            "close": float(row.close),
            "high": float(row.high),
            "low": float(row.low),
            "volume": float(row.volume),
            "value": float(row.value),
        }
    return out


def attach_auctions(ev: pd.DataFrame, shares_root: Path | str,
                    cfg: AuctionCostConfig) -> pd.DataFrame:
    """Attach entry/exit auction prints (``*, _ok``), ``auc_ok`` and the
    auction-path ``ret_print`` / ``R_print``.

    ``R_print = -ret_print / sigma20`` (short M1 on ``d_ex``); NaN for
    non-auction events (continuous, not a position).
    """
    ev = ev.copy()
    ev["entry_ok"] = False
    ev["exit_ok"] = False
    ev["auc_ok"] = False
    ev["entry_close"] = np.nan
    ev["exit_close"] = np.nan
    ev["entry_value"] = np.nan
    ev["exit_value"] = np.nan

    ords = day_ordinals(ev["d_ex"])
    ev["_d_ord"] = ords
    for sid, g in ev.groupby("secid", sort=False):
        prints = read_auction_prints(shares_root, str(sid),
                                     entry_m=cfg.entry_m, exit_m=cfg.exit_m)
        if prints is None:
            continue
        for idx, o in zip(g.index, g["_d_ord"].to_numpy()):
            bars = prints.get(int(o))
            if bars is None:
                continue
            for tag, kind in (("entry", "entry"), ("exit", "exit")):
                bar = bars.get(tag)
                if bar is not None and print_is_valid(bar):
                    ev.at[idx, f"{kind}_ok"] = True
                    ev.at[idx, f"{kind}_close"] = bar["close"]
                    ev.at[idx, f"{kind}_value"] = bar["value"]
    ev["auc_ok"] = ev["entry_ok"].astype(bool) & ev["exit_ok"].astype(bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        ev["ret_print"] = ev["exit_close"] / ev["entry_close"] - 1.0
    ev["R_print"] = (-ev["ret_print"] / ev["sigma"])
    ev["R_print"] = ev["R_print"].where(ev["auc_ok"] & ev["sigma"].notna())
    return ev.drop(columns=["_d_ord"])


# ---------------------------------------------------------------------------
# Footprint: dedup (secid, d_ex) + re-quintile
# ---------------------------------------------------------------------------
def dedup_events(tv: pd.DataFrame, n_quintiles: int) -> pd.DataFrame:
    """F1 footprint from the masked train/val frame.

    co-clearing dividends on the same ``(secid, d_ex)`` = one position:
    ``dyield`` summed, scalar fields from the first row, first-row ordering
    kept; ``q`` re-assigned on the deduplicated masked set
    (``qcut(n_quintiles, duplicates="drop")``, Q5 = top q).
    """
    key = tv.assign(_k=np.arange(len(tv)))
    first = key.groupby(["secid", "d_ex"], sort=False).head(1)
    dy = key.groupby(["secid", "d_ex"], sort=False)["dyield"].sum()
    first = first.copy()
    first["dyield"] = dy.to_numpy()          # same group order (sort=False)
    first = first.sort_values("_k").drop(columns="_k").reset_index(drop=True)
    try:
        q = pd.qcut(first["dyield"], n_quintiles, labels=False,
                    duplicates="drop")
    except ValueError:
        q = pd.Series(np.nan, index=first.index)
    first["q"] = q.astype(float)
    return first


def _limit_footprint(ev: pd.DataFrame, limit_names: int, limit_days: int
                     ) -> pd.DataFrame:
    """Dev smoke limiter (NOT used by the canonical run): keep the first N
    names (sorted) and/or first N distinct ``d_ex`` dates (chronological)."""
    ev = ev.copy()
    if limit_names:
        names = sorted(ev["secid"].astype(str).unique())[:int(limit_names)]
        ev = ev[ev["secid"].astype(str).isin(names)]
    if limit_days:
        dates = sorted(pd.to_datetime(ev["d_ex"]).unique())[:int(limit_days)]
        ev = ev[pd.to_datetime(ev["d_ex"]).isin(dates)]
    return ev.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Costs (E1-identical) / capacity
# ---------------------------------------------------------------------------
def attach_cost_fields(ev: pd.DataFrame, commission_pct_side: float
                       ) -> pd.DataFrame:
    """``cost_frac = 2*commission + 2*h_frac`` (E1 ``attach_costs`` verbatim);
    ``cost_R = cost_frac / sigma20``, ``net_R = R_print - cost_R``,
    ``net_hit`` (NaN when costs/print missing)."""
    ev = ev.copy()
    ev["cost_frac"] = 2 * commission_pct_side + 2 * ev["h_frac"]
    ev["cost_R"] = ev["cost_frac"] / ev["sigma"]
    ev["net_R"] = ev["R_print"] - ev["cost_R"]
    valid = ev["cost_frac"].notna() & ev["ret_print"].notna()
    ev["net_hit"] = ((ev["ret_print"] + ev["cost_frac"]) < 0).where(valid)
    return ev


def apply_capacity(ev: pd.DataFrame, cfg: AuctionCostConfig) -> pd.DataFrame:
    """``pass_capacity = auc_ok AND min(value_599, value_1125) >= notional/0.05``
    (conservative: both legs at full size) + report-only ``participation``."""
    ev = ev.copy()
    thr = capacity_threshold(cfg)
    notl = trade_notional(cfg)
    ev["min_auction_value"] = np.minimum(ev["entry_value"], ev["exit_value"])
    ev["pass_capacity"] = (ev["auc_ok"].astype(bool)
                           & (ev["min_auction_value"] >= thr))
    # participation is a position-level quantity: only defined for auction
    # events (auc_ok) with a positive min auction value (non-auction rows NaN).
    with np.errstate(divide="ignore", invalid="ignore"):
        _pos = ev["auc_ok"].astype(bool) & (ev["min_auction_value"] > 0)
        ev["participation"] = np.where(_pos, notl / ev["min_auction_value"], np.nan)
    return ev


def months_of(d_ex: pd.Series) -> pd.Series:
    return pd.to_datetime(d_ex).dt.to_period("M").astype(str)


def audit_bits_f1(events: pd.DataFrame, tv: pd.DataFrame,
                  yield_min: float, yield_max: float) -> dict:
    """Audit bits (canonical ``events.audit_bits``): test rows read from the
    lake/panel but NEVER enter any statistic/report aggregate."""
    ab = audit_bits(events, tv, yield_min, yield_max)
    return {
        "n_test_events_read_but_never_used":
            ab["n_test_events_read_but_never_used"],
        "n_test_events_after_yield_filter":
            ab["n_test_events_after_yield_filter"],
        "n_test_events_in_aggregates": 0,
        "tv_seg_counts": ab["tv_seg_counts"],
        "note": ("test rows are read from the lake/panel but NEVER enter any "
                 "statistic/report aggregate: the segment mask is applied "
                 "before any aggregation."),
    }


# ---------------------------------------------------------------------------
# Gate / kill / report-only blocks
# ---------------------------------------------------------------------------
def f1_gate_and_report(ev: pd.DataFrame, cfg: AuctionCostConfig) -> dict:
    """All F1 verdict blocks on the footprint frame.

    Expects columns: ``d_ex, sigma, dyield, q, h_na, cost_R, net_R, R_print,
    ret_print, entry_ok, exit_ok, auc_ok, pass_capacity, min_auction_value,
    participation``.
    """
    # fail-closed guard: an empty / column-less footprint (0 events) must
    # yield a degenerate report, never a crash.
    ev = ev.copy()
    for _c in ("secid", "d_ex", "dyield", "sigma", "h_na", "q", "cost_R",
               "net_R", "R_print", "ret_print", "entry_ok", "exit_ok",
               "auc_ok", "min_auction_value", "pass_capacity",
               "participation"):
        if _c not in ev.columns:
            ev = ev.assign(**{_c: pd.Series(dtype="float64")})
    q5 = ev[ev["q"] == float(cfg.n_quintiles - 1)]
    q5cap = q5[q5["pass_capacity"].astype(bool)
               & q5["cost_R"].notna()].copy()

    # ---- rate (whole footprint, not only Q5), participation months ----
    pc = ev[ev["pass_capacity"].astype(bool)]
    n_pass = int(len(pc))
    m_pass = months_of(pc["d_ex"]) if n_pass else pd.Series([], dtype=str)
    n_months_participation = int(m_pass.nunique())
    n_months_footprint = int(months_of(ev["d_ex"]).nunique())
    rate = (n_pass / n_months_participation) if n_months_participation else 0.0

    # ---- report-only: calendar-month denominator (PLAN §1 comparability,
    #      e.g. E1 767/64 = 11.98/мес).  Never a gate input. ----
    _d0 = pd.to_datetime(ev["d_ex"])
    n_months_calendar = 0
    if len(ev) and _d0.notna().any():
        _p = _d0.min().to_period("M")
        n_months_calendar = int(
            len(pd.period_range(_p, _d0.max().to_period("M"), freq="M")))
    rate_calendar = (n_pass / n_months_calendar) if n_months_calendar else 0.0

    # ---- cost gate on the Q5∧capacity∧cost-valid sample (fail-closed) ----
    cvals = q5cap["cost_R"].dropna().to_numpy(dtype=float)
    cost_stats = {"n": int(len(cvals)), "median": None, "p90": None,
                  "mean": None}
    cost_bit = False
    if len(cvals):
        med = float(np.median(cvals))
        p90 = float(np.quantile(cvals, 0.90))
        cost_stats = {"n": int(len(cvals)), "median": round(med, 5),
                      "p90": round(p90, 5),
                      "mean": round(float(cvals.mean()), 5)}
        cost_bit = bool(med <= cfg.cost_gate_sigma
                        and p90 <= cfg.cost_gate_sigma)

    rate_bit = bool(rate >= cfg.rate_gate_per_month)
    gate_pass = cost_bit and rate_bit

    # ---- kill rules ----
    mean_q5cap = float(np.mean(cvals)) if len(cvals) else None
    kill_1 = bool(len(cvals) and mean_q5cap is not None
                  and mean_q5cap > cfg.kill_1_sigma)
    kill_2 = bool(rate < cfg.kill_2_per_month)

    # Fail-closed precedence (spec-audit M5): a kill rule wins over a nominal
    # PASS — a Q5∧capacity sample with mean cost_R > 0.10σ (heavy upper tail)
    # does not scale even when median/p90 are <= 0.08σ.
    if kill_1 or kill_2:
        verdict = "KILL"
    elif gate_pass:
        verdict = "PASS"
    else:
        verdict = "MEASURED-PARTIALLY"

    # ---- economics Q5∧capacity (report-only) ----
    m_q5cap = int(months_of(q5cap["d_ex"]).nunique()) if len(q5cap) else 0
    econ: dict = {"n": int(len(q5cap)), "n_months": m_q5cap}
    if len(q5cap):
        r = q5cap["R_print"].dropna().to_numpy(dtype=float)
        nr = q5cap["net_R"].dropna().to_numpy(dtype=float)
        n_cheap = int((q5cap["cost_R"] <= cfg.budget_sigma).sum())
        econ.update({
            "gross_R": round(float(r.mean()), 5) if len(r) else None,
            "gross_hit": round(float((r > 0).mean()), 5) if len(r) else None,
            "net_R": round(float(nr.mean()), 5) if len(nr) else None,
            "net_hit": round(float((nr > 0).mean()), 5) if len(nr) else None,
            "n_cost_le_budget": n_cheap,
            "rate_cost_le_budget":
                round(n_cheap / m_q5cap, 4) if m_q5cap else None,
        })

    # ---- ladder 3/5/7/10 bp × σ-tiers {1.5,2,3}% (report-only) ----
    table: dict[str, dict] = {}
    for bp in cfg.ladder_bp:
        row: dict[str, dict] = {}
        for sp in cfg.ladder_sigma_pct:
            thr = (bp / 10000.0) / (sp / 100.0)
            n_le = int((q5cap["cost_R"] <= thr).sum()) if len(q5cap) else 0
            row[str(sp)] = {"threshold_sigma": round(thr, 5), "n": n_le,
                            "rate_per_month": (round(n_le / m_q5cap, 4)
                                               if m_q5cap else None)}
        table[str(bp)] = row
    fixed: dict[str, dict] = {}
    for tag, thr in (("budget_0.069", cfg.budget_sigma),
                     ("gate_0.08", cfg.cost_gate_sigma)):
        n_le = int((q5cap["cost_R"] <= thr).sum()) if len(q5cap) else 0
        fixed[tag] = {"threshold_sigma": thr, "n": n_le,
                      "rate_per_month": (round(n_le / m_q5cap, 4)
                                         if m_q5cap else None)}

    # ---- σ20 tiers of the Q5 footprint (report-only) ----
    sv = (q5["sigma"].dropna() * 100.0).to_numpy(dtype=float)
    sigma_tiers = {"n": int(len(sv)), "p25": None, "median": None, "p75": None}
    if len(sv):
        sigma_tiers.update({
            "p25": round(float(np.quantile(sv, 0.25)), 3),
            "median": round(float(np.median(sv)), 3),
            "p75": round(float(np.quantile(sv, 0.75)), 3),
        })

    # ---- loss breakdown (not disjoint) ----
    loss = {
        "n_total_footprint": int(len(ev)),
        "n_no_print": int((~ev["entry_ok"].astype(bool)
                           | ~ev["exit_ok"].astype(bool)).sum()),
        "n_auc_ok": int(ev["auc_ok"].astype(bool).sum()),
        "n_low_capacity": int((ev["auc_ok"].astype(bool)
                               & ~ev["pass_capacity"].astype(bool)).sum()),
        "n_cost_na": int(ev["h_na"].astype(bool).sum()),
        "note": "counts are not disjoint",
    }

    # ---- participation p50/p90 over pass_capacity names (report-only) ----
    part = pc["participation"].dropna().to_numpy(dtype=float)
    participation_report = {
        "n_events": int(len(part)),
        "n_names": int(pc["secid"].nunique()) if len(pc) else 0,
        "p50": round(float(np.median(part)), 4) if len(part) else None,
        "p90": round(float(np.quantile(part, 0.90)), 4) if len(part) else None,
        "notional": round(trade_notional(cfg), 2),
        "threshold_value": round(capacity_threshold(cfg), 2),
    }

    return {
        "gate": {
            "sample": "Q5 AND pass_capacity AND cost_R.notna()",
            "cost_bit": cost_bit,
            "rate_bit": rate_bit,
            "pass": gate_pass,
            "rate_per_month": round(rate, 4),
            "n_pass_capacity": n_pass,
            "n_months_participation": n_months_participation,
            "n_months_footprint": n_months_footprint,
            "n_months_calendar": n_months_calendar,
            "rate_per_calendar_month": round(rate_calendar, 4),
            "calendar_note": ("n_months_calendar = calendar months spanning the "
                              "footprint (inclusive); rate_per_calendar_month "
                              "is report-only (PLAN §1 comparability), never a "
                              "gate input."),
            "cost_stats": cost_stats,
        },
        "kill": {
            "kill_1": kill_1,
            "kill_2": kill_2,
            "mean_cost_R_q5cap": mean_q5cap,
            "rate_per_month": round(rate, 4),
            "thresholds": {"kill_1_sigma": cfg.kill_1_sigma,
                           "kill_2_per_month": cfg.kill_2_per_month},
        },
        "verdict": verdict,
        "economy_q5cap": econ,
        "ladder": {"bp_x_sigma_pct": table, "fixed_thresholds": fixed},
        "sigma20_q5_tiers": sigma_tiers,
        "loss_breakdown": loss,
        "capacity": participation_report,
    }


# ---------------------------------------------------------------------------
# Full F1 compute (reads frozen inputs; returns report + frames)
# ---------------------------------------------------------------------------
def compute_auction_cost(cfg: AuctionCostConfig | None = None, *,
                         limit_names: int = 0, limit_days: int = 0) -> dict:
    """Full F1 compute -> ``{"report", "events", "q5_capacity"}``.

    Reads only frozen inputs (dividend lake, xsec panel, 1m shares lake,
    ``configs/events.yaml``).  ``limit_names``/``limit_days`` are the dev-smoke
    limiter (≤ small subsets); the canonical run passes 0/0.

    The ``report`` payload is stable modulo run metadata
    (``run_id/git_sha/generated_utc``); ``events`` is the deduplicated masked
    train/val footprint with all auction/cost/capacity columns,
    ``q5_capacity`` is the Q5∧pass_capacity∧cost-valid gate/econ sample.
    """
    cfg = cfg or AuctionCostConfig()
    root = PROJECT_ROOT

    ev_cfg = EventsConfig.from_yaml(root / cfg.events_config)
    _e0_report, events, tv = compute_events(ev_cfg)  # frozen lake/panel read

    ev = dedup_events(tv, cfg.n_quintiles)
    if limit_names or limit_days:
        ev = _limit_footprint(ev, limit_names, limit_days)

    panel = load_panel(root / cfg.panel)
    ev = attach_prices(ev, panel)                       # pre = close @ d_lb
    ev, _gaps = attach_halves(ev, root / cfg.shares_candles_root,
                              window_days=cfg.roll_window_days,
                              min_valid=cfg.roll_min_valid)
    ev = attach_auctions(ev, root / cfg.shares_candles_root, cfg)
    ev = attach_cost_fields(ev, cfg.commission_pct_side)
    ev = apply_capacity(ev, cfg)

    rep = f1_gate_and_report(ev, cfg)

    q5cap = ev[(ev["q"] == float(cfg.n_quintiles - 1))
               & ev["pass_capacity"].astype(bool)
               & ev["cost_R"].notna()].copy()
    q5 = ev[ev["q"] == float(cfg.n_quintiles - 1)]

    report: dict = {
        "ledger_version": LEDGER_VERSION,
        "configs": cfg.model_dump(),
        "footprint": {
            "n_raw_events": int(len(events)),
            "n_trainval_masked": int(len(tv)),
            "n_dedup": int(len(ev)),
            "n_dedup_q5": int(len(q5)),
            "tv_seg_counts": {},
        },
        "audit_bits": audit_bits_f1(events, tv,
                                    ev_cfg.yield_min, ev_cfg.yield_max),
        "cost": {
            "scheme": ("per-event E1-identical: cost_frac = 2*0.05% + "
                       "2*Roll-PIT h_frac; cost_R = cost_frac/sigma20"),
            "commission_pct_side": cfg.commission_pct_side,
            "roll_window_days": cfg.roll_window_days,
            "roll_min_valid": cfg.roll_min_valid,
            "n_h_na": int(ev["h_na"].astype(bool).sum()),
        },
    }
    report.update({k: v for k, v in rep.items()})
    report["footprint"]["tv_seg_counts"] = report["audit_bits"]["tv_seg_counts"]

    return {"report": report, "events": ev, "q5_capacity": q5cap}
