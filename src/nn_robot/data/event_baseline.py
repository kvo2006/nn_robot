"""E1 event baseline (PLAN-20261210h, wave E1): baseline + costs + short-availability + DD.

Purpose
-------
Fix the event-contour economics *before* spending GPU on E2:

  * **baseline** -- recompute the canonical train/val frame (784 events) from the
    frozen dividend lake + xsec panel via :func:`events.compute_events` and assert
    all ``R`` / ``hit`` within +/-0.02 of the committed canonical 0.362 / 0.607
    (plan gate E1; the mismatch branch is "разбор/повтор", 2 failures -> ADR-0031);
  * **costs in R** -- commission 0.05%/сторона (tariff "Трейдер", exchange
    included) + Roll half-spread (PIT from the frozen 1m shares lake, window of
    the previous ``roll_window_days`` *trading days* of the name, strictly before
    the ex-date -- the SAME estimators already verified in ``passive_fill``:
    ``day_roll_half_spread`` per day + ``pit_h_per_bar`` PIT median); НДФЛ 13% is
    reported SEPARATELY ([fg]e) and never folded into R;
  * **short-availability** -- T-Invest ``Shares`` (read-only) TQBR/SMAL
    ``shortEnabledFlag`` snapshot persisted as-of; coverage of the 784 events by
    shortable tickers (event ``secid`` == T-Invest ticker per the dividend-ingest
    convention), plus a tradable-subset net baseline + monthly DD;
  * **monthly DD** -- monthly net returns at 0.4% risk per trade, p5 month vs
    the -3% monthly stop.

Guarantees (mirror E0 / F0-ledger):

  * ``test`` rows are never aggregated -- the seg mask is applied inside
    ``events.compute_events`` before any statistic; the audit bit is carried.
  * frozen inputs are read-only; the shares 1m lake is read-only.
  * deterministic: no RNG; per-name 1m reads in file order; the PIT window uses
    an *ordered* unique-day collapse -> two runs give a byte-identical payload
    modulo run_id / git_sha / generated_utc.
  * the short-availability snapshot is persisted once (with an as-of sidecar);
    a live fetch happens only when the snapshot is absent (or ``--refresh-shares``);
    no token is ever logged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.events import EventsConfig, compute_events
from nn_robot.data.passive_fill import day_roll_half_spread, pit_h_per_bar
from nn_robot.data.transport import PROJECT_ROOT

DEFAULT_EVENT_BASELINE_YAML = "configs/event_baseline.yaml"
EVENT_BASELINE_VERSION = "ev-e1-1"

# canonical baseline (committed reports/verify-events-LPNET-20261210.json / E0)
CANON_R = 0.362
CANON_HIT = 0.607

# T-Invest tariff "Трейдер" for shares: 0.05 %/сторона (exchange included).
COMMISSION_PCT_SIDE = 0.0005
COMMISSION_ROUND_TRIP_PCT = 2 * COMMISSION_PCT_SIDE

MSK_UTC_OFFSET = pd.Timedelta(hours=3)  # Russia UTC+3, no DST since 2014-10-26


def bar_days_msk(begin: pd.Series | np.ndarray) -> np.ndarray:
    """MSK calendar-day (days since epoch) per 1m bar, vectorized.

    Bars are stored as UTC tz-aware timestamps; the Moscow calendar day is the
    UTC wall-clock + 3h midnight.  Russia has no DST over the lake span
    (2019-2026), so the fixed +3h offset is exact.  Returns int64 day numbers
    (``datetime64[D]`` since epoch), the same convention ``day_roll_half_spread``
    and ``pit_h_per_bar`` expect.
    """
    s = (pd.to_datetime(begin) + MSK_UTC_OFFSET).dt.normalize()
    return s.values.astype("datetime64[D]").astype("int64")


def read_pit_h_by_day(shares_root: Path, secid: str, *,
                      window_days: int, min_valid: int) -> dict[int, float] | None:
    """Per-{MSK-day} PIT Roll half-spread (price units) for a secid.

    Reuses the **verified** ``passive_fill`` estimators verbatim:
    ``day_roll_half_spread`` (per-day Roll), then ``pit_h_per_bar`` which for a
    bar on day D returns the median of per-day Roll over the previous
    ``window_days`` *trading days of the same name* (strictly before D).  Because
    the PIT value is constant for all bars of one day, the map is collapsed to
    ``{day_ordinal: h}`` via the first occurrence of each unique day.

    Returns ``None`` when the 1m file is missing/unreadable (caller records the
    name as a cost-coverage gap); an *empty* dict when the file exists but no
    day has ``min_valid`` prior days (caller flags the name via ``h_na``).
    """
    p = Path(shares_root) / secid / "1m.parquet"
    if not p.exists():
        return None
    try:
        import pyarrow.parquet as pq

        t = pq.read_table(p, columns=["begin", "close"])
    except Exception:  # noqa: BLE001 - a name's missing/broken lake is a cost gap
        return None
    begin = pd.to_datetime(t.column("begin").to_pandas())
    close = t.column("close").to_pandas().to_numpy(dtype=float)
    days = bar_days_msk(begin)
    roll = day_roll_half_spread(close, days, ddof=1, min_pairs=2)
    h_bar = pit_h_per_bar(days, roll, window=window_days, min_valid=min_valid)
    _uniq, first_idx = np.unique(days, return_index=True)
    out = {int(days[i]): float(h_bar[i]) for i in first_idx
           if np.isfinite(h_bar[i])}
    return out


def day_ordinals(d_ex: pd.Series) -> np.ndarray:
    """``d_ex`` (MSK calendar dates) -> the same int64 day ordinals as
    :func:`bar_days_msk` (days since epoch)."""
    return pd.to_datetime(d_ex).values.astype("datetime64[D]").astype("int64")


# ---------------------------------------------------------------------------
# Baseline / costs
# ---------------------------------------------------------------------------
def attach_prices(tv: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Attach ``pre`` = close at ``d_lb`` (price anchor for the h fraction)."""
    panel = panel.copy()
    panel["day"] = pd.to_datetime(panel["day"]).astype("datetime64[ns]")
    pc = panel.set_index(["secid", "day"]).sort_index()
    pre: list[float] = []
    for r in tv.itertuples(index=False):
        try:
            pre.append(float(pc.loc[(str(r.secid), pd.Timestamp(r.d_lb)), "close"]))
        except KeyError:
            pre.append(np.nan)
    out = tv.copy()
    out["pre"] = pre
    return out


def attach_halves(tv: pd.DataFrame, shares_root: Path, *,
                  window_days: int, min_valid: int) -> tuple[pd.DataFrame, list[str]]:
    """Attach PIT half-spread fraction ``h_frac`` and NaN flag ``h_na``.

    Per unique secid: per-day Roll + PIT median over the previous ``window_days``
    trading days (``read_pit_h_by_day``), looked up at the event's ``d_ex`` day
    ordinal.  ``h_frac = h / pre``.  Names whose 1m file is missing/unreadable or
    whose PIT window is below ``min_valid`` are flagged via ``h_na`` and returned
    in ``gaps``.
    """
    out = tv.copy()
    ords = day_ordinals(out["d_ex"])
    out["d_ex_ord"] = ords
    out["h_frac"] = np.nan
    gaps: list[str] = []
    for sid, g in out.groupby("secid", sort=False):
        h_by_day = read_pit_h_by_day(shares_root, sid, window_days=window_days,
                                     min_valid=min_valid)
        if h_by_day is None:
            gaps.append(sid)
            continue
        h = np.asarray([h_by_day.get(int(o), np.nan)
                        for o in g["d_ex_ord"].to_numpy()], dtype=float)
        pre = g["pre"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.loc[g.index, "h_frac"] = h / pre
    out["h_na"] = out["h_frac"].isna().astype(bool)
    return out.drop(columns=["d_ex_ord"]), gaps


def attach_costs(tv: pd.DataFrame, *, commission_pct_side: float
                 ) -> pd.DataFrame:
    """Cost-in-R fields (gross columns ``R`` / ``ret`` / ``sigma`` must exist).

    * ``cost_frac`` = 2*commission + 2*h_frac (round trip; NaN when h_na)
    * ``cost_R``   = cost_frac / sigma        (same R units as ``R = -ret/sigma``)
    * ``net_R``    = R - cost_R               (NaN when cost_R is NaN)
    * ``net_hit``  = (ret + cost_frac < 0)    (== net_R > 0, by algebra)
    """
    out = tv.copy()
    out["cost_frac"] = 2 * commission_pct_side + 2 * out["h_frac"]
    out["cost_R"] = out["cost_frac"] / out["sigma"]
    out["net_R"] = out["R"] - out["cost_R"]
    out["net_hit"] = (out["ret"] + out["cost_frac"]) < 0
    out["net_hit"] = out["net_hit"].where(out["cost_frac"].notna())
    return out


def _monthly_return_pct(net_r: pd.Series, months: pd.Series, *,
                        risk_fraction: float) -> pd.DataFrame:
    """Monthly portfolio return, % of equity: 0.4% risk per trade x sum(net_R)."""
    g = pd.DataFrame({"net_R": net_r, "month": months}).dropna(subset=["net_R"])
    m = g.groupby("month")["net_R"].agg(["count", "sum"])
    m["ret_pct"] = risk_fraction * 100.0 * m["sum"]
    return m.reset_index()


def dd_stats(monthly: pd.DataFrame) -> dict[str, float]:
    """Descriptive DD stats on a monthly return series (net-level)."""
    r = monthly["ret_pct"]
    return {
        "n_months": int(len(r)),
        "n_events": int(monthly["count"].sum()),
        "mean_pct": round(float(r.mean()), 3),
        "p5_pct": round(float(r.quantile(0.05)), 3),
        "worst_pct": round(float(r.min()), 3),
        "std_pct": round(float(r.std(ddof=1)), 3),
    }


def baseline_vs_canonical(computed: dict[str, float], *,
                          canon_R: float, canon_hit: float,
                          tol_R: float, tol_hit: float) -> dict:
    """Baseline gate vs the committed canonical (tolerance assert)."""
    within = {
        "R": abs(computed["R"] - canon_R) <= tol_R,
        "hit": abs(computed["hit"] - canon_hit) <= tol_hit,
    }
    return {
        "canonical": {"R": canon_R, "hit": canon_hit},
        "tolerance": {"R": tol_R, "hit": tol_hit},
        "computed": computed,
        "within_tolerance": within,
        "pass": bool(within["R"] and within["hit"]),
        "note": ("E1 baseline = re-computed canonical train/val frame "
                 "(events.compute_events) -> must equal committed 0.362/0.607 "
                 "within +/-0.02. Mismatch -> разбор/повтор; 2 failures -> "
                 "ADR-0031 (данные)."),
    }


# ---------------------------------------------------------------------------
# Short availability (T-Invest Shares snapshot)
# ---------------------------------------------------------------------------
SHARES_COLS = ["ticker", "classCode", "shortEnabledFlag", "apiTradeAvailableFlag",
               "forQualInvestorFlag", "requiredTests_n"]


def fetch_shares_from_client(client) -> pd.DataFrame:
    """T-Invest ``Shares`` (read-only) restricted to MOEX TQBR/SMAL boards.

    Mirrors ``probe_short_universe.py`` / ``dividends.load_shares_moex``
    (deduplication: TQBR takes priority over SMAL for a ticker); carries the
    short-availability fields the F1 probe uses.
    """
    resp = client._request("POST", "InstrumentsService/Shares",
                           body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
    df = pd.DataFrame((resp or {}).get("instruments", []))
    if df.empty:
        raise RuntimeError("InstrumentsService/Shares returned no instruments")
    df = df[df["classCode"].isin({"TQBR", "SMAL"})].copy()
    df["requiredTests_n"] = df["requiredTests"].map(
        lambda v: len(v) if isinstance(v, list) else 0)
    for c in ("shortEnabledFlag", "apiTradeAvailableFlag", "forQualInvestorFlag"):
        if c not in df.columns:
            df[c] = False
    df = df.dropna(subset=["ticker"]).copy()
    df["_cc_priority"] = df["classCode"].map({"TQBR": 0, "SMAL": 1}).fillna(2)
    df = df.sort_values("_cc_priority").drop_duplicates("ticker", keep="first")
    return df[SHARES_COLS].reset_index(drop=True)


def short_availability(tv: pd.DataFrame, shares: pd.DataFrame) -> dict:
    """Coverage of the event universe by shortable tickers.

    Event ``secid`` == T-Invest ticker for the TQBR/SMAL boards (dividend-ingest
    convention).  ``is_shortable`` = ``shortEnabledFlag`` AND
    ``apiTradeAvailableFlag``; ``nonqual`` additionally requires
    ``forQualInvestorFlag == False`` and no mandatory test gates (the
    qualification the owner has (passed T-Invest tests) implies eligible).
    """
    sh = shares.copy()
    sh["is_shortable"] = sh["shortEnabledFlag"].astype(bool) & \
        sh["apiTradeAvailableFlag"].astype(bool)
    shortable = set(sh.loc[sh["is_shortable"], "ticker"])
    nonqual = set(sh.loc[(sh["is_shortable"])
                         & (~sh["forQualInvestorFlag"].astype(bool))
                         & (sh["requiredTests_n"] == 0), "ticker"])
    ev_secids = sorted(set(tv["secid"].astype(str)))
    n_int = len(set(ev_secids) & shortable)
    n_nonqual = len(set(ev_secids) & nonqual)
    n_unmatched = len(set(ev_secids) - set(sh["ticker"].astype(str)))
    on_shortable = tv["secid"].astype(str).isin(shortable)
    return {
        "n_shortable_tqbr_smal": int(sh["is_shortable"].sum()),
        "n_shortable_nonqual": int(((sh["is_shortable"])
                                    & (~sh["forQualInvestorFlag"].astype(bool))
                                    & (sh["requiredTests_n"] == 0)).sum()),
        "n_unique_secids_events": len(ev_secids),
        "n_matched_secids": len(set(ev_secids) & set(sh["ticker"].astype(str))),
        "n_unmatched_secids": n_unmatched,
        "n_shortable_covered_secids": n_int,
        "n_shortable_nonqual_covered_secids": n_nonqual,
        "pct_events_on_shortable": round(float(on_shortable.mean()), 4),
        "n_events_on_shortable": int(on_shortable.sum()),
        "n_events_total": int(len(tv)),
        "mask": on_shortable.to_numpy(),
        "note": ("event secid == T-Invest TQBR/SMAL ticker (dividend-ingest "
                 "convention). 'shortable' = shortEnabledFlag & "
                 "apiTradeAvailableFlag; 'nonqual' additionally "
                 "forQualInvestorFlag==False and no required tests."),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
class EventBaselineConfig(BaseModel):
    """E1 config (``configs/event_baseline.yaml``, section ``event_baseline``).

    Paths are project-root relative (RULES §5).
    """

    events_config: str = "configs/events.yaml"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    shares_candles_root: str = \
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
    shares_snapshot: str = \
        "data/processed/events_baseline/shares_tqbr_smal.snapshot.parquet"

    commission_pct_side: float = Field(default=COMMISSION_PCT_SIDE, gt=0.0, lt=0.01)
    roll_window_days: int = Field(default=20, ge=2, le=252)
    roll_min_valid: int = Field(default=5, ge=1, le=60)
    risk_fraction: float = Field(default=0.004, gt=0.0, lt=0.1)
    ndfl_rate: float = Field(default=0.13, ge=0.0, lt=1.0)

    baseline_canon_R: float = CANON_R
    baseline_canon_hit: float = CANON_HIT
    baseline_tol_R: float = Field(default=0.02, gt=0.0)
    baseline_tol_hit: float = Field(default=0.02, gt=0.0)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "EventBaselineConfig":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_EVENT_BASELINE_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "event_baseline" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'event_baseline' key")
        return cls.model_validate(raw["event_baseline"])


def _resolve_shares_snapshot(cfg: EventBaselineConfig, *,
                             shares: pd.DataFrame | None,
                             shares_as_of: str | None,
                             fetch_shares: Callable[[], pd.DataFrame] | None
                             ) -> dict:
    """Load (persisted) or fetch+persist the T-Invest shares snapshot.

    Determinism contract: once persisted, ``compute_baseline`` reads the parquet
    (with its as-of sidecar) and never re-fetches.  A live fetch happens only
    when the snapshot is absent (or an explicit fetcher/``shares`` is injected).
    """
    import hashlib
    import json

    root = PROJECT_ROOT
    path = root / cfg.shares_snapshot
    sidecar = path.with_suffix(".json")
    if shares is not None:
        frame = shares
        as_of = shares_as_of or "injected"
    elif path.exists() and fetch_shares is None:
        frame = pd.read_parquet(path)
        as_of = shares_as_of or "persisted"
        if sidecar.exists():
            try:
                as_of = json.loads(sidecar.read_text(encoding="utf-8")).get(
                    "as_of_utc") or as_of
            except (ValueError, OSError):  # noqa: BLE001 - sidecar is best-effort
                as_of = "persisted"
    else:
        fetcher = fetch_shares or (lambda: fetch_shares_from_client(_default_client()))
        frame = fetcher()
        as_of = shares_as_of or pd.Timestamp.now(tz="UTC").isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        sidecar.write_text(
            json.dumps({"as_of_utc": as_of, "rows": int(len(frame)),
                        "cols": list(frame.columns)}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() \
        else hashlib.sha256(frame.to_parquet(index=False)).hexdigest()
    return {"frame": frame, "as_of_utc": as_of, "sha256": sha}


def _default_client():
    from nn_robot.data.tinkoff_rest import TinkoffRestClient

    return TinkoffRestClient()


def _r_hit(df: pd.DataFrame, col: str = "R", hit_col: str = "ret") -> dict:
    """R / hit summary. ``hit`` defaults to the gross ``ret<0`` rate; pass
    ``hit_col=\"net_hit\"`` (a boolean column) for cost-adjusted series."""

    def _rate(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return float("nan")
        if s.dtype == bool:
            return float(s.mean())
        # object columns of Python/numpy bools (e.g. .where(notna) output)
        if all(isinstance(v, (bool, np.bool_)) for v in s):
            return float(s.astype(float).mean())
        return float((s < 0).mean())

    return {
        "R": round(float(df[col].mean()), 3),
        "hit": round(_rate(df[hit_col]), 3),
        "R_train": round(float(df.loc[df["seg"] == "train", col].mean()), 3),
        "R_val": round(float(df.loc[df["seg"] == "val", col].mean()), 3),
        "hit_train": round(_rate(df.loc[df["seg"] == "train", hit_col]), 3),
        "hit_val": round(_rate(df.loc[df["seg"] == "val", hit_col]), 3),
    }


def compute_baseline(cfg: EventBaselineConfig | None = None, *,
                     shares: pd.DataFrame | None = None,
                     shares_as_of: str | None = None,
                     fetch_shares: Callable[[], pd.DataFrame] | None = None,
                     ) -> dict:
    """Full E1 compute -> report dict.

    ``shares`` / ``shares_as_of`` / ``fetch_shares`` may be injected (tests /
    A1 repro); by default the persisted snapshot is used, and only when absent a
    one-time live T-Invest fetch happens.
    """
    cfg = cfg or EventBaselineConfig()
    root = PROJECT_ROOT

    # 1. canonical train/val frame (E0 pipeline; mask applied before aggregation)
    ev_cfg = EventsConfig.from_yaml(root / cfg.events_config)
    e0_report, _events, tv = compute_events(ev_cfg)
    tv = tv.copy()

    # 2. baseline assertion vs committed canonical
    a = e0_report["all"]
    baseline = baseline_vs_canonical(
        {"R": a["R"], "hit": a["hit"],
         "R_train": a["R_train"], "hit_train": a["hit_train"],
         "R_val": a["R_val"], "hit_val": a["hit_val"]},
        canon_R=cfg.baseline_canon_R, canon_hit=cfg.baseline_canon_hit,
        tol_R=cfg.baseline_tol_R, tol_hit=cfg.baseline_tol_hit)

    # 3. prices + costs
    panel = pd.read_parquet(root / cfg.panel)
    tvc = attach_prices(tv, panel)
    tvc, gaps = attach_halves(
        tvc, root / cfg.shares_candles_root,
        window_days=cfg.roll_window_days, min_valid=cfg.roll_min_valid)
    tvc = attach_costs(tvc, commission_pct_side=cfg.commission_pct_side)

    costed = tvc[tvc["cost_frac"].notna()].copy()
    n_costed = int(len(costed))
    n_h_na = int(tvc["h_na"].sum())
    h_cov = round(float(n_costed / len(tv) if len(tv) else 0.0), 4)

    two_h = 2.0 * tvc["h_frac"]
    # Q5 = target segment for E2 (top-yield quintile, q == max)
    q5_all = tv[tv["q"] == float(tv["q"].max())].copy()
    q5_costed = costed[costed["q"] == float(tv["q"].max())].copy()
    q5_block = {
        "threshold_q": float(tv["q"].max()),
        "n_all": int(len(q5_all)),
        "n_costed": int(len(q5_costed)),
        "gross_all": _r_hit(q5_all),
        "net_costed": _r_hit(q5_costed, col="net_R", hit_col="net_hit"),
        "yield_pct_mean": round(float(q5_costed["dyield"].mean()) * 100, 2),
        "note": ("Q5 (high-yield quintile) is the E2 target segment; "
                 "here its gross and net (costed) economics are measured "
                 "so the model lift is expressed against a costed baseline."),
    }
    costs = {
        "method": ("2*commission + 2*Roll-PIT half-spread (1m shares lake, "
                   f"PIT window of previous {cfg.roll_window_days} trading days "
                   f"of the name, min_valid {cfg.roll_min_valid})"),
        "commission_pct_side": cfg.commission_pct_side,
        "commission_round_trip_pct": round(2 * cfg.commission_pct_side, 5),
        "spread_round_trip_bp": {
            "mean": round(float(two_h.mean() * 1e4), 2),
            "median": round(float(two_h.median() * 1e4), 2),
            "p95": round(float(two_h.quantile(0.95) * 1e4), 2),
        },
        "cost_frac_mean": round(float(tvc["cost_frac"].mean()), 6),
        "cost_R": {
            "mean": round(float(costed["cost_R"].mean()), 4),
            "median": round(float(costed["cost_R"].median()), 4),
            "p95": round(float(costed["cost_R"].quantile(0.95)), 4),
        },
        "n_costed": n_costed,
        "n_h_na": n_h_na,
        "h_coverage": h_cov,
        "gaps": sorted(set(gaps)),
        "gross_all": _r_hit(tv),
        "gross_costed": _r_hit(costed),
        "net_costed": _r_hit(costed, col="net_R", hit_col="net_hit"),
        "net_hit_costed": {
            "hit": round(float(costed["net_hit"].astype(float).mean()), 3),
            "hit_train": round(float(costed.loc[costed["seg"] == "train",
                                                "net_hit"].astype(float).mean()), 3),
            "hit_val": round(float(costed.loc[costed["seg"] == "val",
                                              "net_hit"].astype(float).mean()), 3),
        },
        "q5": q5_block,
        "ndfl": {
            "rate": cfg.ndfl_rate,
            "note": ("НДФЛ 13 % reported SEPARATELY (never folded into R); "
                     "a per-trade after-tax R would be net_R*(1-0.13) only on "
                     "the aggregate financial result -- not on a per-trade R."),
        },
    }

    # 4. short availability
    snap = _resolve_shares_snapshot(cfg, shares=shares, shares_as_of=shares_as_of,
                                    fetch_shares=fetch_shares)
    sa = short_availability(tv, snap["frame"])
    sa_mask = sa.pop("mask")  # ndarray aligned to tv (RangeIndex 0..n-1)
    short_s = pd.Series(sa_mask, index=tv.index)
    short_avail = {
        "as_of_utc": snap["as_of_utc"],
        "snapshot_path": cfg.shares_snapshot,
        "snapshot_sha256": snap["sha256"],
        **sa,
    }
    trad_sel = short_s.loc[costed.index].astype(bool)
    tradable = costed[trad_sel].copy()
    short_avail["tradable_costed"] = {
        "n_events": int(len(tradable)),
        "gross": _r_hit(tradable),
        "net": _r_hit(tradable, col="net_R", hit_col="net_hit"),
        "net_hit": round(float(tradable["net_hit"].astype(float).mean()), 3),
    }

    # 5. monthly DD (0.4% risk per event; one position per (secid, d_ex))
    months = pd.to_datetime(tvc["d_ex"]).dt.to_period("M")

    def _dd_by(net_r: pd.Series, m: pd.Series) -> dict:
        return dd_stats(_monthly_return_pct(net_r, m, risk_fraction=cfg.risk_fraction))

    net_m = _monthly_return_pct(costed["net_R"], months.loc[costed.index],
                                risk_fraction=cfg.risk_fraction)
    trad_m = _monthly_return_pct(tradable["net_R"],
                                 months.loc[costed.index][trad_sel],
                                 risk_fraction=cfg.risk_fraction)
    # by-seg (train / val) -- same 0.4 %/event convention, on each segment's months
    net_train_m = _monthly_return_pct(
        costed.loc[costed["seg"] == "train", "net_R"],
        months.loc[costed.index][costed["seg"] == "train"],
        risk_fraction=cfg.risk_fraction)
    net_val_m = _monthly_return_pct(
        costed.loc[costed["seg"] == "val", "net_R"],
        months.loc[costed.index][costed["seg"] == "val"],
        risk_fraction=cfg.risk_fraction)
    # Q5 slice
    q5_m = _monthly_return_pct(
        costed.loc[costed["q"] == float(tv["q"].max()), "net_R"],
        months.loc[costed.index][costed["q"] == float(tv["q"].max())],
        risk_fraction=cfg.risk_fraction)
    # co-clearing / lake-dup rows => ONE trade per (secid, d_ex) (E0 note)
    costed_dd = costed.drop_duplicates(["secid", "d_ex"])
    dd_dedup_m = _monthly_return_pct(
        costed_dd["net_R"],
        pd.to_datetime(costed_dd["d_ex"]).dt.to_period("M"),
        risk_fraction=cfg.risk_fraction)

    dd = {
        "risk_fraction": cfg.risk_fraction,
        "monthly_stop_target_pct": -3.0,
        "gross_all": dd_stats(_monthly_return_pct(
            tvc["R"], months, risk_fraction=cfg.risk_fraction)),
        "net_costed": dd_stats(net_m),
        "net_costed_train": dd_stats(net_train_m),
        "net_costed_val": dd_stats(net_val_m),
        "net_costed_q5": dd_stats(q5_m),
        "net_costed_dedup_one_trade_per_exdate": dd_stats(dd_dedup_m),
        "net_tradable_costed": dd_stats(trad_m),
        "p5_meets_stop": bool(dd_stats(net_m)["p5_pct"] >= -3.0),
        "p5_meets_stop_q5": bool(dd_stats(q5_m)["p5_pct"] >= -3.0),
        "note": ("monthly return = 0.4 % risk x sum(net_R) over the month's "
                 "events (per-trade 0.4 %); p5 = 5th pct of monthly net returns; "
                 "'dedup' counts co-clearing (secid,d_ex) duplicates as one "
                 "position (E0 note: E1 sums yields for one trade)."),
    }

    # 6. throughput
    n_months = dd["net_costed"]["n_months"]
    throughput = {
        "n_events": int(len(tv)),
        "n_costed": n_costed,
        "n_months": n_months,
        "events_per_month": round(n_costed / n_months, 2) if n_months else None,
        "shortable_events_per_month": round(
            short_avail["n_events_on_shortable"] / n_months, 2) if n_months else None,
    }

    audit = {
        "n_test_events_read_but_never_used":
            e0_report["audit_bits"]["n_test_events_read_but_never_used"],
        "test_events_in_report_aggregates":
            e0_report["audit_bits"]["test_events_in_report_aggregates"],
    }

    verdict_ok = bool(baseline["pass"] and n_costed > 0
                      and short_avail["as_of_utc"] and n_months >= 12)

    return {
        "ledger_version": EVENT_BASELINE_VERSION,
        "n_trainval": int(len(tv)),
        "tv_seg_counts": {k: int(v) for k, v in
                          tv["seg"].value_counts().items()},
        "baseline": baseline,
        "costs": costs,
        "short_availability": short_avail,
        "dd": dd,
        "throughput": throughput,
        "audit_bits": audit,
        "verdict": "PASS" if verdict_ok else "FAIL",
    }


__all__ = [
    "EVENT_BASELINE_VERSION", "CANON_R", "CANON_HIT",
    "COMMISSION_PCT_SIDE", "COMMISSION_ROUND_TRIP_PCT",
    "EventBaselineConfig", "bar_days_msk", "day_ordinals",
    "read_pit_h_by_day", "attach_prices", "attach_halves", "attach_costs",
    "baseline_vs_canonical", "fetch_shares_from_client", "short_availability",
    "compute_baseline", "_monthly_return_pct", "dd_stats",
]
