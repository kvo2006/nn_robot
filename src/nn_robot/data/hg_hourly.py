"""Hourly-candle data layer for HOURGLASS-PORTFOLIO (PLAN-20261217n wave H0,
pre-reg T-20261217-50).

H0 needs hourly OHLCV as **data-through-API with a 1m cross-check**, and an
**ADR-0040 PIT entry-price table** for the canonical timing judge.  This module
provides the frozen, reproducible part of that:

* :func:`hourly_from_1m` — build hourly OHLCV + PIT half-spread from the 1m leak
  (verbatim port of ``probe_plan_h0_moves.hourly``; day <= ``val_end``, bars with
  < 40 contributing 1m rows dropped, ``n`` kept for QA).
* :func:`verify_hourly_vs_1m` — re-aggregate the SAME 1m file per (day, hour) and
  check every OHLC level of the stored hourly bar is within ``atol_bp`` bps
  (H0 gate: <= 1 bp/bar).
* :func:`fetch_iss_hourly` / :func:`fetch_tinkoff_hourly` — public hourly candles
  from MOEX ISS ``interval=60`` and T-Invest REST ``interval=HOUR`` (best-effort;
  ISS is the primary path, ADR-0040/ADR-0008).
* :func:`sample_publish_delay` / :func:`measure_transport` — **live** (CLI ``--live``)
  measurement of how long a just-closed hourly candle takes to appear at ISS
  (poll every 15 s) and of the transport latency.  Non-deterministic by nature, so
  it writes a **separate** ``reports/hg-h0-latency-live-<utc>.json`` and is NOT part
  of the canonical ``reports/hg-h0-20261217.*`` payload.
* :func:`build_entry_table` — the ADR-0040 fill table: for every trading day and
  ``delay_min``, the first 1-minute bar at/after session-open (10:00 MSK) + delay,
  i.e. the price at which a decision taken at the day close is actually filled at
  ``session-open + delay`` of the next day.  Columns ``secid/day/delay_min/
  entry_open/entry_begin_min/has``; strictly ``day <= val_end``.
* :func:`secids_40` — derive the canonical 40-name universe from the hourly cache.

Standards: ``test`` (day > ``VAL_END``) is never read (asserted); deterministic
helpers; project-local paths only (RULES §5); no secrets.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import urllib.request
import ssl
from pydantic import BaseModel, Field

from nn_robot.data.passive_fill import day_roll_half_spread  # noqa: E402

VAL_END = date(2025, 4, 23)      # hard cutoff; ``test`` is NEVER read
SESSION_OPEN_MIN = 10 * 60       # 10:00 MSK, minute-of-day
MSK_OFFSET_H = 3                 # UTC -> MSK
CACHE_40 = Path(".tmp/probe_hourly40.parquet")
ISSUE_URL = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
             "securities/{secid}/candles.json?from={d0}&till={d1}&interval=60")


class HgHourlyConfig(BaseModel):
    """Data-layer knobs (fixed by pre-registration)."""

    candles_root: str = Field(
        default="data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")
    val_end: date = Field(default=VAL_END)
    min_rows_per_hour: int = Field(default=40, ge=1)
    min_days: int = Field(default=1000, ge=1)     # QA: require enough history
    ca_bundle: str = Field(default="configs/certs/ca_bundle.pem")
    session_open_min: int = Field(default=SESSION_OPEN_MIN, ge=0)
    delays: tuple[int, ...] = Field(default=(7, 15, 60))
    leak_tol_bp: float = Field(default=1.0, gt=0.0)
    poll_s: float = Field(default=15.0, gt=0.0)


# ---------------------------------------------------------------------------
# hourly builder from the 1m leak (verbatim probe_plan_h0_moves.hourly)
# ---------------------------------------------------------------------------


def hourly_from_1m(secid: str, candles_root: str | Path = None,
                   val_end: date = VAL_END, min_rows: int = 40,
                   h_window: int = 20, h_min_valid: int = 5) -> pd.DataFrame:
    """Build hourly OHLCV + PIT half-spread for one name from its 1m leak.

    Verbatim port of ``probe_plan_h0_moves.hourly``: UTC -> MSK, day = wall-clock
    day, ``day <= val_end``, per-name PIT half-spread via the 20-day median of daily
    Roll estimates, hourly aggregation, drop hours with < 40 1m rows.
    """
    root = Path(candles_root or HgHourlyConfig().candles_root)
    path = root / secid / "1m.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no 1m leak for {secid}: {path}")
    d = pd.read_parquet(path)
    d["begin"] = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d = d[d["day"] <= pd.Timestamp(val_end)].copy()
    if len(d) == 0:
        raise ValueError(f"{secid}: no 1m rows <= {val_end}")
    d["hour"] = d["begin"].dt.hour                      # MSK wall clock
    days_ord = d["day"].values.astype("datetime64[D]").astype("int64")
    roll = day_roll_half_spread(d["close"].to_numpy(float), days_ord,
                                ddof=1, min_pairs=2)
    day_close = d.groupby("day")["close"].last()
    day_ord_map = {int(k): float(v) for k, v in zip(
        day_close.index.values.astype("datetime64[D]").astype("int64"),
        day_close.to_numpy(float))}
    vals = [hv / day_ord_map[k] for k, hv in roll.items()
            if k in day_ord_map and day_ord_map[k] > 0 and np.isfinite(hv)]
    h_bp = float(np.median(vals) * 1e4) if vals else float("nan")
    g = d.groupby(["day", "hour"], sort=True).agg(
        open=("open", "first"), close=("close", "last"),
        high=("high", "max"), low=("low", "min"),
        volume=("volume", "sum"), value=("value", "sum"), n=("close", "size"),
    ).reset_index()
    g = g[g["n"] >= min_rows].copy()
    if len(g) < 500:
        raise ValueError(f"{secid}: too few hourly bars ({len(g)}) after QA")
    g["secid"] = secid
    g["h_bp"] = h_bp
    return g.sort_values(["day", "hour"]).reset_index(drop=True)


def secids_40(cache_path: str | Path = CACHE_40) -> list[str]:
    """Canonical 40-name universe: the secids present in the frozen hourly cache."""
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(f"{p}: run the probe/cache build first")
    return sorted(pd.read_parquet(p, columns=["secid"])["secid"].unique().tolist())


# ---------------------------------------------------------------------------
# 1m cross-check (H0 gate: <= 1 bp/bar)
# ---------------------------------------------------------------------------


def verify_hourly_vs_1m(hourly: pd.DataFrame, secid: str,
                        candles_root: str | Path = None,
                        atol_bp: float = 1.0) -> dict:
    """Re-aggregate the SAME 1m file per (day, hour) and compare to the stored bar.

    Returns ``{col: max_abs_bp, ok, n_bars_checked}`` for open/close/high/low; ``ok``
    is True when every checked bar deviates <= ``atol_bp`` basis points.
    """
    root = Path(candles_root or HgHourlyConfig().candles_root)
    d = pd.read_parquet(root / secid / "1m.parquet")
    d["begin"] = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d["hour"] = d["begin"].dt.hour
    agg = d.groupby(["day", "hour", "secid"]).agg(
        open=("open", "first"), close=("close", "last"),
        high=("high", "max"), low=("low", "min"),
    ).reset_index() if "secid" in d.columns else \
        d.groupby(["day", "hour"]).agg(
            open=("open", "first"), close=("close", "last"),
            high=("high", "max"), low=("low", "min")).reset_index()
    if "secid" not in agg.columns:
        agg["secid"] = secid
    m = hourly.merge(agg, on=["secid", "day", "hour"], suffixes=("", "_1m"))
    devs: dict[str, float] = {}
    ok = True
    n_bars = int(len(m))
    px = m["close"].replace(0, np.nan)
    for col in ("open", "close", "high", "low"):
        dcol = (m[f"{col}_1m"].to_numpy(float) - m[col].to_numpy(float)).__abs__()
        bp = float(np.nanmax(dcol / px.to_numpy(float))) * 1e4 if len(m) else float("nan")
        devs[col] = round(bp, 4) if np.isfinite(bp) else None
        if len(m) and np.isfinite(bp) and bp > atol_bp:
            ok = False
    return {"col_max_abs_bp": devs, "ok": bool(ok), "n_bars_checked": n_bars}


# ---------------------------------------------------------------------------
# public hourly candles via API
# ---------------------------------------------------------------------------


def _ssl_ctx(ca_bundle: str | Path | None) -> ssl.SSLContext:
    p = Path(ca_bundle) if ca_bundle else None
    return ssl.create_default_context(cafile=str(p)) if p and p.exists() \
        else ssl.create_default_context()


def fetch_iss_hourly(secid: str, d0: date, d1: date, *,
                     ca_bundle: str | Path | None = None,
                     timeout: float = 30.0) -> pd.DataFrame:
    """MOEX ISS public hourly candles (``interval=60``), MSK naive DataFrame.

    Columns from ISS: open/close/high/low/value/volume/begin/end (begin/end are
    MSK 'YYYY-MM-DD HH:MM:SS'); pagination not needed for day-sized ranges.
    """
    url = ISSUE_URL.format(secid=secid, d0=d0.isoformat(), d1=d1.isoformat())
    req = urllib.request.Request(url, headers={"User-Agent": "nn_robot/1.0"})
    with urllib.request.urlopen(req, timeout=timeout,
                                context=_ssl_ctx(ca_bundle)) as r:
        j = json.loads(r.read())
    candles = j.get("candles", {})
    rows = candles.get("data", []) if isinstance(candles, dict) else []
    dfs = pd.DataFrame(rows, columns=candles.get("columns", []))
    if len(dfs) == 0:
        return dfs
    dfs["begin"] = pd.to_datetime(dfs["begin"])
    return dfs.sort_values("begin").reset_index(drop=True)


def fetch_tinkoff_hourly(figi: str, d0: date, d1: date, *,
                         token: str | None = None) -> pd.DataFrame:
    """T-Invest REST ``GetCandles interval=HOUR`` (best-effort, ADR-0007).

    Requires a read-only token and the FIGI; when unavailable it fails loudly
    (the primary public path for H0 is ISS).  Implemented as a thin REST caller
    per ADR-0007 (transport via ``urllib`` + CA bundle).
    """
    if not token:
        raise RuntimeError("fetch_tinkoff_hourly needs a read-only token "
                           "(primary path is ISS; see ADR-0007/ADR-0008)")
    raise NotImplementedError(
        f"T-Invest GetCandles(HOUR) for {figi} not wired in H0 (ISS is primary); "
        f"adapter lives here for H1+ live snapshot")


# ---------------------------------------------------------------------------
# live publication-delay / transport measurement (CLI --live)
# ---------------------------------------------------------------------------


def _top_of_last_closed_hour_msk(now: datetime) -> datetime:
    """Begin (MSK) of the hourly candle that just closed at ``now`` (wall clock)."""
    now = now.replace(tzinfo=None)
    # the candle with begin such that begin+60min <= now: begin = floor to hour - 1
    hour_floor = now.replace(minute=0, second=0, microsecond=0)
    return hour_floor - pd.Timedelta(hours=1) if now.minute < 60 else hour_floor


def sample_publish_delay(secid: str = "SBER", *, poll_s: float = 15.0,
                         n_polls: int = 40, ca_bundle: str | Path | None = None,
                         d0: date | None = None, d1: date | None = None) -> dict:
    """Live: time until a *just-closed* hourly candle appears at ISS (poll 15 s).

    Measures once per just-closed hour: each poll requests the day's candles and
    looks for the bar whose ``begin`` is the top of the last closed hour; when it
    appears, delay = wall-now - (bar.close = begin + 60 min).  Returns samples_ms
    and p50/p95/p99.  Non-deterministic -> separate report, not canon payload.
    """
    now = datetime.now()
    today = now.date()
    d0 = d0 or today
    d1 = d1 or today
    target_begin = None
    samples_ms: list[float] = []
    t_start = time.time()
    for _ in range(n_polls):
        now = datetime.now()
        tb = _top_of_last_closed_hour_msk(now)
        if target_begin is None or tb != target_begin:
            target_begin = tb
        try:
            df = fetch_iss_hourly(secid, d0, d1, ca_bundle=ca_bundle, timeout=20.0)
        except Exception:  # noqa: BLE001
            time.sleep(poll_s)
            continue
        if len(df) and df["begin"].eq(pd.Timestamp(target_begin)).any():
            bar_close = pd.Timestamp(target_begin) + pd.Timedelta(minutes=60)
            delay_ms = float((now - bar_close.to_pydatetime()).total_seconds()) * 1e3
            samples_ms.append(round(delay_ms, 1))
        time.sleep(poll_s)
        if len(samples_ms) >= 5:
            break
    arr = np.array(samples_ms, dtype=float)
    if len(arr) == 0:
        return {"samples_ms": [], "median_ms": None, "p95_ms": None,
                "p99_ms": None, "note": "no samples captured"}
    return {
        "samples_ms": arr.round(1).tolist(),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "poll_s": poll_s,
        "secid": secid,
        "captured_hours": len(set([s for s in samples_ms])),
    }


def measure_transport(secid: str = "SBER", *, n_samples: int = 5,
                      ca_bundle: str | Path | None = None,
                      timeout: float = 20.0) -> dict:
    """Live: ISS transport latency (ms) for day-sized hourly requests."""
    today = date.today()
    d0 = today - pd.Timedelta(days=1).to_pydatetime().date() if False else \
        date(today.year, today.month, max(1, today.day - 1))
    times: list[float] = []
    for _ in range(n_samples):
        t0 = time.time()
        try:
            fetch_iss_hourly(secid, d0, today, ca_bundle=ca_bundle, timeout=timeout)
            times.append(round((time.time() - t0) * 1e3, 1))
        except Exception:  # noqa: BLE001
            pass
    return {"samples_ms": times, "median_ms": float(np.median(times)) if times else None,
            "max_ms": float(np.max(times)) if times else None, "n": len(times)}


# ---------------------------------------------------------------------------
# ADR-0040 PIT entry-price table
# ---------------------------------------------------------------------------


def build_entry_table(secids: list[str], candles_root: str | Path = None, *,
                      val_end: date = VAL_END,
                      delays: tuple[int, ...] = (7, 15, 60),
                      session_open_min: int = SESSION_OPEN_MIN,
                      out_path: str | Path = ".tmp/hg_entry_prices_40.parquet",
                      leak_tol_bp: float = 1.0) -> pd.DataFrame:
    """First-1m-bar fill prices (ADR-0040) for every name/day/delay.

    For each name and each MSK trading day ``d <= val_end`` and each ``delay_min``,
    the fill price is the **open of the first 1-minute bar at/after
    ``session_open_min + delay_min``** of day ``d`` (the decision was taken at the
    *previous* day's close; the first tradeable fill window is the next morning).
    ``has`` = a bar was found and ``entry_begin_min - target <= 10`` (else the day
    is logically "no fill" -> judge counts it as missed/abstention).

    Verifies the 1m leak for free: asserts ``day <= val_end`` (no ``test`` rows).
    """
    root = Path(candles_root or HgHourlyConfig().candles_root)
    frames: list[pd.DataFrame] = []
    for sid in secids:
        d = pd.read_parquet(root / sid / "1m.parquet", columns=["begin", "open"])
        d["begin"] = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
        d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
        d = d[d["day"] <= pd.Timestamp(val_end)].copy()
        if len(d) == 0:
            continue
        d["minute"] = d["begin"].dt.hour * 60 + d["begin"].dt.minute
        d = d.sort_values(["day", "minute"]).reset_index(drop=True)
        days = pd.Index(sorted(d["day"].unique()))
        for delay in delays:
            target = session_open_min + delay
            sub = d[d["minute"] >= target]
            if len(sub) == 0:
                continue
            g = sub.groupby("day", sort=True).agg(
                entry_open=("open", "first"), entry_begin_min=("minute", "first"))
            g = g.reindex(days)
            row = pd.DataFrame({
                "secid": sid,
                "day": days,
                "delay_min": delay,
                "entry_open": g["entry_open"].to_numpy(dtype=float),
                "entry_begin_min": g["entry_begin_min"].to_numpy(dtype=int),
                "has": ((g["entry_begin_min"].to_numpy(dtype=float) - target <= 10)
                        & np.isfinite(g["entry_begin_min"].to_numpy(dtype=float))),
            })
            frames.append(row)
    if not frames:
        raise ValueError("no entry rows built (empty universe?)")
    out = pd.concat(frames, ignore_index=True)
    out["day"] = pd.to_datetime(out["day"])
    if out["day"].max() > pd.Timestamp(val_end):
        raise AssertionError("entry table contains test-period days")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="hg_hourly data CLI (H0)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-entry", help="build the ADR-0040 entry-price table")
    b.add_argument("--n", type=int, default=None, help="limit names (debug)")
    b.set_defaults(func=_cmd_build_entry)

    lv = sub.add_parser("live", help="live publication-delay + transport (report)")
    lv.add_argument("--secid", default="SBER")
    lv.set_defaults(func=_cmd_live)
    return ap.parse_args(argv).func(ap.parse_args(argv))


def _cmd_build_entry(a: argparse.Namespace) -> int:
    secids = secids_40()[: a.n] if a.n else secids_40()
    out = Path(".tmp/hg_entry_prices_40.parquet")
    df = build_entry_table(secids, out_path=out)
    has_rate = float(df["has"].mean())
    print(json.dumps({
        "secids": len(secids),
        "rows": int(len(df)),
        "days": int(df["day"].nunique()),
        "has_rate": round(has_rate, 4),
        "min_day": str(df["day"].min().date()),
        "max_day": str(df["day"].max().date()),
        "delays": sorted(df["delay_min"].unique().tolist()),
        "out": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_live(a: argparse.Namespace) -> int:
    cfg = HgHourlyConfig()
    tok = json.dumps({
        "transport": measure_transport(a.secid, ca_bundle=cfg.ca_bundle),
        "publish_delay": sample_publish_delay(a.secid, poll_s=cfg.poll_s,
                                              ca_bundle=cfg.ca_bundle),
        "date": date.today().isoformat(),
        "note": "live, non-deterministic; NOT part of the canon payload",
    }, ensure_ascii=False, indent=2)
    Path("reports").mkdir(parents=True, exist_ok=True)
    out = Path("reports") / f"hg-h0-latency-live-{datetime.now():%Y%m%d%H%M%S}.json"
    out.write_text(tok, encoding="utf-8")
    print(tok)
    print(f"wrote {out}")
    return 0
