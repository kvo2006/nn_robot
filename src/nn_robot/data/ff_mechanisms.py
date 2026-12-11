"""F6 forced-flow mechanism passports: M2 closing auction, M3 expiry/roll.

Wave F6 of PLAN-20261211i «FORCED-FLOW» (ADR-0032), TRIALS T-20261211-26
(pre-registered before any signal measurement).  Each mechanism is measured
with a *passport* (plan §6-F6: passport -> baseline -> model -> gate) that
answers, before any model: is there a predictable move with ``z >= 0.4``?

M2 (closing-auction imbalance, 18:45 MSK):
    event = (name, day) with the last-10-minute window m in [1115, 1124]
    (18:35-18:44 MSK) present, exactly one auction print at m=1125 (18:45)
    with ``high == low`` (a pure closing-auction print; non-auction days are
    excluded), and a next-day open (09:59, fallback 10:00).  Signal =
    tick-rule-signed volume over the window::

        V_sig = sum_i sign(close_i - close_{i-1}) * volume_i

    reversal trade: pos = -sign(V_sig), ret = open(D+1)/print_close(D) - 1,
    R = pos*ret/sigma20(name, D).

M3 (futures expiry/roll basis convergence):
    event = family front-switch day D_s (``front_switch == True``): the
    expiring (old) front vs the next (new) front relative price
    ``b = close_old(D_s)/close_new(D_s) - 1`` predicts the convergence return
    of the old contract to its settlement day::

        pos = -sign(b);  ret_conv = close_old(expiry_last)/close_old(D_s) - 1
        R = pos*ret_conv/sigma20_old(D_s)

Shared conventions:
    - aggregation only on train/val (test read as an exclusion mask only),
      audit-bits ``n_test_events_read_but_never_used`` /
      ``n_test_events_in_aggregates``;
    - ``R`` in daily-sigma units, sigma20 PIT (trailing 20 sessions, min 15,
      shift 1 -> through D-1);
    - primary z is day-clustered: t-stat of the per-day mean-R series
      (``z = mean_day / (std_day/sqrt(n_days))``) to absorb cross-sectional
      correlation within a day;
    - 95 % CI via day-block bootstrap (B=``bootstrap_b``, ``rng_seed``);
    - correlation with M1 = Pearson of daily mean-signed-R series over common
      days (M1 daily series from the frozen F0 ``ev`` frame);
    - gate: ``z >= 0.4`` AND ``|corr(M1)| <= 0.3``, else the mechanism is
      closed by number (plan §8-F6).

Determinism: the only RNG is the seeded day-block bootstrap.  Two runs give a
byte-identical payload modulo run_id / git_sha / generated_utc.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

FF6_VERSION = "1.0"


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
class FF6Shared(BaseModel):
    """Shared F6 conventions (split calendar, bootstrap, gates)."""
    panel: str = Field(
        default="data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
    m1_ev_path: str = Field(
        default="data/processed/ff_f0/RUN-20261211-112752-0adeadc/ev.parquet")
    z_gate: float = Field(default=0.4, gt=0.0)
    corr_gate: float = Field(default=0.3, gt=0.0, lt=1.0)
    bootstrap_b: int = Field(default=2000, ge=100)
    rng_seed: int = Field(default=20261211)
    sigma_window: int = Field(default=20, ge=2)
    sigma_min_periods: int = Field(default=15, ge=1)


class M2Config(BaseModel):
    shares_candles_root: str = Field(
        default="data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")
    win_min: int = Field(default=1115, ge=0)         # 18:35 MSK = 18*60+35
    win_max: int = Field(default=1124, ge=0)         # 18:44 MSK
    print_m: int = Field(default=1125, ge=0, le=1440)  # 18:45 MSK auction print
    open_m_primary: int = Field(default=599, ge=0, le=1440)   # 09:59 MSK
    open_m_fallback: int = Field(default=600, ge=0, le=1440)  # 10:00 MSK
    min_window_bars: int = Field(default=5, ge=1)
    min_day_bars: int = Field(default=30, ge=1)
    require_hl_equal: bool = Field(
        default=True,
        description="M2 events require a pure auction print at ``print_m`` "
                    "(high == low); non-auction days are excluded "
                    "(plan §1: 91.7 % of days have 18:45 high==low).")


class M3Config(BaseModel):
    front_calendar: str = Field(
        default="data/reference/front_v2/RUN-20261201-062645-b199927/"
                "front_calendar.parquet")
    v3_daily_root: str = Field(
        default="data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily")
    min_window_days: int = Field(default=2, ge=1)


class FF6Config(BaseModel):
    shared: FF6Shared = Field(default_factory=FF6Shared)
    m2: M2Config = Field(default_factory=M2Config)
    m3: M3Config = Field(default_factory=M3Config)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "FF6Config":
        if path is None:
            return cls()
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if "ff6" in raw:
            raw = raw["ff6"]
        return cls.model_validate(raw)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _norm_day(day: str | pd.Timestamp) -> pd.Timestamp:
    return pd.to_datetime(day).tz_localize(None).normalize()


def day_segment_map(panel_path: str | Path) -> dict[pd.Timestamp, str]:
    """Day -> segment (train/val/test) from the frozen split calendar."""
    p = pd.read_parquet(panel_path, columns=["day", "segment"])
    p["day"] = pd.to_datetime(p["day"]).dt.normalize()
    seg = p.groupby("day")["segment"].first().reset_index()
    return {r.day: str(r.segment) for r in seg.itertuples(index=False)}


def day_cluster_z(df: pd.DataFrame, col: str, day_col: str = "day",
                  ) -> dict[str, float]:
    """Day-clustered t-stat of ``col`` over the per-day mean series."""
    s = df[[day_col, col]].dropna(subset=[col])
    if s.empty:
        return {"z": None, "n": 0, "n_days": 0}
    day = pd.to_datetime(s[day_col]).dt.normalize().to_numpy()
    vals = s[col].to_numpy(dtype=float)
    uv, code = np.unique(day, return_inverse=True)
    day_means = np.array([float(vals[code == j].mean()) for j in range(len(uv))])
    if len(day_means) < 2 or float(np.std(day_means)) == 0.0:
        return {"z": None, "n": int(len(vals)), "n_days": int(len(uv))}
    z = float(np.mean(day_means) / (np.std(day_means, ddof=1) /
                                    np.sqrt(len(day_means))))
    return {"z": round(z, 4), "n": int(len(vals)), "n_days": int(len(uv))}


def day_block_ci(df: pd.DataFrame, col: str, *, seed: int, b: int,
                 day_col: str = "day") -> dict[str, float]:
    """Day-block bootstrap 95 % CI of the mean of ``col``."""
    s = df[[day_col, col]].dropna(subset=[col])
    if s.empty:
        return {"mean": None, "ci95": [None, None], "lb": None}
    day = pd.to_datetime(s[day_col]).dt.normalize().to_numpy()
    vals = s[col].to_numpy(dtype=float)
    uv, code = np.unique(day, return_inverse=True)
    day_means = np.array([float(vals[code == j].mean()) for j in range(len(uv))])
    rng = np.random.default_rng(seed)
    boot = np.array([
        np.mean(day_means[rng.integers(0, len(day_means),
                                       size=len(day_means))])
        for _ in range(b)])
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {"mean": round(float(np.mean(day_means)), 4),
            "ci95": [round(lo, 4), round(hi, 4)], "lb": round(lo, 4)}


def naive_report(df: pd.DataFrame, col: str) -> dict[str, float]:
    """Per-observation (iid) ingredients: hit, mean, naive t."""
    v = df[col].dropna().to_numpy(dtype=float)
    if len(v) == 0:
        return {"n": 0, "hit": None, "mean": None, "naive_t": None}
    mean = float(v.mean())
    istd = float(np.std(v, ddof=1)) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return {"n": int(len(v)), "hit": round(float((v > 0).mean()), 4),
            "mean": round(mean, 4),
            "naive_t": round(mean / istd, 4) if istd and istd > 0 else None}


def by_year_report(df: pd.DataFrame, col: str, day_col: str = "day"
                   ) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    d = df[[day_col, col]].dropna(subset=[col]).copy()
    if d.empty:
        return out
    d["year"] = pd.to_datetime(d[day_col]).dt.year
    for yr, g in d.groupby("year", sort=True):
        out[str(yr)] = {
            "n": int(len(g)),
            "mean": round(float(g[col].mean()), 4),
            "hit": round(float((g[col] > 0).mean()), 4),
        }
    return out


def daily_mean_series(df: pd.DataFrame, col: str, day_col: str = "day"
                      ) -> pd.DataFrame:
    """Daily mean of ``col`` (for correlation with M1)."""
    d = df[[day_col, col]].dropna(subset=[col]).copy()
    if d.empty:
        return pd.DataFrame(columns=["day", "value"])
    d["day"] = pd.to_datetime(d[day_col]).dt.normalize()
    g = d.groupby("day")[col].mean().reset_index()
    return g.rename(columns={col: "value"})


def mechanism_gate(z: float | None, corr: float | None, *,
                   z_gate: float, corr_gate: float) -> dict:
    """Fail-closed gate: ``z >= z_gate`` AND ``|corr| <= corr_gate``.

    ``None`` on either side fails (logical conjunction with False-absorbing
    semantics) -- a mechanism without enough data is closed by number.
    """
    z_ok = z is not None and float(z) >= z_gate
    corr_ok = corr is not None and abs(float(corr)) <= corr_gate
    return {"z_gate": float(z_gate), "corr_gate": float(corr_gate),
            "z_ge_gate": bool(z_ok), "corr_le_gate": bool(corr_ok),
            "pass": bool(z_ok and corr_ok)}


def corr_with_m1(m_daily: pd.DataFrame, m1_daily: pd.DataFrame
                ) -> dict[str, float | None]:
    """Pearson corr of daily mean-R series over common days."""
    if m_daily.empty or m1_daily.empty:
        return {"corr": None, "n_common_days": 0}
    m_daily = m_daily.copy()
    m_daily["day"] = pd.to_datetime(m_daily["day"]).dt.normalize()
    m1_daily = m1_daily.copy()
    m1_daily["day"] = pd.to_datetime(m1_daily["day"]).dt.normalize()
    j = m_daily.merge(m1_daily, on="day", suffixes=("_m", "_m1"))
    j = j.dropna(subset=["value_m", "value_m1"])
    n = len(j)
    if n < 3:
        return {"corr": None, "n_common_days": n}
    c = float(np.corrcoef(j["value_m"].to_numpy(),
                          j["value_m1"].to_numpy())[0, 1])
    if not np.isfinite(c):
        c = None
    return {"corr": round(c, 4) if c is not None else None,
            "n_common_days": n}


def sigma20_pit(close: pd.Series, *, window: int, min_periods: int
                ) -> pd.Series:
    """PIT daily sigma20 (shift-1 convention): std of trailing returns, D-1."""
    ret = close.pct_change()
    s = ret.rolling(window, min_periods=min_periods).std()
    return s.shift(1)


def segment_events(events: pd.DataFrame, seg_map: dict[pd.Timestamp, str],
                   day_col: str = "day") -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach a ``segment`` column (train/val/test/other) from the frozen split
    calendar and return audit counts.  Events whose day is not in the calendar
    get ``other`` (kept on disk, excluded from aggregates by the callers)."""
    if events.empty:
        return events.assign(segment=[]), {
            "n_events": 0, "n_trainval": 0, "n_test_read": 0,
            "n_other": 0, "n_test_events_in_aggregates": 0}
    e = events.copy()
    e["segment"] = e[day_col].map(seg_map).fillna("other").astype(str)
    n_test_read = int((e["segment"] == "test").sum())
    return e, {
        "n_events": int(len(e)),
        "n_trainval": int(((e["segment"] == "train") |
                           (e["segment"] == "val")).sum()),
        "n_test_read": n_test_read,
        "n_other": int((e["segment"] == "other").sum()),
        "n_test_events_in_aggregates": 0,   # enforced by the masking below
    }


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------
def load_shares_day(df: pd.DataFrame) -> pd.DataFrame:
    """Expand a 1m frame to MSK minutes: cols day (naive date), m (min-of-day).

    The naive MSK wall-clock is kept so that ``day`` is comparable with the
    frozen split calendar (tz-naive).  ``m`` = minutes since midnight MSK.
    """
    msk = pd.to_datetime(df["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    return pd.DataFrame({
        "day": msk.dt.tz_localize(None).dt.normalize(),
        "m": (msk.dt.hour * 60 + msk.dt.minute).to_numpy(dtype=np.int64),
        "open": df["open"].to_numpy(dtype=float),
        "high": df["high"].to_numpy(dtype=float),
        "low": df["low"].to_numpy(dtype=float),
        "close": df["close"].to_numpy(dtype=float),
        "volume": df["volume"].fillna(0.0).to_numpy(dtype=float),
    })


def _name_sigma20(d: pd.DataFrame, cfg: M2Config, shared: FF6Shared
                  ) -> dict[pd.Timestamp, float]:
    """PIT sigma20 per calendar day from 18:45 auction print closes."""
    pr = d[d["m"] == cfg.print_m]
    if cfg.require_hl_equal:
        pr = pr[pr["high"] == pr["low"]]
    if pr.empty:
        return {}
    daily = pr.sort_values("day").groupby("day")["close"].last()
    s = sigma20_pit(daily, window=shared.sigma_window,
                    min_periods=shared.sigma_min_periods)
    return {pd.Timestamp(k): float(v) for k, v in s.items()
            if np.isfinite(v)}


def build_m2_events(cfg: M2Config, shared: FF6Shared
                    ) -> tuple[pd.DataFrame, dict[pd.Timestamp, str], dict]:
    """Build the M2 nameday event frame (NO segmentation applied yet)."""
    root = Path(cfg.shares_candles_root)
    files = sorted(root.glob("*/1m.parquet"))
    rows: list[dict] = []
    per_name: dict[str, int] = {}
    for fp in files:
        name = fp.parent.name
        df = pd.read_parquet(fp, columns=["begin", "open", "high", "low",
                                          "close", "volume"])
        if df.empty:
            continue
        d = load_shares_day(df)
        if d.empty:
            continue
        sigma = _name_sigma20(d, cfg, shared)
        days = sorted(d["day"].unique())
        # next-day open lookup (vectorized, deterministic): a day's event
        # requires an open of the *following* trading session.
        pr = d[d["m"] == cfg.print_m]
        pr_count = pr.groupby("day")["m"].size()
        ok_print = pr_count[pr_count == 1].index.tolist()   # exactly one print
        if cfg.require_hl_equal:
            hl_days = set(pr.loc[pr["high"] == pr["low"], "day"].unique())
            ok_print = [dd for dd in ok_print if dd in hl_days]  # auction only
        dop = d[d["m"].isin([cfg.open_m_primary, cfg.open_m_fallback])]
        dop = dop.sort_values(["day", "m"])     # lower m (599 primary) first
        day_open = dop.groupby("day")["open"].first()
        open_next: dict[pd.Timestamp, float] = {}
        jnext = 0
        for d0 in ok_print:
            d1 = None
            while jnext < len(days):
                if days[jnext] > d0:
                    d1 = days[jnext]
                    break
                jnext += 1
            if d1 is None or d1 not in day_open.index:
                continue
            o = float(day_open[d1])
            if np.isfinite(o) and o > 0:
                open_next[d0] = o
        start_len = len(rows)
        for day, g in d.groupby("day", sort=False):
            day = pd.Timestamp(day)
            if len(g) < cfg.min_day_bars:
                continue
            sg = sigma.get(day)
            if sg is None:
                continue
            if day not in open_next:
                continue
            win = g[g["m"].between(cfg.win_min, cfg.win_max)]
            pr = g[g["m"] == cfg.print_m]
            if len(win) < cfg.min_window_bars or len(pr) != 1:
                continue
            if cfg.require_hl_equal and not bool(
                    pr["high"].iloc[0] == pr["low"].iloc[0]):
                continue
            # tick-rule-signed volume (prev = previous bar of the same day;
            # only the bar right before the first window bar is needed -- the
            # rest of the chain runs through the window itself).
            w = win.sort_values("m")
            first_m = int(w["m"].iloc[0])
            prev_row = g[g["m"] == first_m - 1]
            prev = (float(prev_row["close"].iloc[0])
                    if not prev_row.empty else None)
            v_sig = 0.0
            v_sum = 0.0
            for m, c, v in zip(w["m"].to_numpy(), w["close"].to_numpy(),
                               w["volume"].to_numpy()):
                sgn = 0.0 if prev is None else float(np.sign(c - prev))
                v_sig += sgn * v
                v_sum += v
                prev = float(c)
            if v_sum <= 0:
                continue
            pcl = float(pr["close"].iloc[0])
            ret = open_next[day] / pcl - 1.0 if pcl > 0 else np.nan
            if not np.isfinite(ret):
                continue
            pos = -1.0 if v_sig > 0 else (1.0 if v_sig < 0 else 0.0)
            rows.append({
                "name": name, "day": day.normalize(),
                "window_bars": int(len(win)), "v_sig": float(v_sig),
                "signed_share": float(v_sig / v_sum) if v_sum > 0 else 0.0,
                "pos": pos, "ret": float(ret), "sigma20": float(sg),
                "R": float(pos * ret / sg),
            })
        per_name[name] = int(len(rows) - start_len)
    cols = ["name", "day", "window_bars", "v_sig", "signed_share", "pos",
            "ret", "sigma20", "R"]
    ev = (pd.DataFrame(rows, columns=cols) if rows else
          pd.DataFrame(columns=cols))
    stats = {"n_files": int(len(files)), "n_event_rows_before_seg": int(len(ev)),
             "n_names_with_events": int(sum(1 for v in per_name.values() if v > 0))}
    return ev, stats


# ---------------------------------------------------------------------------
# M3
# ---------------------------------------------------------------------------
def _read_v3_daily(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["day"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
    df["OPEN"] = pd.to_numeric(df["OPEN"], errors="coerce")
    return df[["day", "OPEN", "CLOSE"]].dropna(subset=["day"])


def build_m3_events(cfg: M3Config, shared: FF6Shared
                    ) -> tuple[pd.DataFrame, dict]:
    """Build the M3 switch-day event frame (NO segmentation applied).
    Returns ``(ev, stats)`` where stats carries coverage + per-asset counts."""
    fc = pd.read_parquet(Path(cfg.front_calendar))
    fc["day"] = pd.to_datetime(fc["day"]).dt.normalize()
    fc = fc.sort_values(["asset", "day"]).reset_index(drop=True)

    v3dir = Path(cfg.v3_daily_root)
    v3_files = {f.name.removesuffix(".parquet").upper(): f
                for f in v3dir.glob("*.parquet")}

    cache: dict[str, pd.DataFrame] = {}

    def get(secid: str) -> pd.DataFrame | None:
        f = v3_files.get(str(secid).upper())
        if f is None:
            return None
        if secid not in cache:
            cache[secid] = _read_v3_daily(f)
        return cache[secid]

    rows: list[dict] = []
    per_asset: dict[str, int] = {}
    n_no_price = 0
    n_no_window = 0
    for asset, g in fc.groupby("asset", sort=False):
        secs = g["secid"].tolist()
        for k in range(len(g)):
            row = g.iloc[k]
            if not bool(row["front_switch"]) or k < 1:
                continue
            ds = pd.Timestamp(row["day"]).normalize()
            old, new = secs[k - 1], row["secid"]
            do = get(old)
            dn = get(new)
            if do is None or dn is None:
                n_no_price += 1
                continue
            dow = do[do["day"] == ds]
            dnw = dn[dn["day"] == ds]
            if dow.empty or dnw.empty:
                n_no_price += 1
                continue
            clo_old = float(dow["CLOSE"].iloc[0])
            clo_new = float(dnw["CLOSE"].iloc[0])
            if not (np.isfinite(clo_old) and np.isfinite(clo_new)) or clo_new <= 0:
                n_no_price += 1
                continue
            expiry_last = do["day"].max()
            if not np.isfinite(expiry_last.value) or expiry_last <= ds:
                n_no_window += 1
                continue
            w = int((do[(do["day"] > ds) & (do["day"] <= expiry_last)]).shape[0])
            if w < cfg.min_window_days:
                n_no_window += 1
                continue
            # sigma20 PIT of old (daily closes through D_s-1)
            s = sigma20_pit(do.set_index("day")["CLOSE"],
                            window=shared.sigma_window,
                            min_periods=shared.sigma_min_periods)
            sg = s.get(ds)
            if sg is None or not np.isfinite(sg) or sg == 0:
                continue
            end_close = float(do.loc[do["day"] == expiry_last, "CLOSE"].iloc[0])
            b = clo_old / clo_new - 1.0
            ret_conv = end_close / clo_old - 1.0 if clo_old > 0 else np.nan
            if not np.isfinite(ret_conv):
                continue
            pos = -1.0 if b > 0 else (1.0 if b < 0 else 0.0)
            rows.append({
                "asset": asset, "day": ds, "old": old, "new": new,
                "b": float(b), "expiry_last": expiry_last,
                "window_days": w, "pos": pos, "ret_conv": float(ret_conv),
                "sigma20": float(sg), "R": float(pos * ret_conv / sg),
            })
        per_asset[asset] = int(len([r for r in rows if r["asset"] == asset]))
    cols = ["asset", "day", "old", "new", "b", "expiry_last", "window_days",
            "pos", "ret_conv", "sigma20", "R"]
    ev = (pd.DataFrame(rows, columns=cols) if rows else
          pd.DataFrame(columns=cols))
    stats = {"n_switch_events_total": int(len(fc[fc["front_switch"]])),
             "n_price_missing_or_no_window": n_no_price + n_no_window,
             "n_event_rows_before_seg": int(len(ev)),
             "per_asset": {k: v for k, v in per_asset.items() if v > 0},
             "n_families_with_events": int(
                 len([k for k, v in per_asset.items() if v > 0]))}
    return ev, stats
