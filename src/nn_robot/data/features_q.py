"""I1 block -- Q_* : 1m intraday structure/sequence features (ADR-0024).

A complementary 1m feature block to the existing M_* (``features_v3.py``).
M_* covers realized/bipower variance, signed-volume imbalance, vwap/location,
amihud, last-hour volume share, open-range break, jump frequency and time-to-
first move. **Q_*** adds what M_* does *not*: the shape and sequence structure
of the day-window -- return autocorrelation, skew/kurtosis, volatility-of-
volatility, RV distribution across the window, normalized intraday drift,
max run/drawdown of the cumulative log-path, volume concentration, up-volume
share, bar body/wick geometry and first/last hour returns.

PIT: bars with ``begin`` in ``[day 00:00 UTC, day + decision_utc_time)``
(strictly before the decision), exactly like M_*/G4. Every feature is computed
from the day-D window only (no future, no cross-day lookahead). Deterministic
(no RNG, no network, no GPU); same inputs -> byte-identical frame.

The block is keyed on the F4 grid (one row per unique ``(contract_id, day)``,
12 940 rows; ``side`` dropped -- the W1 lift-harness merges 1:1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

Q_FEATURES: list[str] = [
    # return structure
    "q_ret_autocorr_1",          # lag-1 Pearson autocorrelation of 1m log-ret
    "q_ret_skew",                # skewness of 1m log-returns
    "q_ret_kurtosis",            # excess kurtosis of 1m log-returns
    "q_vol_of_vol",              # sd of rolling-30-bar RV (vol clustering)
    "q_rv_first30_share",        # RV fraction in the first 30 finite returns
    "q_rv_last30_share",         # RV fraction in the last 30 finite returns
    "q_drift_z",                 # sum(ret)/sqrt(sum(ret^2)) -- trend signal/noise
    # cumulative path
    "q_max_run_up",              # max cumulative log-return above session start
    "q_max_run_dn",              # min cumulative log-return below session start
    "q_max_drawdown",            # max drawdown of the cumulative log-path
    # volume shape
    "q_vol_hhi",                 # Herfindahl concentration of bar volume
    "q_vol_first30_share",       # volume fraction of the first 30 bars
    "q_up_vol_share",            # up-bar volume / (up+down bar volume)
    # bar geometry
    "q_body_frac_med",           # median |close-open|/(high-low) over ranged bars
    "q_wick_top_share",          # mean (high-max(o,c))/(high-low) (upper wick)
    # session phases
    "q_first_hour_ret",          # close@first-hour-mark / close@first bar - 1
    "q_last_hour_ret",           # close@last / close@(decision-1h) - 1
]

# Per-(contract, day) intermediate raw frame (not the final key-aligned table).
Q_DAY_COLUMNS: list[str] = ["day", "n_bars", *Q_FEATURES]

_DAY_NS = 24 * 60 * 60 * 10**9


def _decision_ns(hhmm: str) -> int:
    parts = hhmm.split(":")
    if len(parts) != 2:
        raise ValueError(f"decision_utc_time out of range: {hhmm!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"decision_utc_time out of range: {hhmm!r}")
    return (hour * 60 + minute) * 60 * 10**9


class QConfig(BaseModel):
    """Q_* block config (``configs/features_q.yaml`` -> ``features_q`` section).

    Numeric knobs only in the pure module; paths are read by the CLI.
    """

    feature_set: str = "F4"
    version: str = "Q/v1"
    block: str = "Q"
    # bars with begin at/beyond the decision instant are NOT in the PIT window
    decision_utc_time: str = "16:05"
    # fewer bars (begin < decision) => "thin" day -> NaN row (never dropped)
    min_bars_for_features: int = Field(default=30, ge=2)
    # rolling-window size for RV chunks / bar-count slices (first/last N)
    window_bars: int = Field(default=30, ge=2)
    # "hour" length for first/last hour returns (minutes before decision)
    hour_minutes: int = Field(default=60, ge=1)
    # stride for the rolling-RV chunks used by q_vol_of_vol
    stride: int = Field(default=5, ge=1)
    # input paths (used by scripts/build_q_features.py only)
    grid: str = "data/processed/features_v4/F4/v1/f4.parquet"
    candles_roots: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v4"
    m_out_root: str = "data/processed/features_v4/M"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "QConfig":
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_Q_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "features_q" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'features_q' key")
        return cls.model_validate(raw["features_q"])


DEFAULT_FEATURES_Q_YAML = (
    Path(__file__).resolve().parents[3] / "configs" / "features_q.yaml")


def q_features_from_window(
    open_b: Sequence[float],
    high_b: Sequence[float],
    low_b: Sequence[float],
    close_b: Sequence[float],
    volume_b: Sequence[float],
    begin_off_ns: Sequence[int],
    cfg: QConfig | None = None,
) -> dict[str, float]:
    """The 17 raw Q metrics of one day's 1m window (pure; see module doc).

    ``begin_off_ns`` : per-bar offset from the day's UTC midnight (ns); used for
    the session-phase returns. Arrays are aligned and begin-sorted; bar 0 = the
    day's first bar. A day with fewer than ``min_bars_for_features`` bars yields
    all-NaN (the caller raises the thin-day flag). No I/O, no RNG.
    """
    cfg = cfg if cfg is not None else QConfig()
    nan = float("nan")
    out = {c: nan for c in Q_FEATURES}
    o = np.asarray(open_b, dtype=float)
    h = np.asarray(high_b, dtype=float)
    l = np.asarray(low_b, dtype=float)
    c = np.asarray(close_b, dtype=float)
    v = np.asarray(volume_b, dtype=float)
    boff = np.asarray(begin_off_ns, dtype=np.int64)
    n = len(c)
    if n < int(cfg.min_bars_for_features) or len(h) != n or len(l) != n \
            or len(o) != n or len(v) != n or len(boff) != n:
        return out

    # ---- log returns on bars 1..n-1 ----------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.where(c > 0.0, np.log(np.where(c > 0.0, c, np.nan)), np.nan)
    r = np.diff(logc)
    rf = np.isfinite(r)
    rr = r[rf]
    nf = int(len(rr))
    if nf < 3:
        return out

    # ---- return structure ----------------------------------------------------
    if nf >= 4:
        a = rr[:-1]
        b = rr[1:]
        sda = float(np.std(a))
        sdb = float(np.std(b))
        if sda > 0.0 and sdb > 0.0:
            out["q_ret_autocorr_1"] = float(np.corrcoef(a, b)[0, 1])
    mu = float(np.mean(rr))
    sd = float(np.std(rr, ddof=1))
    if np.isfinite(sd) and sd > 0.0:
        zm = (rr - mu) / sd
        out["q_ret_skew"] = float(np.mean(zm ** 3)) if nf >= 3 else nan
        out["q_ret_kurtosis"] = float(np.mean(zm ** 4) - 3.0) if nf >= 4 else nan

    rv = float(np.sum(rr ** 2))
    if rv > 0.0:
        w = int(cfg.window_bars)
        out["q_drift_z"] = float(np.sum(rr) / np.sqrt(rv))
        if nf > w:
            out["q_rv_first30_share"] = float(np.sum(rr[:w] ** 2) / rv)
            out["q_rv_last30_share"] = float(np.sum(rr[-w:] ** 2) / rv)
        else:
            out["q_rv_first30_share"] = 1.0
            out["q_rv_last30_share"] = 1.0
        # rolling RV chunks (stride) -> vol-of-vol
        stride = max(1, int(cfg.stride))
        chunk_rv: list[float] = []
        start = 0
        while start + w <= nf:
            chunk_rv.append(float(np.sum(rr[start:start + w] ** 2)))
            start += stride
        if len(chunk_rv) >= 2:
            out["q_vol_of_vol"] = float(np.std(chunk_rv, ddof=1))

    # ---- cumulative path ------------------------------------------------------
    cum = np.cumsum(rr)
    out["q_max_run_up"] = float(cum.max())
    out["q_max_run_dn"] = float(cum.min())
    running_max = np.maximum.accumulate(cum)
    out["q_max_drawdown"] = float(np.max(running_max - cum))

    # ---- volume shape -----------------------------------------------------------
    vs = float(np.sum(v))
    if np.isfinite(vs) and vs > 0.0:
        vsh = v / vs
        out["q_vol_hhi"] = float(np.sum(vsh ** 2))
        wv = int(cfg.window_bars)
        out["q_vol_first30_share"] = (
            float(np.sum(v[:wv]) / vs) if n > wv else 1.0)
    dc = np.diff(c)
    up = dc > 0
    dn = dc < 0
    vup = float(np.sum(v[1:][up]))
    vdn = float(np.sum(v[1:][dn]))
    if np.isfinite(vup) and np.isfinite(vdn) and (vup + vdn) > 0.0:
        out["q_up_vol_share"] = float(vup / (vup + vdn))

    # ---- bar geometry -------------------------------------------------------------
    rng = h - l
    mask = rng > 0.0
    if mask.any():
        body = np.abs(c - o)[mask] / rng[mask]
        out["q_body_frac_med"] = float(np.median(body))
        top = (h - np.maximum(o, c))[mask] / rng[mask]
        out["q_wick_top_share"] = float(np.mean(top))

    # ---- session phases (first / last hour) --------------------------------------
    hour_ns = int(cfg.hour_minutes) * 60 * 10**9
    decide_ns = _decision_ns(cfg.decision_utc_time)
    i_hour = int(np.searchsorted(boff, hour_ns, side="left"))
    i_late = int(np.searchsorted(boff, decide_ns - hour_ns, side="left"))
    if 0 < i_hour < n and c[0] > 0.0 and c[i_hour] > 0.0:
        out["q_first_hour_ret"] = float(c[i_hour] / c[0] - 1.0)
    if 0 < i_late < n - 1 and c[i_late] > 0.0 and c[-1] > 0.0:
        out["q_last_hour_ret"] = float(c[-1] / c[i_late] - 1.0)
    return out


def per_day_q_frame(
    bars: pd.DataFrame | None,
    cfg: QConfig | None = None,
) -> pd.DataFrame:
    """One row per (contract trading day with enough 1m data), raw Q metrics.

    Same windowing as ``per_day_micro_frame``: a day = the bar's UTC civil
    date; window = bars with ``begin`` in ``[day 00:00 UTC, day + decision)``.
    Only days with ``>= min_bars_for_features`` bars enter; thin/no-bar days
    are missing rows (the caller maps them to NaN). Columns:
    :data:`Q_DAY_COLUMNS`, sorted by day. Deterministic.
    """
    cfg = cfg if cfg is not None else QConfig()
    empty = pd.DataFrame(columns=Q_DAY_COLUMNS)
    if bars is None or len(bars) == 0:
        return empty
    required = ("begin", "open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns {missing}")

    b = bars.copy()
    begin = pd.to_datetime(b["begin"], errors="coerce", utc=True)
    keep = (~begin.isna()).to_numpy()
    if not bool(keep.any()):
        return empty
    begin = begin[keep].dt.tz_convert(None)
    b = b.loc[keep]
    ns = begin.astype("datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    order = np.argsort(ns, kind="stable")
    ns = ns[order]
    o = pd.to_numeric(b["open"], errors="coerce").to_numpy(dtype=float)[order]
    h = pd.to_numeric(b["high"], errors="coerce").to_numpy(dtype=float)[order]
    l = pd.to_numeric(b["low"], errors="coerce").to_numpy(dtype=float)[order]
    c = pd.to_numeric(b["close"], errors="coerce").to_numpy(dtype=float)[order]
    v = pd.to_numeric(b["volume"], errors="coerce").to_numpy(dtype=float)[order]

    day_ns = (ns // _DAY_NS) * _DAY_NS
    unique_days = np.unique(day_ns)  # sorted, deterministic
    decide_ns = _decision_ns(cfg.decision_utc_time)
    min_bars = int(cfg.min_bars_for_features)
    records: list[dict[str, Any]] = []
    for d in unique_days:
        lo = int(np.searchsorted(ns, d, side="left"))
        hi = int(np.searchsorted(ns, d + decide_ns, side="left"))
        if hi - lo < min_bars:
            continue
        feats = q_features_from_window(
            o[lo:hi], h[lo:hi], l[lo:hi], c[lo:hi], v[lo:hi],
            ns[lo:hi] - d, cfg)
        rec: dict[str, Any] = {
            "day": pd.Timestamp(d, unit="ns").normalize(),
            "n_bars": int(hi - lo),
        }
        rec.update(feats)
        records.append(rec)
    if not records:
        return empty
    out = pd.DataFrame(records)
    return out[Q_DAY_COLUMNS].sort_values("day").reset_index(drop=True)


def attach_q_to_grid(
    keys: pd.DataFrame,
    day_frame: pd.DataFrame,
    cfg: QConfig | None = None,
) -> pd.DataFrame:
    """Align the Q block to ``keys`` rows (contract_id, day) -- no drops.

    For each decision day D the raw Q metrics are read from D's own 1m window
    (frame row at exactly D); a day absent from ``day_frame`` (no/too-few bars)
    becomes all-NaN (the row is kept). Output ``contract_id, day`` + the 17 Q
    features; rows == len(keys). No MAs, no RNG.
    """
    cfg = cfg if cfg is not None else QConfig()
    if "day" not in keys.columns or "contract_id" not in keys.columns:
        raise ValueError("keys must have 'day' and 'contract_id' columns")
    missing = [col for col in Q_FEATURES if col not in day_frame.columns]
    if len(day_frame) and missing:
        raise ValueError(f"day_frame missing column(s) {missing}")

    n = len(keys)
    day_v = (pd.to_datetime(keys["day"], errors="coerce", utc=True)
             .dt.tz_convert(None).dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = keys["contract_id"].astype(str).to_numpy()
    out["day"] = day_v

    if len(day_frame) == 0:
        for col in Q_FEATURES:
            out[col] = np.full(n, np.nan, dtype=np.float64)
        return out[["contract_id", "day", *Q_FEATURES]].reset_index(drop=True)

    fdays = day_frame["day"].astype("datetime64[ns]").to_numpy()
    day_i = day_v.astype("int64")
    j = np.searchsorted(fdays.astype("int64"), day_i, side="left")
    in_frame = (j < len(fdays)) & (fdays[np.clip(j, 0, len(fdays) - 1)] == day_v)

    for col in Q_FEATURES:
        vals = day_frame[col].to_numpy(dtype=float)
        out[col] = np.where(
            in_frame, vals[np.clip(j, 0, len(fdays) - 1)], np.nan)
    return out[["contract_id", "day", *Q_FEATURES]].reset_index(drop=True)


def q_coverage_table(
    qtable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family Q-block coverage over the key rows (row covered = >=1 finite
    feature). ``asset, n_rows, n_covered, coverage`` + TOTAL row."""
    if not isinstance(qtable, pd.DataFrame) or len(qtable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = qtable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    covered = rows[Q_FEATURES].notna().any(axis=1).to_numpy()
    rows["_covered"] = covered
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("_covered", "sum"),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int(covered.sum()),
        "coverage": float(covered.mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)
