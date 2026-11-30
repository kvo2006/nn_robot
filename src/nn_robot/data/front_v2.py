"""Rolling front-contract calendar and coverage report (PROJECT_PLAN_V2 T1).

Pure, deterministic module. It reads already-downloaded ISS daily history
(``data/raw/moex_iss*/<run>/daily/*.parquet``), the securities listing, contract
specs and ``configs/universe_v2.yaml``, and produces:

- ``build_front_calendar`` -- one row per (family, trading day): the front
  contract (max ``OPENPOSITION``, fallback ``VOLUME``), ``days_to_expiry``,
  ``is_roll_window`` (within the expiry-approach window), ``front_switch``
  (contract changed vs prior session), OI/volume, gap flag (no data that day).
- ``coverage_report`` -- per (front contract, year) coverage of the 1m candle
  lake (days with 1m bars / front days), for the T1 report and the T2 QA.

Roll rules (plan V2 §2.2): a contract is selectable on day D iff D is at least
``roll.days_before_expiry`` (5) trading days before its expiry; otherwise the
"expiry week" is excluded and the next-most-liquid contract becomes front.
Expiry = spec ``LASTTRADEDATE`` when available, else the contract's last
observed ``TRADEDATE``.

No randomness, no network, no writes. Paths are project-root-relative.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from nn_robot.data.transport import repo_git_sha, write_manifest

# Standard futures month codes (F=1 .. Z=12), index 0 unused (spec §3).
MONTH_CODES: dict[int, str] = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
}
_MONTH_CODE_TO_N: dict[str, int] = {code: n for n, code in MONTH_CODES.items()}

DEFAULT_UNIVERSE_V2_YAML = (
    Path(__file__).resolve().parents[2] / "configs" / "universe_v2.yaml"
)

DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION")

FRONT_COLUMNS: list[str] = [
    "day", "asset", "cluster", "secid", "days_to_expiry", "is_roll_window",
    "front_switch", "oi", "volume", "n_candidates", "is_gap",
]


class RollConfig(BaseModel):
    method: str = "max_open_interest"
    fallback: str = "max_volume"
    days_before_expiry: int = Field(default=5, ge=1)
    exclude_expiry_week: bool = True
    continuity: str = "returns"


class LiquidityGate(BaseModel):
    min_median_daily_turnover_rub: float = 50_000_000.0
    min_median_trades_per_day: int = 500
    min_days_history: int = 60


class Family(BaseModel):
    asset: str
    assetcode: str
    secid_prefix: str
    cluster: str
    since: date | None = None
    venue: str = "FORTS"


class Limits(BaseModel):
    max_positions: int = 3
    max_positions_per_cluster: int = 1
    max_trades_per_month: int = 10


class UniverseV2Config(BaseModel):
    universe: str = "FORTS_v2"
    start_date: date = date(2019, 1, 10)
    end_date: date | None = None
    decision_time_utc: str = "15:55"
    window_utc_min: list[str] = ["15:45", "16:05"]
    roll: RollConfig = Field(default_factory=RollConfig)
    liquidity_gate: LiquidityGate = Field(default_factory=LiquidityGate)
    families: list[Family] = Field(min_length=1)
    limits: Limits = Field(default_factory=Limits)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "UniverseV2Config":
        """Load ``configs/universe_v2.yaml`` (root resolved from module path)."""
        cfg_path = Path(path) if path is not None else DEFAULT_UNIVERSE_V2_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "families" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'families' list")
        return cls.model_validate(raw)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


def candidate_secid(secid_prefix: str, year: int, month: int) -> str:
    """SECID candidate: ``<prefix><month code><year % 10>`` (Si, 2019, 12 -> SiZ9)."""
    if month not in MONTH_CODES:
        raise ValueError(f"invalid month {month!r} (must be 1..12)")
    return f"{secid_prefix}{MONTH_CODES[month]}{year % 10}"


def family_of_secid(secid: str, config: UniverseV2Config) -> str | None:
    """Family ``asset`` owning ``secid`` (matched by the real SECID prefix)."""
    for fam in config.families:
        if secid.startswith(fam.secid_prefix) and len(secid) >= len(fam.secid_prefix) + 2:
            if secid[len(fam.secid_prefix)] in _MONTH_CODE_TO_N and secid[-1].isdigit():
                return fam.asset
    return None


def family_candidates(config: UniverseV2Config, years: Iterable[int]) -> pd.DataFrame:
    """Per-family candidate contract grid: rows ``(asset, cluster, secid, year, month)``.

    Existence is NOT checked here -- it is confirmed by daily data downstream.
    """
    records: list[dict[str, Any]] = []
    for fam in config.families:
        since_year = fam.since.year if fam.since is not None else config.start_date.year
        for year in sorted(set(int(y) for y in years)):
            if year < since_year:
                continue
            for month in sorted(MONTH_CODES):
                records.append({
                    "asset": fam.asset,
                    "cluster": fam.cluster,
                    "secid": candidate_secid(fam.secid_prefix, year, month),
                    "year": year,
                    "month": month,
                })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Daily lake loading
# ---------------------------------------------------------------------------


def _normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize one contract's daily frame (dates UTC-naive, numeric, sorted)."""
    out = df.copy()
    out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"], errors="coerce")
    for col in ("OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"):
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["TRADEDATE"]).drop_duplicates(subset=["TRADEDATE"])
    return out.sort_values("TRADEDATE").reset_index(drop=True)


def load_daily_lake(daily_dirs: Iterable[Path | str]) -> dict[str, pd.DataFrame]:
    """Load all ``<SECID>.parquet`` daily frames from one or more lake roots.

    Later roots override earlier ones on ``SECID`` collisions (a fresh V2 lake
    shadows a reused v1 lake). Deterministic ordering by SECID.
    """
    merged: dict[str, pd.DataFrame] = {}
    for root in daily_dirs:
        root = Path(root)
        if not root.is_dir():
            continue
        for parquet in sorted(root.glob("*.parquet")):
            secid = parquet.stem
            merged[secid] = _normalize_daily(pd.read_parquet(parquet))
    return merged


# ---------------------------------------------------------------------------
# Expiry / days-to-expiry helpers
# ---------------------------------------------------------------------------


def _expiry_of(secid: str, specs: Mapping[str, Mapping[str, Any]],
               daily: pd.DataFrame) -> date | None:
    """Expiry date: spec ``LASTTRADEDATE`` first, else the last observed TRADEDATE."""
    sp = specs.get(secid) or {}
    raw = sp.get("LASTTRADEDATE")
    if raw is not None and str(raw).strip():
        parsed = pd.to_datetime(str(raw), errors="coerce")
        if not pd.isna(parsed):
            return parsed.date()
    if len(daily):
        last = daily["TRADEDATE"].dropna()
        if len(last):
            return pd.Timestamp(pd.to_datetime(last.max())).date()
    return None


# ---------------------------------------------------------------------------
# Front calendar
# ---------------------------------------------------------------------------


def build_front_calendar(
    daily_lake: Mapping[str, pd.DataFrame],
    config: UniverseV2Config,
    *,
    specs: Mapping[str, Mapping[str, Any]] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    trading_calendar: Iterable[date] | None = None,
) -> pd.DataFrame:
    """Build the rolling front calendar, one row per (family, trading day).

    The trading-day calendar is the union of every contract's ``TRADEDATE`` in
    the lake when ``trading_calendar`` is omitted, or the explicitly supplied
    reference calendar otherwise (the plan's "MOEX/IMOEX calendar"; use it to
    keep ``days_to_expiry`` exact on partial data). FORTS sessions are shared
    across families, so the lake-wide union is complete in full runs.

    A family/day is kept if it falls within the family window (``since`` ..
    end). Front = the selectable contract with max ``OPENPOSITION`` (fallback
    ``VOLUME``; ties by lexicographically smaller SECID). Selectable : traded on
    D AND >= ``roll.days_before_expiry`` trading days left to expiry.

    Columns: :data:`FRONT_COLUMNS`; ``is_gap`` = no selectable contract that day.
    """
    specs = dict(specs or {})
    start = start_date or config.start_date
    end = end_date

    # -- shared trading-day calendar (uint64 day ordinals) --------------------
    if trading_calendar is not None:
        cal = np.unique(np.asarray([
            int(np.datetime64(_as_date(d), "D").astype(np.int64))
            for d in trading_calendar]))
        cal_days = np.sort(cal)
    else:
        all_days: list[np.ndarray] = []
        for df in daily_lake.values():
            if df is None or len(df) == 0:
                continue
            d = pd.to_datetime(df["TRADEDATE"], errors="coerce").dropna()
            if len(d):
                arr = d.to_numpy(dtype="datetime64[D]").astype(np.int64)
                all_days.append(arr)
        if not all_days:
            raise ValueError("daily lake is empty: cannot build a trading calendar")
        cal_days = np.unique(np.concatenate(all_days))  # int64 day ordinals
    if not len(cal_days):
        raise ValueError("trading_calendar is empty")
    _last_cal = np.datetime64("2099-12-31", "D").astype(np.int64)

    def _dte(day_ord: int, expiry: date | None) -> int | None:
        """Trading days strictly after ``day`` up to and including ``expiry``."""
        if expiry is None:
            return None
        exp_ord = int(np.datetime64(expiry, "D").astype(np.int64))
        if exp_ord <= day_ord:
            return 0
        left = int(np.searchsorted(cal_days, day_ord, side="right"))
        right = int(np.searchsorted(cal_days, exp_ord, side="right"))
        return max(0, right - left)

    records: list[dict[str, Any]] = []
    # global per-family calendar bounds (integer day ordinals)
    cal_lo = int(np.datetime64(start, "D").astype(np.int64)) if isinstance(start, date) else int(np.datetime64(config.start_date, "D"))
    cal_hi = int(np.datetime64(end, "D").astype(np.int64)) if end is not None else int(cal_days.max())
    for fam in config.families:
        fam_start = max(start, fam.since or start) if isinstance(start, date) else max(config.start_date, fam.since or config.start_date)
        fam_secids = sorted(
            secid for secid, df in daily_lake.items()
            if family_of_secid(secid, config) == fam.asset and df is not None and len(df)
        )
        if not fam_secids:
            continue

        # per-day candidate matrix: (day, oi_1..oi_n, vol_1..vol_n)
        frames: list[pd.DataFrame] = []
        for secid in fam_secids:
            df = daily_lake[secid]
            frames.append(pd.DataFrame({
                "day": df["TRADEDATE"].to_numpy(
                    dtype="datetime64[D]").astype(np.int64),
                secid: df["OPENPOSITION"].to_numpy(dtype=float),
                secid + "!v": df["VOLUME"].to_numpy(dtype=float),
            }))
        merged = frames[0]
        for f in frames[1:]:
            merged = merged.merge(f, on="day", how="outer")
        merged = merged.sort_values("day").reset_index(drop=True)
        merged_i = merged.set_index("day")

        expiry: dict[str, date | None] = {
            secid: _expiry_of(secid, specs, daily_lake[secid]) for secid in fam_secids
        }
        col_oi = {secid: secid for secid in fam_secids}
        col_vol = {secid: secid + "!v" for secid in fam_secids}

        # iterate over the family's slice of the GLOBAL trading calendar so a
        # family with missing sessions is flagged as a gap instead of skipped;
        # the window is capped at the family's OWN last observed day so a
        # partial lake does not emit a long NaN tail after the data ends.
        fam_lo = int(np.datetime64(fam_start, "D").astype(np.int64))
        fam_tail = int(max(
            daily_lake[s]["TRADEDATE"].to_numpy(
                dtype="datetime64[D]").astype(np.int64).max()
            for s in fam_secids))
        fam_cal = cal_days[(cal_days >= fam_lo) & (cal_days <= min(cal_hi, fam_tail))]
        if not len(fam_cal):
            continue
        framed = merged_i.reindex(fam_cal)

        prev_front: str | None = None
        for day_ord, (_, row) in zip(fam_cal, framed.iterrows()):
            day_ts = pd.Timestamp(int(day_ord) * np.int64(86_400_000_000_000),
                                  unit="ns", tz="UTC")
            sel: list[tuple[str, float, float]] = []
            for secid in fam_secids:
                oi = row.get(col_oi[secid])
                vol = row.get(col_vol[secid])
                if (pd.isna(oi) or oi is None) and (pd.isna(vol) or vol is None):
                    continue  # no daily row on this day
                oi = 0.0 if (oi is None or pd.isna(oi)) else float(oi)
                vol = 0.0 if (vol is None or pd.isna(vol)) else float(vol)
                dte = _dte(day_ord, expiry[secid])
                if dte is not None and dte < config.roll.days_before_expiry:
                    continue  # expiry week / roll window excluded
                sel.append((secid, oi, vol))
            if not sel:
                records.append({
                    "day": day_ts, "asset": fam.asset, "cluster": fam.cluster,
                    "secid": None, "days_to_expiry": None, "is_roll_window": False,
                    "front_switch": False, "oi": None, "volume": None,
                    "n_candidates": 0, "is_gap": True,
                })
                prev_front = None
                continue
            use_oi = config.roll.method == "max_open_interest"
            if use_oi:
                front = min(sel, key=lambda t: (-t[1], t[0]))
            else:
                front = min(sel, key=lambda t: (-t[2], t[0]))
            front_secid, oi, vol = front[0], front[1], front[2]
            is_switch = prev_front is not None and front_secid != prev_front
            prev_front = front_secid
            dte = _dte(day_ord, expiry[front_secid])
            records.append({
                "day": day_ts, "asset": fam.asset, "cluster": fam.cluster,
                "secid": front_secid,
                "days_to_expiry": float(dte) if dte is not None else None,
                "is_roll_window": bool(dte is not None and dte <= config.roll.days_before_expiry),
                "front_switch": is_switch,
                "oi": oi, "volume": vol,
                "n_candidates": len(sel), "is_gap": False,
            })

    out = pd.DataFrame(records, columns=FRONT_COLUMNS)
    if len(out):
        out["day"] = pd.to_datetime(out["day"], utc=True).dt.tz_localize(None).dt.normalize()
        out = out.sort_values(["asset", "day"]).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 1m coverage report
# ---------------------------------------------------------------------------


def candle_days_present(
    secid: str,
    candle_lake_dirs: Iterable[Path | str],
) -> set[date]:
    """Distinct trading days (as python ``date``) that have >=1 1m bar in the lake.

    Layouts supported: ``<root>/<SECID>/`` and ``<root>/candles/<SECID>/`` with
    ``YYYY.parquet`` or nested month files; the frame needs a ``begin`` column.
    """
    present: set[date] = set()
    for root in candle_lake_dirs:
        root = Path(root)
        candidates = [
            root / secid,
            root / "candles" / secid,
        ]
        secid_dir = next((p for p in candidates if p.is_dir()), None)
        if secid_dir is None and root.name == "candles":
            secid_dir = root / secid
        if secid_dir is None or not secid_dir.is_dir():
            continue
        for parquet in sorted(secid_dir.rglob("*.parquet")):
            try:
                df = pd.read_parquet(parquet, columns=["begin"])
            except Exception:  # noqa: BLE001 - skip unreadable files
                continue
            if not len(df):
                continue
            begin = pd.to_datetime(df["begin"], errors="coerce", utc=True).dropna()
            if not len(begin):
                continue
            days = pd.to_datetime(begin.dt.floor("D"), utc=True).dt.tz_localize(None)
            present.update({d.date() for d in days.tolist()})
    return present


def coverage_report(
    front: pd.DataFrame,
    candle_lake_dirs: Iterable[Path | str],
    *,
    trading_calendar: Iterable[date] | None = None,
) -> pd.DataFrame:
    """Per (front contract, year) 1m-coverage of the candle lake.

    ``trading_days`` = the contract's front days in that year (or the shared
    calendar); ``coverage`` = days_with_1m / trading_days. Deterministic.
    """
    rows: list[dict[str, Any]] = []
    if len(front):
        cal = sorted({_as_date(d) for d in
                      (trading_calendar if trading_calendar is not None else front["day"])})
    else:
        cal = []
    for secid, sub in front.groupby("secid", dropna=True):
        years = sorted({int(dt.year) for dt in pd.to_datetime(sub["day"]).dropna()})
        present = candle_days_present(secid, candle_lake_dirs)
        for year in years:
            year_sub = sub[pd.to_datetime(sub["day"]).dt.year == year]
            contract_days = {_as_date(d) for d in year_sub["day"]}
            trading_days = contract_days if contract_days else {d for d in cal if d.year == year}
            if not trading_days:
                continue
            days_with = trading_days & present
            rows.append({
                "secid": secid,
                "year": year,
                "front_days": len(trading_days),
                "days_with_1m": len(days_with),
                "coverage": len(days_with) / len(trading_days),
            })
    return pd.DataFrame(rows, columns=[
        "secid", "year", "front_days", "days_with_1m", "coverage",
    ])


def _as_date(value: Any) -> date:
    ts = pd.to_datetime(value)
    return ts.date()


# ---------------------------------------------------------------------------
# Report rendering + manifest
# ---------------------------------------------------------------------------


def config_sha256(config: UniverseV2Config) -> str:
    return hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest()


def render_front_report(
    front: pd.DataFrame,
    coverage: pd.DataFrame,
    config: UniverseV2Config,
    run_id: str,
) -> str:
    """Deterministic markdown report for T1."""
    lines: list[str] = [f"# Front universe report — `{run_id}`", ""]
    if len(front) == 0:
        lines.append("_No front calendar rows (check the daily lake)._")
        return "\n".join(lines)
    lines += [f"- families: {front['asset'].nunique()}",
              f"- decision rows: {len(front):,}",
              f"- gap days: {int(front['is_gap'].sum()):,} ({front['is_gap'].mean():.2%})",
              f"- distinct front contracts: {front['secid'].nunique()}",
              ""]
    per_asset = (
        front.dropna(subset=["secid"])
        .groupby("asset")
        .agg(rows=("day", "size"),
             contracts=("secid", "nunique"),
             gaps=("is_gap", "sum"),
             median_oi=("oi", "median"),
             median_vol=("volume", "median"),
             switches=("front_switch", "sum"))
        .reset_index()
    )
    cols = ["asset", "rows", "contracts", "gaps", "median_oi", "median_vol", "switches"]
    lines += ["## Per family", "", _md_table(per_asset[cols], cols), ""]
    if len(coverage):
        cov_pivot = coverage.pivot_table(
            index="secid", columns="year", values="coverage", aggfunc="max")
        # normalize all column labels to str so the markdown renderer and the
        # row lookups agree (mixed int/str labels silently render blank cells)
        cov_pivot = cov_pivot.rename(columns={c: str(c) for c in cov_pivot.columns})
        cov_pivot = cov_pivot.reset_index()
        cov_cols = ["secid"] + [str(c) for c in cov_pivot.columns if c != "secid"]
        lines += ["## 1m coverage by contract / year", "",
                  _md_table(cov_pivot, cov_cols), ""]
    lines += ["## Config hash", "", f"`{config_sha256(config)}`", ""]
    return "\n".join(lines)


def _md_table(df: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = [_fmt_cell(row.get(c)) for c in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (np.floating, float)):
        v = float(value)
        # coverage-style values in [0, 1] render as percentages
        if 0.0 <= v <= 1.0:
            return f"{v:.2%}"
        return f"{v:,.2f}"
    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"
    return str(value)


__all__ = [
    "MONTH_CODES", "DEFAULT_UNIVERSE_V2_YAML", "FRONT_COLUMNS",
    "RollConfig", "LiquidityGate", "Family", "Limits", "UniverseV2Config",
    "candidate_secid", "family_of_secid", "family_candidates",
    "load_daily_lake", "build_front_calendar", "coverage_report",
    "candle_days_present", "config_sha256", "render_front_report",
]
