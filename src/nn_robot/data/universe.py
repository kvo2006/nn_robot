"""Universe snapshot (data-ingest-cycle2, §8 / PROJECT_PLAN §4.2).

Reads the securities listing, daily history and specs from the data lake and
produces a per-contract table -- liquidity, margin (GO), exchange fees,
expiry, data coverage -- plus a **tradable** filter with DEFERRED marks.

Computable tradable filters (spec §8):
- median daily ``turnover_rub = CLOSE * VOLUME * LOTVOLUME`` >= 50 mn RUB;
- >= 10 trading days left to expiry (perpetuals: unlimited);

Deferred (not computed in this cycle, marked ``DEFERRED`` with a reason):
spread <= 15 bps (needs orderbook/depth), ``c_R <= 0.10`` (risk / Phase 2),
capital 250 kn (sizing / Phase 2 / G7).

Deterministic w.r.t. its data (no randomness, no network). Pure module: it
writes nothing; CLI scripts persist ``reports/universe-<run_id>.csv|md``.
"""
from __future__ import annotations

import json  # noqa: F401  (kept out of the public API surface)
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Taxonomy (as-of-code conventions, spec §8)
# ---------------------------------------------------------------------------

UNIVERSE_COLUMNS: list[str] = [
    "SECID", "ASSETCODE", "SHORTNAME", "SECTYPE", "FRSTTRADE", "LASTTRADEDATE",
    "LOTVOLUME", "GO", "BUYSELLFEE", "years_with_data",
    "median_turnover_rub_per_year", "mean_volume", "source",
]

SECTYPE_PERPETUAL = "perpetual"
SECTYPE_REGULAR = "regular"

# ISS marks perpetual futures with a far-future LASTTRADEDATE sentinel instead
# of a real expiry (verified on the 2026-11-28 listing: 63 contracts carry it,
# including the classic FORTS perpetuals IMOEXF/CNYRUBF/USDRUBF/GLDRUBF/GAZPF,
# plus EURRUBF/SLVRUBF/SBERF and the 2026 US/stock & crypto listings). This is
# the data-driven marker; the ASSETCODE/SECID table below is a name-based
# fallback (A5 VER-20261128-003, final re-run #4: 58 contracts outside the
# fixed-5 were mislabelled regular with days_to_expiry=19070).
PERPETUAL_LASTTRADEDATE_SENTINEL = "2100-01-01"

# Fixed perpetual ASSETCODEs/SECIDs (spec §3 / §4.2 + ingest pool knowledge).
# The set holds BOTH namespaces (real ISS ASSETCODEs and SECID/pool names) so
# classification works whether the caller passes a listing ASSETCODE (from
# ``securities.parquet``) or a SECID / ingest-pool name. It is a FALLBACK for
# listing rows that lack the sentinel (e.g. synthetic fixtures); the primary
# perpetual marker is ``PERPETUAL_LASTTRADEDATE_SENTINEL``.
PERPETUAL_ASSETCODES: frozenset[str] = frozenset(
    {
        # real ISS ASSETCODEs
        "IMOEX", "CNYRUBTOM", "USDRUBTOM", "GLDRUBTOM", "GAZPF",
        # SECID / ingest-pool names (perpetuals are their own SECID)
        "IMOEXF", "CNYRUBF", "USDRUBF", "GLDRUBF",
    }
)

# Cluster by ASSETCODE convention (spec §8: index/fx/energy/metal/stock/perpetual).
# Keys are the REAL ISS ASSETCODEs as they appear in ``securities.parquet`` /
# contract specs (e.g. the CR family exposes CNY, GD -> GOLD, GZ -> GAZR,
# RI -> RTS); short section-codes are kept as aliases.
CLUSTER_BY_ASSETCODE: dict[str, str] = {
    # fx
    "SI": "fx", "EU": "fx", "CR": "fx", "ED": "fx", "UT": "fx",
    "USDRUB": "fx", "USDRUBF": "fx", "USDRUBTOM": "fx", "CNYRUBF": "fx",
    "CNYRUBTOM": "fx", "CNY": "fx",
    "EURRUBF": "fx", "KRORUBF": "fx", "TRYRUBF": "fx",
    # index
    "MIX": "index", "RI": "index", "RTS": "index", "IMOEXF": "index",
    "IMOEX": "index", "MMI": "index",
    "NA": "index", "SF": "index", "SPYF": "index", "VX": "index",
    # energy
    "BR": "energy", "NG": "energy",
    # metal
    "GD": "metal", "GOLD": "metal", "SV": "metal", "PT": "metal", "PD": "metal",
    "GLDRUBF": "metal", "GLDRUBTOM": "metal",
    # stock
    "GZ": "stock", "GAZR": "stock", "SR": "stock", "LK": "stock", "GAZPF": "stock",
    "SBRF": "stock", "ALRS": "stock", "GMKR": "stock", "MVID": "stock",
    "YNDX": "stock",
    # crypto
    "BTC": "crypto", "ETH": "crypto", "SOL": "crypto",
}

DEFAULT_CLUSTER = "other"


def classify_sectype(assetcode: Any, sectype_raw: Any = None,
                     last_tradedate: Any = None) -> str:
    """Perpetual if the ISS sentinel ``LASTTRADEDATE=2100-01-01`` is present
    (data-driven), else by ASSETCODE table (PERPETUAL_ASSETCODES) or an
    explicit SECTYPE like perpetual/pfut."""
    if last_tradedate is not None:
        ltd = str(last_tradedate).strip()
        if ltd == PERPETUAL_LASTTRADEDATE_SENTINEL:
            return SECTYPE_PERPETUAL
    code = str(assetcode or "").upper().strip()
    if code in PERPETUAL_ASSETCODES:
        return SECTYPE_PERPETUAL
    if str(sectype_raw or "").strip().lower() in (
        "perpetual", "pfut",
    ):
        return SECTYPE_PERPETUAL
    return SECTYPE_REGULAR


# Ingest-client service files inside specs/ that are NOT contract specs
# (mirrors the exclusion in ingest.py `resolve_contracts` on-disk reload).
SPEC_MISSING_PROBES = "missing-probes.json"  # confirmed-non-existent candidates


def iter_spec_files(specs_dir: Path) -> list[Path]:
    """Per-contract ``<SECID>.json`` spec files in ``specs_dir``.

    The ingest client writes two kinds of non-contract files next to the real
    specs: ``<SECID>.manifest.json`` sidecars and ``missing-probes.json`` (the
    cache of confirmed-non-existent candidates). Neither is a contract spec;
    both are excluded so a service file is never misread as a contract
    (phantom universe SECIDs / inflated contract counts - VER-20261128-003).
    """
    return [p for p in sorted(Path(specs_dir).glob("*.json"))
            if p.name != SPEC_MISSING_PROBES
            and not p.name.endswith(".manifest.json")]


def classify_cluster(assetcode: Any, sectype: Any = None,
                     last_tradedate: Any = None) -> str:
    """Cluster by ASSETCODE table; unknown perpetuals fall back to 'perpetual'."""
    code = str(assetcode or "").upper().strip()
    if code in CLUSTER_BY_ASSETCODE:
        return CLUSTER_BY_ASSETCODE[code]
    if classify_sectype(assetcode, sectype, last_tradedate) == SECTYPE_PERPETUAL:
        return "perpetual"
    return DEFAULT_CLUSTER


# Marked DEFERRED (not computed this cycle) - spec §8. Kept as data so the
# report can enumerate them without hard-coding text in the writers.
DEFERRED_CRITERIA: list[dict[str, str]] = [
    {
        "id": "spread",
        "criterion": "median spread <= 15 bps",
        "reason": "needs orderbook/depth (forward collection, Phase 4)",
        "phase": "phase2+",
    },
    {
        "id": "c_R",
        "criterion": "c_R <= 0.10 at target SL",
        "reason": "risk/sizing layer, depends on SL and volatility",
        "phase": "phase2",
    },
    {
        "id": "capital_250k",
        "criterion": "equity covers 1 contract at 0.4% risk",
        "reason": "sizing / min equity; 250k is a planning parameter",
        "phase": "phase2/G7",
    },
]

# Required universe report columns (spec §8). Extra derived columns are added
# during :func:`build_universe_snapshot` and documented below.
REQUIRED_REPORT_COLUMNS: list[str] = UNIVERSE_COLUMNS


@dataclass(frozen=True)
class UniverseConfig:
    """Tradable-filter parameters (spec §8 / configs/universe.yaml defaults)."""

    min_median_daily_turnover_rub: float = 50_000_000.0
    min_days_to_expiry: int = 10
    # A missing/non-positive BUYSELLFEE means the fee tier cannot be confirmed;
    # such contracts are excluded from tradable (spec: "не подозрительный fee-tier").
    require_fee_specs: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _spec_value(specs: Mapping[str, Any] | None, *keys: str, default: Any = None) -> Any:
    if not specs:
        return default
    for key in keys:
        value = specs.get(key)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            return value
    return default


def _num(value: Any, default: Any = None) -> Any:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _daily_stats(
    daily: pd.DataFrame | None, lotvolume: Any
) -> dict[str, Any]:
    """Turnover/liquidity statistics from a contract's daily history.

    Proxy ``turnover_rub = CLOSE * VOLUME * LOTVOLUME`` (spec §5) - ISS daily
    has no VALUE column.
    """
    if daily is None or len(daily) == 0:
        return {
            "years": [], "median_turnover": None, "per_year": {},
            "mean_volume": None, "data_min": None, "data_max": None,
        }
    df = daily.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce")
    df = df.dropna(subset=["TRADEDATE"])
    close = pd.to_numeric(df["CLOSE"], errors="coerce")
    volume = pd.to_numeric(df["VOLUME"], errors="coerce")
    lot = 1.0 if lotvolume is None else float(_num(lotvolume, 1.0))
    turnover = close * volume * lot
    df = df.assign(turnover=turnover, volume=volume)
    years = sorted({int(v) for v in df["TRADEDATE"].dt.year.dropna()})
    per_year: dict[str, float] = {}
    if len(df):
        grouped = df.dropna(subset=["turnover"]).groupby(df["TRADEDATE"].dt.year)["turnover"]
        per_year = {int(yr): float(med) for yr, med in grouped.median().items()}
    return {
        "years": years,
        "median_turnover": _num(df["turnover"].median()) if len(df) else None,
        "per_year": per_year,
        "mean_volume": _num(df["volume"].mean()) if len(df) else None,
        "data_min": (df["TRADEDATE"].min().date()
                     if len(df) and not pd.isna(df["TRADEDATE"].min()) else None),
        "data_max": (df["TRADEDATE"].max().date()
                     if len(df) and not pd.isna(df["TRADEDATE"].max()) else None),
    }


def _business_days_between(reference: date, target: Any) -> int | None:
    target = pd.to_datetime(target, errors="coerce")
    if pd.isna(target):
        return None
    if target.date() <= reference:
        return 0
    return int(len(pd.bdate_range(reference, target.date()))) - 1


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_universe_snapshot(
    securities: pd.DataFrame | None = None,
    daily: Mapping[str, pd.DataFrame] | None = None,
    specs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    reference_date: date | None = None,
    config: UniverseConfig | None = None,
) -> pd.DataFrame:
    """Build the per-contract universe snapshot (spec §8).

    Parameters
    ----------
    securities : listing snapshot (``securities.parquet``) or None.
    daily : {SECID: daily-frame with TRADEDATE/CLOSE/VOLUME} or None.
    specs : {SECID: specification dict} or None.
    reference_date : "today" for the days-to-expiry filter; inferred from the
        data (max data date) when None.

    Returns
    -------
    DataFrame whose columns are ``UNIVERSE_COLUMNS`` plus derived columns:
    ``cluster, median_turnover_rub, days_to_expiry, tradable, excluded_reason,
    deferred, data_min, data_max``.
    """
    cfg = config or UniverseConfig()
    daily = dict(daily or {})
    specs = dict(specs or {})

    secid_sources: set[str] = set()
    listing = pd.DataFrame() if securities is None else securities
    if len(listing):
        listing = listing.rename(columns={c: str(c).upper() for c in listing.columns})
        if "SECID" in listing.columns:
            secid_sources.update(listing["SECID"].dropna().astype(str).tolist())
    secid_sources.update(daily.keys())
    secid_sources.update(specs.keys())

    reference = reference_date or _infer_reference_date(daily)

    records: list[dict[str, Any]] = []
    for secid in sorted(secid_sources):
        secid = str(secid)
        sec_row: Mapping[str, Any] = {}
        if len(listing) and "SECID" in listing.columns:
            hit = listing[listing["SECID"].astype(str) == secid]
            if len(hit):
                sec_row = hit.iloc[0].to_dict()
        sp = specs.get(secid)

        assetcode = (
            _spec_value(sec_row, "ASSETCODE")
            or _spec_value(sp, "ASSETCODE")
            or (sp.get("ASSETCODE") or "").upper().strip() or None
        )
        shortname = _spec_value(sec_row, "SHORTNAME") or _spec_value(sp, "SHORTNAME")
        frst = _spec_value(sec_row, "FRSTTRADE") or _spec_value(sp, "FRSTTRADE")
        last = _spec_value(sec_row, "LASTTRADEDATE") or _spec_value(sp, "LASTTRADEDATE")
        sectype = classify_sectype(
            assetcode,
            _spec_value(sec_row, "SECTYPE") or _spec_value(sp, "SECTYPE"),
            last_tradedate=last,  # ISS perpetual sentinel 2100-01-01 (U5)
        )
        lot = _spec_value(sec_row, "LOTVOLUME") or _spec_value(sp, "LOTVOLUME", "LOT")
        go = _spec_value(sec_row, "INITIALMARGIN") or _spec_value(sp, "INITIALMARGIN", "GO")
        fee = _spec_value(sec_row, "BUYSELLFEE") or _spec_value(sp, "BUYSELLFEE")

        stats = _daily_stats(daily.get(secid), lot)
        source = "resolved" if (sec_row or sp) else "generated"

        # --- expiry / tradable -------------------------------------------------
        days_to_expiry: int | None = None
        expiry_reason: str | None = None
        if sectype == SECTYPE_PERPETUAL:
            days_to_expiry = None  # no expiry
        elif last is None:
            expiry_reason = "expiry:unknown(LASTTRADEDATE missing)"
        else:
            days_to_expiry = _business_days_between(reference, last)
            if days_to_expiry is None:
                expiry_reason = "expiry:unparseable"
            elif days_to_expiry < cfg.min_days_to_expiry:
                expiry_reason = f"expiry<{cfg.min_days_to_expiry}trading days({days_to_expiry})"

        turnover = stats["median_turnover"]
        if turnover is None:
            turnover_reason = "turnover:no data"
        elif turnover < cfg.min_median_daily_turnover_rub:
            turnover_reason = (
                f"turnover<{cfg.min_median_daily_turnover_rub / 1e6:.0f}M "
                f"(median={turnover:,.0f} RUB)"
            )
        else:
            turnover_reason = None

        fee_reason = None
        if cfg.require_fee_specs and (fee is None or _num(fee, 0.0) <= 0):
            fee_reason = "fee_tier:suspicious(missing/non-positive BUYSELLFEE)"

        reasons = [r for r in (turnover_reason, expiry_reason, fee_reason) if r]
        tradable = not reasons
        deferred = [c["id"] for c in DEFERRED_CRITERIA]

        records.append(
            {
                "SECID": secid,
                "ASSETCODE": assetcode,
                "SHORTNAME": shortname,
                "SECTYPE": sectype,
                "FRSTTRADE": str(frst) if frst is not None else None,
                "LASTTRADEDATE": str(last) if last is not None else None,
                "LOTVOLUME": lot if lot is not None else None,
                "GO": _num(go) if go is not None else None,
                "BUYSELLFEE": _num(fee) if fee is not None else None,
                "years_with_data": stats["years"],
                "median_turnover_rub_per_year": stats["per_year"],
                "mean_volume": stats["mean_volume"],
                "source": source,
                "cluster": classify_cluster(assetcode, sectype, last_tradedate=last),
                "median_turnover_rub": turnover,
                "days_to_expiry": days_to_expiry,
                "tradable": tradable,
                "excluded_reason": "; ".join(reasons) if reasons else "",
                "deferred": deferred,
                "data_min": stats["data_min"],
                "data_max": stats["data_max"],
            }
        )

    df = pd.DataFrame(records, columns=UNIVERSE_COLUMNS + [
        "cluster", "median_turnover_rub", "days_to_expiry",
        "tradable", "excluded_reason", "deferred", "data_min", "data_max",
    ])
    return df


def _infer_reference_date(daily: Mapping[str, pd.DataFrame]) -> date:
    latest: date | None = None
    for frame in daily.values():
        if frame is None or len(frame) == 0:
            continue
        col = "TRADEDATE" if "TRADEDATE" in frame.columns else "begin"
        try:
            vals = pd.to_datetime(frame[col], errors="coerce").dropna()
            if len(vals):
                d = vals.max().date() if "TRADEDATE" in frame.columns else vals.max().date()
                latest = max(latest, d) if latest else d
        except Exception:  # noqa: BLE001 - a bad frame just doesn't contribute
            continue
    return latest or date.today()


def _md_table(df: pd.DataFrame, columns: list[str]) -> str:
    """Render a small GitHub-flavoured table without external deps (tabulate is
    not a project dependency)."""
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = [_fmt_cell(row[c]) for c in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:,.0f}"
    return str(value)


def render_universe_markdown(df: pd.DataFrame, run_id: str) -> str:
    """Render the snapshot as a Markdown report (deterministic)."""
    lines: list[str] = [f"# Universe Snapshot — `{run_id}`", ""]
    if len(df) == 0:
        lines.append("_No contracts._")
        return "\n".join(lines)
    tradable = df[df["tradable"]].copy()
    lines += [
        f"- contracts: {len(df)}",
        f"- tradable: {len(tradable)}",
        f"- clusters: {sorted(set(df['cluster']))}",
        "",
        "## Tradable universe",
        "",
    ]
    cols = ["SECID", "ASSETCODE", "cluster", "SECTYPE", "median_turnover_rub",
            "days_to_expiry", "GO", "BUYSELLFEE", "data_min", "data_max"]
    if len(tradable):
        lines.append(_md_table(tradable[cols], cols))
        lines.append("")
    else:
        lines.append("_empty_")
        lines.append("")

    lines += ["## Excluded contracts", "", "| SECID | reason |", "|---|---|"]
    for _, row in df[~df["tradable"]].iterrows():
        lines.append(f"| {row['SECID']} | {row['excluded_reason']} |")
    lines += ["", "## Deferred (not computed this cycle)", "",
              "| id | criterion | reason | phase |", "|---|---|---|---|"]
    for item in DEFERRED_CRITERIA:
        lines.append(
            f"| {item['id']} | {item['criterion']} | {item['reason']} | {item['phase']} |"
        )
    return "\n".join(lines)


__all__ = [
    "UNIVERSE_COLUMNS",
    "REQUIRED_REPORT_COLUMNS",
    "SECTYPE_PERPETUAL",
    "SECTYPE_REGULAR",
    "PERPETUAL_ASSETCODES",
    "CLUSTER_BY_ASSETCODE",
    "DEFERRED_CRITERIA",
    "classify_sectype",
    "classify_cluster",
    "iter_spec_files",
    "UniverseConfig",
    "build_universe_snapshot",
    "render_universe_markdown",
]
