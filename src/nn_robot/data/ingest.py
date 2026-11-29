"""Ingest pipeline for MOEX FORTS history (data-ingest-cycle2, T-2a).

Passes 0-4 over the MOEX ISS client (and, for crosscheck, the T-Invest client):

- Pass 0  securities: FORTS listing snapshot + specs of resolved contracts (live:
           true metadata; historical: family-reference defaults, spec cycle-2 §3).
- Pass 1  daily:       daily history per resolved contract, active years only.
- Pass 2  liquidity:   turnover proxy ``CLOSE*VOLUME*LOTVOLUME``, rank per
           family-year, top_k selection.
- Pass 3  candles 1m:  selected contracts, month chunks, idempotent,
           PageLimitError -> split window in half (never silent truncation).
- Pass 4  crosscheck:  (optional) ISS vs T-Invest sample.

Layout (spec §4) under ``data/raw``:
    securities/<run_id>/securities.parquet        (+client manifest.json)
    specs/<run_id>/<SECID>.json                   (+<SECID>.manifest.json)
    specs/<run_id>/missing-probes.json            (confirmed-non-existent candidates)
    daily/<run_id>/<SECID>.parquet                (years combined; +manifest)
    candles/<run_id>/<SECID>/1m.parquet           (+manifest.json)
    liquidity/<run_id>/selection.csv|json         (pass 2 output, used by pass 3)

Idempotency: re-running the same ``run_id`` does not duplicate/overwrite ready
datasets (clients refuse repeats via FileExistsError; we guard on existing
parquet files first). Per-contract failures are recorded in a failed table and
the run continues; ``--stop-on-error`` aborts.

No network at import time; clients are injected so unit tests mock them.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.transport import (
    PROJECT_ROOT,
    DataError,
    PageLimitError,
    PermanentError,
    repo_git_sha,
    sha256_file,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

# Month -> single-letter contract code (spec §3). Index 0 unused.
MONTH_CODES: dict[int, str] = {
    1: "F", 2: "G", 3: "H", 4: "J", 5: "K", 6: "M",
    7: "N", 8: "Q", 9: "U", 10: "V", 11: "X", 12: "Z",
}

# Perpetual futures: the ASSETCODE *is* the SECID (no month/year suffix).
PERPETUAL_ASSETCODES: frozenset[str] = frozenset(
    {"IMOEXF", "CNYRUBF", "USDRUBF", "GLDRUBF", "GAZPF"}
)

DAILY_COLUMNS = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"]
CANDLE_COLUMNS = ["begin", "open", "high", "low", "close", "volume", "value"]

# Matches trailing month-letter + year-digit, e.g. SiZ6 -> Si; BRF9 -> BR.
_SECD_SUFFIX = re.compile(r"^(.*)[FGHJKMNQUVXZ][0-9]$")


class IngestConfig(BaseModel):
    """Parameters of an ingest run (data-ingest-cycle2 §6)."""

    pool: list[str] = Field(min_length=1)
    years: list[int] = Field(min_length=1)
    intervals: list[str] = ["1m"]
    top_k_per_family_year: int = 2
    chunk_by: str = "month"
    split_on_page_limit: bool = True
    crosscheck_sample: list[tuple[str, str]] = []
    max_contracts_candles: int | None = None

    @classmethod
    def from_yaml(cls, path: Path | str) -> "IngestConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


@dataclass(frozen=True)
class Contract:
    """A single resolved futures contract.

    ``year``/``month`` are None for perpetuals (which never expire by month).
    """

    secid: str
    assetcode: str
    year: int | None
    month: int | None
    is_perpetual: bool

    def __post_init__(self) -> None:
        if not self.is_perpetual and (self.year is None or self.month is None):
            raise ValueError(f"non-perpetual contract {self.secid} needs year+month")


# ---------------------------------------------------------------------------
# Contract resolution (spec §3) and active-year helpers
# ---------------------------------------------------------------------------


def candidate_secid(assetcode: str, year: int, month: int) -> str:
    """SECID candidate: <ASSETCODE><month code><last digit of year>.

    e.g. Si + (2019, 12) -> SiZ9.
    """
    if month not in MONTH_CODES:
        raise ValueError(f"invalid month {month!r} (must be 1..12)")
    return f"{assetcode}{MONTH_CODES[month]}{year % 10}"


def _to_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def is_active_in(specs: dict[str, Any], year: int) -> bool:
    """True if the contract traded in ``year``.

    The **observed window** ``[OBSERVED_MIN_TRADEDATE, OBSERVED_MAX_TRADEDATE]``
    (from daily data, spec cycle-2 §3) has priority. The metadata window
    ``[FRSTTRADE, LASTTRADEDATE]`` (only available for live contracts) is used as
    a fallback; missing edges are treated as open (conservative: assume active).
    """
    start = _to_date(specs.get("OBSERVED_MIN_TRADEDATE"))
    end = _to_date(specs.get("OBSERVED_MAX_TRADEDATE"))
    if start is None or end is None:
        window_start = _to_date(specs.get("FRSTTRADE"))
        window_end = _to_date(specs.get("LASTTRADEDATE"))
        year_start, year_end = date(year, 1, 1), date(year, 12, 31)
        start = window_start if window_start is not None else year_start
        end = window_end if window_end is not None else year_end
    year_start, year_end = date(year, 1, 1), date(year, 12, 31)
    return not (end < year_start or start > year_end)


def active_years(
    contract: Contract, years: list[int], specs_map: dict[str, dict[str, Any]]
) -> list[int]:
    """Years from ``years`` in which ``contract`` traded (spec §3, for Q7/Q8).

    Uses the **observed** ``ACTIVE_YEARS`` derived from daily data when present,
    falling back to the metadata window via :func:`is_active_in`.
    """
    specs = specs_map.get(contract.secid)
    if specs is None:
        return []
    observed = specs.get("ACTIVE_YEARS")
    if observed:
        return sorted(set(int(y) for y in observed) & set(years))
    return [y for y in years if is_active_in(specs, y)]


PENDING = "missing-probes.json"


def _load_or_probe_specs(
    client: Any, secid: str, specs_dir: Path
) -> dict[str, Any]:
    """Reuse an on-disk spec (idempotence across pass re-runs) or probe ISS."""
    target = Path(specs_dir) / f"{secid}.json"
    if target.is_file():
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            logger.warning("specs/%s.json unreadable; re-probing ISS", secid)
    return client.get_security_specs(secid)


def _load_missing_secids(specs_dir: Path) -> set[str]:
    """Confirmed non-existent candidates of this run (probe cache)."""
    cache = specs_dir / PENDING
    if cache.is_file():
        try:
            return set(json.loads(cache.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return set()
    return set()


def _save_missing_secids(specs_dir: Path, missing: set[str]) -> None:
    specs_dir.mkdir(parents=True, exist_ok=True)
    (specs_dir / PENDING).write_text(
        json.dumps(sorted(missing), ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_contracts(
    config: IngestConfig,
    client: Any,
    specs_dir: Path | str | None = None,
    daily_dir: Path | str | None = None,
) -> tuple[list[Contract], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Resolve historical contracts of the starter pool (spec cycle-2 §3).

    Contract existence is confirmed via **daily data**, NOT metadata: the
    ``securities/<SECID>.json`` endpoint only serves live contracts, so for each
    candidate ``get_daily_history`` is probed on the candidate's own years
    ``{year-1, year} ∩ config.years`` (December contracts list from December of
    the previous year; perpetuals probe all config years). ``rows>0`` in any
    probe year means the contract exists, and the **observed** active window is
    derived as ``[min TRADEDATE, max TRADEDATE]`` from that data; ``rows==0`` in
    every probe year means no data (skip), and the candidate is cached in
    ``missing-probes.json``.

    Metadata: live contracts (present in the ISS listings snapshot) keep their
    TRUE spec from ``get_security_specs`` + observed window; historical
    contracts have no metadata (specs endpoint only serves live), so they are
    filled with family defaults from a live contract of the same ASSETCODE and
    marked ``metadata_source: family_reference_live_<SECID>``.

    Pass 0 (securities snapshot + live specs) is still the source for the live
    universe and family defaults. Daily probe frames written to ``daily_dir``
    are exactly what Pass 1 reuses (no duplicate downloads). On-disk specs and
    the missing cache make a re-run of the same run_id probe-free.

    Returns ``(contracts, specs_by_secid, probes_failed)``.
    """
    if specs_dir is not None:
        specs_dir = Path(specs_dir)
        persist = True
        missing = _load_missing_secids(specs_dir)
    else:
        specs_dir = Path()
        persist = False
        missing = set()
    daily_root = Path(daily_dir) if daily_dir is not None else None
    config_years = set(config.years)

    contracts: list[Contract] = []
    specs_map: dict[str, dict[str, Any]] = {}
    probes_failed: list[dict[str, Any]] = []

    # On-disk resolved specs (idempotence: a re-run performs no ISS probes).
    on_disk: dict[str, dict[str, Any]] = {}
    if persist and specs_dir.is_dir():
        for spec_file in sorted(specs_dir.glob("*.json")):
            name = spec_file.name
            if name == PENDING or name.endswith(".manifest.json"):
                continue
            try:
                on_disk[spec_file.stem] = json.loads(
                    spec_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                logger.warning("specs/%s.json unreadable; will re-probe", name)
    specs_map.update(on_disk)

    # -- live universe (ISS listings snapshot) and family references ----------
    live_secids: set[str] = set()
    live_by_assetcode: dict[str, str] = {}
    listing: pd.DataFrame | None = None

    def _ensure_listing() -> None:
        nonlocal listing
        if listing is not None:
            return
        frame = client.get_futures_securities()
        listing = frame
        if frame is None or not len(frame):
            return
        for _, row in frame.iterrows():
            secid = str(row.get("SECID", ""))
            assetcode = str(row.get("ASSETCODE", ""))
            if not secid or assetcode not in config.pool:
                continue
            live_secids.add(secid)
            live_by_assetcode.setdefault(assetcode, secid)

    def _family_reference(assetcode: str) -> tuple[dict[str, Any], str | None]:
        """Live spec of the family, if any: a live candidate or a listing row."""
        for secid in sorted(specs_map):
            sp = specs_map[secid]
            if (sp.get("ASSETCODE") == assetcode
                    and "metadata_source" not in sp
                    and sp.get("LOTVOLUME") is not None):
                return sp, secid
        _ensure_listing()
        ref_secid = live_by_assetcode.get(assetcode)
        if ref_secid is None:
            return {}, None
        try:
            return _load_or_probe_specs(client, ref_secid, specs_dir), ref_secid
        except (PermanentError, DataError) as exc:
            logger.warning("family reference %s unavailable: %s",
                           ref_secid, exc)
            return {}, None

    def _probe_daily_year(secid: str, year: int) -> pd.DataFrame | None:
        """Daily frame for (secid, year); None = probe error (contract skipped).

        Reuses/ persists the Pass-1 ``<secid>_parts/<year>.parquet`` so Pass 1
        does not re-download (spec §3: probe data == Pass 1 data).
        """
        parquet = None
        if daily_root is not None:
            parquet = daily_root / f"{secid}_parts" / f"{year}.parquet"
            if parquet.exists():
                if parquet.stat().st_size == 0:
                    return pd.DataFrame(columns=DAILY_COLUMNS)
                return pd.read_parquet(parquet)
        try:
            frame = client.get_daily_history(secid, year)
        except (PermanentError, DataError) as exc:
            probes_failed.append(
                {"secid": secid, "year": year, "stage": "resolve_daily",
                 "error": f"{type(exc).__name__}: {exc}"}
            )
            return None
        if daily_root is not None and len(frame):
            parquet.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(parquet, index=False)
        return frame

    def resolve_one(
        secid: str,
        assetcode: str,
        year: int | None,
        month: int | None,
        *,
        is_perpetual: bool,
        probe_years: list[int],
    ) -> bool:
        """Resolve a single candidate; True if it exists (stored in specs_map)."""
        if secid in specs_map:
            contracts.append(Contract(secid=secid, assetcode=assetcode,
                                      year=year, month=month,
                                      is_perpetual=is_perpetual))
            return True
        if secid in missing:
            return False
        if not probe_years:
            return False
        frames: dict[int, pd.DataFrame] = {}
        for py in probe_years:
            frame = _probe_daily_year(secid, py)
            if frame is None:
                return False
            frames[py] = frame
        if not any(len(df) for df in frames.values()):
            missing.add(secid)
            return False
        merged = pd.concat(frames.values(), ignore_index=True) if len(frames) > 1 \
            else next(iter(frames.values()))
        dates = pd.to_datetime(merged["TRADEDATE"], errors="coerce").dropna()
        min_date = dates.min().date() if len(dates) else None
        max_date = dates.max().date() if len(dates) else None
        active = sorted(int(y) for y in set(dates.dt.year) if y in config_years)
        _ensure_listing()
        is_live = secid in live_secids
        if is_live:
            try:
                specs = _load_or_probe_specs(client, secid, specs_dir)
            except (PermanentError, DataError) as exc:
                logger.warning("live spec %s unavailable (%s); using family "
                               "defaults", secid, exc)
                specs = None
            if specs is not None:
                specs = dict(specs)
                if min_date is not None:
                    specs["OBSERVED_MIN_TRADEDATE"] = min_date.isoformat()
                    specs["OBSERVED_MAX_TRADEDATE"] = max_date.isoformat()
                specs["ACTIVE_YEARS"] = active
                specs.setdefault("ASSETCODE", assetcode)
                specs_map[secid] = specs
                contracts.append(Contract(secid=secid, assetcode=assetcode,
                                          year=year, month=month,
                                          is_perpetual=is_perpetual))
                return True
        # historical: exists in the data but the metadata endpoint cannot
        # serve it -> family defaults filled in phase 2 below.
        specs_map[secid] = {
            "SECID": secid,
            "ASSETCODE": assetcode,
            "OBSERVED_MIN_TRADEDATE": min_date.isoformat() if min_date else None,
            "OBSERVED_MAX_TRADEDATE": max_date.isoformat() if max_date else None,
            "ACTIVE_YEARS": active,
            "LOTVOLUME": None,
            "BUYSELLFEE": None,
            "INITIALMARGIN": None,
        }
        contracts.append(Contract(secid=secid, assetcode=assetcode, year=year,
                                  month=month, is_perpetual=is_perpetual))
        return True

    for assetcode in config.pool:
        if assetcode in PERPETUAL_ASSETCODES:
            resolve_one(assetcode, assetcode, None, None,
                        is_perpetual=True, probe_years=sorted(config_years))
            continue
        for year in config.years:
            probe_years = sorted({year - 1, year} & config_years)
            for month in sorted(MONTH_CODES):
                secid = candidate_secid(assetcode, year, month)
                resolve_one(secid, assetcode, year, month,
                            is_perpetual=False, probe_years=probe_years)

    # -- phase 2: family-default metadata for historical contracts ------------
    for secid, specs in specs_map.items():
        if secid in on_disk:
            continue
        if "metadata_source" in specs or specs.get("LOTVOLUME") is not None:
            continue
        ref_spec, ref_secid = _family_reference(specs["ASSETCODE"])
        if ref_secid is not None:
            specs["LOTVOLUME"] = ref_spec.get("LOTVOLUME")
            specs["BUYSELLFEE"] = ref_spec.get("BUYSELLFEE")
            specs["INITIALMARGIN"] = ref_spec.get("INITIALMARGIN")
            if not specs.get("SHORTNAME"):
                specs["SHORTNAME"] = ref_spec.get("SHORTNAME")
            specs["metadata_source"] = f"family_reference_live_{ref_secid}"
        else:
            specs["metadata_source"] = "family_reference_missing"

    if persist and missing:
        _save_missing_secids(specs_dir, missing)
    return contracts, specs_map, probes_failed


# ---------------------------------------------------------------------------
# Liquidity ranking (pass 2)
# ---------------------------------------------------------------------------


def family_of(secid: str) -> str:
    """Family = ASSETCODE of a contract (falls back to SECID for perpetuals)."""
    if secid in PERPETUAL_ASSETCODES:
        return secid
    match = _SECD_SUFFIX.match(secid)
    return match.group(1) if match else secid


def rank_liquidity(
    daily_by_secid: dict[str, pd.DataFrame],
    lotvol_by_secid: dict[str, int],
    years: list[int],
) -> pd.DataFrame:
    """Per-family-year liquidity ranking via the turnover proxy.

    ``turnover_rub = CLOSE * VOLUME * LOTVOLUME`` (spec §5; daily has no VALUE).
    Rank by median turnover within (family, year), deterministic ties.
    """
    rows: list[dict[str, Any]] = []
    for secid, frame in daily_by_secid.items():
        if frame is None or frame.empty or "TRADEDATE" not in frame.columns:
            continue
        df = frame.copy()
        if not pd.api.types.is_datetime64_any_dtype(df["TRADEDATE"]):
            df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce")
        df = df.dropna(subset=["TRADEDATE"])
        df["year"] = df["TRADEDATE"].dt.year
        lot = int(lotvol_by_secid.get(secid, 1) or 1)
        close = pd.to_numeric(df["CLOSE"], errors="coerce")
        volume = pd.to_numeric(df["VOLUME"], errors="coerce")
        df["turnover_rub"] = close.fillna(0.0) * volume.fillna(0.0) * lot
        for year, group in df.groupby("year"):
            year = int(year)
            if year not in years:
                continue
            rows.append({
                "secid": secid,
                "family": family_of(secid),
                "year": year,
                "sum_turnover_rub": float(group["turnover_rub"].sum()),
                "median_turnover_rub": float(group["turnover_rub"].median()),
                "mean_volume": float(pd.to_numeric(group["VOLUME"], errors="coerce").mean()),
                "n_days": int(len(group)),
            })
    if not rows:
        return pd.DataFrame(columns=[
            "secid", "family", "year", "sum_turnover_rub",
            "median_turnover_rub", "mean_volume", "n_days", "rank",
        ])
    ranked = pd.DataFrame(rows)
    ranked["rank"] = (
        ranked.groupby(["family", "year"])["median_turnover_rub"]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    return ranked.sort_values(["family", "year", "rank"]).reset_index(drop=True)


def select_top_k(ranked: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Keep the ``top_k`` most liquid contracts per (family, year)."""
    if ranked.empty:
        return ranked.copy()
    return (
        ranked[ranked["rank"] <= int(top_k)]
        .sort_values(["family", "year", "rank"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Candle windowing (pass 3)
# ---------------------------------------------------------------------------


def month_windows(year: int) -> list[tuple[date, date]]:
    """Monthly [start, end] windows for a year (``chunk_by: month``)."""
    windows = []
    for month in range(1, 13):
        last = calendar.monthrange(year, month)[1]
        windows.append((date(year, month, 1), date(year, month, last)))
    return windows


def _fetch_window(
    client: Any,
    secid: str,
    start: date,
    end: date,
    leaf_dir: Path,
    split_on_page_limit: bool,
) -> pd.DataFrame:
    """Fetch 1m candles for [start, end] into ``leaf_dir`` (client manifest +
    our parquet). On PageLimitError the window is split in half and retried
    recursively (spec §2/§6: split, never resume, never silent truncation).

    ``leaf_dir`` is the directory the client writes its manifest into; a leaf
    parquet file lives next to it (``<leaf_dir>.parquet``) for idempotent
    resume. A manifest without a data parquet = incomplete previous ingest.
    """
    leaf_dir = Path(leaf_dir)
    parquet = Path(str(leaf_dir) + ".parquet")
    if parquet.exists():
        if parquet.stat().st_size == 0:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        return pd.read_parquet(parquet)
    if (leaf_dir / "manifest.json").exists():
        raise DataError(
            f"{secid}: chunk {leaf_dir} has a manifest but no data file "
            "(incomplete previous ingest; rerun with a fresh run_id)"
        )
    try:
        frame = client.get_candles(secid, start, end, "1", write_manifest=leaf_dir)
    except PageLimitError:
        days = (end - start).days
        if not split_on_page_limit or days < 2:
            raise
        mid = start + timedelta(days=max(days // 2, 1))
        left_end = mid - timedelta(days=1)
        left = _fetch_window(
            client, secid, start, left_end,
            leaf_dir.parent / f"{start:%Y%m%d}-{left_end:%Y%m%d}",
            split_on_page_limit,
        )
        right = _fetch_window(
            client, secid, mid, end,
            leaf_dir.parent / f"{mid:%Y%m%d}-{end:%Y%m%d}",
            split_on_page_limit,
        )
        frame = pd.concat([left, right], ignore_index=True)
        if len(frame):
            frame = (frame.drop_duplicates(subset="begin")
                          .sort_values("begin")
                          .reset_index(drop=True))
        # Persist the merged window so a repeated pass / resumed run of the
        # same run_id does not re-fetch it (idempotent resume, spec §2/§6).
        frame.to_parquet(parquet, index=False)
        return frame
    except FileExistsError as exc:  # client refused a repeat ingest
        raise DataError(f"{secid}: {exc}") from exc
    frame.to_parquet(parquet, index=False)
    return frame


# ---------------------------------------------------------------------------
# T-Invest crosscheck helpers (pass 4)
# ---------------------------------------------------------------------------


TINKOFF_HISTORY_COLUMNS: tuple[str, ...] = (
    "figi", "time", "open", "high", "low", "close", "volume",
)


def _read_tinkoff_history_csv(path: Path) -> pd.DataFrame:
    """Parse one T-Invest history CSV into ``[time, open, high, low, close, volume]``.

    The bulk archive downloaded by ``get_history_year`` is **semicolon-delimited
    without a header**: ``figi;UTC-ISO-time;open;high;low;close;volume;`` (a
    trailing empty field is dropped). A stray header line is dropped because its
    ``time`` cell fails to parse. A comma-delimited CSV with a header (other
    exporters) is handled as a fallback: the first column is the UTC timestamp.
    """
    names = list(TINKOFF_HISTORY_COLUMNS)
    keep = ("time", "open", "high", "low", "close", "volume")
    try:
        # native T-Invest bulk format (';', no header, 7 fields)
        df = pd.read_csv(path, sep=";", header=None, names=names, usecols=range(7))
        times = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df = df[times.notna()].copy()
        df["time"] = times[times.notna()].to_numpy()
    except Exception:
        # fallback: comma-delimited with a header line
        df = pd.read_csv(path)
        if not df.empty:
            df.columns = [str(c).strip().lower() for c in df.columns]
            if "time" not in df.columns:
                df = df.rename(columns={df.columns[0]: "time"})
            df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=True)
            df = df[df["time"].notna()].copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    present = [c for c in keep if c in df.columns]
    return df[present]


def load_tinkoff_history_year(history_dir: Path | str) -> pd.DataFrame:
    """Load the yearly 1m archive downloaded by ``TinkoffRestClient.get_history_year``.

    The T-Invest archive is semicolon-delimited without a header
    (see :func:`_read_tinkoff_history_csv`). Returns one frame sorted and
    deduplicated on the UTC ``time`` column; columns are lower-cased so
    ``close`` is always addressable regardless of source format.
    """
    history_dir = Path(history_dir)
    frames: list[pd.DataFrame] = []
    for csv_path in sorted(history_dir.glob("*.csv")):
        try:
            df = _read_tinkoff_history_csv(csv_path)
        except Exception as exc:  # noqa: BLE001 - per-file isolation (never kill the run)
            logger.warning("tinkoff history: skipping %s: %s", csv_path.name, exc)
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True)
    out = (out.dropna(subset=["time"])
              .drop_duplicates(subset="time")
              .sort_values("time")
              .reset_index(drop=True))
    return out


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------


def make_run_id(now: datetime | None = None) -> str:
    """``RUN-YYYYMMDD-HHMMSS-<sha7>`` (RULES §4.3)."""
    now = now or datetime.now(timezone.utc)
    return f"RUN-{now:%Y%m%d}-{now:%H%M%S}-{repo_git_sha()}"


def _iso_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).isoformat()
    ts = _to_date(value)
    return _iso_utc(ts)


def write_manifest_json(
    path: Path | str,
    *,
    source: str,
    dataset: str,
    params: dict[str, Any],
    rows: int,
    min_ts: Any,
    max_ts: Any,
    sha256: str,
    schema_version: str = SCHEMA_VERSION,
    git_sha: str | None = None,
    **extra: Any,
) -> Path:
    """Write a combine-style manifest next to a per-artifact dataset.

    Used where the underlying client writes its own per-chunk manifests and we
    need one merged manifest with a custom filename (``<SECID>.manifest.json``,
    ``candles/<SECID>/manifest.json``). Refuses to overwrite (immutability).
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"manifest already exists: {path}")
    doc: dict[str, Any] = {
        "source": source,
        "dataset": dataset,
        "params": params,
        "ingest_ts_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(rows),
        "min_ts_utc": _iso_utc(min_ts),
        "max_ts_utc": _iso_utc(max_ts),
        "sha256": sha256,
        "schema_version": schema_version,
        "git_sha": git_sha or repo_git_sha(),
    }
    doc.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return path


class IngestRun:
    """A single ingest run under one ``run_id``.

    ``data_root`` overrides the default data lake root (tests write to
    fixtures); ``iss_client``/``tinkoff_client`` are injectable mocks.
    """

    def __init__(
        self,
        config: IngestConfig,
        run_id: str,
        *,
        data_root: Path | str | None = None,
        iss_client: Any | None = None,
        tinkoff_client: Any | None = None,
        log_dir: Path | str | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.data_root = Path(data_root) if data_root is not None else PROJECT_ROOT / "data"
        self._iss = iss_client
        self._tinkoff = tinkoff_client
        self.log_path = (Path(log_dir) if log_dir is not None else PROJECT_ROOT / "logs" / "ingest") / f"{run_id}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.failed: list[dict[str, Any]] = []
        self.counters: dict[str, int] = defaultdict(int)
        self._resolutions: tuple[list[Contract], dict[str, dict[str, Any]]] | None = None
        self._resolution_stats: dict[str, Any] | None = None

    # -- clients (lazy; avoids imports/net at construction) -----------------

    def _get_iss(self) -> Any:
        if self._iss is None:
            from nn_robot.data.moex_iss import MoexIssClient

            self._iss = MoexIssClient()
        return self._iss

    def _get_tinkoff(self) -> Any:
        if self._tinkoff is None:
            from nn_robot.data.tinkoff_rest import TinkoffRestClient

            self._tinkoff = TinkoffRestClient()
        return self._tinkoff

    # -- lake paths ---------------------------------------------------------

    def _securities_dir(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "securities" / self.run_id

    def _specs_dir(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "specs" / self.run_id

    def _daily_root(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "daily" / self.run_id

    def _candles_root(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "candles" / self.run_id

    def _liquidity_dir(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "liquidity" / self.run_id

    def _crosscheck_dir(self) -> Path:
        return self.data_root / "raw" / "moex_iss" / "crosscheck" / self.run_id

    # -- logging ------------------------------------------------------------

    def _log(self, event: str, **kw: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **{k: (v if not isinstance(v, Path) else str(v)) for k, v in kw.items()},
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _handle_error(
        self, secid: str, stage: str, exc: BaseException, stop_on_error: bool
    ) -> None:
        record = {"secid": secid, "stage": stage,
                  "error": f"{type(exc).__name__}: {exc}"}
        if record not in self.failed:
            self.failed.append(record)
        self._log("contract_failed", **record)
        if stop_on_error:
            raise exc

    def _get_resolution(
        self, stop_on_error: bool = False,
    ) -> tuple[list[Contract], dict[str, dict[str, Any]]]:
        if self._resolutions is None:
            contracts, specs, probes_failed = resolve_contracts(
                self.config, self._get_iss(), self._specs_dir(),
                self._daily_root(),
            )
            for probe in probes_failed:
                self.failed.append(probe)
                self._log("probe_failed", **probe)
                if stop_on_error:
                    raise PermanentError(probe["error"])
            n_hist = sum(
                1 for sp in specs.values()
                if str(sp.get("metadata_source", "")).startswith(
                    "family_reference_live_")
            )
            self._resolutions = (contracts, specs)
            self._resolution_stats = {
                "contracts_total": len(contracts),
                "contracts_live": len(contracts) - n_hist,
                "contracts_historical": n_hist,
            }
        return self._resolutions

    # -- pass 0 -------------------------------------------------------------

    def _pass0(self, stop_on_error: bool) -> None:
        contracts, specs = self._get_resolution(stop_on_error)
        sec_dir = self._securities_dir()
        securities_parquet = sec_dir / "securities.parquet"
        if securities_parquet.exists() or (sec_dir / "manifest.json").exists():
            self.counters["securities_skipped"] += 1
            self._log("dataset_skipped", pass_no=0, dataset="securities")
        else:
            frame = self._get_iss().get_futures_securities(write_manifest=sec_dir)
            frame = (frame.drop_duplicates(subset="SECID")
                         .sort_values("SECID")
                         .reset_index(drop=True))
            frame.to_parquet(securities_parquet, index=False)
            self.counters["securities_rows"] = int(len(frame))
            self._log("securities_ok", pass_no=0, rows=len(frame))

        specs_dir = self._specs_dir()
        for secid in specs:
            target = specs_dir / f"{secid}.json"
            if target.exists():
                self.counters["specs_skipped"] += 1
                self._log("contract_skipped", pass_no=0, secid=secid,
                          dataset="specs")
                continue
            try:
                specs_dir.mkdir(parents=True, exist_ok=True)
                text = json.dumps(specs[secid], ensure_ascii=False,
                                  indent=2, default=str) + "\n"
                target.write_text(text, encoding="utf-8")
                write_manifest_json(
                    specs_dir / f"{secid}.manifest.json",
                    source="moex_iss",
                    dataset="security_specs",
                    params={"secid": secid},
                    rows=1,
                    min_ts=specs[secid].get("FRSTTRADE"),
                    max_ts=specs[secid].get("LASTTRADEDATE"),
                    sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    git_sha=repo_git_sha(),
                    secid=secid,
                )
                self.counters["specs"] += 1
                self._log("contract_ok", pass_no=0, secid=secid, dataset="specs")
            except DataError as exc:
                self._handle_error(secid, "pass0_specs", exc, stop_on_error)
            except FileExistsError as exc:  # manifest raced with another pass
                self._handle_error(secid, "pass0_specs", exc, stop_on_error)
            except Exception as exc:  # noqa: BLE001 - per-contract isolation
                self._handle_error(secid, "pass0_specs", exc, stop_on_error)

    # -- pass 1 -------------------------------------------------------------

    def _pass1(self, stop_on_error: bool) -> None:
        contracts, specs = self._get_resolution(stop_on_error)
        daily_root = self._daily_root()
        for contract in contracts:
            secid = contract.secid
            combined = daily_root / f"{secid}.parquet"
            if combined.exists():
                self.counters["daily_skipped"] += 1
                self._log("contract_skipped", pass_no=1, secid=secid,
                          dataset="daily")
                continue
            years = sorted(active_years(contract, self.config.years, specs))
            if not years:
                self._log("contract_skipped", pass_no=1, secid=secid,
                          dataset="daily", reason="no_active_years")
                continue
            parts = daily_root / f"{secid}_parts"
            frames: list[pd.DataFrame] = []
            ok = True
            for year in years:
                year_parquet = parts / f"{year}.parquet"
                if year_parquet.exists():
                    if year_parquet.stat().st_size == 0:
                        frames.append(pd.DataFrame(columns=DAILY_COLUMNS))
                    else:
                        frames.append(pd.read_parquet(year_parquet))
                    continue
                year_dir = parts / str(year)
                if (year_dir / "manifest.json").exists():
                    self._handle_error(
                        secid, "pass1_daily",
                        DataError(
                            f"{secid}/{year}: manifest exists but no daily "
                            "parquet (incomplete ingest; rerun with a fresh run_id)"
                        ),
                        stop_on_error,
                    )
                    ok = False
                    break
                try:
                    frame = self._get_iss().get_daily_history(
                        secid, year, write_manifest=year_dir
                    )
                    frame.to_parquet(year_parquet, index=False)
                    frames.append(frame)
                    self.counters["daily_year_rows"] += int(len(frame))
                    self._log("year_ok", pass_no=1, secid=secid, year=year,
                              rows=len(frame))
                except FileExistsError as exc:
                    self._handle_error(secid, "pass1_daily",
                                       DataError(f"{secid}/{year}: {exc}"),
                                       stop_on_error)
                    ok = False
                    break
                except Exception as exc:  # noqa: BLE001 - per-contract isolation
                    self._handle_error(secid, "pass1_daily", exc, stop_on_error)
                    ok = False
                    break
            if not ok:
                self._log("contract_partial", pass_no=1, secid=secid)
                continue
            combined_df = pd.concat(
                frames, ignore_index=True
            ) if frames else pd.DataFrame(columns=DAILY_COLUMNS)
            if not combined_df.empty:
                combined_df = (combined_df
                               .drop_duplicates(subset="TRADEDATE")
                               .sort_values("TRADEDATE")
                               .reset_index(drop=True))
            daily_root.mkdir(parents=True, exist_ok=True)
            combined_df.to_parquet(combined, index=False)
            digest = sha256_file(combined)
            write_manifest_json(
                daily_root / f"{secid}.manifest.json",
                source="moex_iss",
                dataset="daily_history_combined",
                params={"secid": secid, "years": years},
                rows=len(combined_df),
                min_ts=combined_df["TRADEDATE"].min() if len(combined_df) else None,
                max_ts=combined_df["TRADEDATE"].max() if len(combined_df) else None,
                sha256=digest,
                git_sha=repo_git_sha(),
                secid=secid,
            )
            self.counters["daily_ok"] += 1
            self._log("contract_ok", pass_no=1, secid=secid,
                      dataset="daily", rows=len(combined_df), years=years)

    # -- pass 2 -------------------------------------------------------------

    def _load_secid_to_lotvol(self, stop_on_error: bool = False) -> dict[str, int]:
        lotvol: dict[str, int] = {}
        securities_parquet = self._securities_dir() / "securities.parquet"
        if securities_parquet.exists():
            sec = pd.read_parquet(securities_parquet)
            if len(sec) and "LOTVOLUME" in sec.columns:
                for _, row in sec.iterrows():
                    try:
                        lotvol[str(row["SECID"])] = int(row["LOTVOLUME"])
                    except (TypeError, ValueError, KeyError):
                        pass
        _, specs = self._get_resolution(stop_on_error)
        for secid, sp in specs.items():
            if secid not in lotvol:
                try:
                    lotvol[secid] = int(sp.get("LOTVOLUME") or 1)
                except (TypeError, ValueError):
                    lotvol[secid] = 1
        return lotvol

    def _load_daily_lake(self) -> dict[str, pd.DataFrame]:
        daily_root = self._daily_root()
        daily_root.mkdir(parents=True, exist_ok=True)
        out: dict[str, pd.DataFrame] = {}
        for parquet in daily_root.glob("*.parquet"):
            out[parquet.stem] = pd.read_parquet(parquet)
        return out

    def _pass2(self, stop_on_error: bool = False) -> pd.DataFrame:
        daily = self._load_daily_lake()
        lotvol = self._load_secid_to_lotvol(stop_on_error)
        ranked = rank_liquidity(daily, lotvol, self.config.years)
        selection = select_top_k(ranked, self.config.top_k_per_family_year)
        liq_dir = self._liquidity_dir()
        liq_dir.mkdir(parents=True, exist_ok=True)
        ranked.to_csv(liq_dir / "rankings.csv", index=False)
        selection.to_csv(liq_dir / "selection.csv", index=False)
        manifest_path = liq_dir / "selection.json"
        if not manifest_path.exists():
            digest = hashlib.sha256(
                selection.to_csv(index=False).encode("utf-8")
            ).hexdigest()
            write_manifest_json(
                manifest_path,
                source="moex_iss",
                dataset="liquidity_selection",
                params={"top_k_per_family_year": self.config.top_k_per_family_year,
                        "years": self.config.years},
                rows=len(selection),
                min_ts=None,
                max_ts=None,
                sha256=digest,
                git_sha=repo_git_sha(),
                families=(sorted(selection["family"].unique().tolist())
                          if not selection.empty else []),
            )
        self.counters["selected"] = int(len(selection))
        self._log("selection_ok", pass_no=2, rows=len(selection),
                  families=(sorted(selection["family"].unique().tolist())
                            if not selection.empty else []))
        return selection

    def _load_selection(self) -> pd.DataFrame | None:
        csv_path = self._liquidity_dir() / "selection.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)
        return None

    # -- pass 3 -------------------------------------------------------------

    def _ingest_contract_candles(self, secid: str, stop_on_error: bool) -> None:
        contracts, specs = self._get_resolution(stop_on_error)
        contract = next((c for c in contracts if c.secid == secid), None)
        if contract is None:
            self._handle_error(
                secid, "pass3_candles",
                DataError(f"{secid}: not a resolved starter-pool contract"),
                stop_on_error,
            )
            return
        years = sorted(active_years(contract, self.config.years, specs))
        if not years:
            self._log("contract_skipped", pass_no=3, secid=secid,
                      dataset="candles", reason="no_active_years")
            return
        cdir = self._candles_root() / secid
        target = cdir / "1m.parquet"
        if target.exists():
            self.counters["candles_skipped"] += 1
            self._log("contract_skipped", pass_no=3, secid=secid,
                      dataset="candles")
            return
        frames: list[pd.DataFrame] = []
        ok = True
        for year in years:
            for start, end in month_windows(year):
                leaf_dir = cdir / f"{year:04d}" / f"{start:%Y%m%d}-{end:%Y%m%d}"
                try:
                    frame = _fetch_window(
                        self._get_iss(), secid, start, end, leaf_dir,
                        self.config.split_on_page_limit,
                    )
                    frames.append(frame)
                    self.counters["candle_chunks_ok"] += 1
                    self._log("window_ok", pass_no=3, secid=secid, year=year,
                              start=start.isoformat(), end=end.isoformat(),
                              rows=len(frame))
                except DataError as exc:
                    self._handle_error(secid, "pass3_candles", exc,
                                       stop_on_error)
                    ok = False
                    break
                except Exception as exc:  # noqa: BLE001 - per-contract isolation
                    self._handle_error(secid, "pass3_candles", exc,
                                       stop_on_error)
                    ok = False
                    break
            if not ok:
                break
        if ok:
            combined = pd.concat(
                frames, ignore_index=True
            ) if frames else pd.DataFrame(columns=CANDLE_COLUMNS)
            if not combined.empty:
                combined = (combined
                            .drop_duplicates(subset="begin")
                            .sort_values("begin")
                            .reset_index(drop=True))
            cdir.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(target, index=False)
            digest = sha256_file(target)
            write_manifest_json(
                cdir / "manifest.json",
                source="moex_iss",
                dataset="candles_1m",
                params={"secid": secid, "years": years,
                        "chunk_by": self.config.chunk_by,
                        "split_on_page_limit": self.config.split_on_page_limit},
                rows=len(combined),
                min_ts=combined["begin"].min() if len(combined) else None,
                max_ts=combined["begin"].max() if len(combined) else None,
                sha256=digest,
                git_sha=repo_git_sha(),
                secid=secid,
            )
            self.counters["candles_ok"] += 1
            self._log("contract_ok", pass_no=3, secid=secid,
                      dataset="candles", rows=len(combined), years=years)
        else:
            self._log("contract_partial", pass_no=3, secid=secid)

    def _contract_years(self, secid: str, stop_on_error: bool = False) -> list[int]:
        contracts, specs = self._get_resolution(stop_on_error)
        contract = next((c for c in contracts if c.secid == secid), None)
        if contract is None:
            return []
        return sorted(active_years(contract, self.config.years, specs))

    def _pass3(self, stop_on_error: bool) -> None:
        selection = self._load_selection()
        if selection is None or selection.empty:
            self._log("pass_auto", pass_no=2,
                      reason="pass-2 selection missing; computing from lake")
            selection = self._pass2(stop_on_error)
        if selection.empty:
            self._log("selection_empty", pass_no=3)
            return
        secids = list(dict.fromkeys(str(s) for s in selection["secid"].tolist()))
        cap = self.config.max_contracts_candles
        if cap is not None:
            secids = secids[: int(cap)]
        for secid in secids:
            self._ingest_contract_candles(secid, stop_on_error)

    # -- pass 4 -------------------------------------------------------------

    def _pass4(self, stop_on_error: bool, crosscheck: bool) -> list[dict[str, Any]]:
        if not crosscheck:
            self._log("pass_skipped", pass_no=4, reason="--crosscheck not set")
            return []
        if not self.config.crosscheck_sample:
            self._log("pass_skipped", pass_no=4, reason="crosscheck_sample empty")
            return []
        tinkoff = self._get_tinkoff()
        futures = tinkoff.get_instruments_futures()
        figi_by_ticker: dict[str, str] = {}
        if len(futures):
            for _, row in futures.iterrows():
                ticker = str(row.get("ticker", ""))
                if ticker:
                    figi_by_ticker[ticker.lower()] = str(row.get("figi", ""))
        results: list[dict[str, Any]] = []
        for assetcode, suffix in self.config.crosscheck_sample:
            secid = f"{assetcode}{suffix}"
            years = self._contract_years(secid, stop_on_error)
            if not years:
                self._log("crosscheck_no_active_years", pass_no=4, secid=secid)
                results.append({"secid": secid, "status": "no_active_years"})
                continue
            year = max(years)  # contract's own (latest) trading year in cfg
            figi = figi_by_ticker.get(secid.lower())
            if not figi:
                self._log("crosscheck_no_figi", pass_no=4, secid=secid)
                results.append({"secid": secid, "year": year,
                                "status": "no_figi"})
                continue
            self._ingest_contract_candles(secid, stop_on_error)
            iss_parquet = self._candles_root() / secid / "1m.parquet"
            iss_frame = (pd.read_parquet(iss_parquet)
                         if iss_parquet.exists()
                         else pd.DataFrame(columns=CANDLE_COLUMNS))
            if not iss_frame.empty:
                iss_frame = iss_frame[
                    pd.to_datetime(iss_frame["begin"], utc=True).dt.year == year
                ]
            if iss_frame.empty:
                self._log("crosscheck_no_iss", pass_no=4, secid=secid,
                          year=year)
                results.append({"secid": secid, "year": year,
                                "status": "no_iss_data"})
                continue
            try:
                history_dir = tinkoff.get_history_year(figi, year)
            except FileExistsError:
                history_dir = self.data_root / "raw" / "tinkoff" / "history" / figi / str(year)
            except Exception as exc:  # noqa: BLE001 - per-sample isolation
                self._handle_error(secid, "pass4_tinkoff_history", exc,
                                   stop_on_error)
                continue
            tinkoff_frame = load_tinkoff_history_year(history_dir)
            if tinkoff_frame.empty:
                self._log("crosscheck_no_tinkoff", pass_no=4, secid=secid,
                          year=year)
                results.append({"secid": secid, "year": year,
                                "status": "no_tinkoff_data"})
                continue
            iss = iss_frame[["begin", "open", "high", "low", "close"]].rename(
                columns={"open": "iss_open", "high": "iss_high", "low": "iss_low",
                         "close": "iss_close"})
            tink = tinkoff_frame[["time", "open", "high", "low", "close"]].rename(
                columns={"time": "begin", "open": "tinkoff_open", "high": "tinkoff_high",
                         "low": "tinkoff_low", "close": "tinkoff_close"})
            common = pd.merge(iss, tink, on="begin", how="inner")
            if common.empty:
                self._log("crosscheck_no_common", pass_no=4, secid=secid,
                          year=year)
                results.append({"secid": secid, "year": year,
                                "status": "no_common_bars"})
                continue
            iss_close = pd.to_numeric(common["iss_close"], errors="coerce")
            tink_close = pd.to_numeric(common["tinkoff_close"], errors="coerce")
            common = common[iss_close.ne(0)]
            common["diff_pct"] = (
                (tink_close - iss_close) / iss_close * 100.0
            ).fillna(0.0)
            evidence_dir = self._crosscheck_dir()
            evidence_dir.mkdir(parents=True, exist_ok=True)
            evidence = evidence_dir / f"{secid}-{year}.parquet"
            common.to_parquet(evidence, index=False)
            metrics = {
                "secid": secid,
                "year": year,
                "figi": figi,
                "n_common": int(len(common)),
                "max_diff_pct": float(common["diff_pct"].abs().max())
                                 if len(common) else 0.0,
                "mean_diff_pct": float(common["diff_pct"].mean())
                                 if len(common) else 0.0,
                "evidence": str(evidence),
            }
            results.append(metrics)
            self.counters["crosscheck_samples"] += 1
            self._log("crosscheck_ok", pass_no=4, **metrics)
        return results

    # -- top level ----------------------------------------------------------

    def run(
        self,
        passes: list[int] | tuple[int, ...] | None = None,
        *,
        crosscheck: bool = False,
        stop_on_error: bool = False,
    ) -> dict[str, Any]:
        """Run the requested passes under ``run_id`` and return a summary.

        The summary (report schema) is stable:
        ``{run_id, status, passes, crosscheck, config, datasets, n_failed,
        failed, log}``.
        """
        passes = list(passes) if passes is not None else [0, 1, 2, 3]
        unknown = [p for p in passes if p not in (0, 1, 2, 3, 4)]
        if unknown:
            raise ValueError(f"unknown passes: {unknown} (allowed 0..4)")
        self._log("run_start", passes=passes, crosscheck=bool(crosscheck),
                  config=self.config.model_dump(mode="json"))
        status = "ok"
        try:
            for pass_no in passes:
                self._log("pass_start", pass_no=pass_no)
                if pass_no == 0:
                    self._pass0(stop_on_error)
                elif pass_no == 1:
                    self._pass1(stop_on_error)
                elif pass_no == 2:
                    self._pass2(stop_on_error)
                elif pass_no == 3:
                    self._pass3(stop_on_error)
                elif pass_no == 4:
                    self._pass4(stop_on_error, crosscheck)
                self._log("pass_end", pass_no=pass_no,
                          status="ok")
        except Exception as exc:  # noqa: BLE001 - recorded as failure/abort
            self._log("run_aborted", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if self.failed:
                status = "partial"
            self._log("run_end", status=status,
                      failed_count=len(self.failed))
        summary: dict[str, Any] = {
            "run_id": self.run_id,
            "status": status,
            "passes": passes,
            "crosscheck": bool(crosscheck),
            "config": self.config.model_dump(mode="json"),
            "datasets": dict(self.counters),
            "n_failed": len(self.failed),
            "failed": list(self.failed),
            "log": str(self.log_path),
        }
        if self._resolution_stats is not None:
            summary["resolution"] = dict(self._resolution_stats)
        return summary


__all__ = [
    "MONTH_CODES",
    "PERPETUAL_ASSETCODES",
    "DAILY_COLUMNS",
    "CANDLE_COLUMNS",
    "IngestConfig",
    "Contract",
    "IngestRun",
    "candidate_secid",
    "is_active_in",
    "active_years",
    "resolve_contracts",
    "family_of",
    "rank_liquidity",
    "select_top_k",
    "month_windows",
    "make_run_id",
    "load_tinkoff_history_year",
    "write_manifest_json",
]
