"""V2 ISS ingest pipeline (PROJECT_PLAN_V2, T2).

Extends the frozen v1 MOEX ISS lake to the V2 rolling front-contract universe
in deterministic stages (spec/CLI ``scripts/ingest_front.py``):

- ``resolve``: candidate grid per family (real SECID-prefix + month code + year
  digit, validated against the live ISS listings = ASSETCODE match,
  LASTTRADEDATE >= family ``since``) -> ``candidates.parquet``.
- ``daily``:   ``get_daily_history`` per candidate of the families NOT in the
  frozen v1 lake (SV, EU, AF, LK, PT, PD, MMI, NA, SF) -> NEW lake
  ``data/raw/moex_iss_v2/<run_id>/daily/<SECID>.parquet``. Families already
  present in v1 are reused (v1 daily dirs load at the ``front`` stage; ``later
  wins`` on SECID collisions).
- ``specs``:   listing snapshot + per-contract ``get_security_specs`` for live
  contracts (true metadata; expired contracts are served by no ISS metadata
  endpoint, so their expiry comes from observed daily data at ``front``).
- ``front``:   merge v1+v2 daily lakes, ``build_front_calendar`` ->
  ``data/reference/front_v2/<run_id>/front_calendar.parquet``.
- ``candles``: ``get_candles`` per month window for every distinct front
  contract (layout mirrors v1: ``<SECID>/<YYYY>/<from>-<to>.parquet`` +
  ``<SECID>/1m.parquet``).
- ``qa``:      1m coverage >= ``coverage_min`` per (front contract, year),
  OHLC invariants, duplicate/monotonic checks, ISS<->T-Invest REST sample
  cross-check, per-dataset manifest + SHA256 + ``run.json``.

No network at import time; clients are injected so unit tests mock them.
Deterministic byte-level output (sorted rows, no randomness, fixed seeds).
Paths are project-root-relative; nothing is written outside the project.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from nn_robot.data.ingest import (
    CANDLE_COLUMNS,
    MONTH_CODES,
    make_run_id,
    month_windows,
    write_manifest_json,
)
from nn_robot.data.moex_iss import DAILY_HISTORY_COLUMNS
from nn_robot.data.front_v2 import (
    MONTH_CODES as _V2_MONTH_CODES,
    UniverseV2Config,
    build_front_calendar,
    config_sha256,
    coverage_report,
    family_candidates,
    load_daily_lake,
)
from nn_robot.data.transport import (
    PROJECT_ROOT,
    DataError,
    PageLimitError,
    PermanentError,
    repo_git_sha,
    sha256_file,
    write_manifest,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0"
V2_LAKE = "moex_iss_v2"

# Trailing <month-code><digit> suffix, e.g. SiZ6 -> ('Z', '6').
_SUFFIX = re.compile(r"^.*([FGHJKMNQUVXZ])([0-9])$")
_MONTH_CODE_TO_N: dict[str, int] = {
    code: n for n, code in _V2_MONTH_CODES.items()
}

# Interval string understood by the T-Invest MarketDataService candles endpoint.
TINKOFF_1MIN = "1"  # REST enum CANDLE_INTERVAL_1_MIN; "1min" is not valid for the REST API

STAGES: tuple[str, ...] = (
    "resolve", "daily", "specs", "front", "candles", "qa",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class CrosscheckConfig(BaseModel):
    """ISS<->T-Invest REST cross-check sample parameters (T2 QA)."""

    sample_size: int = Field(default=5, ge=0)
    days_per_sample: int = Field(default=5, ge=1)
    max_diff_pct: float = Field(default=0.05, ge=0.0)
    tolerance: float = Field(default=1e-9, ge=0.0)


class IngestV2Config(BaseModel):
    """Parameters of a V2 ingest run (configs/ingest_v2.yaml)."""

    universe_config: str = "configs/universe_v2.yaml"
    # Output lake directory name under ``<data_root>/raw/`` (``moex_iss_v2`` by
    # default; the T1/A5 daily re-ingest uses ``moex_iss_v3``). Changed runs
    # write to a NEW root and never touch the frozen v1/v2 lakes on disk.
    lake: str = Field(default="moex_iss_v2")
    years: list[int] = Field(
        min_length=1, default_factory=lambda: list(range(2019, 2027)))
    v1_daily_dirs: list[str] = Field(default_factory=list)
    v1_candles_dirs: list[str] = Field(default_factory=list)
    reuse_daily: bool = True
    # families fetched into the NEW v2 daily lake; the families already
    # present in the frozen v1 lake are excluded and reused at the front stage.
    daily_families: list[str] = Field(default_factory=list)
    chunk_by: str = "month"
    split_on_page_limit: bool = True
    coverage_min: float = Field(default=0.95, ge=0.0, le=1.0)
    max_candidates_daily: int | None = None
    max_contracts_candles: int | None = None
    crosscheck: CrosscheckConfig = Field(default_factory=CrosscheckConfig)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "IngestV2Config":
        """Load ``configs/ingest_v2.yaml`` (root resolved from module path)."""
        cfg_path = (
            Path(path) if path is not None
            else PROJECT_ROOT / "configs" / "ingest_v2.yaml"
        )
        if not cfg_path.is_file():
            raise FileNotFoundError(f"ingest_v2 config not found: {cfg_path}")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: expected a top-level mapping")
        return cls.model_validate(raw)

    def universe(self) -> UniverseV2Config:
        universe_path = Path(self.universe_config)
        if not universe_path.is_absolute():
            universe_path = PROJECT_ROOT / universe_path
        return UniverseV2Config.from_yaml(universe_path)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _quotation_to_float(value: Any) -> float | None:
    """Decode a T-Invest REST Quotation (``{"units", "nano"}``) to a float.

    ``get_candles`` returns OHLC as Quotation objects; a raw dict would make
    ``pd.to_numeric`` yield NaN and silently disable the ISS<->T-Invest
    comparison. Plain numeric values pass through unchanged.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        try:
            units = float(value.get("units", 0))
            nano = float(value.get("nano", 0))
        except (TypeError, ValueError):
            return None
        return units + nano / 1_000_000_000.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _secid_ymd(secid: str) -> tuple[int, int] | None:
    """``(month, last_digit)`` from the trailing suffix, or None (e.g. SiZ6)."""
    match = _SUFFIX.match(str(secid))
    if match is None:
        return None
    month = _MONTH_CODE_TO_N.get(match.group(1))
    if month is None:
        return None
    return month, int(match.group(2))


def _is_perpetual_style(secid: str) -> bool:
    """True if the SECID has no month+digit suffix (perpetual)."""
    return _secid_ymd(secid) is None


def _family_for_listing(
    cfg: UniverseV2Config, secid: str, assetcode: str
) -> Any:
    """Family whose real prefix and ASSETCODE own this listing SECID, else None.

    Used to validate historical prefix assumptions against the live ISS
    listing (the plan's "ASSETCODE match" identity check).
    """
    for fam in cfg.families:
        if (secid.startswith(fam.secid_prefix)
                and assetcode == fam.assetcode
                and _secid_ymd(secid) is not None):
            return fam
    return None


def _listing_last_tradedate(row: Any, cfg: UniverseV2Config,
                            fam: Any) -> date | None:
    """LASTTRADEDATE of a listing row, or None if missing/not a date."""
    raw = row.get("LASTTRADEDATE") if hasattr(row, "get") else None
    if raw is None or str(raw).strip() == "":
        return None
    parsed = pd.to_datetime(str(raw), errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def _clean_frame(df: pd.DataFrame, columns: list[str],
                 sort_col: str) -> pd.DataFrame:
    """Naive/coerced frame with required columns, deduped and sorted."""
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = pd.NA
    if sort_col in out.columns:
        out = out.dropna(subset=[sort_col]).drop_duplicates(subset=[sort_col])
        out = out.sort_values(sort_col).reset_index(drop=True)
    return out


def _to_daily_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a daily frame to the full :data:`DAILY_HISTORY_COLUMNS` schema.

    Any column the ISS response omitted for a contract is padded with NaN and
    reordered into the canonical sequence, so every ``daily/<SECID>.parquet``
    of a re-ingest carries the enriched columns (T1/A5).
    """
    out = df.copy()
    for col in DAILY_HISTORY_COLUMNS:
        if col not in out.columns:
            out[col] = float("nan")
    return out.reindex(columns=DAILY_HISTORY_COLUMNS)


# Enriched daily columns added by the T1/A5 re-ingest to the 7-column core.
DAILY_EXTRA_COLUMNS: list[str] = [
    "SETTLEPRICE", "WAPRICE", "NUMTRADES", "OPENPOSITIONVALUE",
]
# T1 acceptance thresholds: each enriched column is present in >=99% of the
# daily parquet files and its row-weighted NaN share is <=1%.
DAILY_QA_CONTRACTS_MIN: float = 0.99
DAILY_QA_NAN_MAX: float = 0.01


def daily_columns_qa(
    daily_dir: Path | str,
    *,
    contracts_min: float = DAILY_QA_CONTRACTS_MIN,
    nan_max: float = DAILY_QA_NAN_MAX,
) -> dict[str, Any]:
    """QA the enriched daily columns of one daily lake RUN (T1/A5).

    Scans ``daily_dir/*.parquet`` (per-SECID files; the ``manifest.json`` index
    is not a data file), and for each column of :data:`DAILY_EXTRA_COLUMNS`
    computes the fraction of contracts where the column is present and the
    row-weighted fraction of NaN cells. The **gate NaN metric is the NaN share
    on trading rows only** (``VOLUME > 0``): ISS serves ``WAPRICE`` as null on
    days with no trades, so overall NaN on zero-volume days is a market-data
    fact, not a pipeline gap (v3 re-ingest: WAPRICE overall 14.7% NaN, 100% on
    zero-volume rows, 0% on trading rows). A contract without the column counts
    as fully NaN. Returns a dict with per-column stats plus ``pass`` =
    presence >= ``contracts_min`` and nan_frac_traded <= ``nan_max`` for every
    enriched column; ``nan_frac`` (overall) stays as a raw diagnostic. Read-only
    and deterministic.
    """
    daily_dir = Path(daily_dir)
    files = sorted(p for p in daily_dir.glob("*.parquet"))
    stats: dict[str, dict[str, int]] = {
        col: {"contracts": 0, "contracts_with_col": 0,
              "n_total": 0, "n_nan": 0,
              "n_traded": 0, "n_nan_traded": 0}
        for col in DAILY_EXTRA_COLUMNS
    }
    read_errors: list[str] = []
    for path in files:
        try:
            df = pd.read_parquet(path)
        except Exception as exc:  # noqa: BLE001 - per-file isolation
            read_errors.append(f"{path.name}: {type(exc).__name__}")
            continue
        n = int(len(df))
        if n == 0:
            continue
        traded = (pd.to_numeric(df["VOLUME"], errors="coerce").fillna(0) > 0)
        n_traded = int(traded.sum())
        for col in DAILY_EXTRA_COLUMNS:
            st = stats[col]
            st["contracts"] += 1
            st["contracts_with_col"] += int(col in df.columns)
            st["n_total"] += n
            st["n_traded"] += n_traded
            if col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce")
                st["n_nan"] += int(s.isna().sum())
                st["n_nan_traded"] += int(s.isna()[traded].sum())
            else:
                st["n_nan"] += n  # missing column == fully NaN
                st["n_nan_traded"] += n_traded
    columns: dict[str, Any] = {}
    ok = True
    for col in DAILY_EXTRA_COLUMNS:
        st = stats[col]
        presence = (st["contracts_with_col"] / st["contracts"]
                    if st["contracts"] else 0.0)
        nan_frac = (st["n_nan"] / st["n_total"] if st["n_total"] else 0.0)
        nan_frac_traded = (st["n_nan_traded"] / st["n_traded"]
                           if st["n_traded"] else 0.0)
        col_ok = bool(presence >= contracts_min and nan_frac_traded <= nan_max)
        ok = ok and col_ok
        columns[col] = {
            "contracts": st["contracts"],
            "contracts_with_col": st["contracts_with_col"],
            "presence": round(presence, 6),
            "n_total": st["n_total"],
            "n_nan": st["n_nan"],
            "nan_frac": round(nan_frac, 6),
            "n_traded": st["n_traded"],
            "n_nan_traded": st["n_nan_traded"],
            "nan_frac_traded": round(nan_frac_traded, 6),
            "pass": col_ok,
        }
    total_n = sum(st["n_total"] for st in stats.values())
    total_nan = sum(st["n_nan"] for st in stats.values())
    total_traded = sum(st["n_traded"] for st in stats.values())
    total_nan_traded = sum(st["n_nan_traded"] for st in stats.values())
    return {
        "daily_dir": str(daily_dir),
        "contracts": len(files),
        "rows_total": total_n,
        "contracts_min": contracts_min,
        "nan_max": nan_max,
        "nan_frac_all": round(total_nan / total_n, 6) if total_n else 0.0,
        "rows_traded": total_traded,
        "nan_frac_all_traded": (round(total_nan_traded / total_traded, 6)
                                if total_traded else 0.0),
        "read_errors": sorted(read_errors),
        "columns": columns,
        "pass": ok,
    }


def _iso_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day,
                        tzinfo=timezone.utc).isoformat()
    return str(value)


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------


class IngestV2Run:
    """A single V2 ingest run under one ``run_id``.

    ``data_root`` overrides the default data lake root for the NEW v2 output
    (tests write to fixtures); ``ref_root`` overrides the reference output root
    (front calendar/coverage). ``iss_client``/``tinkoff_client`` are injectable
    mocks. ``dry_run`` plans the network & writes without performing them.
    """

    def __init__(
        self,
        config: IngestV2Config,
        run_id: str,
        *,
        data_root: Path | str | None = None,
        ref_root: Path | str | None = None,
        iss_client: Any | None = None,
        tinkoff_client: Any | None = None,
        log_dir: Path | str | None = None,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.data_root = Path(data_root) if data_root is not None else PROJECT_ROOT / "data"
        self.ref_root = Path(ref_root) if ref_root is not None else PROJECT_ROOT / "data"
        self.dry_run = bool(dry_run)
        self._iss = iss_client
        self._tinkoff = tinkoff_client
        self.log_path = (
            Path(log_dir) if log_dir is not None
            else PROJECT_ROOT / "logs" / "ingest_v2"
        ) / f"{run_id}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.failed: list[dict[str, Any]] = []
        self.counters: dict[str, int] = defaultdict(int)
        self.plan: list[dict[str, Any]] = []

    # -- clients (lazy; avoids imports/net at construction) ------------------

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

    # -- paths ---------------------------------------------------------------

    def _v2_root(self) -> Path:
        return self.data_root / "raw" / self.config.lake / self.run_id

    def _securities_dir(self) -> Path:
        return self._v2_root() / "securities"

    def _specs_dir(self) -> Path:
        return self._v2_root() / "specs"

    def _daily_root(self) -> Path:
        return self._v2_root() / "daily"

    def _candles_root(self) -> Path:
        return self._v2_root() / "candles"

    def _qa_dir(self) -> Path:
        return self._v2_root() / "qa"

    def _front_dir(self) -> Path:
        return self.ref_root / "reference" / "front_v2" / self.run_id

    def _candidates_path(self) -> Path:
        return self._v2_root() / "candidates.parquet"

    def _resolve_lake_dir(self, value: str | Path) -> Path:
        """Project-root-relative (or absolute) v1 lake path."""
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def _v1_daily_dirs(self) -> list[Path]:
        return [self._resolve_lake_dir(p) for p in self.config.v1_daily_dirs]

    def _v1_candles_dirs(self) -> list[Path]:
        return [self._resolve_lake_dir(p) for p in self.config.v1_candles_dirs]

    # -- logging -------------------------------------------------------------

    def _log(self, event: str, **kw: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **{k: (v if not isinstance(v, Path) else str(v)) for k, v in kw.items()},
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _plan(self, stage: str, detail: str, n: int = 0) -> None:
        self.plan.append({"stage": stage, "detail": detail, "n": int(n)})
        self._log("dry_run", stage=stage, detail=detail, n=int(n))

    def _handle_error(self, secid: str, stage: str, exc: BaseException,
                      stop_on_error: bool) -> None:
        record = {"secid": secid, "stage": stage,
                  "error": f"{type(exc).__name__}: {exc}"}
        if record not in self.failed:
            self.failed.append(record)
        self._log("contract_failed", **record)
        if stop_on_error:
            raise exc

    # -- offline grid --------------------------------------------------------

    def _build_candidates_grid(self, cfg: UniverseV2Config) -> pd.DataFrame:
        """Per-family candidate grid (no network) for ``config.years``."""
        grid = family_candidates(cfg, sorted(set(self.config.years)))
        if not len(grid):
            return grid
        since_map = {fam.asset: (fam.since or cfg.start_date)
                     for fam in cfg.families}
        grid["since"] = grid["asset"].map(
            lambda a: since_map[a].isoformat() if since_map.get(a) else None)
        grid = grid.sort_values(
            ["asset", "year", "month", "secid"]).reset_index(drop=True)
        return grid

    # -- stage 1: resolve ----------------------------------------------------

    def stage_resolve(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Candidate contracts per family from the live listing + the grid."""
        cfg = self.config.universe()
        grid = self._build_candidates_grid(cfg)
        if self.dry_run:
            self._plan("resolve",
                       f"{len(grid)} candidate rows for {len(cfg.families)} "
                       "families (+1 get_futures_securities call)")
            return {"stage": "resolve", "dry_run": True, "rows": int(len(grid))}

        listing = self._get_iss().get_futures_securities()
        listed: dict[str, tuple[Any, Any]] = {}  # secid -> (row, family)
        if listing is not None and len(listing):
            for _, row in listing.iterrows():
                secid = str(row.get("SECID", ""))
                if not secid or _is_perpetual_style(secid):
                    continue
                fam = _family_for_listing(
                    cfg, secid, str(row.get("ASSETCODE", "")))
                if fam is None:
                    continue
                last = _listing_last_tradedate(row, cfg, fam)
                if last is not None and last < (fam.since or cfg.start_date):
                    continue  # fully before the family's listing window
                listed[secid] = (row, fam)
        grid["in_listing"] = grid["secid"].map(lambda s: s in listed)
        grid["assetcode_ok"] = grid["secid"].map(lambda s: s in listed)

        out = self._v2_root()
        out.mkdir(parents=True, exist_ok=True)
        target = self._candidates_path()
        grid.to_parquet(target, index=False)
        digest = hashlib.sha256(
            grid.to_csv(index=False).encode("utf-8")).hexdigest()
        write_manifest(
            out, source="moex_iss_v2", dataset="candidates_v2", url="local",
            params={"universe": cfg.universe},
            rows=len(grid), min_ts=None, max_ts=None, sha256=digest,
            schema_version=SCHEMA_VERSION,
            git_sha=repo_git_sha(),
            families=sorted(set(grid["asset"].tolist())),
            contracts_listed=int(sum(grid["in_listing"])),
        )
        self.counters["candidates_rows"] = int(len(grid))
        self._log("resolve_ok", stage="resolve", rows=len(grid),
                  campaigns=sorted(set(grid["asset"].tolist())))
        return {"stage": "resolve", "rows": int(len(grid)),
                "families": sorted(set(grid["asset"].tolist())),
                "in_listing": int(sum(grid["in_listing"]))}

    def _load_candidates(self) -> pd.DataFrame:
        path = self._candidates_path()
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    # -- stage 2: daily ------------------------------------------------------

    def _fetch_daily_secid(self, secid: str, years: list[int],
                           stop_on_error: bool) -> bool:
        """Fetch+combine daily for one contract; True on success/skip."""
        daily_root = self._daily_root()
        combined = daily_root / f"{secid}.parquet"
        if combined.exists():
            self.counters["daily_skipped"] += 1
            return True
        parts = daily_root / f"{secid}_parts"
        frames: list[pd.DataFrame] = []
        for year in years:
            year_parquet = parts / f"{year}.parquet"
            if year_parquet.exists():
                if year_parquet.stat().st_size == 0:
                    frames.append(pd.DataFrame(columns=DAILY_HISTORY_COLUMNS))
                else:
                    frames.append(pd.read_parquet(year_parquet))
                continue
            try:
                frame = self._get_iss().get_daily_history(secid, year)
            except (PermanentError, DataError) as exc:
                self._handle_error(secid, "daily", exc, stop_on_error)
                return False
            parts.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(year_parquet, index=False)
            frames.append(frame)
            self.counters["daily_year_fetched"] += 1
        combined_df = (pd.concat(frames, ignore_index=True)
                       if frames else pd.DataFrame(columns=DAILY_HISTORY_COLUMNS))
        if not combined_df.empty:
            combined_df = (combined_df
                           .drop_duplicates(subset="TRADEDATE")
                           .sort_values("TRADEDATE")
                           .reset_index(drop=True))
        # T1/A5: pad to the enriched schema so every parquet carries
        # SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE (NaN where absent).
        combined_df = _to_daily_columns(combined_df)
        daily_root.mkdir(parents=True, exist_ok=True)
        combined_df.to_parquet(combined, index=False)
        digest = sha256_file(combined)
        write_manifest_json(
            daily_root / f"{secid}.manifest.json",
            source="moex_iss", dataset="daily_history_v2",
            params={"secid": secid, "years": years, "lake": self.config.lake},
            rows=len(combined_df),
            min_ts=combined_df["TRADEDATE"].min() if len(combined_df) else None,
            max_ts=combined_df["TRADEDATE"].max() if len(combined_df) else None,
            sha256=digest, git_sha=repo_git_sha(), secid=secid,
        )
        self.counters["daily_ok"] += 1
        self._log("daily_ok", stage="daily", secid=secid, years=years,
                  rows=len(combined_df))
        return True

    def _write_daily_manifest(self) -> Path:
        """Per-parquet SHA256 + row-count index at ``daily/manifest.json``."""
        root = self._daily_root()
        target = root / "manifest.json"
        entries: list[dict[str, Any]] = []
        for path in sorted(root.glob("*.parquet")):
            try:
                rows = int(len(pd.read_parquet(path)))
            except Exception:  # noqa: BLE001 - unreadable single file
                rows = 0
            entries.append({"secid": path.stem, "rows": rows,
                            "sha256": sha256_file(path)})
        target.write_text(
            json.dumps({
                "artifact": f"{self.config.lake}_daily",
                "run_id": self.run_id,
                "git_sha": repo_git_sha(),
                "contracts": len(entries),
                "files": entries,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def stage_daily(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Daily history for the NEW families (others are reused from v1)."""
        cfg = self.config.universe()
        candidates = self._load_candidates()
        if not len(candidates):
            candidates = self._build_candidates_grid(cfg)
        families = set(self.config.daily_families)
        if families:
            candidates = candidates[candidates["asset"].isin(families)]
        secids = list(dict.fromkeys(candidates["secid"].tolist()))
        cap = self.config.max_candidates_daily
        if cap is not None:
            secids = secids[: int(cap)]
        if self.dry_run:
            self._plan("daily", f"{len(secids)} daily contracts for families "
                       f"{sorted(families)}", n=len(secids))
            return {"stage": "daily", "dry_run": True, "contracts": len(secids)}

        by_secid = candidates.groupby("secid")[["year", "month"]].apply(
            lambda g: g.to_dict("records")).to_dict()
        ok = 0
        for secid in secids:
            rows = by_secid.get(secid) or []
            years = sorted({y for r in rows for y in (int(r["year"]) - 1,
                                                      int(r["year"]))}
                           & set(self.config.years))
            if self._fetch_daily_secid(str(secid), years, stop_on_error):
                ok += 1
        self._write_daily_manifest()
        return {"stage": "daily", "handled": ok, "total": len(secids),
                "skipped": int(self.counters["daily_skipped"])}

    # -- stage 3: specs ------------------------------------------------------

    def _collect_specs_for_front(self) -> dict[str, dict[str, Any]]:
        """Merged specs for the front calendar (from disk; no network).

        Priority: per-contract spec file -> listing-derived live spec -> {}.
        Missing/expired contracts keep their expiry from observed daily data
        inside ``build_front_calendar``.
        """
        merged: dict[str, dict[str, Any]] = {}
        specs_dir = self._specs_dir()
        if specs_dir.is_dir():
            for spec_file in sorted(specs_dir.glob("*.json")):
                if spec_file.name.endswith(".manifest.json"):
                    continue
                try:
                    merged[spec_file.stem] = json.loads(
                        spec_file.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                    logger.warning("specs/%s unreadable; skipping", spec_file.name)
        listing_parquet = self._securities_dir() / "securities.parquet"
        if listing_parquet.exists():
            listing = pd.read_parquet(listing_parquet)
            if len(listing) and "SECID" in listing.columns:
                for _, row in listing.iterrows():
                    secid = str(row.get("SECID", ""))
                    if not secid or secid in merged:
                        continue
                    merged[secid] = {str(k): v for k, v in row.items()
                                     if str(k) in (
                                         "SECID", "ASSETCODE", "SHORTNAME",
                                         "LOTVOLUME", "INITIALMARGIN",
                                         "MINSTEP", "STEPPRICE", "BUYSELLFEE",
                                         "LASTTRADEDATE", "LASTDELDATE",
                                         "FRSTTRADE")}
                    merged[secid]["metadata_source"] = "listing_snapshot"
        return merged

    def stage_specs(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Listing snapshot + per-contract specs (live contracts only).

        ISS serves metadata only for *live* contracts; expired/historical ones
        return 4xx and are recorded as ``metadata_not_served`` (their expiry is
        derived from observed daily data at the front stage).
        """
        specs_dir = self._specs_dir()
        secs_dir = self._securities_dir()
        if self.dry_run:
            self._plan("specs", "1 get_futures_securities + live-contract "
                       "get_security_specs")
            return {"stage": "specs", "dry_run": True}

        secs_dir.mkdir(parents=True, exist_ok=True)
        listing_parquet = secs_dir / "securities.parquet"
        listing: pd.DataFrame | None = None
        if listing_parquet.exists():
            listing = pd.read_parquet(listing_parquet)
        else:
            listing = self._get_iss().get_futures_securities(
                write_manifest=secs_dir)
            listing = (listing.drop_duplicates(subset="SECID")
                              .sort_values("SECID")
                              .reset_index(drop=True))
            listing.to_parquet(listing_parquet, index=False)
            self.counters["securities_rows"] = int(len(listing))

        cfg = self.config.universe()
        specs_dir.mkdir(parents=True, exist_ok=True)
        missing: list[str] = []
        specs_ok = 0
        # live-contract secids (from the listing) for the family identity set
        live_secids: set[str] = set()
        if listing is not None and len(listing) and "SECID" in listing.columns:
            for _, row in listing.iterrows():
                secid = str(row.get("SECID", ""))
                if not secid:
                    continue
                if _family_for_listing(cfg, secid,
                                       str(row.get("ASSETCODE", ""))) is not None:
                    live_secids.add(secid)
        # also try the contracts resolved with daily data (bounded real set)
        data_secids: set[str] = set()
        for parquet in self._daily_root().glob("*.parquet"):
            data_secids.add(parquet.stem)
        targets = sorted(live_secids | data_secids)
        for secid in targets:
            target = specs_dir / f"{secid}.json"
            if target.exists():
                self.counters["specs_skipped"] += 1
                continue
            try:
                spec = self._get_iss().get_security_specs(secid)
            except (PermanentError, DataError) as exc:
                missing.append(secid)  # historical contract: no metadata served
                self._log("specs_missing", stage="specs", secid=secid,
                          error=f"{type(exc).__name__}")
                continue
            spec.setdefault("SECID", secid)
            text = json.dumps(spec, ensure_ascii=False, indent=2,
                              default=str) + "\n"
            target.write_text(text, encoding="utf-8")
            write_manifest_json(
                specs_dir / f"{secid}.manifest.json",
                source="moex_iss", dataset="security_specs_v2",
                params={"secid": secid},
                rows=1, min_ts=spec.get("FRSTTRADE"),
                max_ts=spec.get("LASTTRADEDATE"),
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                git_sha=repo_git_sha(), secid=secid,
            )
            specs_ok += 1
            self._log("specs_ok", stage="specs", secid=secid)
        if missing:
            (specs_dir / "missing-probes.json").write_text(
                json.dumps(sorted(missing), ensure_ascii=False) + "\n",
                encoding="utf-8")
        self.counters["specs_ok"] = specs_ok
        return {"stage": "specs", "specs_ok": specs_ok,
                "metadata_not_served": len(missing),
                "listing_rows": int(len(listing)) if listing is not None else 0}

    # -- stage 4: front ------------------------------------------------------

    def stage_front(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Merge v1+v2 daily lakes (later wins) + build the front calendar."""
        cfg = self.config.universe()
        daily_dirs = list(self._v1_daily_dirs()) if self.config.reuse_daily else []
        if self._daily_root().is_dir():
            daily_dirs.append(self._daily_root())
        if self.dry_run:
            self._plan("front", f"merge daily lakes {[str(p) for p in daily_dirs]} "
                       "+ build_front_calendar")
            return {"stage": "front", "dry_run": True,
                    "daily_dirs": [str(p) for p in daily_dirs]}

        daily_dirs = [p for p in daily_dirs if p.is_dir()]
        if not daily_dirs:
            raise DataError("stage front: no daily lake directories found; "
                            "run 'daily' first or reuse v1")
        lake = load_daily_lake(daily_dirs)
        if not lake:
            raise DataError("stage front: merged daily lake is empty")
        specs = self._collect_specs_for_front()
        front = build_front_calendar(lake, cfg, specs=specs,
                                     start_date=cfg.start_date)
        out_dir = self._front_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        cal_path = out_dir / "front_calendar.parquet"
        front.to_parquet(cal_path, index=False)
        digest = hashlib.sha256(
            front.to_csv(index=False).encode("utf-8")).hexdigest()
        write_manifest(
            out_dir, source="build_front_universe", dataset="front_calendar_v2",
            url="local", params={"config": str(self.config.universe_config),
                                 "run_id": self.run_id},
            rows=len(front),
            min_ts=front["day"].min() if len(front) else None,
            max_ts=front["day"].max() if len(front) else None,
            sha256=digest, schema_version=SCHEMA_VERSION,
            git_sha=repo_git_sha(),
            daily_lakes=[str(p) for p in daily_dirs],
            config_hash=config_sha256(cfg),
        )
        summary = {
            "run_id": self.run_id,
            "git_sha": repo_git_sha(),
            "config_hash": config_sha256(cfg),
            "daily_dirs": [str(p) for p in daily_dirs],
            "front_rows": int(len(front)),
            "families": int(front["asset"].nunique()) if len(front) else 0,
            "distinct_contracts": int(front["secid"].nunique()) if len(front) else 0,
            "gap_days": int(front["is_gap"].sum()) if len(front) else 0,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        (out_dir / "run.json").write_text(
            json.dumps({
                "artifact": "front_calendar_v2", "run_id": self.run_id,
                "front_calendar.parquet": {"sha256": digest,
                                           "rows": int(len(front))},
                "config_hash": summary["config_hash"],
                "git_sha": summary["git_sha"],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        self.counters["front_rows"] = int(len(front))
        self._log("front_ok", stage="front", rows=len(front), summary=summary)
        return summary

    def _load_front_calendar(self) -> pd.DataFrame:
        cal_path = self._front_dir() / "front_calendar.parquet"
        if not cal_path.exists():
            raise DataError("front calendar missing; run stage 'front' first")
        return pd.read_parquet(cal_path)

    # -- stage 5: candles ----------------------------------------------------

    def _fetch_candle_window(self, secid: str, start: date, end: date,
                             leaf_dir: Path) -> pd.DataFrame:
        """Fetch 1m candles for [start, end] into ``leaf_dir`` (+ leaf parquet).

        Mirrors the v1 pattern: on PageLimitError the window is split in half
        and retried recursively (never silent truncation); a manifest without a
        data parquet is treated as an incomplete previous ingest.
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
                "(incomplete previous ingest; rerun with a fresh run_id)")
        try:
            frame = self._get_iss().get_candles(
                secid, start, end, "1", write_manifest=leaf_dir)
        except PageLimitError:
            days = (end - start).days
            if not self.config.split_on_page_limit or days < 2:
                raise
            mid = start + timedelta(days=max(days // 2, 1))
            left = self._fetch_candle_window(
                secid, start, mid - timedelta(days=1),
                leaf_dir.parent / f"{start:%Y%m%d}-{(mid - timedelta(days=1)):%Y%m%d}")
            right = self._fetch_candle_window(
                secid, mid, end,
                leaf_dir.parent / f"{mid:%Y%m%d}-{end:%Y%m%d}")
            frame = pd.concat([left, right], ignore_index=True)
            if len(frame):
                frame = (frame.drop_duplicates(subset="begin")
                              .sort_values("begin")
                              .reset_index(drop=True))
            parquet.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(parquet, index=False)
            return frame
        parquet.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(parquet, index=False)
        return frame

    def stage_candles(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Fetch 1m candles per distinct front contract (v1 layout)."""
        cfg = self.config.universe()
        try:
            front = self._load_front_calendar()
        except DataError:
            if self.dry_run:
                self._plan("candles",
                           "0 front contracts (front calendar not built in "
                           "dry-run)", n=0)
                return {"stage": "candles", "dry_run": True,
                        "contracts": 0, "windows": 0}
            raise
        if not len(front):
            return {"stage": "candles", "rows": 0}
        sub = front.dropna(subset=["secid"])
        secids = sorted(set(sub["secid"].astype(str).tolist()))
        cap = self.config.max_contracts_candles
        if cap is not None:
            secids = secids[: int(cap)]
        lookup = {secid: sorted(int(y) for y in
                                sub[sub["secid"] == secid]["day"].dt.year.unique())
                  for secid in secids}
        if self.dry_run:
            n_windows = sum(len(month_windows(y)) for years in lookup.values()
                            for y in years)
            self._plan("candles",
                       f"{len(secids)} front contracts, ~{n_windows} month "
                       "windows", n=len(secids))
            return {"stage": "candles", "dry_run": True,
                    "contracts": len(secids), "windows": n_windows}

        croot = self._candles_root()
        handled = 0
        failed = 0
        for secid in secids:
            years = lookup.get(secid, [])
            cdir = croot / secid
            target = cdir / "1m.parquet"
            if target.exists():
                self.counters["candles_skipped"] += 1
                handled += 1
                continue
            frames: list[pd.DataFrame] = []
            ok = True
            for year in years:
                for start, end in month_windows(year):
                    leaf_dir = cdir / f"{year:04d}" / f"{start:%Y%m%d}-{end:%Y%m%d}"
                    try:
                        frame = self._fetch_candle_window(secid, start, end,
                                                          leaf_dir)
                        frames.append(frame)
                        self.counters["candle_chunks_ok"] += 1
                    except (DataError, PermanentError, PageLimitError) as exc:
                        self._handle_error(secid, "candles", exc, stop_on_error)
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                failed += 1
                continue
            combined = (pd.concat(frames, ignore_index=True)
                        if frames else pd.DataFrame(columns=CANDLE_COLUMNS))
            if not combined.empty:
                combined = (combined.drop_duplicates(subset="begin")
                                    .sort_values("begin")
                                    .reset_index(drop=True))
            cdir.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(target, index=False)
            digest = sha256_file(target)
            write_manifest_json(
                cdir / "manifest.json",
                source="moex_iss", dataset="candles_1m_v2",
                params={"secid": secid, "years": years,
                        "chunk_by": self.config.chunk_by},
                rows=len(combined),
                min_ts=combined["begin"].min() if len(combined) else None,
                max_ts=combined["begin"].max() if len(combined) else None,
                sha256=digest, git_sha=repo_git_sha(), secid=secid,
            )
            self.counters["candles_ok"] += 1
            self._log("candles_ok", stage="candles", secid=secid,
                      rows=len(combined), years=years)
            handled += 1
        return {"stage": "candles", "handled": handled, "failed": failed,
                "total": len(secids)}

    # -- stage 6: qa ---------------------------------------------------------

    def _ohlc_invariants(self, secid: str, candle_dirs: list[Path]
                         ) -> list[dict[str, Any]]:
        """OHLC/duplicate/monotonic violations for one contract's 1m lake."""
        for root in candle_dirs:
            cand = root / secid
            if not cand.is_dir() and root.name == "candles":
                cand = root / secid
            if not cand.is_dir():
                continue
            # Read the canonical consolidated 1m.parquet when present. The
            # monthly chunks mirror the same minutes, so concatenating both
            # would count every `begin` twice and produce false duplicates.
            # Fall back to monthly chunks only if the canonical file is
            # missing/unreadable.
            df: pd.DataFrame | None = None
            one = cand / "1m.parquet"
            if one.is_file():
                try:
                    df = pd.read_parquet(one)
                except Exception:  # noqa: BLE001 - unreadable canonical file
                    df = None
            if df is None:
                for parquet in sorted(cand.rglob("*.parquet")):
                    if parquet.name == "1m.parquet":
                        continue
                    try:
                        frame = pd.read_parquet(parquet)
                    except Exception:  # noqa: BLE001 - skip unreadable chunks
                        continue
                    df = frame if df is None else pd.concat(
                        [df, frame], ignore_index=True)
            if df is None or not len(df):
                continue
            df = df.dropna(subset=["begin"]).copy()
            df["begin"] = pd.to_datetime(df["begin"], utc=True)
            rows: list[dict[str, Any]] = []
            n_dup = int(df.duplicated(subset="begin").sum())
            if n_dup:
                rows.append({
                    "secid": secid, "check": "duplicate_begin", "n": n_dup,
                    "example": str(df[df.duplicated(subset="begin")]
                                   ["begin"].iloc[0])})
            keep = (df.drop_duplicates(subset="begin")
                      .sort_values("begin")
                      .reset_index(drop=True))
            if not len(keep):
                return rows
            num = pd.DataFrame({
                c: pd.to_numeric(keep[c], errors="coerce")
                for c in ("open", "high", "low", "close", "volume")})
            eps = 1e-9
            high_ref = pd.concat([num["open"], num["close"]],
                                 axis=1).max(axis=1)
            low_ref = pd.concat([num["open"], num["close"]],
                                axis=1).min(axis=1)
            bad = ((num["high"] + eps < high_ref)
                   | (num["low"] - eps > low_ref)
                   | (num["high"] < num["low"])
                   | (num["open"] <= 0) | (num["high"] <= 0)
                   | (num["low"] <= 0) | (num["close"] <= 0)
                   | (num["volume"] < 0))
            n_bad = int(bad.sum())
            if n_bad:
                rows.append({
                    "secid": secid, "check": "ohlc_invariant", "n": n_bad,
                    "example": str(keep.loc[bad, "begin"].iloc[0]),
                })
            return rows
        return [{"secid": secid, "check": "no_candles", "n": 0,
                 "example": None}]

    def _crosscheck(self, front: pd.DataFrame,
                    candle_dirs: list[Path]) -> pd.DataFrame:
        """ISS (v1+v2 lake) vs T-Invest REST close comparison on a sample."""
        cfg = self.config.crosscheck
        sample: list[str] = []
        if len(front):
            sub = front.dropna(subset=["secid"])
            # Sample the CURRENT front contracts first (most recent calendar
            # day, stable order): T-Invest /Futures lists only live instruments,
            # so expired historical contracts have no figi to compare against.
            order: list[str] = []
            seen: set[str] = set()
            for _, row in sub.sort_values(
                    ["day", "secid"], ascending=[False, True]).iterrows():
                s = str(row["secid"])
                if s not in seen:
                    seen.add(s)
                    order.append(s)
            sample = [
                s for s in order
                if any((Path(d) / s).is_dir() or
                       (Path(d) / "candles" / s).is_dir()
                       for d in candle_dirs)
            ][: int(cfg.sample_size)]
        rows: list[dict[str, Any]] = []
        if self.dry_run:
            self._plan("qa", f"cross-check {len(sample)} contracts via "
                       "T-Invest REST (get_candles)")
            return pd.DataFrame(columns=["secid", "status"])
        if not sample:
            return pd.DataFrame(rows)
        try:
            # Lazy init: a token may still be available from the environment
            # even though the client was not injected at construction.
            futures = self._get_tinkoff().get_instruments_futures()
        except Exception as exc:  # noqa: BLE001 - per-stage isolation
            for secid in sample:
                rows.append({"secid": secid, "status": "no_tinkoff_client",
                             "n_common": 0})
            self.failed.append({"secid": "tinkoff", "stage": "qa_crosscheck",
                                "error": f"{type(exc).__name__}: {exc}"})
            return pd.DataFrame(rows)
        figi_by_ticker = {}
        if futures is not None and len(futures) and "ticker" in futures.columns:
            for _, row in futures.iterrows():
                figi_by_ticker[str(row.get("ticker", "")).lower()] = \
                    str(row.get("figi", ""))
        for secid in sample:
            figi = figi_by_ticker.get(secid.lower())
            if not figi:
                rows.append({"secid": secid, "status": "no_figi"})
                continue
            iss_frame = None
            for root in candle_dirs:
                cand = root / secid
                if not cand.is_dir() and root.name == "candles":
                    cand = root / secid
                if cand.is_dir():
                    for parquet in sorted(cand.rglob("*.parquet")):
                        frame = pd.read_parquet(parquet)
                        iss_frame = frame if iss_frame is None else \
                            pd.concat([iss_frame, frame], ignore_index=True)
            if iss_frame is None or not len(iss_frame):
                rows.append({"secid": secid, "status": "no_iss_data"})
                continue
            iss = iss_frame.dropna(subset=["begin"]).copy()
            iss["begin"] = pd.to_datetime(iss["begin"], utc=True)
            end_ts = iss["begin"].max()
            from_utc = end_ts - timedelta(days=int(cfg.days_per_sample))
            try:
                # T-Invest caps a 1-minute GetCandles request to 1 day of
                # data; slice the window into daily chunks and concatenate.
                frames: list[pd.DataFrame] = []
                cursor = from_utc
                while cursor <= end_ts:
                    piece = self._get_tinkoff().get_candles(
                        figi, TINKOFF_1MIN, cursor,
                        min(cursor + timedelta(days=1), end_ts))
                    if piece is not None and len(piece):
                        frames.append(piece)
                    cursor += timedelta(days=1)
                tink = (pd.concat(frames, ignore_index=True) if frames
                        else pd.DataFrame())
            except Exception as exc:  # noqa: BLE001 - per-sample isolation
                rows.append({"secid": secid, "status": "tinkoff_error",
                             "error": f"{type(exc).__name__}: {exc}"})
                continue
            if tink is None or not len(tink) or "time" not in tink.columns:
                rows.append({"secid": secid, "status": "no_tinkoff_data"})
                continue
            tink = tink.dropna(subset=["time"]).copy()
            tink["time"] = pd.to_datetime(tink["time"], utc=True)
            if "close" in tink.columns:
                # T-Invest REST returns Quotation objects -> numeric float.
                tink["close"] = tink["close"].map(_quotation_to_float)
            iss_m = iss[["begin", "close"]].copy()
            iss_m["begin"] = iss_m["begin"].dt.floor("min")
            tink_m = tink[["time", "close"]].copy()
            tink_m["time"] = tink_m["time"].dt.floor("min")
            common = iss_m.merge(tink_m, left_on="begin", right_on="time",
                                 how="inner")
            common = common.rename(columns={"close_x": "iss_close",
                                            "close_y": "tink_close"})
            common["iss_close"] = pd.to_numeric(common["iss_close"],
                                                errors="coerce")
            common["tink_close"] = pd.to_numeric(common["tink_close"],
                                                 errors="coerce")
            common = common[common["iss_close"].notna() &
                            (common["iss_close"] != 0)]
            if not len(common):
                rows.append({"secid": secid, "status": "no_common_bars"})
                continue
            diff = (common["tink_close"] - common["iss_close"]) / \
                   common["iss_close"] * 100.0
            rows.append({
                "secid": secid, "status": "ok",
                "n_common": int(len(common)),
                "max_diff_pct": float(diff.abs().max()),
                "mean_diff_pct": float(diff.mean()),
                "pass": bool(diff.abs().max() <= cfg.max_diff_pct),
            })
        return pd.DataFrame(rows)

    def stage_qa(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Coverage / OHLC / cross-check for the V2 front+candle lakes."""
        # OHLC/cross-check validate the freshly written V2 candle lake; the
        # frozen v1 lake was independently QA'd in cycle-2 (VER-20261128-003).
        # Coverage still scans both lakes so front days present only in v1 are
        # counted for the (contract, year) coverage ratio.
        cov_dirs = [d for d in (self._v1_candles_dirs() +
                                [self._candles_root()]) if d.is_dir()]
        candle_dirs = [d for d in [self._candles_root()] if d.is_dir()]
        if self.dry_run:
            try:
                front = self._load_front_calendar()
            except DataError:
                front = pd.DataFrame()
            self._plan("qa", "coverage + OHLC invariants + ISS<->T-Invest "
                       f"cross-check over {len(front)} front rows")
            return {"stage": "qa", "dry_run": True}
        front = self._load_front_calendar()
        qa_dir = self._qa_dir()

        qa_dir.mkdir(parents=True, exist_ok=True)
        cov = coverage_report(front, cov_dirs,
                              trading_calendar=front["day"]) \
            if len(front) else pd.DataFrame(columns=[
                "secid", "year", "front_days", "days_with_1m", "coverage"])
        cov.to_parquet(qa_dir / "coverage.parquet", index=False)
        cov_fail = cov[cov["coverage"] + self.config.crosscheck.tolerance
                       < self.config.coverage_min] \
            if len(cov) else cov.iloc[0:0]

        viols: list[dict[str, Any]] = []
        if len(front):
            for secid in sorted(set(front.dropna(subset=["secid"])
                                    ["secid"].astype(str).tolist())):
                viols.extend(self._ohlc_invariants(secid, candle_dirs))
        violations = pd.DataFrame(viols) if viols else pd.DataFrame(
            columns=["secid", "check", "n", "example"])
        violations.to_parquet(qa_dir / "ohlc_violations.parquet",
                              index=False)

        xcheck = self._crosscheck(front, candle_dirs)
        xcheck.to_parquet(qa_dir / "crosscheck.parquet", index=False)

        manifest_rows = {
            "coverage.parquet": cov,
            "ohlc_violations.parquet": violations,
            "crosscheck.parquet": xcheck,
        }
        run_doc: dict[str, Any] = {"artifact": "v2_qa", "run_id": self.run_id}
        summary: dict[str, Any] = {
            "stage": "qa",
            "coverage_rows": int(len(cov)),
            "coverage_fail": int(len(cov_fail)),
            "coverage_fail_contracts": sorted(set(
                cov_fail["secid"].astype(str).tolist())),
            "ohlc_violations": int(len(violations)),
            "crosscheck_samples": int(len(xcheck)),
            "crosscheck_status": sorted(
                set(xcheck["status"].tolist())) if len(xcheck) else [],
        }
        for name, frame in manifest_rows.items():
            path = qa_dir / name
            run_doc[name] = {"sha256": sha256_file(path),
                             "rows": int(len(frame))}
        (qa_dir / "run.json").write_text(
            json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        self._log("qa_ok", stage="qa", summary=summary)
        return summary

    # -- write run.json + top-level run -------------------------------------

    def _write_v2_run_json(self, summaries: dict[str, dict[str, Any]]) -> Path:
        root = self._v2_root()
        target = root / "run.json"
        if self.dry_run:
            return target  # planned path only: dry-run performs no writes
        root.mkdir(parents=True, exist_ok=True)
        doc: dict[str, Any] = {
            "run_id": self.run_id,
            "artifact": f"{self.config.lake}_ingest",
            "lake": self.config.lake,
            "git_sha": repo_git_sha(),
            "config_raw": self.config.model_dump(mode="json"),
            "config_hash": hashlib.sha256(
                self.config.model_dump_json().encode("utf-8")).hexdigest(),
            "dry_run": self.dry_run,
            "stages": summaries,
            "counters": dict(self.counters),
            "failed": list(self.failed),
        }
        for name, path in {
            "candidates.parquet": self._candidates_path(),
        }.items():
            if path.is_file():
                doc[name] = {"sha256": sha256_file(path), "rows":
                             int(pd.read_parquet(path).shape[0])}
        daily_manifest = self._daily_root() / "manifest.json"
        if daily_manifest.is_file():
            doc["daily"] = {"manifest.json": sha256_file(daily_manifest)}
        target = root / "run.json"
        target.write_text(json.dumps(doc, ensure_ascii=False, indent=2,
                                     default=str), encoding="utf-8")
        return target

    def run(
        self,
        stages: Iterable[str] | None = None,
        *,
        stop_on_error: bool = False,
    ) -> dict[str, Any]:
        """Run the requested stages in dependency order; return a summary."""
        order = list(STAGES)
        requested = list(stages) if stages is not None else order
        unknown = [s for s in requested if s not in order]
        if unknown:
            raise ValueError(f"unknown stages: {unknown} (allowed {order})")
        self._log("run_start", stages=requested, dry_run=self.dry_run,
                  config=self.config.model_dump(mode="json"))
        summaries: dict[str, dict[str, Any]] = {}
        status = "ok"
        try:
            for stage in requested:
                self._log("stage_start", stage=stage)
                summaries[stage] = getattr(self, f"stage_{stage}")(
                    stop_on_error)
                self._log("stage_end", stage=stage, status="ok")
        except Exception as exc:  # noqa: BLE001 - recorded as abort
            self._log("run_aborted", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if self.failed:
                status = "partial"
            self._log("run_end", status=status,
                      failed_count=len(self.failed))
        run_json = self._write_v2_run_json(summaries)
        return {
            "run_id": self.run_id,
            "status": status,
            "dry_run": self.dry_run,
            "stages": requested,
            "summaries": summaries,
            "counters": dict(self.counters),
            "n_failed": len(self.failed),
            "failed": list(self.failed),
            "run_json": str(run_json),
        }


__all__ = [
    "SCHEMA_VERSION",
    "V2_LAKE",
    "TINKOFF_1MIN",
    "STAGES",
    "CrosscheckConfig",
    "IngestV2Config",
    "IngestV2Run",
    "DAILY_EXTRA_COLUMNS",
    "DAILY_QA_CONTRACTS_MIN",
    "DAILY_QA_NAN_MAX",
    "daily_columns_qa",
    "_secid_ymd",
    "_is_perpetual_style",
    "_family_for_listing",
    "_to_daily_columns",
]
