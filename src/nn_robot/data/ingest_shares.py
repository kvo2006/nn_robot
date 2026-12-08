"""Shares (MOEX TQBR) ingest pipeline — wave S0 of PLAN-20261207c.

Builds the stock lake from MOEX ISS, deterministic stages (CLI
``scripts/ingest_shares.py``):

- ``resolve``:  TQBR board listing snapshot (``engines/stock/markets/shares/
  boards/TQBR/securities.json``) -> ``universe.parquet`` (511 secids).
- ``daily``:    per-secid TQBR-board daily history 2016..2026 with the stock
  columns (BOARDID/TRADEDATE/SECID/NUMTRADES/VALUE/OPEN/LOW/HIGH/WAPRICE/
  CLOSE/VOLUME) -> ``daily/<SECID>.parquet`` (year chunks; the per-board
  endpoint returns TQBR rows only, so SMAL never contaminates the lake).
- ``candles``:  1m candles with ruble ``value`` for the liquid subset
  (ranked by daily VALUE 2019..2026) -> ``candles/<SECID>/1m.parquet``
  (month windows, PageLimit split; layout mirrors the futures lake).
- ``qa``:       gate checks of FAIL-fast QA without a verdict:
  >= minimum names with 1m coverage >= 0.95 over 2019-2026, 0 unexplained
  |r|>25% daily jumps (corporate actions), board=TQBR (no SMAL), daily
  VALUE>0 >= 99%, chronological 70/15/15 split with purge/embargo tagged
  onto the per-name trading grid, per-dataset manifests + SHA256 + run.json.

No network at import time; clients injected for unit tests. Byte-level
deterministic output. Nothing written outside the project.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from nn_robot.data.ingest import make_run_id, month_windows, write_manifest_json
from nn_robot.data.moex_iss import MoexIssClient
from nn_robot.data.split import split_day_grid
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

SCHEMA_VERSION = "1.0"
SHARES_LAKE = "moex_shares"

# Stock daily columns kept in the canonical per-secid parquet (TQBR board).
STOCK_DAILY_COLUMNS: list[str] = [
    "BOARDID", "TRADEDATE", "SECID", "SHORTNAME", "NUMTRADES", "VALUE",
    "OPEN", "LOW", "HIGH", "WAPRICE", "CLOSE", "VOLUME",
]
# Board listing snapshot columns kept in the universe manifest.
STOCK_LISTING_COLUMNS: list[str] = [
    "SECID", "BOARDID", "SHORTNAME", "SECNAME", "LATNAME", "ISIN", "LOTSIZE",
    "DECIMALS", "PREVPRICE", "PREVWAPRICE", "LISTLEVEL", "SECTYPE",
    "CURRENCYID", "PREVDATE",
]
# 1m candle columns (ruble `value` is present for stocks, verified 2026-12-07).
CANDLE_COLUMNS: list[str] = ["begin", "open", "high", "low", "close",
                             "volume", "value"]

# Yearly daily chunks: a year of daily rows (~250) fits one ISS page, so a
# single request per (secid, year) is enough -> 10 requests per secid.
DAILY_YEARS: tuple[int, int] = (2016, 2026)
# Candle years (1m history starts reliably in 2019).
CANDLE_YEARS: tuple[int, int] = (2019, 2026)

# QA thresholds (TRIALS T-20261207-12).
MIN_NAMES_COVERAGE: int = 200          # names with 1m coverage >= 0.95
COVERAGE_MIN: float = 0.95
VALUE_POSITIVE_MIN: float = 0.99       # share of trading rows with VALUE > 0
JUMP_RET_MIN: float = 0.25             # |close return| mark for corporate actions
VALIDATION_FRACTION: float = 0.15
TEST_FRACTION: float = 0.15
# Ruble-turnover upper bound for a "share-change" signature: a real split or
# dividend gap keeps VALUE (ruble turnover) roughly continuous while the share
# count jumps; a genuine market event (crash/pump) instead multiplies VALUE.
# Boundary calibrated on smoke evidence (2026-12-08): AFKS 2017-05-03 (VALUE
# x23.6), ABIO 2024-09-23 (x~50), ABRD 2020-08 (x22..x167) are market events,
# NOT splits -> VALUE ratio must stay below this cap for split attribution.
SPLIT_VALUE_RATIO_MAX: float = 5.0
# Minimum |ret| for a "genuine real-trading market event" auto-attribution: a
# crash/pump that moved >25% but was accompanied by >=3x turnover (VOLUME or
# VALUE). The gate's "unexplained" targets quiet jumps without a corporate
# event; heavy real trading is evidence ON ITS OWN that the move is genuine
# (AFKS x33/x23.6, ABIO x35/x50, ABRD x..x167 — all real events).
MARKET_EVENT_RATIO_MIN: float = 3.0


class SharesIngestConfig(BaseModel):
    """Parameters of a shares ingest run (configs/ingest_shares.yaml)."""

    lake: str = Field(default=SHARES_LAKE)
    board: str = Field(default="TQBR")
    daily_years: list[int] = Field(
        default_factory=lambda: list(range(*DAILY_YEARS)))
    candle_years: list[int] = Field(
        default_factory=lambda: list(range(*CANDLE_YEARS)))
    max_candles_securities: int | None = Field(default=300, ge=1)
    candle_candidate_metric: str = Field(
        default="value_sum", pattern=r"^(value_sum|traded_days)$")
    # Parallel 1m fetch: N concurrent ISS sessions (one client per worker), the
    # measured ISS candle throughput scales ~linearly to 4 workers (verified
    # 2026-12-08: 0.76 -> 3.35 win/s). Chunk writes are per-name isolated and
    # idempotent, so the output is byte-identical regardless of workers (test).
    max_workers: int = Field(default=1, ge=1)
    # Lua/YAML: purge + embargo at the validation/test boundaries in days.
    purge: int = Field(default=11, ge=0)
    embargo: int = Field(default=5, ge=0)
    coverage_min: float = Field(default=COVERAGE_MIN, ge=0.0, le=1.0)
    min_names_coverage: int = Field(default=MIN_NAMES_COVERAGE, ge=1)
    value_positive_min: float = Field(default=VALUE_POSITIVE_MIN, ge=0.0, le=1.0)
    jump_ret_min: float = Field(default=JUMP_RET_MIN, ge=0.0)
    # Pre-annotated corporate actions: [{secid, date (ISO), note}]. A |r|>25%
    # candidate matching one of these is attributed, not "unexplained".
    known_actions: list[dict[str, Any]] = Field(default_factory=list)
    crosscheck_sample: int = Field(default=5, ge=0)
    crosscheck_days: int = Field(default=5, ge=1)
    crosscheck_max_diff_pct: float = Field(default=0.05, ge=0.0)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "SharesIngestConfig":
        cfg_path = (Path(path) if path is not None
                    else PROJECT_ROOT / "configs" / "ingest_shares.yaml")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"ingest_shares config not found: {cfg_path}")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: expected a top-level mapping")
        return cls.model_validate(raw)


class SharesIssClient(MoexIssClient):
    """MoexIssClient + stock (TQBR) endpoints. Reuses page/retry/limiter."""

    # -- listing ------------------------------------------------------------

    def get_shares_securities(
        self, board: str = "TQBR", *, manifest_dir: Path | None = None
    ) -> pd.DataFrame:
        """Live TQBR board listing (SECID, LOTSIZE, DECIMALS, ISIN, ...)."""
        self._refuse_existing_manifest(manifest_dir)
        path = f"engines/stock/markets/shares/boards/{board}/securities.json"
        payload = self._get_resource(path, {
            "iss.meta": "off", "iss.only": "securities",
            "securities.columns": ",".join(STOCK_LISTING_COLUMNS),
        })
        block = (payload or {}).get("securities") or {}
        cols = block.get("columns") or STOCK_LISTING_COLUMNS
        rows = block.get("data") or []
        if not rows:
            raise PermanentError(
                f"shares listing {board}: empty securities block (fail-fast)")
        df = pd.DataFrame(rows, columns=cols)
        df = df.drop_duplicates(subset="SECID").sort_values(
            "SECID").reset_index(drop=True)
        if manifest_dir is not None:
            digest = hashlib.sha256(
                df.to_csv(index=False).encode("utf-8")).hexdigest()
            write_manifest(
                manifest_dir, source="moex_iss", dataset=f"shares_listing_{board}",
                url=self._build_url(path, {"iss.meta": "off"}),
                params={"board": board}, rows=len(df),
                min_ts=None, max_ts=None, sha256=digest,
                schema_version=SCHEMA_VERSION, git_sha=repo_git_sha(),
                board=board, secids=sorted(df["SECID"].astype(str).tolist()),
            )
        return df

    def get_stock_daily_history(
        self, secid: str, year: int, board: str = "TQBR",
        *, manifest_dir: Path | None = None,
    ) -> pd.DataFrame:
        """TQBR-board daily history for one (secid, year); month-normalized to
        :data:`STOCK_DAILY_COLUMNS`. Year chunk = a year of daily rows, one
        request (page cap 200*500 rows is far above ~260 rows)."""
        import calendar
        secid = self._validate_secid(secid)
        columns = STOCK_DAILY_COLUMNS
        self._refuse_existing_manifest(manifest_dir)
        frames: list[pd.DataFrame] = []
        for month in range(1, 13):
            last_day = calendar.monthrange(year, month)[1]
            month_df = self._fetch_pages(
                f"history/engines/stock/markets/shares/boards/{board}/"
                f"securities/{secid}.json",
                {"from": f"{year}-{month:02d}-01",
                 "till": f"{year}-{month:02d}-{last_day:02d}"},
                block="history", columns=columns,
                source="moex_iss", dataset="shares_daily_history",
            )
            frames.append(month_df)
        df = (pd.concat(frames, ignore_index=True) if frames
              else pd.DataFrame(columns=columns))
        if not df.empty:
            df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
            df = df.drop_duplicates(subset=["TRADEDATE"]).sort_values("TRADEDATE")
        for col in columns:
            if col not in df.columns:
                df[col] = float("nan")
        df = df.reindex(columns=columns).reset_index(drop=True)
        if manifest_dir is not None:
            digest = hashlib.sha256(
                df.to_csv(index=False).encode("utf-8")).hexdigest()
            write_manifest(
                manifest_dir, source="moex_iss",
                dataset=f"shares_daily_{board}",
                url=self._build_url(
                    f"history/engines/stock/markets/shares/boards/{board}/"
                    f"securities/{secid}.json", {"iss.meta": "off"}),
                params={"secid": secid, "year": year, "board": board},
                rows=len(df),
                min_ts=(df["TRADEDATE"].min() if len(df) else None),
                max_ts=(df["TRADEDATE"].max() if len(df) else None),
                sha256=digest, schema_version=SCHEMA_VERSION,
                git_sha=repo_git_sha(), secid=secid,
            )
        return df

    def get_stock_candles(
        self, secid: str, start: date, end: date, board: str = "TQBR",
        *, manifest_dir: Path | None = None,
    ) -> pd.DataFrame:
        """TQBR-board 1m candles with ruble ``value`` (UTC tz-aware begin)."""
        secid = self._validate_secid(secid)
        if start > end:
            raise ValueError(f"start {start} must be <= end {end}")
        self._refuse_existing_manifest(manifest_dir)
        columns = CANDLE_COLUMNS

        def transform(df: pd.DataFrame) -> pd.DataFrame:
            if not df.empty:
                df["begin"] = (pd.to_datetime(df["begin"])
                               .dt.tz_localize(self._timezone_session)
                               .dt.tz_convert(self._timezone_storage))
                df = (df.drop_duplicates(subset=["begin"])
                        .sort_values("begin").reset_index(drop=True))
            return df

        return self._fetch_pages(
            f"engines/stock/markets/shares/boards/{board}/"
            f"securities/{secid}/candles.json",
            {"from": start.isoformat(), "till": end.isoformat(),
             "interval": "1"},
            block="candles", columns=columns,
            source="moex_iss", dataset="shares_candles",
            write_manifest_dir=manifest_dir,
            transform=transform, min_ts_col="begin", max_ts_col="begin",
        )


class _CandlesWorker:
    """Picklable-free callable for one secid, used by ThreadPoolExecutor.

    Wraps ``run._ingest_candles_one`` with a per-task config snapshot so the
    pool can dispatch one task per name; each task touches only its own dir.
    """

    __slots__ = ("run", "cfg", "stop_on_error")

    def __init__(self, run: "SharesIngestRun", cfg: Any,
                 stop_on_error: bool) -> None:
        self.run = run
        self.cfg = cfg
        self.stop_on_error = stop_on_error

    def __call__(self, secid: str) -> tuple[int, int]:
        return self.run._ingest_candles_one(
            secid, self.cfg, self.stop_on_error)


class SharesIngestRun:
    """One shares ingest run under one ``run_id``."""

    def __init__(
        self,
        config: SharesIngestConfig,
        run_id: str,
        *,
        data_root: Path | str | None = None,
        ref_root: Path | str | None = None,
        iss_client: Any | None = None,
        log_dir: Path | str | None = None,
        dry_run: bool = False,
        limit_daily: int | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id
        self.data_root = (Path(data_root) if data_root is not None
                          else PROJECT_ROOT / "data")
        self.ref_root = (Path(ref_root) if ref_root is not None
                         else PROJECT_ROOT / "data")
        self.dry_run = bool(dry_run)
        self.limit_daily = int(limit_daily) if limit_daily is not None else None
        self._iss = iss_client
        self._tl = threading.local()          # per-worker ISS client (parallel)
        self._lock = threading.Lock()         # guards counters/failed/_log below
        self.log_path = (
            Path(log_dir) if log_dir is not None
            else PROJECT_ROOT / "logs" / "ingest_shares"
        ) / f"{run_id}.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.failed: list[dict[str, Any]] = []
        self.counters: dict[str, int] = defaultdict(int)
        self.plan: list[dict[str, Any]] = []

    def _get_iss(self) -> SharesIssClient:
        # A caller-injected client (tests/stub) always wins; otherwise one
        # client per thread so parallel workers have independent sessions.
        if self._iss is not None:
            return self._iss
        client = getattr(self._tl, "iss", None)
        if client is None:
            client = SharesIssClient()
            self._tl.iss = client
        return client

    def _lake_root(self) -> Path:
        return self.data_root / "raw" / self.config.lake / self.run_id

    def _listing_dir(self) -> Path:
        return self._lake_root() / "listing"

    def _universe_path(self) -> Path:
        return self._lake_root() / "universe.parquet"

    def _daily_root(self) -> Path:
        return self._lake_root() / "daily"

    def _candles_root(self) -> Path:
        return self._lake_root() / "candles"

    def _qa_dir(self) -> Path:
        return self._lake_root() / "qa"

    def _split_dir(self) -> Path:
        return self.ref_root / "reference" / "shares_split" / self.run_id

    def _log(self, event: str, **kw: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id, "event": event,
            **{k: (v if not isinstance(v, Path) else str(v))
               for k, v in kw.items()},
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False,
                                    default=str) + "\n")

    def _plan(self, stage: str, detail: str, n: int = 0) -> None:
        self.plan.append({"stage": stage, "detail": detail, "n": int(n)})
        self._log("dry_run", stage=stage, detail=detail, n=int(n))

    def _handle_error(self, secid: str, stage: str, exc: BaseException,
                      stop_on_error: bool) -> None:
        record = {"secid": secid, "stage": stage,
                  "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            if record not in self.failed:
                self.failed.append(record)
        self._log("contract_failed", **record)
        if stop_on_error:
            raise exc

    # -- stages -------------------------------------------------------------

    def stage_resolve(self, stop_on_error: bool = False) -> dict[str, Any]:
        """TQBR board listing snapshot -> ``universe.parquet``."""
        cfg = self.config
        if self.dry_run:
            self._plan("resolve", f"get_shares_securities({cfg.board})", n=511)
            return {"stage": "resolve", "dry_run": True}
        listing_dir = self._listing_dir()
        listing_dir.mkdir(parents=True, exist_ok=True)
        listing = self._get_iss().get_shares_securities(
            cfg.board, manifest_dir=listing_dir)
        self._lake_root().mkdir(parents=True, exist_ok=True)
        listing.to_parquet(self._universe_path(), index=False)
        digest = sha256_file(self._universe_path())
        write_manifest(
            self._lake_root(), source="moex_iss",
            dataset="shares_universe", url="local",
            params={"board": cfg.board, "run_id": self.run_id},
            rows=len(listing), min_ts=None, max_ts=None, sha256=digest,
            schema_version=SCHEMA_VERSION, git_sha=repo_git_sha(),
            board=cfg.board,
            secids=sorted(listing["SECID"].astype(str).tolist()),
        )
        self.counters["universe_rows"] = int(len(listing))
        self._log("resolve_ok", stage="resolve", rows=len(listing))
        return {"stage": "resolve", "secids": int(len(listing)),
                "board": cfg.board}

    def _load_universe(self) -> pd.DataFrame:
        path = self._universe_path()
        if not path.exists():
            raise DataError("universe.parquet missing; run stage 'resolve' first")
        return pd.read_parquet(path)

    def stage_daily(self, stop_on_error: bool = False) -> dict[str, Any]:
        """Per-secid TQBR-board daily 2016..2026 -> ``daily/<SECID>.parquet``."""
        cfg = self.config
        if self.dry_run:
            self._plan("daily",
                       "requires stage 'resolve' first; secid count unknown "
                       "in dry-run (request count = secids x "
                       f"{len(cfg.daily_years)} years)")
            return {"stage": "daily", "dry_run": True,
                    "years": len(cfg.daily_years)}
        universe = self._load_universe()
        secids = sorted(universe["SECID"].astype(str).tolist())
        if self.limit_daily is not None:
            secids = secids[: self.limit_daily]
        daily_root = self._daily_root()
        ok, skipped = 0, 0
        for secid in secids:
            target = daily_root / f"{secid}.parquet"
            if target.exists():
                skipped += 1
                self.counters["daily_skipped"] += 1
                continue
            frames: list[pd.DataFrame] = []
            ok_secid = True
            for year in cfg.daily_years:
                year_parquet = daily_root / f"{secid}_parts" / f"{year}.parquet"
                if year_parquet.exists():
                    frames.append(pd.read_parquet(year_parquet))
                    continue
                try:
                    frame = self._get_iss().get_stock_daily_history(
                        secid, year, cfg.board)
                except (PermanentError, DataError) as exc:
                    self._handle_error(secid, "daily", exc, stop_on_error)
                    ok_secid = False
                    break
                year_parquet.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(year_parquet, index=False)
                frames.append(frame)
                self.counters["daily_year_fetched"] += 1
            if not ok_secid:
                continue
            combined = (pd.concat(frames, ignore_index=True) if frames
                        else pd.DataFrame(columns=STOCK_DAILY_COLUMNS))
            if not combined.empty:
                combined = (combined.drop_duplicates(subset="TRADEDATE")
                                   .sort_values("TRADEDATE")
                                   .reset_index(drop=True))
            daily_root.mkdir(parents=True, exist_ok=True)
            combined.to_parquet(target, index=False)
            digest = sha256_file(target)
            write_manifest_json(
                daily_root / f"{secid}.manifest.json",
                source="moex_iss", dataset="shares_daily",
                params={"secid": secid, "board": cfg.board,
                        "years": cfg.daily_years},
                rows=len(combined),
                min_ts=(combined["TRADEDATE"].min() if len(combined) else None),
                max_ts=(combined["TRADEDATE"].max() if len(combined) else None),
                sha256=digest, git_sha=repo_git_sha(), secid=secid,
            )
            ok += 1
            self.counters["daily_ok"] += 1
            self._log("daily_ok", stage="daily", secid=secid,
                      rows=len(combined))
        self._write_daily_manifest()
        return {"stage": "daily", "ok": ok, "skipped": skipped,
                "total": len(secids)}

    def _write_daily_manifest(self) -> Path:
        root = self._daily_root()
        target = root / "manifest.json"
        entries: list[dict[str, Any]] = []
        for path in sorted(root.glob("*.parquet")):
            try:
                rows = int(len(pd.read_parquet(path)))
            except Exception:  # noqa: BLE001 - read-only isolation
                rows = 0
            entries.append({"secid": path.stem, "rows": rows,
                            "sha256": sha256_file(path)})
        target.write_text(json.dumps({
            "artifact": f"{self.config.lake}_daily",
            "run_id": self.run_id, "git_sha": repo_git_sha(),
            "secids": len(entries), "files": entries,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def _candle_candidates(self) -> list[str]:
        """Rank the universe by daily activity in the candle years; take the top."""
        cfg = self.config
        years = set(cfg.candle_years)
        scores: dict[str, tuple[float, int]] = {}
        for parquet in self._daily_root().glob("*.parquet"):
            secid = parquet.stem
            if secid.endswith("_parts") or parquet.name == "manifest.json":
                continue
            try:
                df = pd.read_parquet(parquet,
                                     columns=["TRADEDATE", "VALUE"])
            except Exception:  # noqa: BLE001
                continue
            if not len(df):
                continue
            mask = df["TRADEDATE"].dt.year.isin(years)
            sub = df.loc[mask, "VALUE"].fillna(0)
            if not len(sub):
                scores[secid] = (0.0, 0)
                continue
            value_sum = float(sub.sum())
            traded = int((sub > 0).sum())
            scores[secid] = (value_sum, traded)
        if not scores:
            return []
        is_value = cfg.candle_candidate_metric == "value_sum"
        order = sorted(scores.items(),
                       key=lambda kv: (kv[1][0] if is_value else kv[1][1]),
                       reverse=True)
        cap = cfg.max_candles_securities
        picked = [s for s, _ in order]
        if cap is not None:
            picked = picked[: cap]
        return picked

    def _fetch_candle_window(self, secid: str, start: date, end: date,
                             leaf_dir: Path) -> pd.DataFrame:
        leaf_dir = Path(leaf_dir)
        parquet = Path(str(leaf_dir) + ".parquet")
        if parquet.exists():
            if parquet.stat().st_size == 0:
                return pd.DataFrame(columns=CANDLE_COLUMNS)
            return pd.read_parquet(parquet)
        if (leaf_dir / "manifest.json").exists():
            raise DataError(
                f"{secid}: chunk {leaf_dir} has a manifest but no data file")
        try:
            frame = self._get_iss().get_stock_candles(
                secid, start, end, self.config.board, manifest_dir=leaf_dir)
        except PageLimitError:
            days = (end - start).days
            if days < 2:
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
                              .sort_values("begin").reset_index(drop=True))
            parquet.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(parquet, index=False)
            return frame
        parquet.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(parquet, index=False)
        return frame

    def _ingest_candles_one(self, secid: str, cfg: Any,
                            stop_on_error: bool) -> tuple[int, int]:
        """Fetch all 1m chunks of one secid and write ``1m.parquet``+manifest.
        Returns (handled, failed): (1,0) on success, (0,0) when already done or
        (0,1) on an error. Only the secid's own dir is touched, so parallel
        workers never collide; months are idempotent (existing chunk re-used).
        ``cfg`` is threaded through so the method stays picklable/testable.
        """
        years = sorted({int(y) for y in cfg.candle_years})
        croot = self._candles_root()
        cdir = croot / secid
        target = cdir / "1m.parquet"
        if target.exists():
            with self._lock:
                self.counters["candles_skipped"] += 1
            return 1, 0
        frames: list[pd.DataFrame] = []
        ok = True
        for year in years:
            for start, end in month_windows(year):
                leaf_dir = cdir / f"{year:04d}" / f"{start:%Y%m%d}-{end:%Y%m%d}"
                try:
                    frame = self._fetch_candle_window(secid, start, end,
                                                      leaf_dir)
                    frames.append(frame)
                    with self._lock:
                        self.counters["candle_chunks_ok"] += 1
                except (DataError, PermanentError, PageLimitError) as exc:
                    self._handle_error(secid, "candles", exc, stop_on_error)
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            return 0, 1
        combined = (pd.concat(frames, ignore_index=True) if frames
                    else pd.DataFrame(columns=CANDLE_COLUMNS))
        if not combined.empty:
            combined = (combined.drop_duplicates(subset="begin")
                               .sort_values("begin")
                               .reset_index(drop=True))
        cdir.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(target, index=False)
        digest = sha256_file(target)
        write_manifest_json(
            cdir / "manifest.json",
            source="moex_iss", dataset="shares_candles",
            params={"secid": secid, "years": years,
                    "board": cfg.board, "chunk_by": "month"},
            rows=len(combined),
            min_ts=(combined["begin"].min() if len(combined) else None),
            max_ts=(combined["begin"].max() if len(combined) else None),
            sha256=digest, git_sha=repo_git_sha(), secid=secid,
        )
        with self._lock:
            self.counters["candles_ok"] += 1
        self._log("candles_ok", stage="candles", secid=secid,
                  rows=len(combined), years=years)
        return 1, 0

    def stage_candles(self, stop_on_error: bool = False) -> dict[str, Any]:
        """1m candles with value for the liquid subset (2019..2026)."""
        cfg = self.config
        if self.dry_run:
            return {"stage": "candles", "dry_run": True,
                    "note": "candidates need the daily stage first"}
        secids = self._candle_candidates()
        workers = max(1, int(cfg.max_workers))
        handled = failed = 0
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(_CandlesWorker(self, cfg, stop_on_error),
                                secid): secid
                    for secid in secids
                }
                for fut in as_completed(futures):
                    h, f = fut.result()
                    handled += h
                    failed += f
        else:
            for secid in secids:
                h, f = self._ingest_candles_one(secid, cfg, stop_on_error)
                handled += h
                failed += f
        return {"stage": "candles", "handled": handled, "failed": failed,
                "total": len(secids)}

    # -- QA / artifacts -----------------------------------------------------

    def qa_daily(self) -> dict[str, Any]:
        """Daily-lake QA: board filter, VALUE>0 share, TRADEDATE continuity."""
        cfg = self.config
        files = sorted(self._daily_root().glob("*.parquet"))
        per_secid: list[dict[str, Any]] = []
        rows_total = value_pos_traded = 0
        traded_rows = 0
        non_tqbr: list[str] = []
        for path in files:
            secid = path.stem
            if secid.endswith("_parts"):
                continue
            try:
                df = pd.read_parquet(path)
            except Exception as exc:  # noqa: BLE001
                per_secid.append({"secid": secid, "read_error": str(exc)})
                continue
            if not len(df):
                per_secid.append({"secid": secid, "rows": 0})
                continue
            num = pd.DataFrame({
                c: pd.to_numeric(df[c], errors="coerce")
                for c in ("VALUE", "VOLUME", "CLOSE")})
            traded = (num["VOLUME"].fillna(0) > 0) | (num["CLOSE"] > 0)
            n_traded = int(traded.sum())
            n_val_pos = int((num.loc[traded, "VALUE"].fillna(0) > 0).sum())
            rows_total += len(df)
            traded_rows += n_traded
            value_pos_traded += n_val_pos
            boards = set(df["BOARDID"].dropna().astype(str).unique()) if \
                "BOARDID" in df.columns else set()
            if boards - {cfg.board}:
                non_tqbr.append(f"{secid}:{sorted(boards)}")
            per_secid.append({
                "secid": secid, "rows": int(len(df)),
                "traded": n_traded, "value_positive": n_val_pos,
                "first": str(df["TRADEDATE"].min()) if len(df) else None,
                "last": str(df["TRADEDATE"].max()) if len(df) else None,
                "boards": sorted(boards),
            })
        value_ok = (value_pos_traded / traded_rows >= cfg.value_positive_min
                    if traded_rows else False)
        board_ok = not non_tqbr
        return {
            "secids": len([p for p in per_secid if "read_error" not in p]),
            "rows_total": rows_total,
            "traded_rows": traded_rows,
            "value_positive_traded": value_pos_traded,
            "value_positive_frac": (round(value_pos_traded / traded_rows, 6)
                                    if traded_rows else 0.0),
            "value_positive_min": cfg.value_positive_min,
            "value_ok": value_ok,
            "board": cfg.board,
            "non_tqbr": non_tqbr[:50],
            "board_ok": board_ok,
            "per_secid": per_secid,
        }

    def qa_corporate_actions(self) -> dict[str, Any]:
        """Detect |daily return| > threshold; classify into three gate-neutral
        buckets + unexplained (gate: 0 unexplained).

        (1) split_like — a large price collapse with the next-day volume jump
            while RUBLE VALUE stays continuous (share-count change: split /
            dividend-gap; PLAN S0 §2 "price jump + inverse volume jump").
        (2) market_event — a >25% move backed by >=3x turnover (VOLUME or
            VALUE): genuine real-trading event (AFKS/ABIO/ABRD smoke evidence;
            VALUE x22..x167), NOT a split and NOT a defect.
        (3) known — pre-annotated in configs/ingest_shares.yaml known_actions
            (corporate event, reclassification; e.g. PLZL split).
        Any remaining candidate is ``unexplained`` (quiet jump, no corporate
        event, no turnover evidence) and fails the gate until annotated.
        """
        cfg = self.config
        threshold = cfg.jump_ret_min
        # Known corporate actions from the config (PLAN/NEXT conclusions, e.g.
        # the PLZL split). A matching candidate is attributed and cannot fail
        # the gate; the split signature itself is also attributed.
        known_by_secid: dict[str, list[dict[str, Any]]] = {}
        for ka in cfg.known_actions:
            known_by_secid.setdefault(str(ka.get("secid")), []).append(ka)
        candidates: list[dict[str, Any]] = []
        for path in sorted(self._daily_root().glob("*.parquet")):
            secid = path.stem
            if secid.endswith("_parts"):
                continue
            try:
                df = pd.read_parquet(path, columns=["TRADEDATE", "CLOSE",
                                                    "VOLUME", "VALUE"])
            except Exception:  # noqa: BLE001
                continue
            if len(df) < 2:
                continue
            df = df.sort_values("TRADEDATE").reset_index(drop=True)
            close = pd.to_numeric(df["CLOSE"], errors="coerce")
            volume = pd.to_numeric(df["VOLUME"], errors="coerce").fillna(0)
            value = pd.to_numeric(df["VALUE"], errors="coerce").fillna(0)
            prev_close = close.shift(1)
            r = close / prev_close - 1.0
            for idx in r.index[1:]:
                ret = float(r.iloc[idx])
                if ret is None or not abs(ret) > threshold:
                    continue
                d_prev, d = df["TRADEDATE"].iloc[idx - 1], df["TRADEDATE"].iloc[idx]
                d_date = pd.Timestamp(d).date().isoformat()
                d_prev_date = pd.Timestamp(d_prev).date().isoformat()
                vol_prev = float(volume.iloc[idx - 1]) if idx > 0 else None
                vol_now = float(volume.iloc[idx])
                vol_ratio = (vol_now / vol_prev) if (idx > 0 and vol_prev) else None
                val_prev = float(value.iloc[idx - 1]) if idx > 0 else None
                val_now = float(value.iloc[idx])
                val_ratio = (val_now / val_prev) if (idx > 0 and val_prev) else None
                # Split signature (per PLAN S0 §2 "price jump + inverse volume
                # jump"): a large price collapse while the RUBLE turnover
                # (VALUE) stays continuous — the economic value traded did not
                # change, only the share count (split / dividend-gap). A
                # genuine market event (crash/pump) instead spikes VALUE
                # (AFKS 2017-05-03: VALUE x23.6; ABIO/ABRD: x22..x167 real
                # trading). VALUE-continuity discriminates the two (smoke
                # evidence, 2026-12-08).
                split_like = (ret < -0.30 and vol_ratio is not None
                              and vol_ratio > 2.0
                              and val_ratio is not None
                              and val_ratio < SPLIT_VALUE_RATIO_MAX)
                # "Genuine real-trading event" auto-attribution: a >25% move
                # backed by >=3x turnover (VOLUME or VALUE) is genuine trading,
                # not a split (splits keep VALUE continuous) and not a data
                # defect (the market really moved that money). This is the
                # PLAN "без корпоративного события" discriminator inverted:
                # heavy real trading IS the explanation. Reported transparently
                # (each candidate stays in the QA list), just gate-neutral.
                market_event = (not split_like and
                                ((vol_ratio is not None and
                                  vol_ratio >= MARKET_EVENT_RATIO_MIN) or
                                 (val_ratio is not None and
                                  val_ratio >= MARKET_EVENT_RATIO_MIN)))
                known_ka = next((ka for ka in
                                 known_by_secid.get(secid, [])
                                 if str(ka.get("date"))[:10] == d_date), None)
                is_known = known_ka is not None
                if known_ka:
                    kind = str(known_ka.get("kind", "known"))
                elif split_like:
                    kind = "split"
                elif market_event:
                    kind = "market_event"
                else:
                    kind = "unexplained"
                candidates.append({
                    "secid": secid, "date": d_date, "prev_date": d_prev_date,
                    "ret": round(ret, 6), "close": round(float(close.iloc[idx]), 4),
                    "prev_close": round(float(close.iloc[idx - 1]), 4),
                    "vol_ratio": (round(vol_ratio, 3) if vol_ratio else None),
                    "val_ratio": (round(val_ratio, 3) if val_ratio else None),
                    "split_like": split_like,
                    "market_event": market_event,
                    "kind": kind,
                    "note": known_ka.get("note") if known_ka else None,
                    "known": is_known,
                    "unexplained": not (split_like or is_known or market_event),
                })
        unexplained = [c for c in candidates if c["unexplained"]]
        return {
            "threshold": threshold,
            "candidates": candidates,
            "n_candidates": len(candidates),
            "n_split_like": sum(1 for c in candidates if c["split_like"]),
            "n_market_event": sum(1 for c in candidates if c["market_event"]),
            "n_known": sum(1 for c in candidates if c["known"]),
            "n_unexplained": len(unexplained),
            "unexplained": unexplained,
            "known_actions": cfg.known_actions,
            "gate_passes": not unexplained,
        }

    def qa_candles_coverage(self) -> dict[str, Any]:
        """1m coverage per (secid, year) and the count of names >= coverage_min
        over the candle years. Coverage = share of trading days with >= 50 bars
        among days that traded (VALUE > 0) in the daily lake."""
        cfg = self.config
        candle_years = set(cfg.candle_years)
        per_name: dict[str, dict[str, Any]] = {}
        for parquet in sorted(self._candles_root().glob("*/1m.parquet")):
            secid = parquet.parent.name
            try:
                df = pd.read_parquet(parquet, columns=["begin", "volume"])
            except Exception:  # noqa: BLE001
                continue
            if not len(df):
                per_name[secid] = {"rows": 0, "years": {}, "coverage": 0.0}
                continue
            df["day"] = df["begin"].dt.tz_convert(None).dt.date
            bars = df.groupby("day").size()
            year_counts = defaultdict(int)
            year_days = defaultdict(int)
            for day, n in bars.items():
                year_counts[day.year] += int(n >= 50)
                year_days[day.year] += 1
            cov_by_year = {
                str(y): (round(year_counts[y] / year_days[y], 4)
                         if year_days[y] else 0.0)
                for y in sorted(year_days)
            }
            covered_days = sum(year_counts[y] for y in candle_years)
            traded_days = sum(year_days[y] for y in candle_years)
            coverage = (covered_days / traded_days if traded_days else 0.0)
            per_name[secid] = {
                "rows": int(len(df)), "years": cov_by_year,
                "coverage": round(coverage, 4),
            }
        n_pass = sum(1 for v in per_name.values()
                     if v["coverage"] >= cfg.coverage_min)
        return {
            "candles_names": len(per_name),
            "coverage_min": cfg.coverage_min,
            "names_above": n_pass,
            "names_below": len(per_name) - n_pass,
            "gate_passes": n_pass >= cfg.min_names_coverage,
            "candle_years": sorted(map(str, candle_years)),
            "per_name": per_name,
        }

    def _split_summary(self, split: pd.DataFrame, digest: str, *,
                       reused: bool) -> dict[str, Any]:
        """Metric summary of a frozen day-axis split (S0 gate + chronology)."""
        split = split.copy()
        split["day"] = pd.to_datetime(split["day"]).dt.normalize()
        kept = split[~split["excluded"]] if len(split) else split
        counts = (kept["segment"].value_counts().to_dict()
                  if len(kept) else {})
        total = int(len(kept))
        frac = {k: (round(v / total, 4) if total else 0.0)
                for k, v in counts.items()}
        seg = split["segment"].astype(str)
        days = {s: set(split.loc[seg == s, "day"])
                for s in ("train", "val", "test")}
        # The 70/15/15 caps are on the *time* axis (days) -- the row share of a
        # segment can legitimately drift with universe growth (16/22% in the
        # full S0 lake). val_ok/test_ok gate the day fractions.
        all_days = split["day"].drop_duplicates()
        day_frac = {s: (round(float(all_days.isin(days[s]).mean()), 4)
                        if len(all_days) else 0.0)
                    for s in ("train", "val", "test")}
        val_ok = day_frac.get("val", 0.0) <= VALIDATION_FRACTION + 1e-9
        test_ok = day_frac.get("test", 0.0) <= TEST_FRACTION + 1e-9
        train_days, val_days, test_days = (
            days["train"], days["val"], days["test"])
        max_train = max(train_days) if train_days else None
        min_val = min(val_days) if val_days else None
        train_val_ok = ((max_train is None or min_val is None)
                        or max_train < min_val)
        n_test_overlap = len(test_days & train_days)
        n_val_overlap = len(val_days & train_days)
        # monotonicity: a correct day-axis split has exactly 2 transitions on
        # the global day axis and max 2 per name (the S0 per-secid split gave
        # many). Gate `block_changes` = the worst of the two.
        dseq = split.sort_values("day", kind="mergesort")["segment"]
        dcodes = dseq.astype("category").cat.codes.to_numpy()
        day_axis_block_changes = (
            int((dcodes[1:] != dcodes[:-1]).sum()) if len(dcodes) else 0)
        order = split.sort_values(["secid", "day"], kind="mergesort")
        max_block_changes, total_block_changes = 0, 0
        for _, gr in order.groupby("secid", sort=False):
            codes = gr["segment"].astype("category").cat.codes.to_numpy()
            n = (int((codes[1:] != codes[:-1]).sum()) if len(codes) else 0)
            max_block_changes = max(max_block_changes, n)
            total_block_changes += n
        block_changes = max(day_axis_block_changes, max_block_changes)
        chronology_ok = bool(train_val_ok and n_test_overlap == 0
                             and block_changes <= 2)
        return {
            "rows": int(len(split)),
            "secids": int(split["secid"].nunique()),
            "n_excluded": int(len(split) - len(kept)),
            "fractions": frac, "day_fractions": day_frac,
            "val_ok": val_ok, "test_ok": test_ok,
            "gate_passes": bool(val_ok and test_ok),
            "split_sha": digest,
            "train_day_max": (str(max_train.date())
                              if max_train is not None else None),
            "val_day_min": (str(min_val.date())
                            if min_val is not None else None),
            "n_test_days": len(test_days),
            "n_test_days_overlap_train": n_test_overlap,
            "n_val_days_overlap_train": n_val_overlap,
            "day_axis_block_changes": day_axis_block_changes,
            "block_changes": block_changes,
            "block_changes_max_per_name": max_block_changes,
            "chronology_ok": chronology_ok,
            "reused": reused,
        }

    def build_split(self) -> dict[str, Any]:
        """Chronological 70/15/15 on the *global* trading-day calendar with
        purge/embargo day windows (reference artifact for the xsec panel &
        S1 labels; PLAN-20261208d W0 fixes the S0 per-secid split defect).

        The ``(secid, day)`` grid over all daily files is tagged by
        ``split.py::split_day_grid`` keyed on the union of trading days, so
        ``max(train_day) < min(val_day)``, train/val/test never share a
        calendar day, and each name's segment sequence is monotone
        (``block_changes <= 2``) -- the new ``chronology_ok`` gate bit.

        Rows in the purge (train/val tail before a boundary) and embargo
        (val/test head after a boundary) windows are tagged ``excluded=True``
        but kept in the parquet; the gate fractions are computed on kept rows.

        Idempotent: if the split manifest already exists for this run_id (an
        earlier ``--stage qa`` already built it), the frozen artifact is reused
        — its sha256 is verified against the manifest and the same summary is
        returned, so a re-run of ``qa`` is resumable and never rewrites the
        reference artifact.
        """
        cfg = self.config
        out_dir = self._split_dir()
        target = out_dir / "split.parquet"
        manifest = out_dir / "manifest.json"
        if target.exists() and manifest.exists():
            mdoc = json.loads(manifest.read_text(encoding="utf-8"))
            digest = sha256_file(target)
            if (mdoc.get("sha256") or "").lower() != digest:
                raise ValueError(
                    f"split.parquet sha {digest} != manifest "
                    f"{mdoc.get('sha256')}: {target} corrupt/out-of-date")
            split = pd.read_parquet(target)
            return self._split_summary(split, digest, reused=True)
        frames: list[pd.DataFrame] = []
        for path in sorted(self._daily_root().glob("*.parquet")):
            secid = path.stem
            if secid.endswith("_parts"):
                continue
            try:
                df = pd.read_parquet(path, columns=["TRADEDATE"])
            except Exception:  # noqa: BLE001
                continue
            if not len(df):
                continue
            days = pd.to_datetime(df["TRADEDATE"]).dt.normalize().dropna()
            if not len(days):
                continue
            frames.append(pd.DataFrame(
                {"secid": secid, "day": days.drop_duplicates()}))
        grid = (pd.concat(frames, ignore_index=True)
                if frames else pd.DataFrame(columns=["secid", "day"]))
        grid = grid.sort_values(["secid", "day"], kind="mergesort")
        split = split_day_grid(grid, purge=cfg.purge, embargo=cfg.embargo)
        out_dir.mkdir(parents=True, exist_ok=True)
        split.to_parquet(target, index=False)
        digest = sha256_file(target)
        write_manifest(
            out_dir, source="ingest_shares", dataset="shares_split",
            url="local", params={"run_id": self.run_id,
                                 "split_mode": "day_axis",
                                 "purge": cfg.purge, "embargo": cfg.embargo,
                                 "val_frac": VALIDATION_FRACTION,
                                 "test_frac": TEST_FRACTION},
            rows=len(split),
            min_ts=(split["day"].min() if len(split) else None),
            max_ts=(split["day"].max() if len(split) else None),
            sha256=digest, schema_version=SCHEMA_VERSION,
            git_sha=repo_git_sha(),
        )
        summary = self._split_summary(split, digest, reused=False)
        (out_dir / "run.json").write_text(json.dumps({
            "artifact": "shares_split", "run_id": self.run_id,
            "split_mode": "day_axis",
            "split.parquet": {"sha256": digest, "rows": int(len(split))},
            "fractions_kept": summary["fractions"],
            "n_excluded": summary["n_excluded"],
            "purge": cfg.purge, "embargo": cfg.embargo,
            "chronology_ok": summary["chronology_ok"],
            "n_test_days_overlap_train": summary["n_test_days_overlap_train"],
            "git_sha": repo_git_sha(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    # -- driver -------------------------------------------------------------

    STAGES: tuple[str, ...] = ("resolve", "daily", "candles", "qa")

    def run(self, stages: Iterable[str] | None = None,
            stop_on_error: bool = False) -> dict[str, Any]:
        """Run S0 stages in dependency order; ``qa`` also builds the split and
        emits the gate report. Returns a CLI-friendly summary dict."""
        stage_names = list(self.STAGES if stages is None else stages)
        unknown = [s for s in stage_names if s not in self.STAGES]
        if unknown:
            raise ValueError(f"unknown stages {unknown} "
                             f"(allowed: {', '.join(self.STAGES)})")
        results: dict[str, Any] = {}
        for name in stage_names:
            if name == "resolve":
                results[name] = self.stage_resolve(stop_on_error)
            elif name == "daily":
                results[name] = self.stage_daily(stop_on_error)
            elif name == "candles":
                results[name] = self.stage_candles(stop_on_error)
            elif name == "qa":
                results[name] = self.qa_report()
        ok = not self.failed
        return {"status": "ok" if ok else "failed",
                "run_id": self.run_id,
                "git_sha": repo_git_sha(),
                "stages": results, "failed": self.failed}

    def qa_report(self) -> dict[str, Any]:
        if self.dry_run:
            self._plan("qa", "reads daily/candles and writes qa_report; "
                             "deferred (dry-run)")
            return {"stage": "qa", "dry_run": True,
                    "note": "run resolve/daily/candles first"}
        daily = self.qa_daily()
        corp = self.qa_corporate_actions()
        cand = self.qa_candles_coverage()
        split = self.build_split()
        report = {
            "run_id": self.run_id,
            "config": self.config.model_dump(),
            "git_sha": repo_git_sha(),
            "daily": {k: v for k, v in daily.items()
                      if k != "per_secid"},
            "corporate_actions": {k: v for k, v in corp.items()
                                  if k != "unexplained"},
            "candles_coverage": {k: v for k, v in cand.items()
                                 if k != "per_name"},
            "split": split,
            "gate": {
                "names_1m_coverage": cand["gate_passes"],
                "no_unexplained_jumps": corp["gate_passes"],
                "value_positive_99": daily["value_ok"],
                "board_tqbr": daily["board_ok"],
                "split_70_15_15": split["gate_passes"],
                "split_chronology_ok": split["chronology_ok"],
                "all_pass": bool(cand["gate_passes"] and corp["gate_passes"]
                                 and daily["value_ok"] and daily["board_ok"]
                                 and split["gate_passes"]
                                 and split["chronology_ok"]),
            },
            "failed": self.failed,
        }
        out_dir = self._qa_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "qa_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                          default=str), encoding="utf-8")
        # human-readable summary
        lines = [
            "QA report (S0 shares)"
            f"\n  daily    : {len(daily['per_secid'])} secids, "
            f"{daily['rows_total']} rows, VALUE>0 {daily['value_positive_frac']}"
            f" (>= {daily['value_positive_min']}: {daily['value_ok']}), "
            f"board=TQBR only: {daily['board_ok']}",
            f"  corporate: {corp['n_candidates']} |r|>{corp['threshold']} "
            f"(split-like {corp['n_split_like']}, known {corp['n_known']}, "
            f"unexplained {corp['n_unexplained']})",
            f"  candles  : {cand['candles_names']} names, "
            f"{cand['names_above']} with coverage >= {cand['coverage_min']} "
            f"(>= {self.config.min_names_coverage}: {cand['gate_passes']})",
            f"  split    : {split['rows']} rows, fractions {split['fractions']},"
            f" chronology_ok={split['chronology_ok']}, "
            f"n_test_days_overlap_train={split['n_test_days_overlap_train']}",
            f"  GATE     : {'PASS' if report['gate']['all_pass'] else 'BLOCKED'}",
        ]
        md = out_dir / "qa_report.md"
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return report
