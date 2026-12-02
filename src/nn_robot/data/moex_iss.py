"""MOEX ISS (read-only) data client.

Public futures (FORTS) history and reference data over HTTPS with the project
CA bundle, rate-limiting, and transient-error retry (data-ingest, §5).
Optional HTTP fallback exists only for public ISS reads and only when
``allow_http=True`` and the base URL uses http:// :- a warning is logged.
"""
from __future__ import annotations

import hashlib
import logging
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data.transport import (
    DEFAULT_TIMEOUT_S,
    TRANSIENT_READ_ERRORS,
    PageLimitError,
    PermanentError,
    RateLimiter,
    TransientError,
    make_ssl_context,
    manifest_config,
    merged_section,
    read_json_body,
    repo_git_sha,
    retry_call,
    write_manifest as write_manifest_file,
)

logger = logging.getLogger(__name__)

_DEFAULTS: dict[str, Any] = {
    "base_url": "https://iss.moex.com/iss/",
    "allow_http_fallback": False,
    "page_limit": 500,
    "max_pages": 200,
    "rate_limit_per_second": 50,
    "retry": {"attempts": 4, "base_delay_s": 0.5, "max_delay_s": 8.0},
}

SCHEMA_VERSION = "1.0"

# Daily history columns (PLAN-20261202 §8 T1/A5): the 7-column core
# (TRADEDATE/O/H/L/C/VOLUME/OPENPOSITION) enriched with SETTLEPRICE, WAPRICE,
# NUMTRADES and OPENPOSITIONVALUE for the daily pressure / liquidity features.
# ISS serves these for FORTS futures; a contract/year that lacks one of the
# fields gets NaN in that column (normalized in ``get_daily_history``).
DAILY_HISTORY_COLUMNS = [
    "TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION",
    "SETTLEPRICE", "WAPRICE", "NUMTRADES", "OPENPOSITIONVALUE",
]

# Defaults mirror data_sources.yaml §7 (timezone_session / timezone_storage).
_DEFAULT_TIMEZONE_SESSION = "Europe/Moscow"
_DEFAULT_TIMEZONE_STORAGE = "UTC"


def _config_tz(config: dict[str, Any] | None, key: str, default: str) -> str:
    """Read a timezone key from ``config`` (a full ``data_sources`` mapping or
    the ``moex_iss`` section itself) or fall back to ``default``."""
    if not isinstance(config, dict):
        return default
    src = config.get("data_sources") if isinstance(config.get("data_sources"), dict) else config
    if not isinstance(src, dict):
        return default
    value = src.get(key)
    return value if isinstance(value, str) and value else default


class MoexIssClient:
    """Read-only client for MOEX ISS futures data.

    ``config`` may be a full ``data_sources`` mapping or the ``moex_iss``
    section (keys override built-in defaults). The HTTP scheme is permitted
    only for public ISS reads and only when ``allow_http=True`` or the config
    key ``moex_iss.allow_http_fallback`` is true (D4); HTTPS remains the
    default. ``manifest.forbid_overwrite`` from config controls repeat-ingest
    refusal (A6).
    """

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        allow_http: bool = False,
        limiter: RateLimiter | None = None,
    ) -> None:
        cfg = merged_section(config, "moex_iss", _DEFAULTS)
        self._base_url = str(cfg["base_url"]).rstrip("/") + "/"
        self._page_limit = int(cfg["page_limit"])
        self._max_pages = int(cfg["max_pages"])
        # D4: the config key ``allow_http_fallback`` (data_sources §7) is the
        # default; the constructor-level ``allow_http`` flag overrides it
        # (True wins). Both default to False: HTTPS-only unless explicitly
        # permitted for public ISS reads.
        self._allow_http = bool(allow_http) or bool(
            cfg.get("allow_http_fallback", _DEFAULTS["allow_http_fallback"])
        )
        # A6: ``manifest.forbid_overwrite`` from config (default True -> the
        # pre-network manifest guard and write_manifest both refuse repeats).
        self._forbid_overwrite = bool(
            manifest_config(config).get("forbid_overwrite", True)
        )
        retry = dict(cfg.get("retry") or {})
        self._retry = {
            "attempts": int(retry.get("attempts", _DEFAULTS["retry"]["attempts"])),
            "base_delay_s": float(retry.get("base_delay_s", _DEFAULTS["retry"]["base_delay_s"])),
            "max_delay_s": float(retry.get("max_delay_s", _DEFAULTS["retry"]["max_delay_s"])),
        }
        self._limiter = limiter or RateLimiter(
            float(cfg["rate_limit_per_second"]), per_seconds=1.0
        )
        self._ssl = make_ssl_context()
        self._timeout = DEFAULT_TIMEOUT_S
        # Timezone pair (spec §7): ISS candle `begin` is naive session wall time;
        # it is localized to the session tz and stored in the storage tz (UTC).
        self._timezone_session = _config_tz(
            config, "timezone_session", _DEFAULT_TIMEZONE_SESSION
        )
        self._timezone_storage = _config_tz(
            config, "timezone_storage", _DEFAULT_TIMEZONE_STORAGE
        )
        scheme = urllib.parse.urlparse(self._base_url).scheme
        if scheme == "http":
            if not self._allow_http:
                raise PermanentError(
                    "MOEX ISS base_url is http:// but allow_http=False; "
                    "HTTPS is the default and required for integrity"
                )
            logger.warning(
                "MOEX ISS via HTTP (insecure): only public read-only data, "
                "verify against HTTPS source later"
            )

    # -- internal URL/IO plumbing -------------------------------------------

    def _build_url(self, path: str, params: dict[str, Any]) -> str:
        query = urllib.parse.urlencode(params, doseq=True)
        return f"{self._base_url}{path.lstrip('/')}?{query}"

    def _get_json(self, url: str) -> dict[str, Any]:
        """Perform one HTTPS GET and parse the JSON payload.

        HTTP 429/5xx and network/read/decode failures (URLError, timeout,
        ConnectionResetError, IncompleteRead, malformed JSON from a 2xx body)
        surface as :class:`TransientError` (retried by ``retry_call``); all
        other HTTP errors surface as :class:`PermanentError` (spec §3.6) -
        never a bare HTTPError / socket / http.client error the caller cannot
        classify.
        """
        req = urllib.request.Request(url, headers={"User-Agent": "nn_robot-iss/0.1"})
        try:
            resp = urllib.request.urlopen(req, context=self._ssl, timeout=self._timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                raise TransientError(f"MOEX ISS GET {url} HTTP {exc.code}") from exc
            raise PermanentError(f"MOEX ISS GET {url} HTTP {exc.code}") from exc
        except TRANSIENT_READ_ERRORS as exc:
            raise TransientError(
                f"MOEX ISS GET {url}: transport failure (retryable)"
            ) from exc
        try:
            return read_json_body(resp, context=f"MOEX ISS GET {url}")
        finally:
            if hasattr(resp, "close"):
                resp.close()

    def _get_resource(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = self._build_url(path, params)

        def run() -> dict[str, Any]:
            self._limiter.acquire()
            return self._get_json(url)

        return retry_call(run, **self._retry)

    # -- pagination ---------------------------------------------------------

    def _refuse_existing_manifest(self, write_manifest: Path | None) -> None:
        """Guard FIRST: refuse a repeat ingest before any network call when a
        manifest already exists and ``forbid_overwrite`` is set (A3-RE2/Spec
        §8). Mirrors ``get_history_year``'s guard so candles/listing/daily are
        symmetric - no wasted requests on a duplicate ingest."""
        if write_manifest is not None and self._forbid_overwrite:
            target = Path(write_manifest) / "manifest.json"
            if target.exists():
                raise FileExistsError(f"manifest already exists: {target}")

    def _fetch_pages(
        self,
        path: str,
        base_params: dict[str, Any],
        *,
        block: str,
        columns: list[str],
        source: str,
        dataset: str,
        write_manifest_dir: Path | None = None,
        transform: Any = None,
        min_ts_col: str | None = None,
        max_ts_col: str | None = None,
    ) -> pd.DataFrame:
        """Fetch ``block`` pages with ISS ``start`` pagination into one frame.

        Stops on a short/empty page. A *missing* ``<block>`` key in the payload
        is a hard :class:`PermanentError` (D2, fail-fast like listing/specs);
        a present-but-empty block (``data == []``) is a legitimate empty
        window -> empty frame with a rows=0 manifest. ``max_pages`` is a hard
        cap on the number of requests per call: if the dataset is still full at
        the cap, :class:`PageLimitError` is raised (D3) instead of silently
        returning a truncated frame.
        """
        limit = self._page_limit
        max_pages = self._max_pages
        frames: list[pd.DataFrame] = []
        start = 0
        last_url = ""
        for page in range(max_pages):
            params = {
                "iss.meta": "off",
                "iss.only": block,
                f"{block}.columns": ",".join(columns),
                "start": str(start),
                "limit": str(limit),
                **base_params,
            }
            last_url = self._build_url(path, params)
            payload = self._get_resource(path, params)
            payload = payload or {}
            if block not in payload or payload.get(block) is None:
                raise PermanentError(
                    f"ISS {dataset}: missing '{block}' block in payload (fail-fast)"
                )
            block_data = payload[block] if isinstance(payload[block], dict) else {}
            cols = block_data.get("columns") or list(columns)
            rows = block_data.get("data") or []
            frames.append(pd.DataFrame(rows, columns=cols))
            n = len(rows)
            if n < limit:
                break
            start += n
        else:  # every page was full: the cap would truncate a live dataset
            logger.warning(
                "%s: ISS page cap reached (%d full pages) - narrowing the "
                "requested range is required", dataset, max_pages
            )
            raise PageLimitError(
                f"{dataset}: ISS page cap reached ({max_pages} full pages); "
                "data would be truncated - narrow the requested range"
            )
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
        if transform is not None:
            df = transform(df)
        if write_manifest_dir is not None:
            digest = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
            min_ts = df[min_ts_col].min() if min_ts_col and len(df) else None
            max_ts = df[max_ts_col].max() if max_ts_col and len(df) else None
            write_manifest_file(
                write_manifest_dir,
                source=source,
                dataset=dataset,
                url=last_url,
                params=base_params,
                rows=len(df),
                min_ts=min_ts,
                max_ts=max_ts,
                sha256=digest,
                schema_version=SCHEMA_VERSION,
                git_sha=repo_git_sha(),
                overwrite=not self._forbid_overwrite,
            )
        return df

    # -- public API ---------------------------------------------------------

    def get_futures_securities(
        self, *, write_manifest: Path | None = None
    ) -> pd.DataFrame:
        """FORTS futures instruments list (SECID, SHORTNAME, ASSETCODE, ...).

        The listing endpoint *ignores* ``start`` (a single ~536-row snapshot,
        verified against live ISS 2026-11-28), so exactly ONE request is made
        instead of ``start`` pagination. An empty/missing ``securities`` block
        raises :class:`PermanentError` (fail-fast, never a silent empty frame).
        When ``FRSTTRADE`` is present its range seeds the manifest times.
        """
        columns = [
            "SECID", "BOARDID", "SHORTNAME", "SECNAME", "LATNAME", "ASSETCODE",
            "LOTVOLUME", "INITIALMARGIN", "MINSTEP", "STEPPRICE",
            "LASTTRADEDATE", "LASTDELDATE", "SECTYPE", "BUYSELLFEE",
            "FRSTTRADE",
        ]
        self._refuse_existing_manifest(write_manifest)
        path = "engines/futures/markets/forts/securities.json"
        params = {
            "iss.meta": "off",
            "iss.only": "securities",
            "securities.columns": ",".join(columns),
        }
        payload = self._get_resource(path, params)
        block = (payload or {}).get("securities") or {}
        cols = block.get("columns") or list(columns)
        rows = block.get("data") or []
        if not rows:
            raise PermanentError(
                "futures_securities: empty securities block from ISS (fail-fast)"
            )
        df = pd.DataFrame(rows, columns=cols)
        if write_manifest is not None:
            min_ts = max_ts = None
            if "FRSTTRADE" in df.columns and len(df):
                parsed = pd.to_datetime(df["FRSTTRADE"], errors="coerce", utc=True)
                parsed = parsed.dropna()
                if len(parsed):
                    min_ts = parsed.min()
                    max_ts = parsed.max()
            digest = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
            write_manifest_file(
                write_manifest,
                source="moex_iss",
                dataset="futures_securities",
                url=self._build_url(path, params),
                params={},
                rows=len(df),
                min_ts=min_ts,
                max_ts=max_ts,
                sha256=digest,
                schema_version=SCHEMA_VERSION,
                git_sha=repo_git_sha(),
                overwrite=not self._forbid_overwrite,
            )
        return df

    @staticmethod
    def _validate_secid(secid: str) -> str:
        if not secid or not str(secid).strip():
            raise ValueError("secid must be a non-empty contract code")
        return str(secid).strip()

    def get_security_specs(self, secid: str) -> dict[str, Any]:
        """Contract specification dict (SECID, SHORTNAME, LOTVOLUME, MINSTEP,
        STEPPRICE, INITIALMARGIN, BUYSELLFEE, FRSTTRADE, ...).

        Parses the ``securities`` block of ``securities/<secid>.json`` (the
        block present on live ISS; there is no ``description`` block there).
        Empty/missing ``data`` raises :class:`PermanentError`.
        """
        secid = self._validate_secid(secid)
        params = {"iss.meta": "off"}
        payload = self._get_resource(
            f"engines/futures/markets/forts/securities/{secid}.json", params
        )
        block = (payload or {}).get("securities") or {}
        cols = block.get("columns") or []
        rows = block.get("data") or []
        if not rows:
            raise PermanentError(
                f"securities/{secid}: empty securities block from ISS (fail-fast)"
            )
        row = rows[0]
        return {name: (value if value is not None else None)
                for name, value in zip(cols, row)}

    def get_candles(
        self,
        secid: str,
        start: date,
        end: date,
        interval: str = "1",
        board: str = "FUT",
        *,
        write_manifest: Path | None = None,
    ) -> pd.DataFrame:
        """Minute candles; ``begin`` column is UTC tz-aware.

        Paginated via ISS ``start`` with a hard max_pages cap. Rows are
        deduplicated on ``begin`` and kept sorted.
        """
        secid = self._validate_secid(secid)
        if start > end:
            raise ValueError(f"start {start} must be <= end {end}")
        self._refuse_existing_manifest(write_manifest)
        columns = ["begin", "open", "high", "low", "close", "volume", "value"]

        def transform(df: pd.DataFrame) -> pd.DataFrame:
            if not df.empty:
                # ISS `begin` is naive wall time in the session timezone
                # (default Europe/Moscow, fixed +3, no DST): localize, then
                # convert to the storage timezone (UTC) so storage is tz-aware
                # (spec §3.5) and joins with T-Invest line up to the minute.
                df["begin"] = (
                    pd.to_datetime(df["begin"])
                    .dt.tz_localize(self._timezone_session)
                    .dt.tz_convert(self._timezone_storage)
                )
                df = (df.drop_duplicates(subset=["begin"])
                        .sort_values("begin")
                        .reset_index(drop=True))
            return df

        return self._fetch_pages(
            f"engines/futures/markets/forts/boards/{board}/securities/{secid}/candles.json",
            {"from": start.isoformat(), "till": end.isoformat(), "interval": str(interval)},
            block="candles",
            columns=columns,
            source="moex_iss",
            dataset="candles",
            write_manifest_dir=write_manifest,
            transform=transform,
            min_ts_col="begin",
            max_ts_col="begin",
        )

    def get_daily_history(
        self, secid: str, year: int, *, write_manifest: Path | None = None
    ) -> pd.DataFrame:
        """Daily history (TRADEDATE, O/H/L/C, VOLUME, OPENPOSITION=OI,
        SETTLEPRICE, WAPRICE, NUMTRADES, OPENPOSITIONVALUE).

        Paginates by month chunks (12 requests + ISS start-pagination). The
        returned frame is normalized back up to :data:`DAILY_HISTORY_COLUMNS`.
        A contract/year that ISS serves without one of the fields yields NaN in
        that column (never an exception from a missing column; QA accounts for
        the gaps).
        """
        import calendar

        secid = self._validate_secid(secid)
        columns = DAILY_HISTORY_COLUMNS
        self._refuse_existing_manifest(write_manifest)
        frames: list[pd.DataFrame] = []
        for month in range(1, 13):
            last_day = calendar.monthrange(year, month)[1]
            month_df = self._fetch_pages(
                f"history/engines/futures/markets/forts/securities/{secid}.json",
                {
                    "from": f"{year}-{month:02d}-01",
                    "till": f"{year}-{month:02d}-{last_day:02d}",
                },
                block="history",
                columns=columns,
                source="moex_iss",
                dataset="daily_history",
            )
            frames.append(month_df)
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
        if not df.empty:
            df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
            df = df.drop_duplicates(subset=["TRADEDATE"]).sort_values("TRADEDATE")
        # T1/A5: pad any column ISS omitted with NaN and enforce canonical order
        # so every returned frame carries the full DAILY_HISTORY_COLUMNS schema.
        for col in columns:
            if col not in df.columns:
                df[col] = np.nan
        df = df.reindex(columns=columns).reset_index(drop=True)
        if write_manifest is not None:
            digest = hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()
            write_manifest_file(
                write_manifest,
                source="moex_iss",
                dataset="daily_history",
                url=self._build_url("history/engines/futures/markets/forts/securities/"
                                    f"{secid}.json", {"iss.meta": "off"}),
                params={"year": year},
                rows=len(df),
                min_ts=df["TRADEDATE"].min() if len(df) else None,
                max_ts=df["TRADEDATE"].max() if len(df) else None,
                sha256=digest,
                schema_version=SCHEMA_VERSION,
                git_sha=repo_git_sha(),
                overwrite=not self._forbid_overwrite,
            )
        return df

    def get_buysellfee(self, secid: str) -> float | None:
        """Exchange fee (BUYSELLFEE) per contract, or None if unavailable."""
        specs = self.get_security_specs(secid)
        raw = specs.get("BUYSELLFEE")
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None


__all__ = ["DAILY_HISTORY_COLUMNS", "MoexIssClient"]
