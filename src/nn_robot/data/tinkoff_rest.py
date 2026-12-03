"""T-Invest REST (read-only) data client.

REST transport via urllib/http.client with the project CA bundle, Bearer
authentication, per-category rate limiting (300/100/50 per minute), and
transient-error retry (data-ingest, §6). No order/stop-order methods exist
here by design; execution lives in a separate module (later cycle).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from nn_robot.data.transport import (
    DEFAULT_TIMEOUT_S,
    DEFAULT_TINKOFF_LIMITS,
    PROJECT_ROOT,
    TRANSIENT_READ_ERRORS,
    DataError,
    PermanentError,
    RateLimiter,
    RateLimits,
    TransientError,
    make_ssl_context,
    manifest_config,
    merged_section,
    read_binary_body,
    read_json_body,
    repo_git_sha,
    retry_call,
    sha256_file,
    write_manifest,
)

logger = logging.getLogger(__name__)

_DEFAULTS: dict[str, Any] = {
    "base_url": "https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.",
    "history_base_url": "https://invest-public-api.tinkoff.ru/history-data",
    "rate_limits": {
        "candles_per_minute": 300,
        "orders_per_minute": 100,
        "stop_orders_per_minute": 50,
    },
    "retry": {"attempts": 4, "base_delay_s": 0.5, "max_delay_s": 8.0},
    "data_root": "data/raw",
}

SCHEMA_VERSION = "1.0"
TOKEN_ENV_NAMES = ("TINKOFF_READONLY_TOKEN", "INVEST_TOKEN")
ACCOUNT_ENV_NAME = "TINKOFF_ACCOUNT_ID"


class TinkoffRestClient:
    """Read-only REST client for T-Invest public data."""

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        token: str | None = None,
        account_id: str | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        cfg = merged_section(config, "tinkoff", _DEFAULTS)
        self._base_url = str(cfg["base_url"])  # keep trailing '.': <Service>/<Method>
        self._history_base_url = str(cfg["history_base_url"]).rstrip("/")
        # Security (Bug 4): the Bearer token is a secret; never send it over
        # plaintext http. No allow_http escape hatch for T-Invest (unlike the
        # public ISS reads). MITM/integrity guard, not just a warning.
        for name, value in (("base_url", self._base_url),
                            ("history_base_url", self._history_base_url)):
            if urllib.parse.urlparse(value).scheme == "http":
                raise PermanentError(
                    f"TinkoffRestClient {name} is http:// - the read-only "
                    "Bearer token would be sent in plaintext; HTTPS is required"
                )
        self._token = token or self._resolve_token()
        if not self._token:
            raise PermanentError(
                "TinkoffRestClient needs a read-only token: pass token= or set "
                f"{' or '.join(TOKEN_ENV_NAMES)}"
            )
        self._account_id = account_id or os.environ.get(ACCOUNT_ENV_NAME)
        # A6: ``manifest.forbid_overwrite`` from config (default True): keeps
        # repeat ingest refusal symmetric with MoexIssClient.
        self._forbid_overwrite = bool(
            manifest_config(config).get("forbid_overwrite", True)
        )
        rl = cfg.get("rate_limits") or {}
        self._rate_limits = RateLimits(
            candles_per_minute=int(rl.get("candles_per_minute", DEFAULT_TINKOFF_LIMITS.candles_per_minute)),
            orders_per_minute=int(rl.get("orders_per_minute", DEFAULT_TINKOFF_LIMITS.orders_per_minute)),
            stop_orders_per_minute=int(rl.get("stop_orders_per_minute", DEFAULT_TINKOFF_LIMITS.stop_orders_per_minute)),
        )
        retry = dict(cfg.get("retry") or {})
        self._retry = {
            "attempts": int(retry.get("attempts", _DEFAULTS["retry"]["attempts"])),
            "base_delay_s": float(retry.get("base_delay_s", _DEFAULTS["retry"]["base_delay_s"])),
            "max_delay_s": float(retry.get("max_delay_s", _DEFAULTS["retry"]["max_delay_s"])),
        }
        self._limiters = {
            "candles": limiter or RateLimiter(self._rate_limits.candles_per_minute, 60.0),
            "orders": limiter or RateLimiter(self._rate_limits.orders_per_minute, 60.0),
            "stop_orders": limiter or RateLimiter(self._rate_limits.stop_orders_per_minute, 60.0),
        }
        self._ssl = make_ssl_context()
        self._timeout = DEFAULT_TIMEOUT_S
        data_root = cfg.get("data_root", "data/raw")
        root = Path(str(data_root)) if Path(str(data_root)).is_absolute() else PROJECT_ROOT / str(data_root)
        self._history_root = root / "tinkoff" / "history"
        logger.info(
            "TinkoffRestClient ready (token present=%s, account present=%s)",
            bool(self._token), bool(self._account_id),
        )

    @staticmethod
    def _resolve_token() -> str | None:
        for name in TOKEN_ENV_NAMES:
            value = os.environ.get(name)
            if value:
                return value
        return None

    # -- low-level transport -------------------------------------------------

    def _http_open(self, req: urllib.request.Request, timeout: float) -> Any:
        """Perform one request (overridable in tests)."""
        return urllib.request.urlopen(req, context=self._ssl, timeout=timeout)

    def _request(self, method: str, path: str, *, body: dict[str, Any] | None = None,
                 limiter: RateLimiter | None = None, binary: bool = False) -> Any:
        """REST call with retry + rate limiting; logs only method/path/status."""
        url = f"{self._base_url}{path.lstrip('/')}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self._token}")
        req.add_header("Content-Type", "application/json")

        rate = limiter or self._limiters["orders"]

        def run() -> Any:
            rate.acquire()
            try:
                resp = self._http_open(req, self._timeout)
            except urllib.error.HTTPError as exc:
                code = exc.code
                if code in (429, 500, 502, 503, 504):
                    raise TransientError(f"tinkoff REST {method} {path} HTTP {code}") from exc
                raise PermanentError(f"tinkoff REST {method} {path} HTTP {code}") from exc
            except TRANSIENT_READ_ERRORS as exc:
                raise TransientError(
                    f"tinkoff REST {method} {path}: transport failure (retryable)"
                ) from exc
            try:
                status = getattr(resp, "status", 200)
                logger.info("tinkoff REST %s %s -> %s", method, path, status)
                if binary:
                    return read_binary_body(resp, context=f"tinkoff REST {method} {path}")
                return read_json_body(resp, context=f"tinkoff REST {method} {path}")
            finally:
                if hasattr(resp, "close"):
                    resp.close()

        return retry_call(run, **self._retry)

    # -- read-only public API ------------------------------------------------

    def get_accounts(self) -> list[dict[str, Any]]:
        resp = self._request("POST", "UsersService/GetAccounts", body={})
        return list((resp or {}).get("accounts", []))

    def get_margin_attributes(self, account_id: str | None = None) -> dict[str, Any]:
        account = account_id or self._account_id
        resp = self._request(
            "POST", "UsersService/GetMarginAttributes", body={"accountId": account}
        )
        return dict(resp or {})

    def get_instruments_futures(self) -> pd.DataFrame:
        resp = self._request("POST", "InstrumentsService/Futures", body={})
        instruments = list((resp or {}).get("instruments", []))
        return pd.DataFrame(instruments)

    def get_candles(self, figi: str, interval: str, from_utc: datetime,
                    to_utc: datetime) -> pd.DataFrame:
        # LOW A2-RE2: naive datetimes would be interpreted as local (+3) by
        # astimezone; fail fast instead of silently shifting the window.
        for name, value in (("from_utc", from_utc), ("to_utc", to_utc)):
            if not isinstance(value, datetime) or value.tzinfo is None:
                raise TypeError("from_utc/to_utc must be timezone-aware UTC")
        resp = self._request(
            "POST", "MarketDataService/GetCandles",
            body={
                "figi": figi,
                "interval": interval,
                "from": from_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "to": to_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            limiter=self._limiters["candles"],
        )
        candles = list((resp or {}).get("candles", []))
        df = pd.DataFrame(candles)
        if not df.empty and "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True)
        return df

    def get_history_year(self, figi: str, year: int) -> Path:
        """Download and extract the yearly minute-candle archive.

        GET {history_base_url}?figi=..&year=.. returns a ZIP; it is stored as
        ``<figi>_<year>.zip``, extracted into data/raw/tinkoff/history/
        <figi>/<year>/, and a manifest is written. Returns the extraction dir.
        The manifest min/max timestamps come from the extracted csv (A3-RE2);
        a broken/not-a-zip payload raises :class:`DataError` (D5), while a
        valid-but-empty archive is handled explicitly (rows=0 manifest).

        Idempotent (spec §8): when ``manifest.forbid_overwrite`` is true (the
        default) and ``manifest.json`` already exists the call refuses with
        FileExistsError BEFORE any download/write/extract, so the zip and the
        extracted tree are never silently overwritten.
        """
        params = {"figi": str(figi), "year": int(year)}
        url = f"{self._history_base_url}?{urllib.parse.urlencode(params)}"
        out_dir = self._history_root / str(figi) / str(year)
        # guard FIRST: no mutation of any existing artefacts on a repeat ingest
        manifest_target = out_dir / "manifest.json"
        if self._forbid_overwrite and manifest_target.exists():
            raise FileExistsError(
                f"manifest already exists: {manifest_target} (idempotent ingest; "
                "refusing to overwrite)"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{figi}_{year}.zip"
        req = urllib.request.Request(url, method="GET")
        req.add_header("Authorization", f"Bearer {self._token}")

        def run() -> bytes:
            self._limiters["candles"].acquire()
            try:
                resp = self._http_open(req, self._timeout)
            except urllib.error.HTTPError as exc:
                # spec §3.6: 429/5xx -> TransientError (retried by retry_call),
                # other HTTP errors -> PermanentError (no retry). Never a bare
                # HTTPError; no token/credentials in the message.
                code = exc.code
                if code in (429, 500, 502, 503, 504):
                    raise TransientError(f"tinkoff history GET HTTP {code}") from exc
                raise PermanentError(f"tinkoff history GET HTTP {code}") from exc
            except TRANSIENT_READ_ERRORS as exc:
                raise TransientError(
                    "tinkoff history GET: transport failure (retryable)"
                ) from exc
            try:
                logger.info("tinkoff history GET %s -> %s", "history-data",
                            getattr(resp, "status", 200))
                return read_binary_body(resp, context="tinkoff history GET")
            finally:
                if hasattr(resp, "close"):
                    resp.close()

        data = retry_call(run, **self._retry)
        zip_path.write_bytes(data)
        if not zipfile.is_zipfile(zip_path):
            raise DataError(
                f"tinkoff history {figi}/{year}: downloaded payload is not a "
                "valid ZIP archive (broken/truncated download)"
            )
        digest = sha256_file(zip_path)
        try:
            with zipfile.ZipFile(zip_path, "r") as archive:
                infos = archive.infolist()
                names = archive.namelist()
                archive.extractall(out_dir)
        except zipfile.BadZipFile as exc:
            raise DataError(
                f"tinkoff history {figi}/{year}: ZIP archive is corrupt"
            ) from exc
        # LOW A3-RE2: seed min/max from the data csv (first column) instead of
        # storing nulls. Parse failures keep null with a warning, never crash.
        min_ts = max_ts = None
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if csv_names:
            try:
                frame = pd.read_csv(out_dir / csv_names[0], usecols=[0])
                if len(frame.columns) and len(frame):
                    parsed = pd.to_datetime(
                        frame[frame.columns[0]], errors="coerce", utc=True
                    ).dropna()
                    if len(parsed):
                        min_ts = parsed.min()
                        max_ts = parsed.max()
            except Exception:  # noqa: BLE001 - parsing is best-effort
                logger.warning(
                    "tinkoff history %s/%s: could not parse csv timestamps; "
                    "manifest min/max left null", figi, year,
                )
        write_manifest(
            out_dir,
            source="tinkoff",
            dataset="history_year",
            url=url,
            params=params,
            rows=len(infos),
            min_ts=min_ts,
            max_ts=max_ts,
            sha256=digest,
            schema_version=SCHEMA_VERSION,
            git_sha=repo_git_sha(),
            archive=zip_path.name,
            overwrite=not self._forbid_overwrite,
        )
        return out_dir

    def get_orderbook(self, figi: str, depth: int = 50) -> dict[str, Any]:
        resp = self._request(
            "POST", "MarketDataService/GetOrderBook",
            body={"figi": figi, "depth": int(depth)},
        )
        return dict(resp or {})

    def get_orderbook_md(self, figi: str, depth: int = 50) -> dict[str, Any]:
        """Order-book snapshot on the market-data (quotes, 300/min) bucket.

        Identical payload to :meth:`get_orderbook` but routed through the
        ``candles``/quotes limiter so forward order-book collection (ADR-0022)
        shares the 300 quotes/min budget instead of consuming the 100/min
        order-placement bucket. Read-only; never submits orders.
        """
        resp = self._request(
            "POST", "MarketDataService/GetOrderBook",
            body={"figi": figi, "depth": int(depth)},
            limiter=self._limiters["candles"],
        )
        return dict(resp or {})

    def get_last_trades(
        self, figi: str, from_utc: datetime, to_utc: datetime, limit: int = 1000
    ) -> pd.DataFrame:
        """Last-trades tape for ``[from_utc, to_utc]`` (market-data bucket).

        Read-only; mirrors ``get_candles``' tz guard and parsing (ADR-0022
        forward tape). ``time`` is parsed to tz-aware UTC. ``limit`` caps the
        per-request row count (forward collection polls short intervals, so a
        single page suffices; pagination beyond that is not implied here).
        """
        for name, value in (("from_utc", from_utc), ("to_utc", to_utc)):
            if not isinstance(value, datetime) or value.tzinfo is None:
                raise TypeError("from_utc/to_utc must be timezone-aware UTC")
        if int(limit) <= 0:
            raise ValueError("limit must be > 0")
        resp = self._request(
            "POST", "MarketDataService/GetLastTrades",
            body={
                "figi": figi,
                "from": from_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "to": to_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "limit": int(limit),
            },
            limiter=self._limiters["candles"],
        )
        trades = list((resp or {}).get("trades", []))
        df = pd.DataFrame(trades)
        if not df.empty and "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True)
        return df


__all__ = ["TinkoffRestClient"]
