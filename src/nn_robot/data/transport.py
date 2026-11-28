"""Shared data-layer infrastructure for nn_robot.

TLS with the project CA bundle, retry with exponential backoff, a thread-safe
token-bucket rate limiter, git/run metadata, and dataset manifests.

Everything in this module is stdlib-only and touches neither the network nor
secrets at import time.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import random
import socket
import ssl
import subprocess
import threading
import time
import urllib.error
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

# Project root, computed from this file (src/nn_robot/data/transport.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
# Never hard-code absolute paths (e.g. Windows drive letters) anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

CA_BUNDLE_REL = Path("configs") / "certs" / "ca_bundle.pem"
DEFAULT_TIMEOUT_S = 30.0


class DataError(Exception):
    """Base class for all nn_robot data-layer errors."""


class TransientError(DataError):
    """Retryable: network failures, HTTP 429, HTTP 5xx."""


class PermanentError(DataError):
    """Non-retryable: HTTP 4xx (except 429), configuration problems, auth."""


class PageLimitError(DataError):
    """ISS pagination hit the ``max_pages`` cap while data was still flowing.

    Raised instead of returning a silently truncated dataset (the worst
    failure mode for training). The caller must narrow the requested range.
    """


def load_ca_bundle() -> Path:
    """Return the project CA bundle path (fail-fast if missing)."""
    path = PROJECT_ROOT / CA_BUNDLE_REL
    if not path.is_file():
        raise FileNotFoundError(
            f"CA bundle missing at {CA_BUNDLE_REL}; "
            "run Phase 0 bootstrap to assemble certifi + Russian CAs"
        )
    return path


def make_ssl_context() -> ssl.SSLContext:
    """SSL context with the project CA bundle and full certificate verification."""
    ctx = ssl.create_default_context(cafile=str(load_ca_bundle()))
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def repo_git_sha() -> str:
    """Short HEAD sha of the project repo; 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = proc.stdout.strip()
        return sha if sha else "unknown"
    except Exception:  # noqa: BLE001 - any git failure means 'unknown'
        return "unknown"


def sha256_file(path: Path) -> str:
    """Hex SHA256 of a file (streaming)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso_utc(value: Any) -> str | None:
    """Serialize a datetime/date/str into ISO-8601 UTC; None stays None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.isoformat()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).isoformat()
    return str(value)


def write_manifest(
    dir: Path,
    *,
    source: str,
    dataset: str,
    url: str,
    params: dict[str, Any],
    rows: int,
    min_ts: Any,
    max_ts: Any,
    sha256: str,
    schema_version: str,
    git_sha: str,
    overwrite: bool = False,
    **extra: Any,
) -> Path:
    """Write a dataset manifest.json (data-ingest, §8).

    Refuses to overwrite an existing manifest unless ``overwrite=True``
    (FileExistsError). ``min_ts``/``max_ts`` are stored as ``min_ts_utc`` /
    ``max_ts_utc`` in ISO-8601 UTC.
    """
    dir = Path(dir)
    target = dir / "manifest.json"
    if target.exists() and not overwrite:
        raise FileExistsError(f"manifest already exists: {target}")
    manifest: dict[str, Any] = {
        "source": source,
        "dataset": dataset,
        "url": url,
        "params": params,
        "ingest_ts_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(rows),
        "min_ts_utc": _iso_utc(min_ts),
        "max_ts_utc": _iso_utc(max_ts),
        "sha256": sha256,
        "schema_version": schema_version,
        "git_sha": git_sha,
    }
    manifest.update(extra)
    dir.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    logger.info("manifest written: %s", target)
    return target


def _retryable(exc: BaseException, retryable: Sequence[int]) -> bool:
    """True if ``exc`` should be retried (transient-only)."""
    if isinstance(exc, TransientError):
        return True
    if isinstance(exc, PermanentError):
        return False
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code in retryable
    # Network / transport errors are transient. HTTPError subclasses URLError,
    # but its .code was already checked above, so OSError here means transport.
    if isinstance(exc, (urllib.error.URLError, ConnectionError, TimeoutError,
                        socket.timeout, OSError)):
        return True
    return False


def retry_call(
    fn: Callable[[], Any],
    *,
    attempts: int = 4,
    base_delay_s: float = 0.5,
    max_delay_s: float = 8.0,
    backoff: float = 2.0,
    jitter: float = 0.1,
    retryable: Sequence[int] = (429, 500, 502, 503, 504),
    on_retry: Callable[..., Any] | None = None,
) -> Any:
    """Call ``fn`` with exponential backoff + random jitter on transient errors.

    Only transient failures (see :class:`TransientError`, HTTP 429/5xx, and
    network errors) are retried. ``PermanentError`` and other HTTP 4xx are
    re-raised immediately. After all attempts the last exception is re-raised.
    ``on_retry(exc, attempt, delay_s)`` is invoked before each sleep.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            if not _retryable(exc, retryable) or attempt >= attempts:
                raise
            delay = min(max_delay_s, base_delay_s * (backoff ** (attempt - 1)))
            if jitter > 0:
                delay += random.uniform(0.0, jitter)
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            time.sleep(delay)


class RateLimiter:
    """Thread-safe token bucket.

    ``rate`` tokens are added every ``per_seconds``; bucket capacity is
    ``rate`` tokens (allows a full-rate burst). ``acquire(tokens)`` blocks
    until the requested number of tokens is available. Usable as a context
    manager.
    """

    def __init__(self, rate: float, per_seconds: float = 60.0) -> None:
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if per_seconds <= 0:
            raise ValueError("per_seconds must be > 0")
        self._rate = float(rate)
        self._per_seconds = float(per_seconds)
        self._capacity = float(rate)
        self._tokens = float(rate)
        self._last = time.monotonic()
        self._cond = threading.Condition()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate / self._per_seconds)
            self._last = now

    def acquire(self, tokens: float = 1.0) -> None:
        if tokens <= 0:
            raise ValueError("tokens must be > 0")
        with self._cond:
            while True:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                need = tokens - self._tokens
                wait = need * self._per_seconds / self._rate
                self._cond.wait(timeout=min(wait, 0.05))

    def __enter__(self) -> RateLimiter:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        return False


@dataclass(frozen=True)
class RateLimits:
    """T-Invest API rate limits (per minute), data-ingest §4."""

    candles_per_minute: int
    orders_per_minute: int
    stop_orders_per_minute: int


DEFAULT_TINKOFF_LIMITS = RateLimits(candles_per_minute=300,
                                    orders_per_minute=100,
                                    stop_orders_per_minute=50)


def merged_section(cfg: dict[str, Any] | None, key: str, defaults: dict[str, Any]) -> dict[str, Any]:
    """Merge a client config section over built-in defaults.

    Accepts the section mapping itself (``{base_url: ...}``), a full
    ``data_sources`` mapping (``{data_sources: {<key>: {...}, ...}}``), or a
    mapping with ``<key>`` at the top level. None means defaults only.
    """
    if not cfg:
        return dict(defaults)
    section = None
    if isinstance(cfg, dict):
        if key in cfg:
            section = cfg[key]
        elif isinstance(cfg.get("data_sources"), dict) and key in cfg["data_sources"]:
            section = cfg["data_sources"][key]
    if section is None:
        section = cfg
    section = section or {}
    out = dict(defaults)
    out.update({k: v for k, v in section.items() if v is not None})
    return out


def manifest_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return the ``manifest`` section of a ``data_sources`` config (or {}).

    Accepts either the full ``{data_sources: {manifest: {...}, ...}}`` mapping
    or ``manifest`` at the top level (data-ingest §7).
    """
    if not isinstance(config, dict):
        return {}
    src = config.get("data_sources") if isinstance(config.get("data_sources"), dict) else config
    if isinstance(src, dict) and isinstance(src.get("manifest"), dict):
        return dict(src["manifest"])
    return {}


# Errors that signal a transient failure while opening/reading an HTTP
# response for a successful request: connection problems, timeouts, partial
# reads. ``OSError`` covers URLError, TimeoutError (== socket.timeout),
# ConnectionError and ConnectionResetError; ``IncompleteRead`` is a
# http.client.HTTPException and must be listed explicitly.
TRANSIENT_READ_ERRORS: tuple[type[Any], ...] = (OSError, http.client.IncompleteRead)


def read_json_body(resp: Any, *, context: str) -> Any:
    """Read an HTTP body and decode it as JSON (spec §3.6).

    Transport failures while reading (timeout, reset, partial read) and a
    malformed JSON body returned by a *successful* HTTP response surface as
    :class:`TransientError` (retried by ``retry_call``) - never a bare
    urllib/http.client/ValueError the caller cannot classify. HTTP status
    handling stays in the caller (429/5xx -> TransientError, 4xx ->
    PermanentError).
    """
    try:
        raw = resp.read()
    except TRANSIENT_READ_ERRORS as exc:
        raise TransientError(f"{context}: failed to read response body (retryable)") from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TransientError(f"{context}: malformed JSON in response body (retryable)") from exc


def read_binary_body(resp: Any, *, context: str) -> bytes:
    """Read an HTTP body as raw bytes, wrapping transport errors as
    :class:`TransientError` (spec §3.6)."""
    try:
        return resp.read()
    except TRANSIENT_READ_ERRORS as exc:
        raise TransientError(f"{context}: failed to read response body (retryable)") from exc


__all__ = [
    "PROJECT_ROOT",
    "CA_BUNDLE_REL",
    "DEFAULT_TIMEOUT_S",
    "DataError",
    "TransientError",
    "PermanentError",
    "PageLimitError",
    "load_ca_bundle",
    "make_ssl_context",
    "repo_git_sha",
    "sha256_file",
    "write_manifest",
    "retry_call",
    "RateLimiter",
    "RateLimits",
    "DEFAULT_TINKOFF_LIMITS",
    "merged_section",
    "manifest_config",
    "read_json_body",
    "read_binary_body",
    "TRANSIENT_READ_ERRORS",
]
