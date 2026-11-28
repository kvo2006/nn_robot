"""Contract tests for nn_robot.data.transport (data-ingest §4/§8/§9)."""
from __future__ import annotations

import hashlib
import json
import ssl
import threading
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nn_robot.data import transport as tr

ROOT = Path(__file__).resolve().parents[1]


def _http_error(code: int, url: str = "https://example.test/api") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "boom", {}, None)


def test_project_root_is_project_root() -> None:
    # transport derives PROJECT_ROOT from __file__; it must be the project root
    # (i.e. a sibling of src/ and configs/), never an absolute literal path.
    assert tr.PROJECT_ROOT.is_dir()
    assert (tr.PROJECT_ROOT / "src").is_dir()
    assert (tr.PROJECT_ROOT / "configs").is_dir()
    assert tr.PROJECT_ROOT.resolve() == ROOT.resolve()


def test_load_ca_bundle_returns_bundle() -> None:
    path = tr.load_ca_bundle()
    assert path.is_file()
    assert path.name == "ca_bundle.pem"
    assert path.is_absolute()  # resolved from __file__, no hard-coded drive


def test_make_ssl_context_requires_verified_certs() -> None:
    ctx = tr.make_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_retry_succeeds_after_transient_failures() -> None:
    calls: list[int] = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise tr.TransientError("burst")
        return "ok"

    assert tr.retry_call(fn, attempts=4, base_delay_s=0.001, max_delay_s=0.01) == "ok"
    assert len(calls) == 3


def test_retry_exhaustion_reraises_last_exception() -> None:
    calls: list[int] = []

    def fn():
        calls.append(1)
        raise tr.TransientError("always")

    with pytest.raises(tr.TransientError):
        tr.retry_call(fn, attempts=2, base_delay_s=0.001, max_delay_s=0.01)
    assert len(calls) == 2  # no extra attempts beyond the budget


def test_retry_400_is_not_retried() -> None:
    calls: list[int] = []

    def fn():
        calls.append(1)
        raise _http_error(400)

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        tr.retry_call(fn, attempts=4, base_delay_s=0.001, max_delay_s=0.01)
    assert exc_info.value.code == 400
    assert len(calls) == 1


def test_retry_429_is_retried_then_succeeds() -> None:
    calls: list[int] = []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise _http_error(429)
        return "ok"

    assert tr.retry_call(fn, attempts=3, base_delay_s=0.001, max_delay_s=0.01) == "ok"
    assert len(calls) == 2


def test_retry_calls_on_retry_hook() -> None:
    events: list[tuple] = []

    def fn():
        raise tr.TransientError("x")

    def on_retry(exc, attempt, delay):
        events.append((type(exc).__name__, attempt, delay))

    with pytest.raises(tr.TransientError):
        tr.retry_call(fn, attempts=3, base_delay_s=0.001, max_delay_s=0.01,
                      jitter=0.0, on_retry=on_retry)
    assert len(events) == 2  # two retries after two failures


def test_rate_limiter_burst_then_blocks() -> None:
    limiter = tr.RateLimiter(rate=1.0, per_seconds=1.0)  # 1 token/s, cap 1
    limiter.acquire()  # consume the initial token -> bucket empty
    finished = threading.Event()

    def worker():
        limiter.acquire()
        finished.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert not finished.wait(0.3), "acquire returned before a refill (~1s expected)"
    assert finished.wait(2.0), "acquire did not return after a refill"
    thread.join(timeout=1.0)


def test_rate_limiter_context_manager() -> None:
    with tr.RateLimiter(rate=10.0, per_seconds=60.0) as limiter:
        limiter.acquire()


def test_rate_limiter_interval_follows_per_seconds() -> None:
    """Bug 2 regression: RateLimiter(rate, per_seconds) spaces acquires at
    >= per_seconds/rate. A 50/s limit (per_seconds=1.0) must average ~0.02s
    between acquires; misreading it as 50/min (per_seconds=60.0) would take
    ~24x longer (Monte-Carlo count/tolerance, no tight timing asserts)."""
    limiter = tr.RateLimiter(rate=50.0, per_seconds=1.0)
    for _ in range(50):
        limiter.acquire()  # drain the initial burst capacity
    n = 10
    start = time.monotonic()
    for _ in range(n):
        limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= n / 50.0 * 0.7, (
        f"acquires too fast ({elapsed:.3f}s < {n / 50.0 * 0.7:.3f}s); "
        "per_seconds is being ignored"
    )
    assert elapsed < 5.0, (
        f"acquires too slow ({elapsed:.3f}s); limiter looks like a 50/"
        "minute rate instead of 50/second"
    )


def test_sha256_file_and_manifest_fields(tmp_path: Path) -> None:
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"hello world")
    sha = tr.sha256_file(blob)
    assert sha == hashlib.sha256(b"hello world").hexdigest()

    manifest = tr.write_manifest(
        tmp_path,
        source="tinkoff",
        dataset="candles",
        url="https://example.test/rest/Candles",
        params={"figi": "FIGI123", "interval": "1"},
        rows=3,
        min_ts=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        max_ts=datetime(2026, 1, 1, 10, 2, 0, tzinfo=timezone.utc),
        sha256=sha,
        schema_version="1.0",
        git_sha=tr.repo_git_sha(),
        extra_field=42,
    )
    assert manifest.name == "manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    for key in ("source", "dataset", "url", "params", "ingest_ts_utc",
                "rows", "min_ts_utc", "max_ts_utc", "sha256",
                "schema_version", "git_sha"):
        assert key in doc, f"manifest missing {key}"
    assert doc["sha256"] == sha
    assert doc["rows"] == 3
    assert doc["params"] == {"figi": "FIGI123", "interval": "1"}
    assert doc["extra_field"] == 42
    assert doc["git_sha"], "git_sha must be non-empty in a git repo"
    assert doc["min_ts_utc"].startswith("2026-01-01T")
    assert doc["max_ts_utc"] >= doc["min_ts_utc"]
    # naive datetime is stored as UTC
    assert doc["min_ts_utc"].endswith("+00:00")


def test_manifest_refuses_overwrite_by_default(tmp_path: Path) -> None:
    kwargs = dict(source="s", dataset="d", url="u", params={}, rows=0,
                  min_ts=None, max_ts=None, sha256="x",
                  schema_version="1.0", git_sha="g")
    tr.write_manifest(tmp_path, **kwargs)
    with pytest.raises(FileExistsError):
        tr.write_manifest(tmp_path, **kwargs)
    # explicit overwrite is allowed
    tr.write_manifest(tmp_path, **kwargs, overwrite=True)
    assert (tmp_path / "manifest.json").is_file()


def test_rate_limits_defaults() -> None:
    triple = (tr.DEFAULT_TINKOFF_LIMITS.candles_per_minute,
              tr.DEFAULT_TINKOFF_LIMITS.orders_per_minute,
              tr.DEFAULT_TINKOFF_LIMITS.stop_orders_per_minute)
    assert triple == (300, 100, 50)
    limits = tr.RateLimits(candles_per_minute=300, orders_per_minute=100,
                           stop_orders_per_minute=50)
    assert limits.candles_per_minute == 300
    assert limits.orders_per_minute == 100
    assert limits.stop_orders_per_minute == 50
