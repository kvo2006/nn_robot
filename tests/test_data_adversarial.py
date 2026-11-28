"""Adversarial contract tests for the data-ingest specification.

Single source of truth: ``docs/architecture/data-ingest.md`` (SSoT). This file is
written BLIND by T-2 (red team) against the SPEC (§4-§6 public names), never
against T-1's implementation. Every test runs on mocks/fixtures only: no network,
no real tokens. A faithful implementation must satisfy all of them.

The module self-skips via ``pytest.importorskip`` until T-1 lands the
``src/nn_robot/data`` package; see ``docs/architecture/data-ingest-redteam.md``.

Run:  .\\scripts\\run.ps1 -m pytest tests\\test_data_adversarial.py -q
"""
from __future__ import annotations

import hashlib
import http.client
import json
import logging
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas", reason="pandas not installed in the project venv")

# --- blind contract surface: only public names from spec §4-§6 -----------------
moex_iss = pytest.importorskip(
    "nn_robot.data.moex_iss", reason="T-1 not merged yet: src/nn_robot/data absent"
)
tinkoff_rest = pytest.importorskip(
    "nn_robot.data.tinkoff_rest", reason="T-1 not merged yet: src/nn_robot/data absent"
)
transport = pytest.importorskip(
    "nn_robot.data.transport", reason="T-1 not merged yet: src/nn_robot/data absent"
)

from nn_robot.data.moex_iss import MoexIssClient  # noqa: E402
from nn_robot.data.tinkoff_rest import TinkoffRestClient  # noqa: E402
from nn_robot.data.transport import (  # noqa: E402
    PermanentError,
    RateLimiter,
    TransientError,
    make_ssl_context,
    retry_call,
    sha256_file,
    write_manifest,
)


ROOT = Path(__file__).resolve().parents[1]

# A token value that would be obviously visible in any leaked output.
DUMMY_TOKEN = "DUMMY_READONLY_TOKEN_7f3a-9c11"

# -- spec §8: mandatory manifest fields.
REQUIRED_MANIFEST = {
    "source", "dataset", "url", "params", "ingest_ts_utc", "rows",
    "min_ts_utc", "max_ts_utc", "sha256", "schema_version", "git_sha",
}

# spec §5: get_candles must return these columns.
ISS_COLUMNS = ["begin", "open", "high", "low", "close", "volume", "value"]


def spec_config(**overrides) -> dict:
    """Config shaped as the ``data_sources`` mapping of spec §7 (section keys).

    Small page_limit/max_pages keep pagination tests fast and deterministic;
    each section key may be overridden by a dict, e.g. spec_config(moex_iss=...).
    """
    cfg = {
        "moex_iss": {
            "base_url": "https://iss.moex.com/iss/",
            "allow_http_fallback": False,
            "page_limit": 3,
            "max_pages": 10,
            "rate_limit_per_second": 1000,
            "retry": {"attempts": 1, "base_delay_s": 0.0, "max_delay_s": 0.01},
        },
        "tinkoff": {
            "base_url": (
                "https://invest-public-api.tbank.ru/rest/"
                "tinkoff.public.invest.api.contract.v1."
            ),
            "history_base_url": "https://invest-public-api.tinkoff.ru/history-data",
            "rate_limits": {
                "candles_per_minute": 300,
                "orders_per_minute": 100,
                "stop_orders_per_minute": 50,
            },
            "retry": {"attempts": 1, "base_delay_s": 0.0, "max_delay_s": 0.01},
        },
    }
    for key, value in overrides.items():
        if not isinstance(value, dict):
            raise ValueError(f"spec_config override for {key!r} must be a dict")
        cfg[key].update(value)
    return cfg


def fast_limiter() -> RateLimiter:
    """A limiter that never sleeps, so tests are not slowed down."""
    return RateLimiter(rate=1e9, per_seconds=60.0)


# --- transport stubs: simulate urllib + http.client, forbid real network --------

class FakeHTTPResponse:
    def __init__(self, status: int, body: bytes, url: str = "") -> None:
        self.status = status
        self.url = url
        self._body = body

    def read(self) -> bytes:
        return self._body

    def getcode(self) -> int:
        return self.status

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *exc_info) -> None:
        return None


class TransportRecorder:
    def __init__(self, respond, max_calls: int = 60) -> None:
        self.respond = respond  # url: str -> (status, dict)
        self.max_calls = max_calls
        self.calls: list[tuple[str, dict]] = []

    def _record(self, url: str, headers: dict | None) -> None:
        self.calls.append((url, headers or {}))
        if len(self.calls) > self.max_calls:
            raise AssertionError(
                "adversarial: transport called too many times "
                f"({len(self.calls)} > {self.max_calls}) - likely an infinite loop"
            )


def install_http_stub(monkeypatch: pytest.MonkeyPatch,
                      respond, max_calls: int = 60) -> TransportRecorder:
    """Patch the two stdlib transports named in spec §6 (urllib/http.client).

    ``respond(url) -> (status, json_dict)``; status >= 400 on the urllib path
    raises :class:`urllib.error.HTTPError` exactly like a real default opener.
    The http.client path is faked fully (no socket I/O).
    """
    rec = TransportRecorder(respond, max_calls=max_calls)

    def fake_urlopen(req, *args, **kwargs):
        url = getattr(req, "full_url", None) or str(req)
        status, payload = rec.respond(url)
        rec._record(url, dict(getattr(req, "headers", {}) or {}))
        body = json.dumps(payload).encode("utf-8")
        if status >= 400:
            raise urllib.error.HTTPError(url, status, f"http {status}", {}, None)
        return FakeHTTPResponse(status, body, url=url)

    def fake_request(self, method, url, body=None, headers=None):
        status, payload = rec.respond(url)
        rec._record(url, headers or {})
        self._adversarial_status = status
        self._adversarial_body = json.dumps(payload).encode("utf-8")

    def fake_getresponse(self):
        status = getattr(self, "_adversarial_status", None)
        if status is None:
            raise AssertionError("adversarial: real network attempted without stub")
        return FakeHTTPResponse(status, getattr(self, "_adversarial_body", b""))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen, raising=True)
    for conn in (http.client.HTTPSConnection, http.client.HTTPConnection):
        monkeypatch.setattr(conn, "request", fake_request, raising=True)
        monkeypatch.setattr(conn, "getresponse", fake_getresponse, raising=True)
    return rec


def iss_rows(n: int, start_ts: str = "2026-01-01 10:00:00") -> list[list]:
    base = datetime.strptime(start_ts, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=timezone.utc
    )
    rows = []
    for i in range(n):
        ts = base + timedelta(minutes=i)
        rows.append(
            [
                ts.strftime("%Y-%m-%d %H:%M:%S"),
                100.0 + i, 100.5 + i, 99.5 + i, 100.2 + i, 10 + i, 1000.0 + i,
            ]
        )
    return rows


def iss_payload(rows: list[list]) -> dict:
    return {"candles": {"columns": ISS_COLUMNS, "data": rows}}


def paginate_rows(rows: list[list], page_limit: int):
    """ISS-like responder: serve slices by ?start= and terminate with empty page."""
    def respond(url: str):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start = int(qs.get("start", ["0"])[0])
        return 200, iss_payload(rows[start:start + page_limit])
    return respond


def _query_start(url: str) -> int | None:
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    vals = qs.get("start")
    if not vals:
        return None
    return int(vals[0])


# ==============================================================================
# Security: TLS + secrets
# ==============================================================================

def test_ssl_context_requires_server_certificate() -> None:
    """spec §4 make_ssl_context / §3.3: verify must be on, hostname checked."""
    ctx = make_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def _strip_comment(line: str) -> str:
    """Drop a trailing #-comment (heuristic; repo source has no '#' in strings)."""
    return line.split("#", 1)[0]


FORBIDDEN = [
    re.compile(r"verify\s*[:=]\s*False"),
    re.compile(r"\bCERT_NONE\b"),
    re.compile(r"_create_unverified_context"),
    re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z]:[\\/]"),  # windows absolute path
]


def test_no_forbidden_security_strings_or_absolute_paths() -> None:
    """spec §3.2/§3.3, acceptance §10.4: grep real code, skipping comments/docs."""
    hits: list[str] = []
    for base in (ROOT / "src", ROOT / "configs"):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml"}:
                continue
            if "__pycache__" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                code = _strip_comment(line)
                for pat in FORBIDDEN:
                    if pat.search(code):
                        hits.append(
                            f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}"
                        )
    assert not hits, "forbidden pattern found:\n" + "\n".join(hits)


@pytest.mark.parametrize("status", [401, 403])
def test_tinkoff_token_never_leaks_on_auth_error(
    status: int, monkeypatch: pytest.MonkeyPatch, capsys, caplog
) -> None:
    """spec §3.4/§6 redaction, ADR-0007 §3: token not in exception/log/URL."""
    rec = install_http_stub(monkeypatch, lambda url: (status, {}))

    def _auth(headers: dict) -> str:
        for k, v in (headers or {}).items():
            if str(k).lower() == "authorization":
                return str(v)
        return ""

    client = TinkoffRestClient(
        config=spec_config(), token=DUMMY_TOKEN, limiter=fast_limiter()
    )
    with caplog.at_level(logging.DEBUG):
        try:
            client.get_accounts()
        except Exception as exc:  # any wrapper the implementation raises
            assert DUMMY_TOKEN not in str(exc), "token leaked into exception"
            assert DUMMY_TOKEN not in repr(exc), "token leaked into exception repr"
        else:
            pytest.fail("expected an error for HTTP %s" % status)

    assert DUMMY_TOKEN not in caplog.text, "token leaked into a log record"
    out = capsys.readouterr()
    assert DUMMY_TOKEN not in out.out, "token leaked to stdout"
    assert DUMMY_TOKEN not in out.err, "token leaked to stderr"

    # Bearer header must carry the token; the URL must not.
    auths = [_auth(h) for _, h in rec.calls]
    assert not rec.calls or any(
        a.startswith("Bearer ") for a in auths
    ), "Authorization: Bearer header missing"
    for url, _ in rec.calls:
        assert DUMMY_TOKEN not in url, "token leaked into the request URL"


# ==============================================================================
# Edge cases: empty / malformed inputs, no infinite loops
# ==============================================================================

def test_zero_candles_empty_pages_terminate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §9: no data must terminate, not loop forever."""
    rec = install_http_stub(monkeypatch, lambda url: (200, iss_payload([])))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    try:
        result = client.get_candles(
            secid="SiZ6", start=date(2026, 1, 1), end=date(2026, 1, 5)
        )
    except AssertionError as exc:
        if str(exc).startswith("adversarial:"):
            pytest.fail("infinite loop on empty data (pagination start made no progress)")
        raise
    except Exception:
        result = None  # a documented error is acceptable; termination is the invariant
    assert isinstance(result, pd.DataFrame) or result is None
    assert len(rec.calls) <= 20, "too many pages requested for empty data"


def test_start_in_future_terminates_without_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §9: 'start from the future' is in-scope; must not crash or loop."""
    rec = install_http_stub(monkeypatch, lambda url: (200, iss_payload([])))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    future = date.today() + timedelta(days=365)
    try:
        result = client.get_candles(secid="SiZ6", start=future, end=future + timedelta(days=30))
    except AssertionError as exc:
        if str(exc).startswith("adversarial:"):
            pytest.fail("infinite loop on empty future data")
        raise
    except Exception:
        result = None
    assert isinstance(result, pd.DataFrame) or result is None
    assert len(rec.calls) <= 20


def test_end_before_start_rejected_before_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §9: end < start -> ValueError/PermanentError, no request sent."""
    rec = install_http_stub(monkeypatch, lambda url: (200, iss_payload([])))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    with pytest.raises((ValueError, PermanentError)):
        client.get_candles(
            secid="SiZ6", start=date(2026, 2, 1), end=date(2026, 1, 1)
        )
    assert len(rec.calls) == 0


@pytest.mark.parametrize("secid", ["", "   ", " \t "])
def test_blank_secid_rejected_without_network(
    secid: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec §9: empty secid must be rejected before any request."""
    rec = install_http_stub(monkeypatch, lambda url: (200, iss_payload([])))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    with pytest.raises((ValueError, PermanentError)):
        client.get_candles(secid=secid, start=date(2026, 1, 1), end=date(2026, 1, 5))
    assert len(rec.calls) == 0


# ==============================================================================
# Pagination
# ==============================================================================

def test_pagination_merges_all_pages_no_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §5: multiple pages merge into one, deduplicated, ordered DataFrame."""
    rows = iss_rows(9)
    rec = install_http_stub(monkeypatch, paginate_rows(rows, page_limit=3))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    df = client.get_candles(secid="SiZ6", start=date(2026, 1, 1), end=date(2026, 1, 10))
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 9, f"expected 9 rows, got {len(df)} (pagination lost rows)"
    assert df["begin"].nunique() == 9, "duplicate candles from pagination"
    assert not df.duplicated().any(), "duplicate rows from pagination"
    assert df["begin"].is_monotonic_increasing or df["begin"].is_monotonic_decreasing
    assert 2 <= len(rec.calls) <= 6, (
        f"unexpected page count {len(rec.calls)}; expected ~4 (3 pages + 1 empty probe)"
    )
    # begin must be tz-aware UTC (spec §5)
    dtype = df["begin"].dtype
    if not getattr(dtype, "tz", None):
        pytest.fail(f"begin must be tz-aware datetime64[ns, UTC]; got {dtype}")
    tz = getattr(dtype, "tz", None)
    assert tz is not None and tz.utcoffset(None) == timedelta(0), (
        "begin must be tz-aware UTC"
    )


def test_pagination_never_requests_negative_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §9: no request may carry a negative page offset."""
    rows = iss_rows(6)
    rec = install_http_stub(monkeypatch, paginate_rows(rows, page_limit=3))
    client = MoexIssClient(config=spec_config(), limiter=fast_limiter())
    client.get_candles(secid="SiZ6", start=date(2026, 1, 1), end=date(2026, 1, 10))
    for url, _ in rec.calls:
        start = _query_start(url)
        assert start is None or start >= 0, f"negative page offset in {url}"


def test_max_pages_hard_cap_stops_runaway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """spec §5/§7: runaway pagination stops at max_pages (data never ends here)."""
    rows = iss_rows(3)  # a "full" page that never empties -> infinite source
    rec = install_http_stub(monkeypatch, paginate_rows(rows, page_limit=3))
    client = MoexIssClient(
        config=spec_config(moex_iss={"max_pages": 2}), limiter=fast_limiter()
    )
    max_pages = 2
    try:
        result = client.get_candles(
            secid="SiZ6", start=date(2026, 1, 1), end=date(2026, 1, 10)
        )
    except AssertionError as exc:
        if str(exc).startswith("adversarial:"):
            pytest.fail("no max_pages guard: pagination never terminates")
        raise
    except Exception:
        result = None  # a documented max-pages error is acceptable
    pages = len(rec.calls)
    assert pages <= max_pages + 2, (
        f"made {pages} requests; hard cap max_pages={max_pages} was ignored"
    )
    if isinstance(result, pd.DataFrame):
        assert len(result) <= max_pages * 3, "returned rows beyond max_pages cap"


# ==============================================================================
# Rate limiter
# ==============================================================================

def _timed_acquire(limiter: RateLimiter, timeout: float = 8.0) -> float:
    """Call acquire() in a worker thread so a broken limiter cannot hang the suite."""
    holder: dict[str, float] = {}

    def work() -> None:
        t0 = time.monotonic()
        limiter.acquire()
        holder["dt"] = time.monotonic() - t0

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        pytest.fail("RateLimiter.acquire() did not return (broken/deadlocked limiter)")
    return holder["dt"]


def test_rate_limiter_blocks_when_bucket_exhausted() -> None:
    """spec §4: token bucket must block once the rate is exceeded."""
    limiter = RateLimiter(rate=1.0, per_seconds=1.0)  # 1 token per second
    first = _timed_acquire(limiter)
    assert first < 0.5, "first token should be served immediately"
    second = _timed_acquire(limiter)
    assert 0.4 < second < 6.0, f"second acquire must block ~1s, took {second:.3f}s"
    third = _timed_acquire(limiter)
    assert 0.4 < third < 6.0, f"third acquire must block ~1s, took {third:.3f}s"


def test_rate_limiter_thread_safety() -> None:
    """spec §4: thread-safe - two threads cannot both take the single token."""
    limiter = RateLimiter(rate=1.0, per_seconds=1.0)
    barrier = threading.Barrier(2)
    dts: list[float] = []
    lock = threading.Lock()

    def work() -> None:
        barrier.wait(timeout=5)
        t0 = time.monotonic()
        limiter.acquire()
        with lock:
            dts.append(time.monotonic() - t0)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(10)
    assert len(dts) == 2, "a thread never acquired"
    span = max(dts) - min(dts)
    assert span >= 0.5, (
        f"span {span:.3f}s: two threads appear to consume tokens concurrently "
        "(limiter is not thread-safe)"
    )


def test_rate_limiter_supports_context_manager() -> None:
    """spec §4: RateLimiter supports the context-manager protocol."""
    with RateLimiter(rate=1e9, per_seconds=60.0):
        pass
    with RateLimiter(rate=1e9, per_seconds=60.0) as limiter:
        limiter.acquire()


def test_tinkoff_rate_limits_from_config_are_300_100_50() -> None:
    """spec §4 RateLimits / §7 config / RULES §8: hard limits 300/100/50."""
    cfg_path = ROOT / "configs" / "data_sources.yaml"
    if not cfg_path.exists():
        pytest.skip("configs/data_sources.yaml not created by T-1 yet")
    import yaml  # loaded lazily: test file must collect without PyYAML

    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rl = data["data_sources"]["tinkoff"]["rate_limits"]
    assert rl["candles_per_minute"] == 300
    assert rl["orders_per_minute"] == 100
    assert rl["stop_orders_per_minute"] == 50
    manifest = data["data_sources"]["manifest"]
    assert manifest["forbid_overwrite"] is True
    assert manifest["schema_version"] == "1.0"


# ==============================================================================
# retry_call
# ==============================================================================

class _StatusError(urllib.error.HTTPError, TransientError):
    """An HTTP error that is BOTH status-flagged and TransientError: whatever the
    implementation keys on, this is transient and must be retried."""

    def __init__(self, status: int) -> None:
        # HTTPError.code must be set; .status is a read-only property on it.
        urllib.error.HTTPError.__init__(
            self, "http://stub", status, f"status {status}", {}, None
        )


class _PermStatusError(urllib.error.HTTPError, PermanentError):
    """An HTTP error that is both status-flagged and PermanentError: must NOT retried."""

    def __init__(self, status: int) -> None:
        urllib.error.HTTPError.__init__(
            self, "http://stub", status, f"status {status}", {}, None
        )


def test_retry_recovers_after_transient_errors() -> None:
    """spec §4 retry_call: transient (429/5xx) is retried; success after retries."""
    calls: list[int] = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise _StatusError(429)
        return "ok"

    assert retry_call(flaky, attempts=4, base_delay_s=0.0, max_delay_s=0.01, jitter=0.0) == "ok"
    assert len(calls) == 3


@pytest.mark.parametrize("status", [400, 401, 404])
def test_retry_never_attempted_for_client_errors(status: int) -> None:
    """spec §3.6: 400/401/404 are never retried; exactly one attempt."""
    calls: list[int] = []

    def bad():
        calls.append(1)
        raise _PermStatusError(status)

    with pytest.raises(_PermStatusError):
        retry_call(bad, attempts=4, base_delay_s=0.0, max_delay_s=0.01, jitter=0.0)
    assert len(calls) == 1, f"client error {status} was retried (calls={len(calls)})"


def test_retry_exhausts_attempts_and_reraises_last_exception() -> None:
    """spec §4: attempts exhausted -> final exception propagates, no extra calls."""
    calls: list[int] = []

    def always_fail():
        calls.append(1)
        if len(calls) > 10:
            raise RuntimeError("adversarial: retry_call loop did not stop at attempts")
        raise _StatusError(429)

    with pytest.raises(_StatusError):
        retry_call(always_fail, attempts=3, base_delay_s=0.0, max_delay_s=0.01, jitter=0.0)
    assert len(calls) == 3, f"expected exactly attempts(3) calls, got {len(calls)}"


def test_retry_does_not_wrap_non_transient_errors() -> None:
    """Non-http / non-transient exceptions pass through without retry."""
    calls: list[int] = []

    def boom():
        calls.append(1)
        raise ValueError("boom")

    with pytest.raises(ValueError):
        retry_call(boom, attempts=4, base_delay_s=0.0, max_delay_s=0.01)
    assert len(calls) == 1


# ==============================================================================
# write_manifest
# ==============================================================================

def manifest_kwargs() -> dict:
    return dict(
        source="tinkoff",
        dataset="candles_1min",
        url="https://example.invalid/candles",
        params={"figi": "ABC123", "interval": "1min"},
        rows=150,
        min_ts=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        max_ts=datetime(2026, 1, 2, 11, 30, tzinfo=timezone.utc),
        sha256="a" * 64,
        schema_version="1.0",
        git_sha="abc1234",
    )


def test_write_manifest_writes_all_mandatory_fields(tmp_path: Path) -> None:
    """spec §4/§8: manifest.json with every mandatory field, ISO-8601 UTC."""
    path = write_manifest(tmp_path, **manifest_kwargs())
    assert path == tmp_path / "manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert REQUIRED_MANIFEST <= doc.keys(), (
        f"missing fields: {REQUIRED_MANIFEST - set(doc)}"
    )
    min_ts = datetime.fromisoformat(doc["min_ts_utc"])
    max_ts = datetime.fromisoformat(doc["max_ts_utc"])
    assert min_ts.tzinfo is not None and min_ts.utcoffset() == timedelta(0)
    assert max_ts.tzinfo is not None and max_ts.utcoffset() == timedelta(0)
    assert doc["rows"] == 150
    assert doc["sha256"] == "a" * 64
    assert doc["schema_version"] == "1.0"
    assert doc["git_sha"], "git_sha must not be empty (spec §9)"


def test_write_manifest_refuses_overwrite_by_default(tmp_path: Path) -> None:
    """spec §4: second write must raise FileExistsError (forbid overwrite)."""
    write_manifest(tmp_path, **manifest_kwargs())
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path, **manifest_kwargs())


def test_write_manifest_honors_overwrite_flag(tmp_path: Path) -> None:
    """spec §4: explicit overwrite=True replaces the existing file."""
    write_manifest(tmp_path, **manifest_kwargs())
    new_rows = dict(manifest_kwargs(), rows=999)
    path = write_manifest(tmp_path, overwrite=True, **new_rows)
    assert json.loads(path.read_text(encoding="utf-8"))["rows"] == 999


def test_write_manifest_missing_mandatory_field_raises(tmp_path: Path) -> None:
    """spec §4/§8: a missing mandatory field is a TypeError and writes nothing."""
    with pytest.raises(TypeError):
        write_manifest(tmp_path)  # no kwargs at all
    partial = manifest_kwargs()
    partial.pop("url")
    with pytest.raises(TypeError):
        write_manifest(tmp_path, **partial)
    assert not (tmp_path / "manifest.json").exists()


def test_sha256_file_password_stable() -> None:
    """spec §4 sha256_file: deterministic, matches hashlib, 64 hex chars."""
    target = ROOT / ".tmp" / "adversarial_payload.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"adversarial payload\n")
    try:
        expected = hashlib.sha256(b"adversarial payload\n").hexdigest()
        assert sha256_file(target) == expected == sha256_file(target)
        assert len(sha256_file(target)) == 64
    finally:
        target.unlink(missing_ok=True)
