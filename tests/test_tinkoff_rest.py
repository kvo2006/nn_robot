"""Contract tests for the T-Invest REST client (data-ingest §6/§9), no network."""
from __future__ import annotations

import io
import json
import http.client
import urllib.error
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data import transport as tr
from nn_robot.data.tinkoff_rest import TinkoffRestClient

TOKEN = "test-readonly-token"


class FakeResp:
    status = 200

    def __init__(self, body: bytes = b"{}") -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResp:
        return self

    def __exit__(self, *exc_info) -> bool:
        return False


@pytest.fixture
def client(monkeypatch) -> TinkoffRestClient:
    monkeypatch.delenv("TINKOFF_READONLY_TOKEN", raising=False)
    monkeypatch.delenv("INVEST_TOKEN", raising=False)
    monkeypatch.delenv("TINKOFF_ACCOUNT_ID", raising=False)
    return TinkoffRestClient(token=TOKEN, account_id="acc-1")


def test_missing_token_fails_fast(monkeypatch) -> None:
    monkeypatch.delenv("TINKOFF_READONLY_TOKEN", raising=False)
    monkeypatch.delenv("INVEST_TOKEN", raising=False)
    with pytest.raises(tr.PermanentError):
        TinkoffRestClient()


def test_http_base_url_rejected_fails_fast(monkeypatch) -> None:
    """Bug 4 regression (security): http:// base_url must fail-fast at
    construction — a Bearer token would otherwise travel in plaintext. HTTPS
    remains the default; no requests are made."""
    monkeypatch.delenv("TINKOFF_READONLY_TOKEN", raising=False)
    monkeypatch.delenv("INVEST_TOKEN", raising=False)
    with pytest.raises(tr.PermanentError):
        TinkoffRestClient(
            token=TOKEN,
            config={"base_url": "http://invest-public-api.tbank.ru/rest/"},
        )


def test_token_resolved_from_env(monkeypatch) -> None:
    # hermetic: shell may export TINKOFF_ACCOUNT_ID (local .env / IDE) -> account must be absent
    monkeypatch.delenv("TINKOFF_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("TINKOFF_READONLY_TOKEN", "env-token")
    c = TinkoffRestClient()  # no token arg -> env resolution (no I/O)
    assert c._token == "env-token"
    assert c._account_id is None


def test_accounts_exact_path_and_bearer(client, monkeypatch) -> None:
    captured: dict = {}

    def fake_open(req, timeout):
        captured["req"] = req
        return FakeResp(b'{"accounts":[{"id":"acc-1","accessLevel":"READ_ONLY"}]}')

    monkeypatch.setattr(client, "_http_open", fake_open)
    accounts = client.get_accounts()
    req = captured["req"]
    assert req.get_method() == "POST"
    assert "UsersService/GetAccounts" in req.full_url
    assert req.get_header("Authorization") == f"Bearer {TOKEN}"
    header_lower = {k.lower(): v for k, v in req.headers.items()}
    assert header_lower["content-type"] == "application/json"
    assert accounts == [{"id": "acc-1", "accessLevel": "READ_ONLY"}]


def test_candles_body_and_utc_parse(client, monkeypatch) -> None:
    captured: dict = {}

    def fake_open(req, timeout):
        captured["req"] = req
        body = {
            "candles": [
                {"time": "2026-11-28T07:00:00Z", "open": 1.0, "high": 1.1,
                 "low": 0.9, "close": 1.05, "volume": 10},
                {"time": "2026-11-28T07:01:00Z", "open": 1.05, "high": 1.2,
                 "low": 1.0, "close": 1.1, "volume": 12},
            ]
        }
        return FakeResp(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(client, "_http_open", fake_open)
    df = client.get_candles(
        "FIGI001", "CANDLE_INTERVAL_1_MIN",
        datetime(2026, 11, 28, 7, 0, tzinfo=timezone.utc),
        datetime(2026, 11, 28, 8, 0, tzinfo=timezone.utc),
    )
    req = captured["req"]
    assert "MarketDataService/GetCandles" in req.full_url
    body = json.loads(req.data.decode("utf-8"))
    assert body["figi"] == "FIGI001"
    assert body["interval"] == "CANDLE_INTERVAL_1_MIN"
    assert body["from"].endswith("Z") and body["to"].endswith("Z")
    assert not df.empty
    assert df["time"].dt.tz is not None
    assert str(df["time"].dt.tz) == "UTC"


def test_redaction_token_not_in_error(client, monkeypatch) -> None:
    def fake_open(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(client, "_http_open", fake_open)
    with pytest.raises(tr.PermanentError) as exc_info:
        client.get_accounts()
    assert TOKEN not in str(exc_info.value)
    assert "Bearer" not in str(exc_info.value)
    assert "GetAccounts" in str(exc_info.value)


def test_history_year_downloads_extracts_and_manifests(client, monkeypatch,
                                                      tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.csv", "UTC,open,close,high,low,volume\n"
                                     "2026-01-05T07:00:00Z,1,1,1,1,5\n")
    zip_bytes = buffer.getvalue()
    captured: dict = {}

    def fake_open(req, timeout):
        captured["req"] = req
        return FakeResp(zip_bytes)

    # reroute the data root to a temp dir so nothing escapes the project tree
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    monkeypatch.setattr(c, "_http_open", fake_open)
    out_dir = c.get_history_year("ABC123", 2026)

    req = captured["req"]
    assert "history-data" in req.full_url
    assert "figi=ABC123" in req.full_url
    assert "year=2026" in req.full_url
    assert req.get_header("Authorization") == f"Bearer {TOKEN}"
    assert req.get_method() == "GET"

    assert (out_dir / "data.csv").is_file()
    zip_path = out_dir / "ABC123_2026.zip"
    assert zip_path.is_file()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "tinkoff"
    assert manifest["dataset"] == "history_year"
    assert manifest["sha256"] == tr.sha256_file(zip_path)
    assert manifest["rows"] == 1
    assert manifest["git_sha"]
    # LOW A3-RE2: min/max must come from the extracted csv, not be null
    assert manifest["min_ts_utc"] is not None
    assert manifest["max_ts_utc"] is not None
    assert manifest["min_ts_utc"].startswith("2026-01-05")
    assert manifest["min_ts_utc"] <= manifest["max_ts_utc"]


def test_margin_attributes_uses_account(client, monkeypatch) -> None:
    captured: dict = {}

    def fake_open(req, timeout):
        captured["req"] = req
        return FakeResp(b'{"liquidPortfolio":"23126.89","moneyValue":null}')

    monkeypatch.setattr(client, "_http_open", fake_open)
    result = client.get_margin_attributes()
    assert result["liquidPortfolio"] == "23126.89"
    assert "UsersService/GetMarginAttributes" in captured["req"].full_url
    assert json.loads(captured["req"].data)["accountId"] == "acc-1"


def test_instruments_futures_dataframe(client, monkeypatch) -> None:
    def fake_open(req, timeout):
        body = {"instruments": [{"figi": "F1", "ticker": "Si", "lot": 1}]}
        return FakeResp(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(client, "_http_open", fake_open)
    df = client.get_instruments_futures()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df.loc[0, "ticker"] == "Si"


def test_limits_from_config() -> None:
    cfg = {"rate_limits": {"candles_per_minute": 300, "orders_per_minute": 100,
                           "stop_orders_per_minute": 50}}
    c = TinkoffRestClient(token=TOKEN, config=cfg)
    assert c._rate_limits.candles_per_minute == 300
    assert c._rate_limits.orders_per_minute == 100
    assert c._rate_limits.stop_orders_per_minute == 50
    # defaults from the module-level T-Invest limits when config omits them
    c2 = TinkoffRestClient(token=TOKEN)
    assert c2._rate_limits.candles_per_minute == 300


def test_readonly_client_exposes_no_order_methods(client) -> None:
    for name in ("post_order", "post_stop_order", "cancel_order", "get_trades",
                 "get_portfolio"):
        assert not hasattr(client, name), f"execution method leaked: {name}"


def _make_history_zip(timestamp: str, price: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "data.csv",
            "UTC,open,close,high,low,volume\n"
            f"{timestamp},1,{price},1,1,5\n",
        )
    return buffer.getvalue()


def test_history_year_idempotent_second_call_refuses_before_mutation(
    monkeypatch, tmp_path: Path
) -> None:
    """Bug A regression (A3): a second ingest into the same dir must refuse
    BEFORE any write - zip bytes/sha256, mtime and extracted files stay intact
    (the repeated call may not even reach the network)."""
    first = _make_history_zip("2026-01-05T07:00:00Z", 1)
    second = _make_history_zip("2026-02-05T07:00:00Z", 9)  # different bytes
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    calls: list = []

    def fake_open(req, timeout):
        calls.append(req)
        return FakeResp(first if len(calls) == 1 else second)

    monkeypatch.setattr(c, "_http_open", fake_open)

    out_dir = c.get_history_year("ABC123", 2026)
    zip_path = out_dir / "ABC123_2026.zip"
    data_path = out_dir / "data.csv"
    sha_before = tr.sha256_file(zip_path)
    mtime_before = zip_path.stat().st_mtime_ns
    content_before = data_path.read_text(encoding="utf-8")
    assert "2026-01-05" in content_before

    with pytest.raises(FileExistsError):
        c.get_history_year("ABC123", 2026)

    assert len(calls) == 1, "refused second call must not hit the network"
    assert tr.sha256_file(zip_path) == sha_before, "zip was rewritten"
    assert zip_path.stat().st_mtime_ns == mtime_before, "zip mtime changed"
    assert data_path.read_text(encoding="utf-8") == content_before, "files rewritten"


def test_history_year_400_is_permanent_error(monkeypatch, tmp_path: Path) -> None:
    """Bug B regression (A4): a 400 surfaces as PermanentError (spec §3.6), not
    a bare HTTPError, and is NOT retried."""
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    calls: list = []

    def fake_open(req, timeout):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(c, "_http_open", fake_open)
    with pytest.raises(tr.PermanentError):
        c.get_history_year("ABC123", 2026)
    assert len(calls) == 1


def test_history_year_429_retries_then_transient(monkeypatch, tmp_path: Path) -> None:
    """Bug B regression (A4): a 429 becomes TransientError, is retried, and after
    exhausting attempts surfaces as TransientError (attempts=2 -> 2 calls)."""
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    monkeypatch.setattr(
        c, "_retry", {"attempts": 2, "base_delay_s": 0.001, "max_delay_s": 0.01}
    )
    calls: list = []

    def fake_open(req, timeout):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(c, "_http_open", fake_open)
    with pytest.raises(tr.TransientError):
        c.get_history_year("ABC123", 2026)
    assert len(calls) == 2


class _GarbageResp(FakeResp):
    """2xx-looking response whose body is not JSON."""

    def __init__(self) -> None:
        super().__init__(b"{ definitely not json")


# ---------------------------------------------------------------------------
# D1 [MAJOR]: transport failures wrap into TransientError (spec §3.6), never a
# bare URLError/TimeoutError/ConnectionResetError/IncompleteRead; malformed
# JSON from a 2xx response is transient (retried).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [
    urllib.error.URLError("dns failure"),
    TimeoutError("read timeout"),
    ConnectionResetError("connection reset"),
    http.client.IncompleteRead(b"partial body"),
])
def test_request_wraps_transport_errors_as_transient(client, monkeypatch, exc) -> None:
    def boom(req, timeout):
        raise exc

    monkeypatch.setattr(client, "_http_open", boom)
    with pytest.raises(tr.TransientError):
        client._request("POST", "UsersService/GetAccounts", body={})


def test_request_wraps_json_decode_error_as_transient(client, monkeypatch) -> None:
    monkeypatch.setattr(client, "_http_open", lambda req, timeout: _GarbageResp())
    with pytest.raises(tr.TransientError):
        client._request("POST", "UsersService/GetAccounts", body={})


def test_incomplete_read_retried_then_transient(client, monkeypatch) -> None:
    monkeypatch.setattr(
        client, "_retry", {"attempts": 3, "base_delay_s": 0.001, "max_delay_s": 0.01}
    )
    calls = {"n": 0}

    def boom(req, timeout):
        calls["n"] += 1
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(client, "_http_open", boom)
    with pytest.raises(tr.TransientError):
        client.get_accounts()
    assert calls["n"] == 3


def test_json_decode_retried_then_transient(client, monkeypatch) -> None:
    monkeypatch.setattr(
        client, "_retry", {"attempts": 3, "base_delay_s": 0.001, "max_delay_s": 0.01}
    )
    calls = {"n": 0}

    def boom(req, timeout):
        calls["n"] += 1
        return _GarbageResp()

    monkeypatch.setattr(client, "_http_open", boom)
    with pytest.raises(tr.TransientError):
        client.get_accounts()
    assert calls["n"] == 3


@pytest.mark.parametrize("exc", [
    urllib.error.URLError("dns failure"),
    TimeoutError("timeout"),
    ConnectionResetError("reset"),
    http.client.IncompleteRead(b"partial"),
])
def test_history_year_wraps_transport_errors_as_transient(
    monkeypatch, tmp_path: Path, exc
) -> None:
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})

    def boom(req, timeout):
        raise exc

    monkeypatch.setattr(c, "_http_open", boom)
    with pytest.raises(tr.TransientError):
        c.get_history_year("ABC123", 2026)


# ---------------------------------------------------------------------------
# LOW A2-RE2: naive datetimes are a fail-fast TypeError, not a silent +3 shift.
# ---------------------------------------------------------------------------
def test_candles_naive_datetime_rejected(client, monkeypatch) -> None:
    monkeypatch.setattr(client, "_http_open", lambda req, timeout: FakeResp(b'{"candles":[]}'))
    with pytest.raises(TypeError, match="timezone-aware"):
        client.get_candles(
            "FIGI1", "CANDLE_INTERVAL_1_MIN",
            datetime(2026, 1, 1, 10, 0), datetime(2026, 1, 1, 11, 0),
        )
    # tz-aware arguments still work
    df = client.get_candles(
        "FIGI1", "CANDLE_INTERVAL_1_MIN",
        datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc),
    )
    assert isinstance(df, pd.DataFrame)


# ---------------------------------------------------------------------------
# D5 [LOW]: a broken/empty archive is a DataError, never a silent empty smell;
# a valid-but-empty archive is handled explicitly with a rows=0 manifest.
# ---------------------------------------------------------------------------
def test_history_year_broken_zip_raises_data_error(monkeypatch, tmp_path: Path) -> None:
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    monkeypatch.setattr(c, "_http_open",
                        lambda req, timeout: FakeResp(b"not a zip archive at all"))
    with pytest.raises(tr.DataError):
        c.get_history_year("ABC123", 2026)


def test_history_year_empty_valid_zip_manifest_rows_zero(monkeypatch,
                                                        tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w"):
        pass  # a valid archive with zero members -> explicit empty handling
    c = TinkoffRestClient(token=TOKEN, config={"data_root": str(tmp_path)})
    monkeypatch.setattr(c, "_http_open",
                        lambda req, timeout: FakeResp(buffer.getvalue()))
    out_dir = c.get_history_year("ABC123", 2026)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["rows"] == 0


# ---------------------------------------------------------------------------
# LOW A3-RE2 / A6: history_year min/max from the data csv, and
# manifest.forbid_overwrite from config.
# ---------------------------------------------------------------------------
def test_history_year_forbid_overwrite_false_allows_second(monkeypatch,
                                                           tmp_path: Path) -> None:
    """A6: forbid_overwrite=false -> a second ingest overwrites (no error);
    the default stays 'refuse' (covered by the idempotency test above)."""
    c = TinkoffRestClient(token=TOKEN, config={
        "data_root": str(tmp_path),
        "manifest": {"forbid_overwrite": False},
    })
    first = _make_history_zip("2026-01-05T07:00:00Z", 1)
    second = _make_history_zip("2026-02-05T07:00:00Z", 9)
    calls: list = []

    def fake_open(req, timeout):
        calls.append(req)
        return FakeResp(first if len(calls) == 1 else second)

    monkeypatch.setattr(c, "_http_open", fake_open)
    c.get_history_year("ABC123", 2026)
    c.get_history_year("ABC123", 2026)  # must NOT raise
    assert len(calls) == 2
