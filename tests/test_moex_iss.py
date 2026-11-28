"""Contract tests for the MOEX ISS client (data-ingest §5/§9), fixtures only."""
from __future__ import annotations

import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from nn_robot.data import transport as tr
from nn_robot.data.moex_iss import MoexIssClient

ROOT = Path(__file__).resolve().parents[1]

SEC_COLUMNS = ["SECID", "SHORTNAME", "ASSETCODE", "NAME", "LOT"]
CANDLE_COLUMNS = ["begin", "open", "high", "low", "close", "volume", "value"]
LISTING_COLUMNS = [
    "SECID", "BOARDID", "SHORTNAME", "SECNAME", "LATNAME", "ASSETCODE",
    "LOTVOLUME", "INITIALMARGIN", "MINSTEP", "STEPPRICE", "LASTTRADEDATE",
    "LASTDELDATE", "SECTYPE", "BUYSELLFEE", "FRSTTRADE",
]


def _listing_row(i: int) -> list:
    return [f"C{i:03d}", "FUT", f"Si{i}", f"Si{i}", f"Si{i} FUTURE", "Si",
            1, 100.0, 1, 1.0, "2027-03-18", "2027-03-10", "FUT", "3.81",
            f"2026-01-{i % 28 + 1:02d}"]


def _query(url: str) -> dict[str, list[str]]:
    return parse_qs(urlsplit(url).query)


def _client(**kwargs) -> MoexIssClient:
    return MoexIssClient(**kwargs)


def test_base_url_default_is_https_iss() -> None:
    client = _client()
    assert client._base_url.startswith("https://iss.moex.com/iss/")


def test_http_allowed_only_with_flag() -> None:
    with pytest.raises(tr.PermanentError):
        MoexIssClient(config={"moex_iss": {"base_url": "http://iss.moex.com/iss/"}})
    # allow_http=True permits it (public read-only, warning logged)
    client = MoexIssClient(
        config={"moex_iss": {"base_url": "http://iss.moex.com/iss/"}},
        allow_http=True,
    )
    assert client._base_url.startswith("http://iss.moex.com/iss/")


def test_get_futures_securities_single_request_ignores_start(monkeypatch) -> None:
    """Regression (live smoke): the listing ignores ``start``. Fetching must do
    exactly ONE request and return the full listing, not 200 x duplicated pages."""
    client = _client()
    seen: list[str] = []
    full = [_listing_row(i) for i in range(536)]

    def fake_get_json(url: str) -> dict:
        seen.append(url)
        # identical payload at any start, like the real endpoint
        return {"securities": {"columns": LISTING_COLUMNS, "data": full}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_futures_securities()
    assert len(seen) == 1, f"listing must be a single request, got {len(seen)}"
    assert len(df) == 536
    assert "SECID" in df.columns and "BOARDID" in df.columns
    qs = _query(seen[0])
    assert "start" not in qs, "listing must not carry start pagination"
    assert qs["securities.columns"] == [",".join(LISTING_COLUMNS)]
    assert qs["iss.meta"] == ["off"]


def test_empty_listing_block_fails_fast(monkeypatch) -> None:
    """Regression: empty securities block must raise, not return an empty frame."""
    client = _client()

    def fake_get_json(url: str) -> dict:
        return {"securities": {"columns": LISTING_COLUMNS, "data": []}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    with pytest.raises(tr.PermanentError):
        client.get_futures_securities()


def test_missing_listing_block_fails_fast(monkeypatch) -> None:
    client = _client()
    monkeypatch.setattr(client, "_get_json", lambda url: {})
    with pytest.raises(tr.PermanentError):
        client.get_futures_securities()


def test_futures_securities_writes_manifest(monkeypatch, tmp_path: Path) -> None:
    import json

    client = _client()
    rows = [_listing_row(0), _listing_row(1)]

    def fake_get_json(url: str) -> dict:
        return {"securities": {"columns": LISTING_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    client.get_futures_securities(write_manifest=tmp_path)
    doc = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert doc["source"] == "moex_iss"
    assert doc["dataset"] == "futures_securities"
    assert doc["rows"] == 2
    # min/max from FRSTTRADE when present
    assert doc["min_ts_utc"].startswith("2026-01-01")
    assert doc["max_ts_utc"].startswith("2026-01-02")
    assert doc["git_sha"]


def test_pagination_stops_on_short_page(monkeypatch) -> None:
    client = _client()
    seen: list[str] = []

    def fake_get_json(url: str) -> dict:
        seen.append(url)
        start = int(_query(url)["start"][0])
        rows = ([["2026-11-28 10:00:00", 1.0, 1.1, 0.9, 1.05, 100, 1000.0]]
                if start == 0 else [])
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_page_limit", 2)
    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_candles("SiH7", date(2026, 11, 28), date(2026, 11, 28))
    assert len(df) == 1
    assert len(seen) == 1  # defunct page after a short one is not requested
    assert _query(seen[0])["start"] == ["0"]


def test_max_pages_hard_cap_limits_requests(monkeypatch) -> None:
    client = _client()
    monkeypatch.setattr(client, "_max_pages", 2)
    monkeypatch.setattr(client, "_page_limit", 2)
    seen: list[str] = []

    def fake_get_json(url: str) -> dict:
        seen.append(url)
        start = int(_query(url)["start"][0])
        rows = [[f"2026-11-28 10:{start:02d}:00", 1.0, 1.1, 0.9, 1.05, 100, 1000.0],
                [f"2026-11-28 10:{start + 1:02d}:00", 1.0, 1.1, 0.9, 1.05, 100, 1000.0]]
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_candles("SiH7", date(2026, 11, 28), date(2026, 11, 28))
    # the cap is a hard ceiling on requests per dataset, not an error: it must
    # stop a runaway source and may return the pages fetched so far
    assert len(df) == 4  # 2 full pages fetched before the cap stopped it
    assert len(seen) == 2  # never more than max_pages page requests


def test_end_before_start_rejected_before_request(monkeypatch) -> None:
    client = _client()
    seen: list[str] = []

    def fake_get_json(url: str) -> dict:
        seen.append(url)
        return {"candles": {"columns": CANDLE_COLUMNS, "data": []}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    with pytest.raises(ValueError):
        client.get_candles("SiH7", date(2026, 2, 1), date(2026, 1, 1))
    assert seen == []  # validation happens before any network call


def test_blank_secid_rejected_before_request(monkeypatch) -> None:
    client = _client()
    seen: list[str] = []

    def fake_get_json(url: str) -> dict:
        seen.append(url)
        return {"candles": {"columns": CANDLE_COLUMNS, "data": []}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    with pytest.raises(ValueError):
        client.get_candles("   ", date(2026, 1, 1), date(2026, 1, 5))
    assert seen == []


def test_candle_begin_is_utc_tz_aware(monkeypatch) -> None:
    client = _client()

    def fake_get_json(url: str) -> dict:
        rows = [
            ["2026-11-28 10:00:00", 1.0, 1.1, 0.9, 1.05, 100, 1000.0],
            ["2026-11-28 10:01:00", 1.05, 1.2, 1.0, 1.1, 120, 1300.0],
        ]
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_candles("SiH7", date(2026, 11, 28), date(2026, 11, 28))
    assert list(df.columns) == CANDLE_COLUMNS
    assert df["begin"].dt.tz is not None, "begin must be tz-aware"
    assert df["begin"].dt.tz.utcoffset(None).total_seconds() == 0
    assert str(df["begin"].dt.tz) == "UTC"


def test_candles_writes_manifest(monkeypatch, tmp_path: Path) -> None:
    import json

    client = _client()
    monkeypatch.setattr(client, "_page_limit", 10)

    def fake_get_json(url: str) -> dict:
        rows = [["2026-11-28 10:00:00", 1.0, 1.1, 0.9, 1.05, 100, 1000.0]]
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    client.get_candles("SiH7", date(2026, 11, 28), date(2026, 11, 28),
                       write_manifest=tmp_path)
    manifest = tmp_path / "manifest.json"
    assert manifest.is_file()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["source"] == "moex_iss"
    assert doc["dataset"] == "candles"
    assert doc["min_ts_utc"].startswith("2026-11-28T")
    assert doc["git_sha"]


def test_moex_retries_transient_error(monkeypatch) -> None:
    client = _client()
    monkeypatch.setattr(
        client, "_retry", {"attempts": 3, "base_delay_s": 0.001, "max_delay_s": 0.01}
    )
    state = {"calls": 0}

    def fake_get_json(url: str) -> dict:
        state["calls"] += 1
        if state["calls"] < 2:
            raise tr.TransientError("simulated 429/5xx")
        return {"securities": {"columns": SEC_COLUMNS, "data": [["C", "N", "AN", "Name", 1]]}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_futures_securities()
    assert len(df) == 1
    assert state["calls"] == 2


def test_candle_begin_msk_shifted_to_utc(monkeypatch, tmp_path: Path) -> None:
    """Bug 1 regression (A2 live case): ISS returns naive MSK wall time; ``begin``
    must become UTC (09:55 MSK -> 06:55 UTC, +3h) both in the frame and manifest."""
    import json

    client = _client()
    rows = [["2026-11-24 09:55:00", 85450.0, 85570.0, 85400.0, 85500.0, 10, 850000.0]]

    def fake_get_json(url: str) -> dict:
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_candles("SiH7", date(2026, 11, 24), date(2026, 11, 24),
                            write_manifest=tmp_path)
    assert df["begin"].iloc[0] == pd.Timestamp("2026-11-24T06:55:00Z"), (
        f"begin must be MSK->UTC; got {df['begin'].iloc[0]}"
    )
    doc = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert doc["min_ts_utc"] == "2026-11-24T06:55:00+00:00"
    assert doc["max_ts_utc"] == "2026-11-24T06:55:00+00:00"


def test_candle_tz_session_from_config(monkeypatch) -> None:
    """Bug C regression (A2-RE): timezone_session/timezone_storage come from
    config (data_sources §7), not a hardcoded zone; defaults are
    Europe/Moscow + UTC (previous behaviour preserved)."""
    client = MoexIssClient(config={"timezone_session": "Asia/Tokyo",
                                   "timezone_storage": "UTC"})
    rows = [["2026-11-24 09:55:00", 85450.0, 85570.0, 85400.0, 85500.0, 10, 850000.0]]

    def fake_get_json(url: str) -> dict:
        return {"candles": {"columns": CANDLE_COLUMNS, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_candles("SiH7", date(2026, 11, 24), date(2026, 11, 24))
    # Asia/Tokyo = UTC+9 (no DST): 09:55 wall time -> 00:55 UTC
    assert df["begin"].iloc[0] == pd.Timestamp("2026-11-24T00:55:00Z")
    # defaults keep the follow-up-2 behaviour (Europe/Moscow -> UTC)
    default = _client()
    assert default._timezone_session == "Europe/Moscow"
    assert default._timezone_storage == "UTC"


def test_moex_limiter_is_per_second() -> None:
    """Bug 2 regression: ``rate_limit_per_second: 50`` must build a 50 requests
    PER SECOND limiter (per_seconds=1.0), not 50 per minute (60.0)."""
    client = _client()
    assert client._limiter._per_seconds == pytest.approx(1.0)


def test_moex_http_400_is_permanent_error(monkeypatch) -> None:
    """Bug 3 regression: ISS 4xx must surface as PermanentError (spec §3.6),
    never a bare HTTPError the caller cannot classify."""
    client = _client()

    def fake_urlopen(req, *args, **kwargs):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(tr.PermanentError):
        client.get_futures_securities()


def test_moex_http_429_is_transient_error(monkeypatch) -> None:
    """429/5xx must surface as TransientError (retryable), not PermanentError."""
    client = _client()
    monkeypatch.setattr(
        client, "_retry", {"attempts": 1, "base_delay_s": 0.001, "max_delay_s": 0.01}
    )

    def fake_urlopen(req, *args, **kwargs):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(tr.TransientError):
        client.get_futures_securities()


def test_get_daily_history_columns(monkeypatch) -> None:
    client = _client()
    columns = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"]

    def fake_get_json(url: str) -> dict:
        month = _query(url).get("from", ["2026-01-01"])[0][5:7]
        rows = [[f"2026-{month}-05", 1.0, 1.1, 0.9, 1.05, 1000, 500]]
        return {"history": {"columns": columns, "data": rows}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    df = client.get_daily_history("SiH7", 2026)
    assert set(("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION")).issubset(df.columns)
    assert len(df) == 12  # one month chunk each


def test_get_security_specs_from_securities_block(monkeypatch) -> None:
    """Regression: live ISS keeps the spec in the ``securities`` block (there is
    no ``description`` block), and BUYSELLFEE must be surfaced."""
    client = _client()
    columns = ["SECID", "SHORTNAME", "LOT", "MINSTEP", "STEPPRICE",
               "INITIALMARGIN", "BUYSELLFEE", "FRSTTRADE"]

    def fake_get_json(url: str) -> dict:
        return {"securities": {"columns": columns,
                               "data": [["SiH7", "Si", 1, 1, 82.5, 12631.31,
                                         "3.81", "2019-01-04"]]}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    specs = client.get_security_specs("SiH7")
    assert specs["SHORTNAME"] == "Si"
    assert specs["LOT"] == 1
    assert specs["INITIALMARGIN"] == 12631.31
    assert specs["BUYSELLFEE"] == "3.81"
    assert client.get_buysellfee("SiH7") == 3.81


def test_get_security_specs_missing_block_fails_fast(monkeypatch) -> None:
    client = _client()

    def fake_get_json(url: str) -> dict:
        return {"description": {"columns": [], "data": []}}

    monkeypatch.setattr(client, "_get_json", fake_get_json)
    with pytest.raises(tr.PermanentError):
        client.get_security_specs("SiH7")


def test_src_and_configs_have_no_forbidden_patterns() -> None:
    # Usage-level security patterns must not appear anywhere in our own code.
    forbidden_code = ["CERT_NONE", "verify=False", "ssl._create_unverified_context"]
    for path in sorted((ROOT / "src" / "nn_robot").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden_code:
            assert needle not in text, f"{needle} found in {path}"
    # No absolute Windows paths in source files or project YAML configs.
    for path in sorted((ROOT / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for needle in ("C:\\", "C:/"):
            assert needle not in text, f"absolute path in {path}"
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        for needle in ("C:\\", "C:/"):
            assert needle not in text, f"absolute path in {path}"
