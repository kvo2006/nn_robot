"""Tests for src/nn_robot/data/dividends.py (T-F1A dividend store).

No network: pure functions only + a mock ``_request``/mock fetcher injection.
The real coverage facts are asserted by the canonical CLI run (254 requests)
and the downstream A1/A2 verification waves.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import pandas as pd
import pytest

from nn_robot.data import dividends as dv
from nn_robot.data.transport import TransientError

# ---------------------------------------------------------------------------
# parse_quotation
# ---------------------------------------------------------------------------


def test_parse_quotation_units_plus_nano() -> None:
    assert dv.parse_quotation({"units": "1", "nano": 200000000}) == 1.2
    assert dv.parse_quotation({"units": "146", "nano": 0}) == 146.0
    assert dv.parse_quotation({"units": 0, "nano": 0}) == 0.0


def test_parse_quotation_negative_and_fraction() -> None:
    assert dv.parse_quotation({"units": "-1", "nano": 500000000}) == -0.5
    # 0.5 nano is 0.0000000005 (nano = 1e-9 units)
    assert dv.parse_quotation({"units": "0", "nano": 500000000}) == 0.5
    assert dv.parse_quotation({"units": "3", "nano": 1}) == pytest.approx(3.000000001)


def test_parse_quotation_none_and_bad() -> None:
    assert math.isnan(dv.parse_quotation(None))
    assert math.isnan(dv.parse_quotation("not-a-quotation"))
    # missing keys -> zeros (units/nano default 0)
    assert dv.parse_quotation({}) == 0.0


# ---------------------------------------------------------------------------
# events_to_df
# ---------------------------------------------------------------------------


def _event(**overrides: object) -> dict[str, object]:
    ev: dict[str, object] = {
        "dividendNet": {"currency": "rub", "units": "1", "nano": 200000000},
        "dividendGross": None,
        "declaredDate": "2026-06-20T00:00:00Z",
        "lastBuyDate": "2026-06-19T00:00:00Z",
        "recordDate": "2026-06-22T00:00:00Z",
        "paymentDate": "2026-07-06T00:00:00Z",
        "regularity": "Annual",
        "dividendType": "",
        "createdAt": "2026-07-06T06:49:28.782283Z",
    }
    ev.update(overrides)
    return ev


def test_events_to_df_normalizes_dates_and_money() -> None:
    df = dv.events_to_df([_event()], secid="ABIO", figi="BBG000000001")
    assert list(df.columns) == dv.OUT_COLUMNS
    row = df.iloc[0]
    assert row["secid"] == "ABIO"
    assert row["figi"] == "BBG000000001"
    assert row["dividend_net"] == pytest.approx(1.2)
    assert math.isnan(row["dividend_gross"])
    assert row["currency"] == "rub"
    assert row["declared_date"] == pd.Timestamp("2026-06-20")
    assert row["last_buy_date"] == pd.Timestamp("2026-06-19")
    assert row["record_date"] == pd.Timestamp("2026-06-22")
    assert row["payment_date"] == pd.Timestamp("2026-07-06")
    assert row["regularity"] == "Annual"
    assert row["dividend_type"] == ""
    assert row["created_at"] == pd.Timestamp("2026-07-06 06:49:28.782283")
    # tz-naive datetime64[ns] dtype
    assert pd.api.types.is_datetime64_any_dtype(df["declared_date"])


def test_events_to_df_missing_dates_become_nat() -> None:
    df = dv.events_to_df(
        [_event(lastBuyDate=None, recordDate="", paymentDate=None)],
        secid="A", figi="F",
    )
    row = df.iloc[0]
    assert pd.isna(row["last_buy_date"])
    assert pd.isna(row["record_date"])
    assert pd.isna(row["payment_date"])
    assert not pd.isna(row["declared_date"])


def test_events_to_df_gross_and_currency_fallback() -> None:
    ev = _event(dividendNet=None,
                dividendGross={"currency": "rub", "units": "10", "nano": 0})
    df = dv.events_to_df([ev], secid="A", figi="F")
    assert math.isnan(df.iloc[0]["dividend_net"])
    assert df.iloc[0]["dividend_gross"] == 10.0
    assert df.iloc[0]["currency"] == "rub"


def test_events_to_df_empty() -> None:
    df = dv.events_to_df([], secid="A", figi="F")
    assert df.empty
    assert list(df.columns) == dv.OUT_COLUMNS


# ---------------------------------------------------------------------------
# load_shares_moex (mapping / classCode filter)
# ---------------------------------------------------------------------------


class _FakeClient:
    def __init__(self, payload: dict[object, object]) -> None:
        self._payload = payload

    def _request(self, method: str, path: str, *, body: dict[object, object] | None = None):
        return self._payload


def _shares_payload() -> dict[str, list[dict[str, object]]]:
    def share(ticker: str, cc: str, figi: str) -> dict[str, object]:
        return {"ticker": ticker, "figi": figi, "classCode": cc, "lot": 1,
                "currency": "rub", "exchange": "moex", "apiTradeAvailableFlag": True}
    return {"instruments": [
        share("SBER", "TQBR", "F1"),
        share("GAZP", "TQBR", "F2"),
        share("ROST", "TQBR", "F3"),   # dup ticker: TQBR preferred
        share("ROST", "SPBXM", "F4"),
        share("SPB", "SPBXM", "F5"),   # usd listing -> dropped
        share("VKCO", "SMAL", "F6"),
        share("T", "TQBR", "F7"),      # dup ticker: TQBR preferred
        share("T", "SPBXM", "F8"),
    ]}


def test_load_shares_moex_filters_classcode_and_dedupes() -> None:
    df = dv.load_shares_moex(_FakeClient(_shares_payload()))
    assert list(df.columns) == ["ticker", "figi", "classCode", "lot", "currency"]
    # SPBXM dropped, dup tickers keep first TQBR
    assert set(df["ticker"]) == {"SBER", "GAZP", "ROST", "VKCO", "T"}
    assert set(df["classCode"]) == {"TQBR", "SMAL"}
    assert list(df.loc[df["ticker"] == "ROST", "figi"]) == ["F3"]
    assert list(df.loc[df["ticker"] == "T", "figi"]) == ["F7"]


def test_load_shares_moex_prefers_smal_when_no_tqbr() -> None:
    payload = {"instruments": [
        {"ticker": "X", "figi": "A", "classCode": "TQBR", "lot": 1,
         "currency": "rub", "exchange": "moex"},
        {"ticker": "Y", "figi": "B", "classCode": "SMAL", "lot": 1,
         "currency": "rub", "exchange": "moex"},
        {"ticker": "Y", "figi": "C", "classCode": "SMAL", "lot": 1,
         "currency": "rub", "exchange": "moex"},
    ]}
    df = dv.load_shares_moex(_FakeClient(payload))
    assert list(df.loc[df["ticker"] == "Y", "figi"]) == ["B"]


# ---------------------------------------------------------------------------
# ingest_dividends (round-trip with injected mock fetcher)
# ---------------------------------------------------------------------------


def _mock_fetcher(by_figi: dict[str, list[dict[str, object]]]):
    def _fetch(figi: str):
        return list(by_figi.get(figi, []))
    return _fetch


def test_ingest_dividends_roundtrip(tmp_path) -> None:
    events = [_event()]
    fetcher = _mock_fetcher({"F1": events, "F2": [events[0], _event(regularity="Irreg")]})
    matched = pd.DataFrame([
        {"ticker": "ABIO", "figi": "F1", "classCode": "TQBR"},
        {"ticker": "ABRD", "figi": "F2", "classCode": "TQBR"},
        {"ticker": "NOEV", "figi": "F9", "classCode": "TQBR"},
    ])
    summary = dv.ingest_dividends(
        tmp_path / "store", matched, fetcher=fetcher,
        n_panel_secids=494, throttle_s=0.0, retry_delay_s=0.0,
    )

    root = tmp_path / "store"
    run_dirs = sorted(p for p in root.glob("RUN-*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    store = pd.read_parquet(run_dir / "dividends.parquet")
    assert len(store) == 3  # 1 (F1) + 2 (F2); F9 has no events
    assert list(store.columns) == dv.OUT_COLUMNS
    assert str(store["declared_date"].dtype) == "datetime64[ns]"  # spec dtype
    assert store.loc[store["secid"] == "ABIO", "dividend_net"].iloc[0] == pytest.approx(1.2)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dividends_parquet_sha256"] == summary["sha256"]
    assert manifest["rows"] == 3
    assert sorted(manifest["columns"]) == sorted(dv.OUT_COLUMNS)

    run_json = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_json["source"] == "T-Invest GetDividends"
    assert run_json["n_matched"] == 3
    assert run_json["n_with_divs"] == 2

    cov = json.loads((run_dir / "coverage.json").read_text(encoding="utf-8"))
    assert cov["n_panel_secids"] == 494
    assert cov["n_matched"] == 3
    assert cov["n_with_ge1_event"] == 2
    assert cov["n_with_ge3_events"] == 0
    assert cov["gate_coverage_ok"] is False
    assert cov["per_class_code_hist"] == {"TQBR": 3}


def test_ingest_dividends_dict_matched_and_unknown_class(tmp_path) -> None:
    fetcher = _mock_fetcher({"F1": _make_ge3("ABIO")})
    summary = dv.ingest_dividends(
        tmp_path / "store", {"ABIO": "F1"}, fetcher=fetcher,
        throttle_s=0.0, retry_delay_s=0.0,
    )
    cov = json.loads(
        (tmp_path / "store" / summary["run_id"] / "coverage.json").read_text(encoding="utf-8")
    )
    assert cov["n_matched"] == 1
    assert cov["per_class_code_hist"] == {"unknown": 1}


def _make_ge3(secid: str, n: int = 3) -> list[dict[str, object]]:
    return [_event(declaredDate=f"2024-0{i+1}-15T00:00:00Z",
                   regularity="Annual") for i in range(n)]


def test_ingest_dividends_coverage_gate_true_and_false(tmp_path) -> None:
    # 200 names x >=3 events -> gate OK (spec: >=200 names with >=3 events)
    big_matched = {f"S{i:03d}": f"F{i}" for i in range(200)}
    big_fetcher = _mock_fetcher({f"F{i}": _make_ge3(f"S{i:03d}") for i in range(200)})
    s1 = dv.ingest_dividends(tmp_path / "a", big_matched, fetcher=big_fetcher,
                             throttle_s=0.0, retry_delay_s=0.0)
    c1 = json.loads((tmp_path / "a" / s1["run_id"] / "coverage.json").read_text(encoding="utf-8"))
    assert c1["n_with_ge3_events"] == 200
    assert c1["gate_coverage_ok"] is True

    # 199 names -> gate not met
    small = {f"S{i:03d}": f"F{i}" for i in range(199)}
    small_fetcher = _mock_fetcher({f"F{i}": _make_ge3(f"S{i:03d}") for i in range(199)})
    s2 = dv.ingest_dividends(tmp_path / "b", small, fetcher=small_fetcher,
                             throttle_s=0.0, retry_delay_s=0.0)
    c2 = json.loads((tmp_path / "b" / s2["run_id"] / "coverage.json").read_text(encoding="utf-8"))
    assert c2["n_with_ge3_events"] == 199
    assert c2["gate_coverage_ok"] is False


def test_ingest_dividends_transient_retry_once(tmp_path) -> None:
    calls = {"n": 0}

    def flaky(figi: str):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TransientError("flaky connection")
        return [dict(_event(declaredDate="2024-01-15T00:00:00Z"))]

    summary = dv.ingest_dividends(
        tmp_path / "store", {"ABIO": "F1"}, fetcher=flaky,
        throttle_s=0.0, retry_delay_s=0.0,
    )
    assert calls["n"] == 2
    store = pd.read_parquet(tmp_path / "store" / summary["run_id"] / "dividends.parquet")
    assert len(store) == 1


def test_ingest_dividends_empty_matched_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="empty"):
        dv.ingest_dividends(tmp_path / "store", {}, fetcher=_mock_fetcher({}))


def test_ingest_dividends_no_overwrite_same_run(tmp_path, monkeypatch) -> None:
    class _FixedDateTime:
        @staticmethod
        def now(*args, **kwargs):
            return datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
        @classmethod
        def strftime(cls, *a, **k):  # pragma: no cover - not used
            raise NotImplementedError

    monkeypatch.setattr(dv, "datetime", _FixedDateTime)
    dv.ingest_dividends(tmp_path / "s", {"A": "F1"},
                        fetcher=_mock_fetcher({"F1": _make_ge3("A")}),
                        throttle_s=0.0, retry_delay_s=0.0)
    with pytest.raises(FileExistsError, match="overwrite"):
        dv.ingest_dividends(tmp_path / "s", {"A": "F1"},
                            fetcher=_mock_fetcher({"F1": _make_ge3("A")}),
                            throttle_s=0.0, retry_delay_s=0.0)


# ---------------------------------------------------------------------------
# load_dividends (latest by RUN name)
# ---------------------------------------------------------------------------


def test_load_dividends_latest(tmp_path, monkeypatch) -> None:
    counter = {"i": 0}

    class _TickDateTime:
        @staticmethod
        def now(*args, **kwargs):
            counter["i"] += 1
            return datetime(2026, 12, 9, 10, 0, counter["i"], tzinfo=timezone.utc)

    monkeypatch.setattr(dv, "datetime", _TickDateTime)
    dv.ingest_dividends(tmp_path / "store", {"A": "F1"},
                        fetcher=_mock_fetcher({"F1": _make_ge3("A")}),
                        throttle_s=0.0, retry_delay_s=0.0)
    dv.ingest_dividends(tmp_path / "store", {"A": "F1"},
                        fetcher=_mock_fetcher({"F1": _make_ge3("A", n=4)}),
                        throttle_s=0.0, retry_delay_s=0.0)
    latest = dv.load_dividends(root=tmp_path / "store")
    assert len(latest) == 4  # the newer store has 4 events


def test_load_dividends_none_when_absent(tmp_path) -> None:
    assert dv.load_dividends(tmp_path / "empty") is None
    # file with unusable schema -> None (tolerant reader)
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"foo": [1]}).to_parquet(bad, index=False)
    assert dv.load_dividends(bad) is None


def test_load_dividends_explicit_path(tmp_path) -> None:
    summary = dv.ingest_dividends(
        tmp_path / "store", {"A": "F1"},
        fetcher=_mock_fetcher({"F1": _make_ge3("A")}),
        throttle_s=0.0, retry_delay_s=0.0,
    )
    loaded = dv.load_dividends(tmp_path / "store" / summary["run_id"])
    assert loaded is not None
    assert len(loaded) == 3
    assert str(loaded["declared_date"].dtype) == "datetime64[ns]"
    assert loaded.attrs["source_path"]
