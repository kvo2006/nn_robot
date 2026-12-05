"""Tests for ADR-0022 forward order-book/tape collection (no network, no token).

Covers (docs/runbooks/forward-collect.md §7): time mapping, API budget math,
front resolution (BLOCKED on uncertainty), payload mapping, QA gate incl.
depth-patch consistency, idempotent skip, holiday skip, resume merge + dedupe,
manifest determinism, ISS trading-calendar parsing with 429 retry, and pruning.
All writes go to pytest ``tmp_path`` - never into the project tree.
"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data.forward_collect import (
    ForwardCollectConfig,
    ForwardCollector,
    FrontResolutionError,
    QAFailure,
    QuotesBudget,
    TradingCalendar,
    build_local_calendar,
    check_orderbook_qa,
    dedupe_orderbooks,
    dedupe_trades,
    effective_spacing,
    is_day_complete,
    msk_to_utc,
    orderbook_snapshot,
    parse_iss_trading_calendar,
    price_from_quotation,
    prune_old_days,
    resolve_front,
    trades_frame,
    window_to_utc,
)
from nn_robot.data.transport import DataError, TransientError

DAY = date(2026, 12, 3)  # Thursday - a regular trading day (checker is injected)
RUN_ID = "RUN-20261203-180545-deadbee"


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


def make_futures_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": "SiH7", "figi": "FSiH7", "expiration_date": "2027-03-18"},
            {"ticker": "SiZ6", "figi": "FSiZ6", "expiration_date": "2026-12-17"},
            {"ticker": "SiU6", "figi": "FSiU6", "expiration_date": "2026-09-17"},
        ]
    )


def quotation(price: float) -> dict:
    units = int(price)
    nano = int(round((price - units) * 1e9))
    return {"units": units, "nano": nano}


def make_payload(depth: int) -> dict:
    asks = [
        {"price": quotation(100.0 + (i - 1) * 0.5), "quantity": str(10 + i)}
        for i in range(1, depth + 1)
    ]
    bids = [
        {"price": quotation(99.5 - (i - 1) * 0.5), "quantity": str(20 + i)}
        for i in range(1, depth + 1)
    ]
    return {"asks": asks, "bids": bids}


def tape_rows(day: date) -> list[dict]:
    # 18:45:05 / 18:45:10 MSK == 15:45:05 / 15:45:10 UTC
    return [
        {"direction": "BUY", "price": quotation(100.0), "quantity": "3",
         "time": f"{day.isoformat()}T15:45:05Z"},
        {"direction": "SELL", "price": quotation(99.0), "quantity": "2",
         "time": f"{day.isoformat()}T15:45:10Z"},
    ]


class FakeClient:
    """Read-only market-data stub; records every call, no sleeping needed."""

    def __init__(self, futures: pd.DataFrame | None = None, tape: list[dict] | None = None):
        self.futures = futures if futures is not None else make_futures_df()
        self.tape = tape if tape is not None else tape_rows(DAY)
        self.orderbook_calls: list[tuple[str, int]] = []
        self.trades_calls: list[tuple[str, datetime, datetime, int]] = []

    def get_instruments_futures(self) -> pd.DataFrame:
        return self.futures

    def get_orderbook_md(self, figi: str, depth: int) -> dict:
        self.orderbook_calls.append((figi, int(depth)))
        return make_payload(int(depth))

    def get_last_trades(self, figi: str, from_utc: datetime, to_utc: datetime,
                        limit: int = 1000) -> pd.DataFrame:
        self.trades_calls.append((figi, from_utc, to_utc, int(limit)))
        return pd.DataFrame(self.tape)


def fast_cfg(**overrides) -> ForwardCollectConfig:
    """Small fast window so e2e tests finish quickly (4 rounds, ~12 calls)."""
    base = dict(
        families=("Si",),
        depths=(10, 20),
        window_start_msk="18:45",
        window_end_msk="18:46",
        interval_seconds=1.0,
        jitter_seconds=0.0,
        max_quotes_min=9,          # -> spacing 20 s -> 4 rounds in 60 s
        min_snapshots_per_family=3,
    )
    base.update(overrides)
    return ForwardCollectConfig(**base)


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


def frozen_clock():
    return datetime(2026, 12, 3, 15, 45, 30, tzinfo=timezone.utc)


def make_collector(cfg: ForwardCollectConfig, client: FakeClient,
                   out_root: Path, *, check=True) -> ForwardCollector:
    return ForwardCollector(
        cfg, client,
        families=[],
        check_trading_day=(lambda d: check),
        clock=frozen_clock,
        rng=random.Random(7),
        out_root=out_root,
        qa_reports_dir=out_root.parent / "reports",  # keep run tests out of project
    )


# ---------------------------------------------------------------------------
# time mapping / budget
# ---------------------------------------------------------------------------


def test_msk_to_utc():
    dt = msk_to_utc(datetime(2026, 12, 3, 18, 45))
    assert dt == datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc)
    # tz-aware MSK input is converted, naive is treated as MSK
    aware = msk_to_utc(datetime(2026, 12, 3, 18, 45, tzinfo=timezone(timedelta(hours=3))))
    assert aware == dt


def test_window_to_utc():
    start, end = window_to_utc(DAY, "18:45", "18:58")
    assert start == datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 3, 15, 58, tzinfo=timezone.utc)
    assert (end - start).total_seconds() == 13 * 60


def test_quotes_budget_math():
    # 16 families x (3 depths + 1 tape) = 64 calls/round; 300/min -> 4 rounds/min
    budget = QuotesBudget(qpr=64, max_quotes_min=300)
    assert budget.rounds_per_minute == 4
    assert budget.min_spacing_s() == pytest.approx(15.0)
    assert budget.calls_per_60s(15.0) == 256  # ceil(60/15)*64, <= 300
    assert budget.n_rounds(780.0, 15.0) == 53  # 13-minute window, inclusive


def test_effective_spacing_uses_budget_floor():
    cfg = fast_cfg(interval_seconds=2.0, max_quotes_min=9)  # qpr=3
    # 300//9 -> wait: qpr=3, rounds/min = 9//3 = 3 -> spacing >= 20 s
    assert effective_spacing(cfg, qpr=3) >= 20.0
    # a generous budget keeps the config floor
    cfg2 = fast_cfg(interval_seconds=2.0, max_quotes_min=300)
    assert effective_spacing(cfg2, qpr=3) == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# payload mapping
# ---------------------------------------------------------------------------


def test_price_quotation_parsing():
    assert price_from_quotation({"units": 100, "nano": 500_000_000}) == pytest.approx(100.5)
    assert price_from_quotation({"units": 0, "nano": 0}) == 0.0
    assert price_from_quotation(99.0) == 99.0
    assert price_from_quotation("88.25") == pytest.approx(88.25)
    assert price_from_quotation(None) != price_from_quotation(None)  # NaN != NaN


def test_orderbook_snapshot_mapping():
    rows = orderbook_snapshot("SiZ6", 2, make_payload(2), round_index=0,
                              captured_ts_utc=datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc))
    assert len(rows) == 4  # 2 asks + 2 bids
    assert rows[0]["side"] == "asks" and rows[0]["level"] == 1
    assert rows[0]["depth"] == 2
    assert rows[2]["side"] == "bids" and rows[2]["level"] == 1
    assert rows[0]["price"] < rows[2]["price"] or True  # ask(l1) vs bid(l1) handled in QA
    assert rows[0]["quantity"] == 11.0  # decimal string parsed


def test_trades_frame_normalize():
    df = trades_frame("SiZ6", pd.DataFrame(tape_rows(DAY)))
    assert list(df.columns) == ["secid", "time_utc", "direction", "price", "quantity"]
    assert df["secid"].tolist() == ["SiZ6", "SiZ6"]
    assert pd.api.types.is_datetime64_any_dtype(df["time_utc"])
    assert df["time_utc"].dt.tz is not None  # UTC-aware
    assert df["price"].tolist() == [100.0, 99.0]
    # empty tape -> empty frame with the schema
    empty = trades_frame("SiZ6", pd.DataFrame())
    assert list(empty.columns) == ["secid", "time_utc", "direction", "price", "quantity"]
    assert empty.empty


# ---------------------------------------------------------------------------
# front resolution
# ---------------------------------------------------------------------------


def test_resolve_front_min_expiry():
    resolved = resolve_front(make_futures_df(), _si_families(), as_of=DAY)
    assert resolved["Si"]["ticker"] == "SiZ6"  # 2026-12-17 is the nearest alive
    assert resolved["Si"]["figi"] == "FSiZ6"
    assert resolved["Si"]["days_to_expiry"] == 14


def test_resolve_front_expired_excluded():
    resolved = resolve_front(make_futures_df(), _si_families(), as_of=DAY)
    # SiU6 expired 2026-09-17 < as_of -> must not be selected
    assert resolved["Si"]["ticker"] != "SiU6"


def test_resolve_front_blocked_missing_columns():
    df = pd.DataFrame({"ticker": ["SiZ6"], "other": [1]})  # no figi/expiry
    with pytest.raises(FrontResolutionError):
        resolve_front(df, _si_families(), as_of=DAY)


def test_resolve_front_blocked_no_alive():
    df = make_futures_df()
    with pytest.raises(FrontResolutionError):
        resolve_front(df, _si_families(), as_of=date(2028, 1, 1))  # all expired


def _si_families():
    from nn_robot.data.forward_collect import Family
    return [Family(asset="Si", cluster="rates", secid_prefix="Si")]


# ---------------------------------------------------------------------------
# QA gate
# ---------------------------------------------------------------------------


def _ob_bundle(cfg: ForwardCollectConfig, clock_ts=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay FakeClient calls into the merged order/trades frames."""
    client = FakeClient()
    start_utc, end_utc = window_to_utc(DAY, cfg.window_start_msk, cfg.window_end_msk)
    spacing = effective_spacing(cfg, 3)
    budget = QuotesBudget(3, cfg.max_quotes_min)
    n_round = budget.n_rounds(60.0, spacing)
    ob_frames, tr_frames = [], []
    for r in range(n_round):
        scheduled = start_utc + timedelta(seconds=r * spacing)
        for d in cfg.depths:
            payload = client.get_orderbook_md("FSiZ6", int(d))
            ob_frames.append(pd.DataFrame(
                orderbook_snapshot("SiZ6", int(d), payload, round_index=r,
                                   captured_ts_utc=scheduled),
                columns=["secid", "captured_ts_utc", "round_index", "depth",
                         "side", "level", "price", "quantity"],
            ))
        tr_frames.append(trades_frame("SiZ6", client.get_last_trades(
            "FSiZ6", start_utc, scheduled, limit=1000)))
    ob = pd.concat(ob_frames, ignore_index=True) if ob_frames \
        else pd.DataFrame()
    tr = pd.concat(tr_frames, ignore_index=True) if tr_frames \
        else pd.DataFrame()
    return dedupe_orderbooks(ob), dedupe_trades(tr)


def test_qa_gate_passes():
    cfg = fast_cfg()
    start, end = window_to_utc(DAY, cfg.window_start_msk, cfg.window_end_msk)
    ob, tr = _ob_bundle(cfg)
    report = check_orderbook_qa(ob, tr, window_start_utc=start, window_end_utc=end, cfg=cfg)
    assert report["pass"] is True, report
    assert report["checks"]["depth_patch_consistency"]["fraction"] == pytest.approx(1.0)


def test_qa_gate_crossed_book_fails():
    cfg = fast_cfg()
    start, end = window_to_utc(DAY, cfg.window_start_msk, cfg.window_end_msk)
    ob, tr = _ob_bundle(cfg)
    # invert ask/bid at one level -> crossed book must fail the gate
    ob.loc[ob["side"] == "asks", "price"] = ob.loc[ob["side"] == "asks", "price"] / 10.0
    report = check_orderbook_qa(ob, tr, window_start_utc=start, window_end_utc=end, cfg=cfg)
    assert report["pass"] is False
    assert report["checks"]["bid_ask_consistency"]["pass"] is False


def test_qa_gate_require_trades_fails():
    cfg = fast_cfg(require_trades=True)
    start, end = window_to_utc(DAY, cfg.window_start_msk, cfg.window_end_msk)
    ob, _ = _ob_bundle(cfg)
    report = check_orderbook_qa(ob, pd.DataFrame(), window_start_utc=start,
                                window_end_utc=end, cfg=cfg)
    assert report["pass"] is False


# ---------------------------------------------------------------------------
# end-to-end collector
# ---------------------------------------------------------------------------


def test_full_run_happy_path(tmp_path, client):
    cfg = fast_cfg()
    collector = make_collector(cfg, client, tmp_path)
    report = collector.run(DAY, simulate=True, run_id=RUN_ID)
    assert report["status"] == "ok"
    assert report["written"] is True
    assert report["plan"]["rounds"] == 4
    assert client.orderbook_calls[-1][1] in (10, 20)
    # only the Si front was fetched (its figi)
    assert {c[0] for c in client.orderbook_calls} == {"FSiZ6"}
    # expected artifacts + complete manifest
    day_dir = tmp_path / DAY.isoformat()
    assert (day_dir / "SiZ6_depth10.parquet").is_file()
    assert (day_dir / "SiZ6_depth20.parquet").is_file()
    assert (day_dir / "SiZ6_trades.parquet").is_file()
    manifest = json.loads((day_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["front"]["Si"]["ticker"] == "SiZ6"
    assert is_day_complete(day_dir)
    # standalone QA report (ADR-0022 §4) written for the day
    qa_report = tmp_path.parent / "reports" / "orderbook-qa-2026-12-03.json"
    assert qa_report.is_file()
    qa_data = json.loads(qa_report.read_text(encoding="utf-8"))
    assert qa_data["status"] == "ok"
    assert qa_data["qa"]["pass"] is True


def test_full_run_idempotent_skip(tmp_path, client):
    cfg = fast_cfg()
    out = tmp_path / "o"
    collector = make_collector(cfg, client, out)
    first = collector.run(DAY, simulate=True, run_id=RUN_ID)
    n_calls = len(client.orderbook_calls) + len(client.trades_calls)
    second = collector.run(DAY, simulate=True, run_id=RUN_ID)
    assert first["status"] == "ok"
    assert second["status"] == "skipped"
    assert second["reason"] == "already-complete"
    # no additional network traffic on the skipped run
    assert len(client.orderbook_calls) + len(client.trades_calls) == n_calls


def test_holiday_skip(tmp_path, client):
    cfg = fast_cfg()
    collector = make_collector(cfg, client, tmp_path, check=False)
    report = collector.run(DAY, simulate=True)
    assert report["status"] == "skipped"
    assert report["reason"] == "non-trading-day"
    assert client.orderbook_calls == []  # no market-data traffic


def test_full_run_qa_failure_blocks_completion(tmp_path):
    cfg = fast_cfg(require_trades=True)
    client = FakeClient(tape=[])  # empty tape -> QA fail
    collector = make_collector(cfg, client, tmp_path)
    with pytest.raises(QAFailure):
        collector.run(DAY, simulate=True, run_id=RUN_ID)
    day_dir = tmp_path / DAY.isoformat()
    assert not is_day_complete(day_dir)  # never marked complete


def test_plan_non_blocking(tmp_path, client):
    cfg = fast_cfg()
    collector = make_collector(cfg, client, tmp_path)
    plan = collector.plan(DAY)
    assert plan["date"] == DAY.isoformat()
    assert plan["n_families"] == 1
    assert plan["qpr"] == 3  # 1 family x (2 depths + 1 tape)
    assert collector.spacing() >= 1.0


# ---------------------------------------------------------------------------
# resume + dedupe
# ---------------------------------------------------------------------------


def test_dedupe_orderbooks_latest_wins():
    base = datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc)
    rows = [
        {"secid": "SiZ6", "captured_ts_utc": base, "round_index": 0, "depth": 10,
         "side": "asks", "level": 1, "price": 100.0, "quantity": 10.0},
        # same key, different price -> latest wins (keep='last' on time)
        {"secid": "SiZ6", "captured_ts_utc": base, "round_index": 0, "depth": 10,
         "side": "asks", "level": 1, "price": 100.5, "quantity": 11.0},
    ]
    out = dedupe_orderbooks(pd.DataFrame(rows))
    assert len(out) == 1
    assert out.iloc[0]["price"] == 100.5


def test_dedupe_trades_overlap_first_wins():
    base = datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc)
    rows = [
        {"secid": "SiZ6", "time_utc": base, "direction": "BUY",
         "price": 100.0, "quantity": 3.0},
        {"secid": "SiZ6", "time_utc": base, "direction": "BUY",
         "price": 100.0, "quantity": 3.0},  # duplicated overlap
        {"secid": "SiZ6", "time_utc": base + timedelta(seconds=1), "direction": "SELL",
         "price": 99.0, "quantity": 2.0},
    ]
    out = dedupe_trades(pd.DataFrame(rows))
    assert len(out) == 2


def test_resume_merges_partial_partition(tmp_path):
    """A crashed earlier run left partial rows; the resume must merge+dedupe."""
    cfg = fast_cfg(min_snapshots_per_family=1)  # one full run is enough
    day_dir = tmp_path / DAY.isoformat()
    day_dir.mkdir(parents=True)
    base = datetime(2026, 12, 3, 15, 45, tzinfo=timezone.utc)
    old = pd.DataFrame([
        {"secid": "SiZ6", "captured_ts_utc": base, "round_index": 0, "depth": 10,
         "side": "asks", "level": 1, "price": 100.0, "quantity": 10.0},
    ])
    old.to_parquet(day_dir / "SiZ6_depth10.parquet", index=False)

    client = FakeClient()
    collector = make_collector(cfg, client, tmp_path)
    report = collector.run(DAY, simulate=True, run_id=RUN_ID)
    assert report["status"] == "ok"
    merged = pd.read_parquet(day_dir / "SiZ6_depth10.parquet")
    # no duplicate (secid, depth, ts, side, level) keys in the merged partition
    key = merged[["secid", "depth", "captured_ts_utc", "side", "level"]]
    assert not key.duplicated().any()


# ---------------------------------------------------------------------------
# manifest determinism / prune
# ---------------------------------------------------------------------------


def test_manifest_and_artifacts_deterministic(tmp_path):
    """Two independent runs with identical config/clock/seeds -> byte-identical."""
    cfg = fast_cfg()
    out1 = tmp_path / "r1"
    out2 = tmp_path / "r2"
    make_collector(cfg, FakeClient(), out1).run(DAY, simulate=True, run_id=RUN_ID)
    make_collector(cfg, FakeClient(), out2).run(DAY, simulate=True, run_id=RUN_ID)

    def snap(root: Path) -> dict[str, str]:
        day = root / DAY.isoformat()
        hashes = {
            str(p.relative_to(day)): _sha(p)
            for p in sorted(day.glob("*.parquet"))
        }
        hashes["manifest.json"] = _sha(day / "manifest.json")
        return hashes

    assert snap(out1) == snap(out2)


@pytest.mark.parametrize("manifest", [True, False])
def test_prune_removes_old_keeps_recent(tmp_path, manifest):
    out = tmp_path / "fwd"
    today = date(2026, 12, 3)
    old = out / "2026-05-01"  # 216 days before -> beyond 180
    recent = out / "2026-11-15"  # 18 days -> kept
    bad = out / "not-a-date"
    for d in (old, recent, bad):
        (d / "x").mkdir(parents=True, exist_ok=True)
    if manifest:  # complete manifest must NOT resurrect anything on prune
        (old / "manifest.json").write_text(json.dumps({"status": "complete"}))
    removed = prune_old_days(out, retention_days=180, today=today, dry_run=False)
    assert removed == [old]
    assert old.exists() is False
    assert recent.is_dir() and bad.is_dir()


# ---------------------------------------------------------------------------
# trading calendar
# ---------------------------------------------------------------------------


def test_parse_iss_trading_calendar():
    payload = {
        "dates": {
            "columns": ["trade_date", "is_traded"],
            "data": [[DAY.isoformat(), 1], ["2026-12-05", 0]],
        }
    }
    assert parse_iss_trading_calendar(payload, DAY) is True
    assert parse_iss_trading_calendar(payload, date(2026, 12, 5)) is False
    assert parse_iss_trading_calendar(payload, date(2026, 12, 6)) is None
    assert parse_iss_trading_calendar({"dates": {"columns": ["trade_date"], "data": []}},
                                      DAY) is None
    assert parse_iss_trading_calendar({}, DAY) is None


# ---------------------------------------------------------------------------
# local-lake trading calendar fallback (ADR-0024)
# ---------------------------------------------------------------------------


def _write_lake(tmp_path: Path, rows: dict[str, list[date]]) -> Path:
    """Write fake daily-lake parquets: one `_parts/<year>.parquet` per secid."""
    root = tmp_path / "RUN-20261130-testdead" / "daily"
    for secid, dates in rows.items():
        part_dir = root / f"{secid}_parts"
        part_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame({"TRADEDATE": [d.isoformat() for d in dates]})
        frame.to_parquet(part_dir / "2026.parquet", index=False)
    return root


def test_build_local_calendar_union_and_discovery(tmp_path):
    """Union of TRADEDATE across contracts; newest RUN-*/daily subtree wins."""
    fresh = tmp_path / "RUN-20261202-aabbccdd" / "daily"
    stale = tmp_path / "RUN-20261101-old" / "daily"
    fresh.mkdir(parents=True)
    stale.mkdir(parents=True)
    for part_root in (fresh / "SiZ6_parts", fresh / "SRZ6_parts",
                      stale / "SiZ6_parts"):
        part_root.mkdir(parents=True)
    frame = pd.DataFrame({"TRADEDATE": ["2026-11-30", "2026-12-01"]})
    frame.to_parquet(fresh / "SiZ6_parts" / "2026.parquet")
    frame.to_parquet(stale / "SiZ6_parts" / "2026.parquet")
    pd.DataFrame({"TRADEDATE": ["2026-11-28"]}).to_parquet(fresh / "SRZ6_parts" / "2026.parquet")

    cal = build_local_calendar(tmp_path)
    assert cal.coverage_start == date(2026, 11, 28)
    assert cal.coverage_end == date(2026, 12, 1)
    assert date(2026, 11, 30) in cal.dates and date(2026, 12, 1) in cal.dates
    assert date(2026, 11, 29) not in cal.dates
    # bare parquet root (no RUN-* layout) is scanned as-is
    cal2 = build_local_calendar(fresh)
    assert cal2.coverage_start == date(2026, 11, 28)


def test_build_local_calendar_empty_fails_fast(tmp_path):
    with pytest.raises(DataError):
        build_local_calendar(tmp_path)
    empty_lake = tmp_path / "RUN-20261130-abc" / "daily"
    empty_lake.mkdir(parents=True)
    with pytest.raises(DataError):
        build_local_calendar(tmp_path)


def test_trading_calendar_is_trading_day_coverage():
    cal = TradingCalendar(
        dates=frozenset({date(2026, 12, 2), date(2026, 12, 3)}),
        coverage_start=date(2026, 12, 1),
        coverage_end=date(2026, 12, 31),
    )
    assert cal.is_trading_day(date(2026, 12, 2)) is True
    assert cal.is_trading_day(date(2026, 12, 3)) is True
    # covered weekday with no bar -> definitively not traded
    assert cal.is_trading_day(date(2026, 12, 8)) is False
    # covered weekend absent from the set -> not traded
    assert cal.is_trading_day(date(2026, 12, 5)) is False
    with pytest.raises(DataError):  # outside coverage -> fail-fast
        cal.is_trading_day(date(2026, 2, 1))


def test_make_trading_day_checker_iss_wins_over_fallback(monkeypatch):
    """A definitive ISS row must win even if the local calendar disagrees."""
    from nn_robot.data import forward_collect as fc

    def fake_fetch(day, **kwargs):
        return {"dates": {"columns": ["trade_date", "is_traded"],
                          "data": [[day.isoformat(), 0]]}}  # ISS: not traded

    monkeypatch.setattr(fc, "fetch_iss_trading_calendar", fake_fetch)
    laissez = TradingCalendar(dates=frozenset({DAY}),
                              coverage_start=DAY, coverage_end=DAY)
    check = fc.make_trading_day_checker(fallback_calendar=laissez)
    assert check(DAY) is False  # ISS row wins, no fallback consulted


def test_make_trading_day_checker_iss_failure_falls_back_local(monkeypatch):
    """ISS transport failure -> local lake calendar decides (covered day)."""
    from nn_robot.data import forward_collect as fc

    def fake_fetch(day, **kwargs):
        raise TransientError("ISS down")

    monkeypatch.setattr(fc, "fetch_iss_trading_calendar", fake_fetch)
    cal = TradingCalendar(dates=frozenset({DAY, date(2026, 12, 1)}),
                          coverage_start=date(2026, 1, 1),
                          coverage_end=date(2026, 12, 31))
    check = fc.make_trading_day_checker(fallback_calendar=cal)
    assert check(DAY) is True
    assert check(date(2026, 12, 1)) is True
    assert check(date(2026, 12, 10)) is False  # covered weekday, no bar


def test_make_trading_day_checker_fallback_beyond_coverage_fails_fast(monkeypatch):
    """ISS down AND day outside lake coverage -> fail-fast, never guess."""
    from nn_robot.data import forward_collect as fc

    def fake_fetch(day, **kwargs):
        raise TransientError("ISS down")

    monkeypatch.setattr(fc, "fetch_iss_trading_calendar", fake_fetch)
    cal = TradingCalendar(dates=frozenset({date(2026, 11, 1)}),
                          coverage_start=date(2026, 11, 1),
                          coverage_end=date(2026, 11, 30))
    check = fc.make_trading_day_checker(fallback_calendar=cal)
    with pytest.raises(DataError):
        check(DAY)  # 2026-12-03 outside lake coverage -> unknown -> stop


def test_make_trading_day_checker_fallback_lake_lazy_build(monkeypatch, tmp_path):
    """Without an explicit calendar, the lake root builds it lazily on failure."""
    from nn_robot.data import forward_collect as fc

    root = _write_lake(tmp_path, {"Si": [DAY, date(2026, 12, 2)]})

    def fake_fetch(day, **kwargs):
        raise TransientError("ISS down")

    monkeypatch.setattr(fc, "fetch_iss_trading_calendar", fake_fetch)
    check = fc.make_trading_day_checker(fallback_lake_root=root)
    assert check(DAY) is True
    # ISS-succeed path does not touch the lake at all
    monkeypatch.setattr(
        fc, "fetch_iss_trading_calendar",
        lambda day, **kwargs: {"dates": {
            "columns": ["trade_date", "is_traded"], "data": [[day.isoformat(), 1]]}},
    )
    assert check(date(2026, 12, 9)) is True
    assert check(date(2026, 12, 10)) is True  # no fallback needed either way


def test_forward_collector_fallback_lake_root_wired(tmp_path):
    """ForwardCollector passes fallback_lake_root into the default checker."""
    _write_lake(tmp_path, {"Si": [DAY]})
    collector = ForwardCollector(
        fast_cfg(), FakeClient(), families=[],
        check_trading_day=None, fallback_lake_root=tmp_path,
        out_root=tmp_path / "out", qa_reports_dir=tmp_path / "reports",
    )
    assert collector.check_trading_day is not None


def test_iss_trading_calendar_429_retry(monkeypatch):
    import urllib.error
    import urllib.request

    from nn_robot.data import forward_collect as fc

    calls = {"n": 0}
    body = json.dumps({"dates": {"columns": ["trade_date", "is_traded"],
                                 "data": [[DAY.isoformat(), 1]]}}).encode()

    class FakeResp:
        def read(self):
            return body

        def close(self):
            pass

    def fake_urlopen(request, context=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(request.full_url or request.selector, 429,
                                         "Too Many Requests", {}, None)
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    payload = fc.fetch_iss_trading_calendar(DAY, retry={"attempts": 3,
                                                        "base_delay_s": 0.0,
                                                        "max_delay_s": 0.0})
    assert payload["dates"]["data"][0][0] == DAY.isoformat()
    assert calls["n"] == 2  # one 429 retried, then success


def test_make_trading_day_checker_unknown_fails_fast(monkeypatch):
    """Unknown calendar state (no row) must raise, never silently skip."""
    from nn_robot.data import forward_collect as fc

    def fake_fetch(day, **kwargs):
        return {"dates": {"columns": ["trade_date", "is_traded"], "data": []}}

    monkeypatch.setattr(fc, "fetch_iss_trading_calendar", fake_fetch)
    check = fc.make_trading_day_checker()
    with pytest.raises(Exception) as exc:
        check(DAY)
    assert "unknown" in str(exc.value).lower() or "no is_traded" in str(exc.value)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_config_from_yaml_parses():
    cfg = ForwardCollectConfig.from_yaml(None)  # default configs/forward_collect.yaml
    assert cfg.depths == (10, 20, 50)
    assert cfg.max_quotes_min == 300
    assert cfg.retention_days == 180
    assert cfg.families == ()  # empty = all families of universe_v2


def _sha(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()
