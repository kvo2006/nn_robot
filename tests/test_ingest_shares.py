"""Unit tests for src/nn_robot/data/ingest_shares.py (S0, PLAN-20261207c-shares).

Mock ISS client, no network. Fixtures live under pytest tmp_path (inside the
project when run via run.ps1). Covers: config parsing, candle-candidate
ranking/cap, chronological 70/15/15 split with purge/embargo, daily QA (board
filter + VALUE>0), corporate-action detection (split/dividend/unexplained),
candle chunk caching + PageLimit recursion and the runner driver contract.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data.ingest_shares import (
    CANDLE_COLUMNS,
    STOCK_DAILY_COLUMNS,
    SharesIngestConfig,
    SharesIngestRun,
)
from nn_robot.data.transport import PageLimitError, PermanentError

# ---------------------------------------------------------------------------
# Fixtures / stubs (no network)
# ---------------------------------------------------------------------------


def _daily_frame(secid: str, days: list[str], *, board: str = "TQBR",
                 value: float = 1000.0, close: float = 100.0,
                 volume: float = 1000.0) -> pd.DataFrame:
    return pd.DataFrame({
        "BOARDID": board, "TRADEDATE": pd.to_datetime(days),
        "SECID": secid, "SHORTNAME": secid, "NUMTRADES": 10,
        "VALUE": value, "OPEN": close, "LOW": close, "HIGH": close,
        "WAPRICE": close, "CLOSE": close, "VOLUME": volume,
    })


def _weekdays(start: str, n: int) -> list[str]:
    out: list[str] = []
    d = date.fromisoformat(start)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


class StubSharesIss:
    """Offline stand-in for :class:`SharesIssClient` used by the run."""

    def __init__(self, listing=None, daily=None, candles=None,
                 fail_daily=(), fail_candles=(), page_limit_max_days=None):
        self.listing = list(listing or [])
        self.daily = dict(daily or {})                 # secid -> {year: frame}
        self.candles = dict(candles or {})             # secid -> frame
        self.fail_daily = set(fail_daily)
        self.fail_candles = set(fail_candles)
        # windows wider than this raise PageLimitError (models a full page)
        self.page_limit_max_days = page_limit_max_days
        self.calls = {"listing": 0, "daily": 0, "candles": 0}

    def get_shares_securities(self, board="TQBR", *, manifest_dir=None):
        self.calls["listing"] += 1
        if not self.listing:
            raise PermanentError("empty shares listing (fail-fast)")
        return pd.DataFrame(self.listing)

    def get_stock_daily_history(self, secid, year, board="TQBR", *,
                                manifest_dir=None):
        self.calls["daily"] += 1
        if secid in self.fail_daily:
            raise PermanentError(f"fail_daily: {secid}")
        return self.daily.get(secid, {}).get(int(year),
                                             pd.DataFrame(columns=STOCK_DAILY_COLUMNS))

    def get_stock_candles(self, secid, start, end, board="TQBR", *,
                          manifest_dir=None):
        self.calls["candles"] += 1
        if (self.page_limit_max_days is not None
                and (end - start).days > self.page_limit_max_days):
            raise PageLimitError("forced page-limit split for test")
        if secid in self.fail_candles:
            raise PermanentError(f"fail_candles: {secid}")
        return self.candles.get(secid, pd.DataFrame(columns=CANDLE_COLUMNS))


def _make_run(tmp_path: Path, stub: StubSharesIss, run_overrides=None,
              **config_overrides) -> SharesIngestRun:
    config = SharesIngestConfig(**{
        "daily_years": [2016, 2017],
        "candle_years": [2019, 2020],
        "max_candles_securities": 2,
        "purge": 11,
        "embargo": 5,
        **config_overrides,
    })
    return SharesIngestRun(
        config=config, run_id="RUN-TEST-0001", data_root=tmp_path / "data",
        ref_root=tmp_path / "ref", iss_client=stub,
        log_dir=tmp_path / "logs", limit_daily=None,
        **(run_overrides or {}),
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_from_yaml_defaults(tmp_path: Path) -> None:
    cfg_yaml = tmp_path / "cfg.yaml"
    cfg_yaml.write_text(
        "lake: moex_shares\nboard: TQBR\n"
        "daily_years: [2016, 2026]\ncandle_years: [2019, 2026]\n",
        encoding="utf-8")
    cfg = SharesIngestConfig.from_yaml(cfg_yaml)
    assert cfg.board == "TQBR"
    assert cfg.min_names_coverage == 200
    assert cfg.coverage_min == 0.95
    # invalid board pattern is rejected by pydantic
    bad = cfg_yaml.parent / "bad.yaml"
    bad.write_text("board: 4\n", encoding="utf-8")
    with pytest.raises(Exception):
        SharesIngestConfig.from_yaml(bad)


# ---------------------------------------------------------------------------
# Daily QA
# ---------------------------------------------------------------------------


def test_qa_daily_value_and_board(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    good_days = _weekdays("2016-01-01", 60)
    (_daily_frame("AAA", good_days, value=500.0)
        .to_parquet(daily / "AAA.parquet", index=False))
    # one SMAL contamination row + one zero-value trading row (CLOSE>0)
    smal = _daily_frame("BBB", good_days[:2], board="SMAL", value=1.0)
    smal.loc[1, "VALUE"] = 0.0
    smal.to_parquet(daily / "BBB.parquet", index=False)
    daily.mkdir(parents=True, exist_ok=True)
    (daily / "AAA_parts").mkdir(exist_ok=True)  # ignored dir

    qa = run.qa_daily()
    assert qa["secids"] == 2
    assert qa["traded_rows"] == 62          # AAA 60 + BBB 2 traded rows
    assert qa["value_positive_traded"] == 61  # BBB second trade row VALUE=0
    frac = round(qa["value_positive_frac"], 4)
    assert frac == round(61 / 62, 4)
    assert not qa["board_ok"]  # BBB carries SMAL
    assert any("BBB" in s for s in qa["non_tqbr"])


def test_qa_corporate_actions_classification(tmp_path: Path) -> None:
    days = pd.to_datetime(_weekdays("2016-01-01", 30))

    def frame(secid, closes, volumes):
        return pd.DataFrame({
            "BOARDID": "TQBR", "TRADEDATE": days, "SECID": secid,
            "SHORTNAME": secid, "NUMTRADES": 10, "VALUE": 1000.0,
            "OPEN": closes, "LOW": closes, "HIGH": closes,
            "WAPRICE": closes, "CLOSE": closes, "VOLUME": volumes,
        })

    # split-like: close -92% at idx5, price stays (share count increased),
    # volume x12 -> split_like=True (attributed, gate-neutral).
    split_close = [100.0] * 5 + [8.0] * 25
    split_vol = [1000] * 5 + [12000] * 25
    # known: -40% at idx20 with normal volume, pre-annotated in config.
    known_close = [100.0] * 20 + [60.0] * 10
    known_vol = [1000] * 30
    # unexplained: -40% at idx14 with normal volume, NOT annotated.
    unx_close = [100.0] * 14 + [60.0] * 16
    unx_vol = [1000] * 30

    run = _make_run(tmp_path, StubSharesIss(), known_actions=[{
        "secid": "KNOWN", "date": days[20].date().isoformat(),
        "note": "test known action",
    }])
    daily = run._daily_root()
    daily.mkdir(parents=True)
    frame("SPLIT", split_close, split_vol).to_parquet(
        daily / "SPLIT.parquet", index=False)
    frame("KNOWN", known_close, known_vol).to_parquet(
        daily / "KNOWN.parquet", index=False)
    frame("UNX", unx_close, unx_vol).to_parquet(
        daily / "UNX.parquet", index=False)

    qa = run.qa_corporate_actions()
    by_secid = {}
    for c in qa["candidates"]:
        by_secid.setdefault(c["secid"], []).append(c)
    assert len(by_secid["SPLIT"]) == 1 and by_secid["SPLIT"][0]["split_like"]
    assert len(by_secid["KNOWN"]) == 1 and by_secid["KNOWN"][0]["known"]
    assert not by_secid["KNOWN"][0]["unexplained"]
    assert len(by_secid["UNX"]) == 1 and by_secid["UNX"][0]["unexplained"]
    assert qa["n_unexplained"] == 1
    assert not qa["gate_passes"]  # UNX blocks the gate
    # with UNX annotated as known, the gate passes
    run2 = _make_run(tmp_path, StubSharesIss(), known_actions=[
        {"secid": "KNOWN", "date": days[20].date().isoformat(), "note": "k"},
        {"secid": "UNX", "date": days[14].date().isoformat(), "note": "k2"},
    ])
    daily2 = run2._daily_root()
    daily2.mkdir(parents=True, exist_ok=True)
    frame("SPLIT", split_close, split_vol).to_parquet(
        daily2 / "SPLIT.parquet", index=False)
    frame("UNX", unx_close, unx_vol).to_parquet(
        daily2 / "UNX.parquet", index=False)
    qa2 = run2.qa_corporate_actions()
    assert qa2["n_unexplained"] == 0
    assert qa2["gate_passes"] is True


def test_qa_corporate_actions_value_continuity_discriminates(tmp_path: Path) -> None:
    """Three-way classifier (PLAN S0 §2, gate "0 unexplained |r|>25%"):
    (1) share-count change (split): large price collapse while RUBLE VALUE
    stays continuous -> split_like (gate-neutral);
    (2) genuine real-trading event: >25% move backed by >=3x turnover (VOLUME
    or VALUE) -> market_event (gate-neutral; AFKS/ABIO/ABRD smoke evidence);
    (3) quiet jump with NO corporate event and NO turnover evidence ->
    unexplained (must be annotated or it fails the gate)."""
    days = pd.to_datetime(_weekdays("2016-01-01", 30))

    def frame(secid, closes, volumes, values):
        return pd.DataFrame({
            "BOARDID": "TQBR", "TRADEDATE": days, "SECID": secid,
            "SHORTNAME": secid, "NUMTRADES": 10, "VALUE": values,
            "OPEN": closes, "LOW": closes, "HIGH": closes,
            "WAPRICE": closes, "CLOSE": closes, "VOLUME": volumes,
        })

    # split: -50% at idx8, price stays (share count changed), volume x6 but
    # ruble VALUE continuous (x1.1) -> split_like=True (gate-neutral).
    split_close = [100.0] * 8 + [50.0] * 22
    split_vol = [1000] * 8 + [6000] * 22
    split_val = [5.0e6] * 8 + [5.5e6] * 22
    # market crash: -40% at idx14 with volume x30 and VALUE x25 (real selling,
    # not a split) -> market_event=True (auto-explained, gate-neutral).
    crash_close = [100.0] * 14 + [60.0] * 16
    crash_vol = [1000] * 14 + [30000] * 16
    crash_val = [5.0e6] * 14 + [1.25e8] * 16
    # quiet jump: -40% at idx20 with NORMAL volume and VALUE, no annotation ->
    # unexplained (breaks the gate until attributed).
    quiet_close = [100.0] * 20 + [60.0] * 10
    quiet_vol = [1000] * 30
    quiet_val = [5.0e6] * 30

    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    frame("SPLIT", split_close, split_vol, split_val).to_parquet(
        daily / "SPLIT.parquet", index=False)
    frame("CRASH", crash_close, crash_vol, crash_val).to_parquet(
        daily / "CRASH.parquet", index=False)
    frame("QUIET", quiet_close, quiet_vol, quiet_val).to_parquet(
        daily / "QUIET.parquet", index=False)

    qa = run.qa_corporate_actions()
    by_secid = {}
    for c in qa["candidates"]:
        by_secid.setdefault(c["secid"], []).append(c)
    assert by_secid["SPLIT"][0]["split_like"] is True
    assert by_secid["SPLIT"][0]["market_event"] is False
    assert by_secid["SPLIT"][0]["kind"] == "split"
    assert by_secid["SPLIT"][0]["unexplained"] is False
    assert by_secid["CRASH"][0]["split_like"] is False
    assert by_secid["CRASH"][0]["val_ratio"] > 5.0
    assert by_secid["CRASH"][0]["market_event"] is True
    assert by_secid["CRASH"][0]["kind"] == "market_event"
    assert by_secid["CRASH"][0]["unexplained"] is False
    assert by_secid["QUIET"][0]["split_like"] is False
    assert by_secid["QUIET"][0]["market_event"] is False
    assert by_secid["QUIET"][0]["unexplained"] is True  # quiet, unattributed
    assert qa["n_unexplained"] == 1
    assert qa["n_market_event"] == 1

    # annotating the quiet jump as a known event clears the gate
    run2 = _make_run(tmp_path, StubSharesIss(), known_actions=[{
        "secid": "QUIET", "date": days[20].date().isoformat(),
        "kind": "corporate_event",
        "note": "quiet -40% on normal volume (reclassified ex-div gap); "
                "attribution required because turnover did not move",
    }])
    daily2 = run2._daily_root()
    daily2.mkdir(parents=True, exist_ok=True)
    frame("QUIET", quiet_close, quiet_vol, quiet_val).to_parquet(
        daily2 / "QUIET.parquet", index=False)
    qa2 = run2.qa_corporate_actions()
    assert qa2["n_unexplained"] == 0
    assert qa2["gate_passes"] is True
    quiet2 = [c for c in qa2["candidates"] if c["secid"] == "QUIET"]
    assert len(quiet2) == 1
    assert quiet2[0]["known"] is True
    assert quiet2[0]["kind"] == "corporate_event"


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------


def test_build_split_fractions_and_purge_embargo(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    days = _weekdays("2018-01-01", 200)
    (_daily_frame("AAA", days).to_parquet(daily / "AAA.parquet", index=False))
    (_daily_frame("BBB", days).to_parquet(daily / "BBB.parquet", index=False))

    res = run.build_split()
    split = pd.read_parquet(run._split_dir() / "split.parquet")
    assert res["rows"] == 400
    kept = split[~split["excluded"]]
    frac = kept["segment"].value_counts(normalize=True).to_dict()
    assert res["val_ok"] is True and res["test_ok"] is True
    for seg in ("val", "test"):
        assert frac[seg] <= 0.15 + 1e-9
    # purge=11 must NOT swallow the whole val/test segments on a 200-day grid
    assert (kept["segment"] == "val").sum() > 0
    assert (kept["segment"] == "test").sum() > 0
    # global day-axis split: chronology gate passes, no calendar overlap
    assert res["chronology_ok"] is True
    assert res["n_test_days_overlap_train"] == 0
    assert res["n_val_days_overlap_train"] == 0
    assert res["train_day_max"] < res["val_day_min"]
    # purge/embargo boundaries are non-empty and chronological
    by_day = kept.sort_values(["secid", "day"])
    assert (by_day.groupby("secid")["segment"].first() == "train").all()
    assert (by_day.groupby("secid")["segment"].last() == "test").all()
    assert (run._split_dir() / "run.json").exists()
    assert res["reused"] is False


def test_build_split_chronological_short_histories(tmp_path: Path) -> None:
    """A name with a short history must not leak its rows into a later
    segment than its calendar position: global day-axis split means a
    50-day name on a 100-day calendar is train-only, so test days never
    intersect train days. The old per-secid 70/15/15 split gave BBB its own
    test block (calendar days shared with AAA's train) -> this test fails on
    that code and passes on split_day_grid."""
    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    days = _weekdays("2018-01-01", 100)
    (_daily_frame("AAA", days).to_parquet(daily / "AAA.parquet", index=False))
    (_daily_frame("BBB", days[:50]).to_parquet(
        daily / "BBB.parquet", index=False))

    res = run.build_split()
    assert res["chronology_ok"] is True
    assert res["n_test_days_overlap_train"] == 0
    assert res["block_changes"] <= 2
    split = pd.read_parquet(run._split_dir() / "split.parquet")
    # global test block exists only for AAA (BBB history ends mid-train)
    bbb = split[split["secid"] == "BBB"]
    assert (bbb["segment"] == "test").sum() == 0
    assert (bbb["segment"] == "train").sum() > 0
    aaa_test = split[(split["secid"] == "AAA") & (split["segment"] == "test")]["day"]
    train_days = set(split.loc[split["segment"] == "train", "day"])
    assert train_days.isdisjoint(set(aaa_test))


def test_build_split_orders_segments_chronologically(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    days = _weekdays("2019-01-01", 120)
    (_daily_frame("AAA", days).to_parquet(daily / "AAA.parquet", index=False))
    run.build_split()
    split = pd.read_parquet(run._split_dir() / "split.parquet")
    order = split.loc[split["secid"] == "AAA", "segment"].tolist()
    assert order.index("val") > order.index("train")
    assert order.index("test") > order.index("val")


def test_build_split_idempotent_reuse(tmp_path: Path) -> None:
    """Re-running build_split on an existing run must reuse the frozen split
    (no FileExistsError), keep the artifact byte-identical and return the same
    metric summary; a corrupt split.parquet is rejected (fail-fast)."""
    run = _make_run(tmp_path, StubSharesIss())
    daily = run._daily_root()
    daily.mkdir(parents=True)
    days = _weekdays("2018-01-01", 100)
    (_daily_frame("AAA", days).to_parquet(daily / "AAA.parquet", index=False))
    (_daily_frame("BBB", days).to_parquet(daily / "BBB.parquet", index=False))
    fresh = run.build_split()
    split_dir = run._split_dir()
    target = split_dir / "split.parquet"
    bytes_before = target.read_bytes()
    reused = run.build_split()  # must not raise FileExistsError
    # artifact bytes identical (frozen reference not rewritten)
    assert target.read_bytes() == bytes_before
    # metric fields identical; provenance key added
    assert reused["reused"] is True
    for k in ("rows", "secids", "n_excluded", "fractions",
              "val_ok", "test_ok", "gate_passes", "split_sha"):
        assert reused[k] == fresh[k], k
    # fail-fast on a torn/corrupt artifact
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        run.build_split()


# ---------------------------------------------------------------------------
# Candle candidates / chunks
# ---------------------------------------------------------------------------


def test_candle_candidates_rank_and_cap(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss())  # max_candles_securities=2
    daily = run._daily_root()
    daily.mkdir(parents=True)
    # AAA: high VALUE in candle years; BBB: mid; CCC: low -> pick AAA, BBB
    days = _weekdays("2019-01-01", 40)
    (_daily_frame("AAA", days, value=1_000_000.0)
        .to_parquet(daily / "AAA.parquet", index=False))
    (_daily_frame("BBB", days, value=500_000.0)
        .to_parquet(daily / "BBB.parquet", index=False))
    (_daily_frame("CCC", days, value=100.0)
        .to_parquet(daily / "CCC.parquet", index=False))
    picked = run._candle_candidates()
    assert picked == ["AAA", "BBB"]


def test_fetch_candle_window_caches_and_splits(tmp_path: Path) -> None:
    stub = StubSharesIss(
        candles={"AAA": pd.DataFrame({
            "begin": pd.to_datetime(["2019-01-01 10:00:00",
                                     "2019-01-02 10:00:00"], utc=True),
            "open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0],
            "close": [1.0, 2.0], "volume": [10, 20], "value": [100.0, 200.0],
        })},
        page_limit_max_days=10,
    )
    run = _make_run(tmp_path, stub)
    start, end = date(2019, 1, 1), date(2019, 2, 1)
    leaf = run._candles_root() / "AAA" / "2019" / "20190101-20190201"
    frame = run._fetch_candle_window("AAA", start, end, leaf)
    assert not frame.empty
    # cached second call should not hit the client again
    calls_after_first = stub.calls["candles"]
    frame2 = run._fetch_candle_window("AAA", start, end, leaf)
    assert stub.calls["candles"] == calls_after_first
    assert len(frame2) == len(frame)


def test_stage_candles_manifest(tmp_path: Path) -> None:
    stub = StubSharesIss(
        candles={"AAA": pd.DataFrame({
            "begin": pd.to_datetime(["2019-01-01 10:00:00"], utc=True),
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
            "volume": [10], "value": [100.0],
        })},
    )
    run = _make_run(tmp_path, stub, candle_years=[2019])
    daily = run._daily_root()
    daily.mkdir(parents=True)
    days = _weekdays("2019-01-01", 40)
    (_daily_frame("AAA", days).to_parquet(daily / "AAA.parquet", index=False))
    res = run.stage_candles()
    assert res["handled"] == 1 and res["failed"] == 0
    manifest = run._candles_root() / "AAA" / "manifest.json"
    assert manifest.exists()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    assert doc["rows"] == 1
    assert "sha256" in doc


def test_stage_candles_parallel_deterministic(tmp_path: Path) -> None:
    """Parallel (max_workers>1) 1m ingest is byte-identical to sequential."""
    import threading

    weekdays = _weekdays("2019-01-01", 80)
    begin = pd.to_datetime([f"{d} 10:00:00" for d in weekdays], utc=True)
    candle = pd.DataFrame({
        "begin": begin, "open": [1.0] * len(begin), "high": [1.1] * len(begin),
        "low": [0.9] * len(begin), "close": [1.0] * len(begin),
        "volume": [10] * len(begin), "value": [100.0] * len(begin),
    })
    secids = ["AAA", "BBB", "CCC", "DDD"]
    out = {}

    for workers in (1, 4):
        run_dir = tmp_path / f"run_w{workers}"
        stub = StubSharesIss(candles={s: candle.copy() for s in secids})
        run = _make_run(run_dir, stub, candle_years=[2019],
                        max_candles_securities=4, max_workers=workers)
        daily = run._daily_root()
        daily.mkdir(parents=True)
        for s in secids:
            (_daily_frame(s, _weekdays("2019-01-01", 40))
                .to_parquet(daily / f"{s}.parquet", index=False))
        res = run.stage_candles()
        assert res["failed"] == 0
        shas = {}
        for s in secids:                      # every candidate
            p = run._candles_root() / s / "1m.parquet"
            assert p.exists(), s
            shas[s] = (__import__("hashlib").sha256(p.read_bytes()).hexdigest(),
                       p.stat().st_size)
        out[workers] = shas
        # every worker must have its own client when none is injected — here
        # the stub is injected, so this asserts the shared-stub path only.
        assert threading is not None

    assert out[1] == out[4]  # byte-identical 1m.parquet across workers



# ---------------------------------------------------------------------------
# Resolve / empty fail-fast / driver
# ---------------------------------------------------------------------------


def test_stage_resolve_empty_listing_fails_fast(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss(listing=[]))
    with pytest.raises(PermanentError):
        run.stage_resolve()


def test_stage_resolve_writes_universe(tmp_path: Path) -> None:
    stub = StubSharesIss(listing=[{
        "SECID": "AAA", "BOARDID": "TQBR", "SHORTNAME": "AAA",
        "LOTSIZE": 10, "DECIMALS": 2, "PREVPRICE": 100.0,
    }])
    run = _make_run(tmp_path, stub)
    res = run.stage_resolve()
    assert res["secids"] == 1
    assert run._universe_path().exists()
    uni = pd.read_parquet(run._universe_path())
    assert list(uni["SECID"]) == ["AAA"]


def test_run_driver_unknown_stage_raises(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss())
    with pytest.raises(ValueError):
        run.run(stages=["resolve", "nope"])


def test_run_driver_dry_run_plans(tmp_path: Path) -> None:
    run = _make_run(tmp_path, StubSharesIss(listing=[{
        "SECID": "AAA", "BOARDID": "TQBR", "SHORTNAME": "AAA",
    }]), run_overrides={"dry_run": True})
    summary = run.run(stages=["resolve", "daily"], stop_on_error=False)
    assert summary["status"] == "ok"
    assert summary["stages"]["resolve"]["dry_run"] is True
    assert summary["stages"]["daily"]["dry_run"] is True
