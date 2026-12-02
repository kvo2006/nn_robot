"""Unit tests for src/nn_robot/data/ingest_v2.py + configs/ingest_v2.yaml (T2).

Mock ISS/T-Invest clients, no network. Fixtures live under pytest tmp_path
(inside the project when run via run.ps1). Covers: candidate resolve from the
listing, family-scoped daily fetch, live/historical specs, v1+v2 front merge,
v1-layout candles, QA (coverage + OHLC invariants + ISS<->T-Invest crosscheck),
idempotency, dry-run planning and run.json.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from nn_robot.data.ingest_v2 import (
    DAILY_EXTRA_COLUMNS,
    IngestV2Config,
    IngestV2Run,
    daily_columns_qa,
    _secid_ymd,
    _to_daily_columns,
)
from nn_robot.data.front_v2 import (  # noqa: F401  (реэкспорт для тестов)
    UniverseV2Config,
)
from nn_robot.data.ingest import CANDLE_COLUMNS, DAILY_COLUMNS
from nn_robot.data.moex_iss import DAILY_HISTORY_COLUMNS
from nn_robot.data.transport import PermanentError, sha256_file

# ---------------------------------------------------------------------------
# Mock clients
# ---------------------------------------------------------------------------

LISTING_COLUMNS = [
    "SECID", "ASSETCODE", "SHORTNAME", "LOTVOLUME", "INITIALMARGIN",
    "LASTTRADEDATE", "BUYSELLFEE", "FRSTTRADE",
]


class StubV2Iss:
    """Offline ISS stand-in for the V2 ingest (listing, specs, daily, candles)."""

    def __init__(self, listing_specs=None, specs=None, daily_rows=None,
                 fail_daily=(), fail_candles=()):
        self.listing_specs = dict(listing_specs or {})  # secid -> listing row
        self.specs = dict(specs or {})                    # secid -> full spec
        self.daily_rows = dict(daily_rows or {})          # secid -> {year: n}
        self.fail_daily = set(fail_daily)
        self.fail_candles = set(fail_candles)
        self.calls = {"listing": 0, "specs": 0, "daily": 0, "candles": 0}

    def get_futures_securities(self, *, write_manifest=None):
        self.calls["listing"] += 1
        rows = []
        for secid, sp in self.listing_specs.items():
            rows.append([
                secid, sp.get("ASSETCODE", _prefix(secid)),
                sp.get("SHORTNAME", secid), sp.get("LOTVOLUME", 1),
                sp.get("INITIALMARGIN", 100.0),
                sp.get("LASTTRADEDATE", "2027-03-18"),
                sp.get("BUYSELLFEE", "3.81"), sp.get("FRSTTRADE", "2026-01-05"),
            ])
        return pd.DataFrame(rows, columns=LISTING_COLUMNS)

    def get_security_specs(self, secid):
        self.calls["specs"] += 1
        if secid not in self.specs:
            raise PermanentError(f"no such contract: {secid}")
        return dict(self.specs[secid])

    def get_daily_history(self, secid, year, *, write_manifest=None):
        self.calls["daily"] += 1
        if secid in self.fail_daily:
            raise PermanentError(f"fail_daily: {secid}")
        n = int(self.daily_rows.get(secid, {}).get(year, 0) or 0)
        if n <= 0:
            return pd.DataFrame(columns=DAILY_COLUMNS)
        days = [d for d in pd.date_range(f"{year}-01-01", f"{year}-12-31")
                if d.weekday() < 5][:n]
        return pd.DataFrame({
            "TRADEDATE": days,
            "OPEN": 100.0, "HIGH": 110.0, "LOW": 90.0, "CLOSE": 1000.0,
            "VOLUME": 1000, "OPENPOSITION": 5000,
        })

    def get_candles(self, secid, start, end, interval="1", board="FUT", *,
                    write_manifest=None):
        self.calls["candles"] += 1
        if secid in self.fail_candles:
            raise PermanentError(f"fail_candles: {secid}")
        rows = []
        day = start
        while day <= end:
            if day.weekday() < 5:
                for minute in (0, 1):
                    rows.append([f"{day} 10:{minute:02d}:00", 1.0, 1.1, 0.9,
                                 1.05, 10, 1000.0])
            day += timedelta(days=1)
        frame = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
        if len(frame):
            frame["begin"] = pd.to_datetime(frame["begin"], utc=True)
        return frame

    def get_buysellfee(self, secid):
        return 3.81


class StubTinkoffV2:
    """Offline T-Invest stand-in (instruments + 1m candles)."""

    def __init__(self, candles_by_secid):
        self.candles_by_secid = dict(candles_by_secid)

    def get_instruments_futures(self):
        return pd.DataFrame([
            {"ticker": secid, "figi": f"F_{secid}"}
            for secid in self.candles_by_secid])

    def get_candles(self, figi, interval, from_utc, to_utc):
        secid = figi[2:]
        df = self.candles_by_secid[secid]
        lo = pd.Timestamp(from_utc).tz_convert("UTC")
        hi = pd.Timestamp(to_utc).tz_convert("UTC")
        return df[(df["time"] >= lo) & (df["time"] <= hi)]


def _prefix(secid: str) -> str:
    return _secid_ymd(secid)[0] * 0 or secid[:-2] if len(secid) >= 2 else secid


def _write_universe(tmp_path: Path, families=None, start="2019-01-01") -> Path:
    """Write a small universe_v2.yaml (2 families: Si + SV) and return its path."""
    families = families or [
        {"asset": "Si", "assetcode": "Si", "secid_prefix": "Si",
         "cluster": "currency", "since": start},
        {"asset": "SV", "assetcode": "SILV", "secid_prefix": "SV",
         "cluster": "commodities", "since": start},
    ]
    cfg = {
        "universe": "FORTS_v2", "start_date": start,
        "roll": {"method": "max_open_interest", "fallback": "max_volume",
                 "days_before_expiry": 5, "exclude_expiry_week": True,
                 "continuity": "returns"},
        "families": families,
    }
    path = tmp_path / "universe_v2.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _config(tmp_path: Path, **overrides) -> IngestV2Config:
    universe = _write_universe(tmp_path)
    data = {
        "universe_config": str(universe),
        "years": [2019, 2020],
        "reuse_daily": True,
        "v1_daily_dirs": [],
        "v1_candles_dirs": [],
        "daily_families": ["SV"],
        "coverage_min": 0.95,
    }
    data.update(overrides)
    return IngestV2Config(**data)


def _run(config: IngestV2Config, tmp_path: Path, **kw) -> IngestV2Run:
    return IngestV2Run(
        config=config, run_id=kw.pop("run_id", "RUN-test-1234567"),
        data_root=tmp_path / "data", ref_root=tmp_path / "ref",
        dry_run=kw.pop("dry_run", False), **kw)


# ---------------------------------------------------------------------------
# Config + pure helpers
# ---------------------------------------------------------------------------


def test_ingest_v2_config_loads_from_repo_yaml():
    config = IngestV2Config.from_yaml(Path("configs/ingest_v2.yaml"))
    assert config.daily_families == ["SV", "EU", "AF", "LK", "PT", "PD",
                                     "MMI", "NA", "SF"]
    assert config.years[0] == 2019 and config.years[-1] == 2026
    assert len(config.v1_daily_dirs) >= 1
    assert config.reuse_daily is True
    assert config.coverage_min == 0.95


def test_secid_ymd_helper():
    assert _secid_ymd("SiZ6") == (12, 6)
    assert _secid_ymd("SVF9") == (1, 9)
    assert _secid_ymd("USDRUBF") is None  # perpetual: no month+digit suffix
    assert _secid_ymd("SiXYZ") is None


# ---------------------------------------------------------------------------
# Stage 1: resolve
# ---------------------------------------------------------------------------


def test_stage_resolve_annotates_listing(tmp_path):
    # A listing row that IS a grid candidate (SiZ9) and one that is not (SiF6).
    iss = StubV2Iss(listing_specs={
        "SiZ9": {"ASSETCODE": "Si", "LASTTRADEDATE": "2019-12-18"},
        "SiF6": {"ASSETCODE": "Si", "LASTTRADEDATE": "2026-03-18"},
        "SVZ9": {"ASSETCODE": "SILV", "LASTTRADEDATE": "2019-12-18"},
    })
    config = _config(tmp_path, years=[2019, 2020])
    run = _run(config, tmp_path, iss_client=iss)
    summary = run.stage_resolve()
    assert summary["rows"] > 0
    cands = pd.read_parquet(run._candidates_path())
    si_z9 = cands[(cands["secid"] == "SiZ9")].iloc[0]
    assert bool(si_z9["in_listing"]) is True
    assert bool(si_z9["assetcode_ok"]) is True
    # SiH9 has no listing row -> not flagged
    si_h9 = cands[(cands["secid"] == "SiH9")].iloc[0]
    assert bool(si_h9["in_listing"]) is False
    # SV family present with both prefixes
    assert "SVF9" in set(cands["secid"])


# ---------------------------------------------------------------------------
# Stage 2: daily (family scoping)
# ---------------------------------------------------------------------------


def test_stage_daily_scoped_to_requested_families(tmp_path):
    # Both families trade; only SV is in daily_families -> only SV fetched.
    daily = {
        "SVF9": {2019: 246},
        "SVZ9": {2019: 40, 2020: 200},
        "SiZ9": {2019: 240},   # v1 family -> must NOT be fetched
    }
    iss = StubV2Iss(listing_specs={}, daily_rows=daily)
    config = _config(tmp_path, daily_families=["SV"],
                     max_candidates_daily=None)
    run = _run(config, tmp_path, iss_client=iss)
    summary = run.stage_resolve()
    run.stage_daily()
    assert (run._daily_root() / "SVF9.parquet").exists()
    assert (run._daily_root() / "SVZ9.parquet").exists()
    assert not (run._daily_root() / "SiZ9.parquet").exists()
    # deterministic manifest + sha
    manifest = json.loads(
        (run._daily_root() / "SVZ9.manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "daily_history_v2"
    assert manifest["rows"] > 0
    assert manifest["secid"] == "SVZ9"
    # idempotent: second run reuses on-disk data (no new daily calls)
    calls_before = iss.calls["daily"]
    run.stage_daily()
    assert iss.calls["daily"] == calls_before


def test_stage_daily_skips_nonexistent_empty(tmp_path):
    daily = {"SVF9": {2019: 0}}  # candidate exists as a row but no bars
    iss = StubV2Iss(listing_specs={}, daily_rows=daily)
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    run.stage_resolve()
    run.stage_daily()
    # empty contract frame is written (consistent with v1) with rows=0
    assert (run._daily_root() / "SVF9.parquet").exists()


# ---------------------------------------------------------------------------
# Stage 3: specs
# ---------------------------------------------------------------------------


def test_stage_specs_live_metadata_and_historical_missing(tmp_path):
    daily = {"SVF9": {2019: 200}, "SVZ9": {2019: 200}}
    specs = {"SVF9": {"SECID": "SVF9", "ASSETCODE": "SILV",
                      "LASTTRADEDATE": "2019-03-15", "LOTVOLUME": 10}}
    iss = StubV2Iss(listing_specs={"SVF9": specs["SVF9"]},
                    specs=specs, daily_rows=daily)
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    run.stage_resolve()
    run.stage_daily()
    summary = run.stage_specs()
    # live contract got a spec file
    spec_file = run._specs_dir() / "SVF9.json"
    assert spec_file.exists()
    stored = json.loads(spec_file.read_text(encoding="utf-8"))
    assert stored["LASTTRADEDATE"] == "2019-03-15"
    # historical SVZ9 has daily data but ISS serves no metadata -> recorded
    assert "SVZ9" in json.loads(
        (run._specs_dir() / "missing-probes.json").read_text(encoding="utf-8"))
    # securities snapshot persisted
    assert (run._securities_dir() / "securities.parquet").exists()


# ---------------------------------------------------------------------------
# Stage 4: front (v1 + v2 merge, later wins)
# ---------------------------------------------------------------------------


def _write_daily_lake(root: Path, secid: str, days: list[str],
                      oi=5000.0, vol=1000.0, price=100.0) -> None:
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "TRADEDATE": pd.to_datetime(days),
        "OPEN": price, "HIGH": price + 1, "LOW": price - 1,
        "CLOSE": price, "VOLUME": vol, "OPENPOSITION": oi,
    }).to_parquet(root / f"{secid}.parquet", index=False)


def _weekdays(month: int, lo: int, hi: int, year: int = 2019) -> list[str]:
    return [f"{year:04d}-{month:02d}-{d:02d}" for d in range(lo, hi + 1)
            if pd.Timestamp(f"{year:04d}-{month:02d}-{d:02d}").weekday() < 5]


def test_stage_front_merges_v1_and_v2(tmp_path):
    # v1 lake has SiZ8 (2018 contract still trading in early 2019) and SiZ9;
    # v2 lake has SVZ9. The front calendar must span both families.
    v1 = tmp_path / "v1"
    _write_daily_lake(v1, "SiZ8", _weekdays(1, 7, 18, 2019), oi=300.0)
    _write_daily_lake(v1, "SiZ9", _weekdays(1, 7, 18, 2019), oi=100.0)
    v2_daily = tmp_path / "data" / "raw" / "moex_iss_v2" / "RUN-test-1234567" / "daily"
    _write_daily_lake(v2_daily, "SVZ9", _weekdays(1, 7, 18, 2019), oi=200.0)

    iss = StubV2Iss(listing_specs={}, daily_rows={})
    config = _config(tmp_path, reuse_daily=True,
                     v1_daily_dirs=[str(v1)], daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    # seed per-contract specs so LASTTRADEDATE lies beyond the observed window
    # (real live metadata would give the same); otherwise the final 5 trading
    # days are rolled out as the expiry week.
    specs_dir = run._specs_dir()
    specs_dir.mkdir(parents=True, exist_ok=True)
    for secid in ("SiZ8", "SiZ9", "SVZ9"):
        specs_dir.joinpath(f"{secid}.json").write_text(
            json.dumps({"SECID": secid, "LASTTRADEDATE": "2019-03-15"}),
            encoding="utf-8")
    # simulate a prior resolve (grid only; no listing annotations needed)
    run.stage_resolve()
    summary = run.stage_front()
    assert summary["front_rows"] > 0
    cal = pd.read_parquet(run._front_dir() / "front_calendar.parquet")
    assert {"Si", "SV"} <= set(cal["asset"])
    # SiZ8 (higher OI) wins over SiZ9 for the Si family wherever selected
    # (the partial fixture lake ends at the data tail, so the calendar emits
    # expiry-week gap rows at the end -- expected build_front_calendar behavior)
    si = cal[cal["asset"] == "Si"]
    selected = si[si["secid"].notna()]
    assert len(selected) >= 1
    assert (selected["secid"] == "SiZ8").all()
    assert si["is_gap"].sum() == 5  # expiry week of the partial window
    # manifests / summary / run.json persisted
    assert (run._front_dir() / "manifest.json").exists()
    assert (run._front_dir() / "summary.json").exists()
    assert (run._front_dir() / "run.json").exists()


def test_stage_front_requires_lake(tmp_path):
    config = _config(tmp_path, reuse_daily=True, v1_daily_dirs=[])
    run = _run(config, tmp_path, iss_client=StubV2Iss())
    with pytest.raises(Exception):
        run.stage_front()


# ---------------------------------------------------------------------------
# Stage 5: candles (v1 layout)
# ---------------------------------------------------------------------------


def test_stage_candles_v1_layout_and_manifest(tmp_path):
    _write_daily_lake(tmp_path / "data" / "raw" / "moex_iss_v2" / "RUN-test-1234567" /
                      "daily", "SVZ9", _weekdays(1, 7, 18, 2019))
    iss = StubV2Iss(listing_specs={}, daily_rows={})
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    run.stage_resolve()
    run.stage_front()
    summary = run.stage_candles()
    assert summary["handled"] >= 1
    cdir = run._candles_root() / "SVZ9"
    assert (cdir / "1m.parquet").exists()
    month_files = list((cdir / "2019").glob("*.parquet"))
    assert len(month_files) >= 1  # v1 layout: <SECID>/<YYYY>/<from>-<to>.parquet
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "candles_1m_v2"
    assert manifest["rows"] > 0


# ---------------------------------------------------------------------------
# Stage 6: QA (coverage + OHLC + crosscheck)
# ---------------------------------------------------------------------------


def test_stage_qa_coverage_ohlc_crosscheck(tmp_path):
    # build a complete-ish fixture lake so coverage >= 95%
    daily_dir = tmp_path / "data" / "raw" / "moex_iss_v2" / "RUN-test-1234567" / "daily"
    days = _weekdays(1, 7, 18, 2019)  # weekdays available in the lake
    _write_daily_lake(daily_dir, "SVZ9", days, oi=200.0)

    iss = StubV2Iss(listing_specs={}, daily_rows={})
    # 1m candles for every weekday in the window (so coverage is full)
    candle_dir = tmp_path / "data" / "raw" / "moex_iss_v2" / "RUN-test-1234567" / "candles" / "SVZ9"
    candle_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in days:
        rows.append([f"{d} 10:00:00", 1.0, 1.1, 0.9, 1.05, 10, 1000.0])
    df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    df.to_parquet(candle_dir / "20190101-20190131.parquet", index=False)
    # add a duplicate + an OHLC violation row to exercise the invariants
    bad = pd.DataFrame([["2019-01-07 10:00:00", 5.0, 0.1, 9.0, 2.0, 10, 1.0],
                        ["2019-01-07 10:01:00", 5.0, 1.0, 0.5, 2.0, -3, 1.0]],
                       columns=CANDLE_COLUMNS)
    bad["begin"] = pd.to_datetime(bad["begin"], utc=True)
    bad.to_parquet(candle_dir / "bad.parquet", index=False)
    # T-Invest agrees on close
    tinkoff = StubTinkoffV2({
        "SVZ9": pd.DataFrame({
            "time": pd.to_datetime([f"{d} 10:00:00" for d in days], utc=True),
            "close": [1.05] * len(days),
        }),
    })
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss, tinkoff_client=tinkoff)
    run.stage_resolve()
    run.stage_front()
    summary = run.stage_qa()
    assert summary["coverage_rows"] >= 1
    assert summary["coverage_fail"] == 0
    assert summary["ohlc_violations"] >= 2
    assert "ok" in summary["crosscheck_status"]
    xcheck = pd.read_parquet(run._qa_dir() / "crosscheck.parquet")
    assert (xcheck["pass"]).all()
    assert (run._qa_dir() / "run.json").exists()


def test_qa_reports_coverage_fail(tmp_path):
    daily_dir = tmp_path / "data" / "raw" / "moex_iss_v2" / "RUN-test-1234567" / "daily"
    _write_daily_lake(daily_dir, "SVZ9", _weekdays(1, 7, 31, 2019))
    iss = StubV2Iss(listing_specs={})
    config = _config(tmp_path, daily_families=["SV"], coverage_min=0.95)
    run = _run(config, tmp_path, iss_client=iss)
    run.stage_resolve()
    run.stage_front()
    summary = run.stage_qa()  # no candles at all -> coverage 0
    assert summary["coverage_rows"] >= 1
    assert summary["coverage_fail"] >= 1


# ---------------------------------------------------------------------------
# Dry-run + orchestration
# ---------------------------------------------------------------------------


def test_dry_run_plans_all_stages_without_writes(tmp_path):
    iss = StubV2Iss(listing_specs={}, daily_rows={})
    # v1 lake present so the front dry-run locates a lake to merge
    v1 = tmp_path / "v1"
    _write_daily_lake(v1, "SiZ8", _weekdays(1, 7, 31, 2019))
    config = _config(tmp_path, v1_daily_dirs=[str(v1)], daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss, dry_run=True)
    summary = run.run()
    assert summary["dry_run"] is True
    assert set(summary["stages"]) == {
        "resolve", "daily", "specs", "front", "candles", "qa"}
    for stage_sum in summary["summaries"].values():
        assert stage_sum.get("dry_run") is True
    # no artifacts written
    assert not run._v2_root().exists()
    assert not run._front_dir().exists()


def test_run_rejects_unknown_stage(tmp_path):
    run = _run(_config(tmp_path), tmp_path, iss_client=StubV2Iss())
    with pytest.raises(ValueError):
        run.run(stages=["resolve", "bogus"])


def test_run_writes_v2_run_json(tmp_path):
    iss = StubV2Iss(listing_specs={}, daily_rows={})
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    run.run(stages=["resolve"])
    doc = json.loads((run._v2_root() / "run.json").read_text(encoding="utf-8"))
    assert doc["run_id"] == "RUN-test-1234567"
    assert "candidates.parquet" in doc


def test_quotation_to_float_decodes_rest_quotation():
    """T-Invest REST candles carry OHLC as {units, nano}; the cross-check must
    decode them to floats instead of letting pd.to_numeric(close) -> NaN."""
    from nn_robot.data.ingest_v2 import _quotation_to_float
    assert _quotation_to_float({"units": "3686", "nano": 200000000}) == 3686.2
    assert _quotation_to_float({"units": 5, "nano": 500000000}) == 5.5
    assert _quotation_to_float({"units": "-3", "nano": 0}) == -3.0
    assert _quotation_to_float({"units": "1", "nano": "y"}) is None  # invalid nano
    assert _quotation_to_float(12.5) == 12.5
    assert _quotation_to_float("7") == 7.0
    assert _quotation_to_float(None) is None
    assert _quotation_to_float({"units": "x"}) is None
    assert _quotation_to_float({"units": "x", "nano": 1}) is None


def test_ohlc_invariants_no_false_duplicate_with_canonical_mirror(tmp_path):
    """A contract whose canonical 1m.parquet is mirrored by monthly chunks must
    NOT be flagged duplicate_begin: the QA read is scoped to the canonical file
    (the monthly files hold the same minutes)."""
    candles_root = (tmp_path / "data" / "raw" / "moex_iss_v2"
                    / "RUN-test-1234567" / "candles")
    candle_dir = candles_root / "SVZ9"
    candle_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        ["2019-01-02 10:00:00", 1.0, 1.1, 0.9, 1.05, 1, 1000.0],
        ["2019-01-02 10:01:00", 1.05, 1.15, 0.95, 1.10, 2, 1000.0],
        ["2019-01-03 10:00:00", 1.10, 1.20, 1.00, 1.15, 3, 1000.0],
        ["2019-01-03 10:01:00", 1.15, 1.25, 1.05, 1.20, 4, 1000.0],
        ["2019-01-04 10:00:00", 1.20, 1.30, 1.10, 1.25, 5, 1000.0],
    ]
    df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    df.to_parquet(candle_dir / "1m.parquet", index=False)               # canonical
    df.to_parquet(candle_dir / "20190101-20190131.parquet", index=False)  # mirror
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=StubV2Iss(listing_specs={}))
    viols = run._ohlc_invariants("SVZ9", [candles_root])
    assert viols == []


def test_ohlc_invariants_uses_canonical_even_when_mirror_has_extra(tmp_path):
    """When the canonical 1m.parquet is clean but a stale monthly chunk adds a
    bogus minute, the QA read (canonical only) stays clean -- the canonical file
    is the single source of truth for the consolidated series."""
    candles_root = (tmp_path / "data" / "raw" / "moex_iss_v2"
                    / "RUN-test-1234567" / "candles")
    candle_dir = candles_root / "SVZ9"
    candle_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        ["2019-01-02 10:00:00", 1.0, 1.1, 0.9, 1.05, 1, 1000.0],
        ["2019-01-02 10:01:00", 1.05, 1.15, 0.95, 1.10, 2, 1000.0],
        ["2019-01-03 10:00:00", 1.10, 1.20, 1.00, 1.15, 3, 1000.0],
        ["2019-01-03 10:01:00", 1.15, 1.25, 1.05, 1.20, 4, 1000.0],
        ["2019-01-04 10:00:00", 1.20, 1.30, 1.10, 1.25, 5, 1000.0],
    ]
    df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    df.to_parquet(candle_dir / "1m.parquet", index=False)
    bad = df.iloc[[0]].copy()
    bad.to_parquet(candle_dir / "stale_mirror.parquet", index=False)
    config = _config(tmp_path, daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=StubV2Iss(listing_specs={}))
    viols = run._ohlc_invariants("SVZ9", [candles_root])
    assert viols == []


# ---------------------------------------------------------------------------
# T1/A5: enriched daily columns (SETTLEPRICE/WAPRICE/NUMTRADES/
# OPENPOSITIONVALUE) + v3 lake + daily-columns QA thresholds
# ---------------------------------------------------------------------------


def test_to_daily_columns_pads_missing_enriched_columns():
    frame = pd.DataFrame({"TRADEDATE": pd.to_datetime(["2026-01-05"]),
                          "CLOSE": [100.0]})
    out = _to_daily_columns(frame)
    assert list(out.columns) == DAILY_HISTORY_COLUMNS
    assert out["SETTLEPRICE"].isna().all()
    assert out["OPENPOSITIONVALUE"].isna().all()
    assert out["CLOSE"].iloc[0] == 100.0


def test_stage_daily_writes_enriched_columns_under_v3_lake(tmp_path):
    # The stub returns the 7-column core only; the daily stage must still write
    # the full enriched schema (enriched columns NaN) into the moex_iss_v3 lake.
    daily = {"SVF9": {2019: 5}, "SVZ9": {2019: 5}}
    iss = StubV2Iss(listing_specs={}, daily_rows=daily)
    config = _config(tmp_path, lake="moex_iss_v3", daily_families=["SV"])
    run = _run(config, tmp_path, iss_client=iss)
    run.stage_resolve()
    run.stage_daily()
    assert run.config.lake == "moex_iss_v3"
    assert "moex_iss_v3" in str(run._v2_root())
    frame = pd.read_parquet(run._daily_root() / "SVF9.parquet")
    assert list(frame.columns) == DAILY_HISTORY_COLUMNS
    for col in DAILY_EXTRA_COLUMNS:
        assert frame[col].isna().all()
    # per-parquet manifest + daily-dir manifest index
    assert (run._daily_root() / "manifest.json").exists()
    manifest = json.loads(
        (run._daily_root() / "SVF9.manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "daily_history_v2"
    assert manifest["params"]["lake"] == "moex_iss_v3"


def test_stage_daily_byte_identical_across_runs(tmp_path):
    """Two fresh v3 runs over the same ISS data must produce byte-identical
    daily parquet (the T1 determinism acceptance at the data level). Uses two
    run-ids inside one data root - each run writes its own run dir."""
    daily = {"SVF9": {2019: 40}, "SVZ9": {2019: 30}}
    base = _config(tmp_path, lake="moex_iss_v3", daily_families=["SV"])
    run_a = _run(base, tmp_path, iss_client=StubV2Iss(listing_specs={},
                                                      daily_rows=daily),
                 run_id="RUN-a-0000001")
    run_a.stage_resolve()
    run_a.stage_daily()
    run_b = _run(base, tmp_path,
                 iss_client=StubV2Iss(listing_specs={}, daily_rows=daily),
                 run_id="RUN-b-0000002")
    run_b.stage_resolve()
    run_b.stage_daily()
    for secid in ("SVF9", "SVZ9"):
        assert sha256_file(run_a._daily_root() / f"{secid}.parquet") == \
            sha256_file(run_b._daily_root() / f"{secid}.parquet")


def test_daily_columns_qa_full_pass(tmp_path):
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    for secid in ("SVF9", "SVZ9", "SVH0"):
        rows = [[f"2029-01-{d:02d}", 100.0, 110.0, 90.0, 105.0,
                 10, 5000, 105.0, 104.0, 12, 5_000_000.0]
                for d in range(1, 4)]
        pd.DataFrame(rows, columns=DAILY_HISTORY_COLUMNS).to_parquet(
            daily_dir / f"{secid}.parquet", index=False)
    result = daily_columns_qa(daily_dir)
    assert result["contracts"] == 3
    assert result["pass"] is True
    for col in DAILY_EXTRA_COLUMNS:
        assert result["columns"][col]["presence"] == 1.0
        assert result["columns"][col]["nan_frac"] == 0.0
        assert result["columns"][col]["nan_frac_traded"] == 0.0


def test_daily_columns_qa_passes_when_nan_only_on_zero_volume(tmp_path):
    """WAPRICE is NaN exactly on no-trade days (VOLUME==0) in real ISS data;
    that is a market fact, not a pipeline gap -> the trading-day NaN gate (the
    actual QA metric) must still pass while overall NaN is high."""
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in range(1, 21):
        # even days: traded (VOLUME=10, WAP present); odd days: no trades,
        # WAPRICE NaN and OPENPOSITIONVALUE NaN (as ISS hands back on no-trade)
        if d % 2:
            rows.append([f"2029-01-{d:02d}", 100.0, 110.0, 90.0, 105.0,
                         0, 5000, 105.0, None, 0, None])
        else:
            rows.append([f"2029-01-{d:02d}", 100.0, 110.0, 90.0, 105.0,
                         10, 5000, 105.0, 104.0, 12, 5_000_000.0])
    pd.DataFrame(rows, columns=DAILY_HISTORY_COLUMNS).to_parquet(
        daily_dir / "SVF9.parquet", index=False)
    result = daily_columns_qa(daily_dir)
    assert result["pass"] is True
    wap = result["columns"]["WAPRICE"]
    assert wap["nan_frac"] == 0.5          # overall: half the rows are no-trade
    assert wap["nan_frac_traded"] == 0.0   # gate: nothing unexplained on trades


def test_daily_columns_qa_fails_on_missing_column(tmp_path):
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    base = pd.DataFrame({
        "TRADEDATE": pd.to_datetime(["2029-01-05"]),
        "OPEN": [100.0], "HIGH": [110.0], "LOW": [90.0], "CLOSE": [105.0],
        "VOLUME": [10], "OPENPOSITION": [5000],
        "SETTLEPRICE": [105.0], "WAPRICE": [104.0],
        "NUMTRADES": [12], "OPENPOSITIONVALUE": [5_000_000.0],
    })
    base.to_parquet(daily_dir / "SVF9.parquet", index=False)
    # SVZ9 lacks SETTLEPRICE entirely and WAPRICE is fully NaN
    svz = base.copy().drop(columns=["SETTLEPRICE"])
    svz["WAPRICE"] = float("nan")
    svz.to_parquet(daily_dir / "SVZ9.parquet", index=False)
    result = daily_columns_qa(daily_dir, contracts_min=1.0, nan_max=0.01)
    assert result["pass"] is False
    assert result["columns"]["SETTLEPRICE"]["presence"] == 0.5
    assert result["columns"]["WAPRICE"]["nan_frac"] == 0.5
    # default thresholds (>=99% contracts / <=1% NaN) also fail SETTLEPRICE
    assert daily_columns_qa(daily_dir)["columns"]["SETTLEPRICE"]["pass"] is False


def test_daily_columns_qa_fails_on_nan_threshold(tmp_path):
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)
    rows = [[f"2029-01-{d:02d}", 100.0, 110.0, 90.0, 105.0,
             10, 5000, 105.0 if d % 20 else None, 104.0, 12, 5_000_000.0]
            for d in range(1, 101)]
    pd.DataFrame(rows, columns=DAILY_HISTORY_COLUMNS).to_parquet(
        daily_dir / "SVF9.parquet", index=False)
    result = daily_columns_qa(daily_dir)
    assert result["columns"]["SETTLEPRICE"]["pass"] is False
    assert result["columns"]["SETTLEPRICE"]["nan_frac"] == 0.05
    assert result["pass"] is False
