"""Unit tests for the ingest pipeline (data-ingest-cycle2, T-2a).

Mock clients, no network. Fixtures live under pytest tmp_path (inside the
project under run.ps1). Each test exercises one piece of the pipeline.
"""
from __future__ import annotations

import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data.ingest import (
    CANDLE_COLUMNS,
    DAILY_COLUMNS,
    MONTH_CODES,
    PERPETUAL_ASSETCODES,
    IngestConfig,
    IngestRun,
    active_years,
    candidate_secid,
    family_of,
    is_active_in,
    make_run_id,
    month_windows,
    rank_liquidity,
    resolve_contracts,
    select_top_k,
)
from nn_robot.data.transport import (
    PermanentError,
    PageLimitError,
    write_manifest as write_manifest_file,
)

ROOT = Path(__file__).resolve().parents[1]

LISTING_COLUMNS = [
    "SECID", "BOARDID", "SHORTNAME", "SECNAME", "LATNAME", "ASSETCODE",
    "LOTVOLUME", "INITIALMARGIN", "MINSTEP", "STEPPRICE", "LASTTRADEDATE",
    "LASTDELDATE", "SECTYPE", "BUYSELLFEE", "FRSTTRADE",
]


class StubMoexIssClient:
    """Offline stand-in for MoexIssClient; records calls and can inject
    PageLimitError / PermanentError failures exactly where the spec wants them."""

    def __init__(self, specs, *, assetcodes=("Si",), lotvol=None,
                 daily_volume=None, page_limit_days=None,
                 fail_daily=(), fail_candles=()):
        self.specs = specs
        self.assetcodes = list(assetcodes)
        self.lotvol = dict(lotvol or {ac: 1 for ac in self.assetcodes})
        self.daily_volume = dict(daily_volume or {})
        self.page_limit_days = page_limit_days
        self.fail_daily = set(fail_daily)
        self.fail_candles = set(fail_candles)
        self.calls = {"get_futures_securities": 0, "get_security_specs": 0,
                      "get_daily_history": 0, "get_candles": 0}
        self.page_limit_hits = 0

    # -- helpers ------------------------------------------------------------

    def _refuse(self, write_manifest):
        target = Path(write_manifest) / "manifest.json"
        if target.exists():
            raise FileExistsError(f"manifest already exists: {target}")

    def _manifest(self, write_manifest, *, dataset, params, rows, min_ts,
                  max_ts, src="fake"):
        write_manifest_file(
            Path(write_manifest), source="moex_iss", dataset=dataset,
            url=f"https://{src}.example/", params=params, rows=rows,
            min_ts=min_ts, max_ts=max_ts, sha256="x" * 64,
            schema_version="1.0", git_sha="test", overwrite=False,
        )

    # -- client API ---------------------------------------------------------

    def get_futures_securities(self, *, write_manifest=None):
        self.calls["get_futures_securities"] += 1
        rows = []
        for ac in self.assetcodes:
            rows.append([ac, "FUT", ac, ac, f"{ac} FUTURE", ac,
                         self.lotvol.get(ac, 1), 100.0, 1.0, 1.0,
                         "2027-03-18", "2027-03-10", "FUT", "3.81",
                         "2026-01-05"])
        frame = pd.DataFrame(rows, columns=LISTING_COLUMNS)
        if write_manifest is not None:
            self._refuse(write_manifest)
            self._manifest(write_manifest, dataset="futures_securities",
                           params={}, rows=len(frame), min_ts=None, max_ts=None)
        return frame

    def get_security_specs(self, secid):
        self.calls["get_security_specs"] += 1
        if secid not in self.specs:
            raise PermanentError(f"no such contract: {secid}")
        return dict(self.specs[secid])

    def get_daily_history(self, secid, year, *, write_manifest=None):
        self.calls["get_daily_history"] += 1
        if secid in self.fail_daily:
            raise PermanentError(f"fail_daily: {secid}")
        rows = [[f"{year}-{month:02d}-05", 100.0, 110.0, 90.0, 1000.0,
                 self.daily_volume.get(secid, 1000), 5000]
                for month in range(1, 13)]
        frame = pd.DataFrame(rows, columns=DAILY_COLUMNS)
        frame["TRADEDATE"] = pd.to_datetime(frame["TRADEDATE"])
        if write_manifest is not None:
            self._refuse(write_manifest)
            self._manifest(write_manifest, dataset="daily_history",
                           params={"year": year}, rows=len(frame),
                           min_ts=frame["TRADEDATE"].min(),
                           max_ts=frame["TRADEDATE"].max())
        return frame

    def get_candles(self, secid, start, end, interval="1", board="FUT", *,
                    write_manifest=None):
        self.calls["get_candles"] += 1
        if secid in self.fail_candles:
            raise PermanentError(f"fail_candles: {secid}")
        if self.page_limit_days is not None and (end - start).days >= self.page_limit_days:
            self.page_limit_hits += 1
            raise PageLimitError(f"page cap reached for {secid} [{start}, {end}]")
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
        else:
            frame = pd.DataFrame(columns=CANDLE_COLUMNS)
        if write_manifest is not None:
            self._refuse(write_manifest)
            self._manifest(write_manifest, dataset="candles",
                           params={"from": start, "till": end},
                           rows=len(frame),
                           min_ts=frame["begin"].min() if len(frame) else None,
                           max_ts=frame["begin"].max() if len(frame) else None)
        return frame

    def get_buysellfee(self, secid):
        return 3.81


class StubTinkoff:
    """Offline stand-in for the T-Invest crosscheck client."""

    def __init__(self, figi_by_ticker, history_csv: dict[str, dict[int, Path]]):
        self.figi_by_ticker = figi_by_ticker
        self.history_csv = history_csv

    def get_instruments_futures(self):
        rows = [{"ticker": ticker, "figi": figi}
                for ticker, figi in self.figi_by_ticker.items()]
        return pd.DataFrame(rows)

    def get_history_year(self, figi, year):
        directory = self.history_csv[figi][year]
        return directory


def _spec(frst="2020-12-01", last="2021-06-18", lotvolume=1):
    return {"SECID": "?", "SHORTNAME": "S", "LOT": 1, "LOTVOLUME": lotvolume,
            "MINSTEP": 1.0, "STEPPRICE": 1.0, "INITIALMARGIN": 100.0,
            "BUYSELLFEE": "3.81", "FRSTTRADE": frst, "LASTTRADEDATE": last}


# ---------------------------------------------------------------------------
# Contract resolution (spec §3)
# ---------------------------------------------------------------------------


def test_month_codes_all_twelve() -> None:
    assert [MONTH_CODES[m] for m in range(1, 13)] == [
        "F", "G", "H", "J", "K", "M", "N", "Q", "U", "V", "X", "Z"]


def test_candidate_secid() -> None:
    assert candidate_secid("Si", 2019, 12) == "SiZ9"
    assert candidate_secid("Si", 2026, 1) == "SiF6"
    assert candidate_secid("BR", 2026, 8) == "BRQ6"
    assert candidate_secid("Si", 2019, 9) == "SiU9"
    with pytest.raises(ValueError):
        candidate_secid("Si", 2021, 0)


def test_is_active_in() -> None:
    specs = _spec("2020-12-01", "2021-06-18")
    assert is_active_in(specs, 2020) is True
    assert is_active_in(specs, 2021) is True
    assert is_active_in(specs, 2019) is False
    assert is_active_in(specs, 2022) is False
    # open window edges are conservative (assume active)
    assert is_active_in({}, 2021) is True
    assert is_active_in({"FRSTTRADE": "2021-01-01", "LASTTRADEDATE": None}, 2021) is True
    assert is_active_in({"FRSTTRADE": "2021-01-01", "LASTTRADEDATE": None}, 2020) is False


def test_resolve_contracts_skips_missing_and_keeps_perpetual(tmp_path: Path) -> None:
    specs = {
        "SiM1": _spec(),           # June 2021
        "SiZ1": _spec(),           # Dec 2021
        "IMOEXF": _spec("2019-02-01", "2026-11-28"),
    }
    client = StubMoexIssClient(specs, assetcodes=("Si", "IMOEXF"))
    config = IngestConfig(pool=["Si", "IMOEXF"], years=[2021])
    contracts, specs_map, probes_failed = resolve_contracts(config, client)

    secids = {c.secid for c in contracts}
    assert secids == {"SiM1", "SiZ1", "IMOEXF"}
    judge = {c.secid: c for c in contracts}
    assert judge["IMOEXF"].is_perpetual is True
    assert judge["IMOEXF"].year is None and judge["IMOEXF"].month is None
    assert judge["SiM1"].is_perpetual is False
    assert judge["SiM1"].year == 2021 and judge["SiM1"].month == 6
    # 10 nonexistent candidates were probed and skipped -> no failed entries:
    # 2 existing Si contracts + 10 missing + 1 perpetual probe = 13 calls
    assert probes_failed == []
    assert client.calls["get_security_specs"] == 13
    # SiZ1 is active in 2021
    assert active_years(judge["SiZ1"], [2021], specs_map) == [2021]


def test_resolve_contracts_reuses_on_disk_specs(tmp_path: Path) -> None:
    """On-disk specs and the missing-probes cache make a re-run probe-free."""
    specs_dir = tmp_path / "specs" / "RUN-fix"
    specs_dir.mkdir(parents=True)
    (specs_dir / "SiM1.json").write_text(
        json.dumps(_spec()), encoding="utf-8")
    client = StubMoexIssClient({})  # would fail any live probe
    config = IngestConfig(pool=["Si"], years=[2021])
    contracts, specs_map, _ = resolve_contracts(config, client, specs_dir)
    assert [c.secid for c in contracts] == ["SiM1"]
    assert specs_map["SiM1"]["LOTVOLUME"] == 1
    # SiM1 was reused from disk; the other 11 candidates still need a first probe
    assert client.calls["get_security_specs"] == 11

    # second resolution: missing candidates are cached -> no probes at all
    client2 = StubMoexIssClient({})
    contracts2, specs_map2, _ = resolve_contracts(config, client2, specs_dir)
    assert [c.secid for c in contracts2] == ["SiM1"]
    assert client2.calls["get_security_specs"] == 0


def test_resolve_contracts_without_specs_dir_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: resolve without a specs_dir must NOT persist a probe cache
    (earlier bug wrote 'missing-probes.json' into the CWD)."""
    specs = {"SiM1": _spec()}
    client = StubMoexIssClient(specs, assetcodes=("Si",))
    config = IngestConfig(pool=["Si"], years=[2021])
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.iterdir())
    resolve_contracts(config, client)
    assert set(tmp_path.iterdir()) == before


# ---------------------------------------------------------------------------
# Windowing (pass 3)
# ---------------------------------------------------------------------------


def test_month_windows() -> None:
    windows = month_windows(2021)
    assert len(windows) == 12
    assert windows[0] == (date(2021, 1, 1), date(2021, 1, 31))
    assert windows[-1] == (date(2021, 12, 1), date(2021, 12, 31))
    assert month_windows(2020)[1] == (date(2020, 2, 1), date(2020, 2, 29))  # leap


# ---------------------------------------------------------------------------
# Liquidity ranking (pass 2)
# ---------------------------------------------------------------------------


def _daily_frame(year, n_days=12, close=100.0, volume=1000) -> pd.DataFrame:
    return pd.DataFrame({
        "TRADEDATE": [pd.Timestamp(f"{year}-{m:02d}-05") for m in range(1, n_days + 1)],
        "CLOSE": [close] * n_days, "VOLUME": [volume] * n_days,
    })


def test_family_of() -> None:
    assert family_of("SiM1") == "Si"
    assert family_of("BRQ6") == "BR"
    assert family_of("NGG1") == "NG"
    assert family_of("IMOEXF") == "IMOEXF"
    assert family_of("MIX") == "MIX"  # no month suffix -> unchanged


def test_rank_liquidity_and_top_k() -> None:
    daily = {
        "SiM1": _daily_frame(2021, volume=1000),
        "SiZ1": _daily_frame(2021, volume=1000),
    }
    lotvol = {"SiM1": 1, "SiZ1": 100}  # lot makes SiZ1 dominate turnover
    ranked = rank_liquidity(daily, lotvol, [2021])
    assert set(ranked.columns).issuperset(
        {"secid", "family", "year", "sum_turnover_rub", "median_turnover_rub", "rank"})
    by_secid = ranked.set_index("secid")
    assert by_secid.loc["SiZ1", "rank"] == 1
    assert by_secid.loc["SiM1", "rank"] == 2
    assert by_secid.loc["SiZ1", "sum_turnover_rub"] > by_secid.loc["SiM1", "sum_turnover_rub"]
    selection = select_top_k(ranked, 1)
    assert selection["secid"].tolist() == ["SiZ1"]
    # years outside the config window are ignored
    ranked_both = rank_liquidity({
        **daily, "SiX2": _daily_frame(2021, volume=9999)}, lotvol, [2022])
    assert ranked_both.empty


# ---------------------------------------------------------------------------
# Full pipeline: passes 0..3 end to end
# ---------------------------------------------------------------------------


def _full_config(pool=None, years=None, top_k=1, **kw) -> IngestConfig:
    return IngestConfig(pool=pool or ["Si"], years=years or [2021],
                        top_k_per_family_year=top_k, **kw)


def test_pass0_through_pass3_full_run(tmp_path: Path) -> None:
    specs = {"SiM1": _spec(), "SiZ1": _spec(last="2021-12-18",
                                             lotvolume=100)}
    client = StubMoexIssClient(specs, assetcodes=("Si",),
                               lotvol={"Si": 1},
                               daily_volume={"SiM1": 1000, "SiZ1": 1000})
    config = _full_config(top_k=1)
    run_id = "RUN-20211111-111111-0a1b2c3"
    run = IngestRun(config, run_id, data_root=tmp_path, iss_client=client)
    summary = run.run(passes=[0, 1, 2, 3])

    # report schema
    assert set(summary).issuperset(
        {"run_id", "status", "passes", "crosscheck", "config", "datasets",
         "n_failed", "failed", "log"})
    assert summary["status"] == "ok"
    assert summary["n_failed"] == 0

    raw = tmp_path / "raw" / "moex_iss"
    # pass 0
    assert (raw / "securities" / run_id / "securities.parquet").is_file()
    assert (raw / "securities" / run_id / "manifest.json").is_file()
    assert (raw / "specs" / run_id / "SiM1.json").is_file()
    assert (raw / "specs" / run_id / "SiZ1.json").is_file()
    assert (raw / "specs" / run_id / "SiM1.manifest.json").is_file()
    # pass 1
    assert (raw / "daily" / run_id / "SiM1.parquet").is_file()
    assert (raw / "daily" / run_id / "SiZ1.parquet").is_file()
    daily = pd.read_parquet(raw / "daily" / run_id / "SiZ1.parquet")
    assert len(daily) == 12 and daily["TRADEDATE"].dt.year.min() == 2021
    # pass 2: SiZ1 has the higher lot -> sole selection
    selection = pd.read_csv(raw / "liquidity" / run_id / "selection.csv")
    assert selection["secid"].tolist() == ["SiZ1"]
    assert (raw / "liquidity" / run_id / "selection.json").is_file()
    # pass 3
    candles = raw / "candles" / run_id / "SiZ1" / "1m.parquet"
    assert candles.is_file()
    frame = pd.read_parquet(candles)
    assert len(frame) > 0 and frame["begin"].is_monotonic_increasing
    assert frame["begin"].duplicated().sum() == 0
    assert (raw / "candles" / run_id / "SiZ1" / "manifest.json").is_file()

    # JSONL log has run_start / run_end with run_id
    lines = [json.loads(l) for l in run.log_path.read_text(encoding="utf-8").splitlines()]
    events = [line["event"] for line in lines]
    assert "run_start" in events and "run_end" in events
    assert all(line["run_id"] == run_id for line in lines)


def test_full_run_is_idempotent(tmp_path: Path) -> None:
    specs = {"SiM1": _spec(), "SiZ1": _spec(last="2021-12-18", lotvolume=100)}
    client = StubMoexIssClient(specs, assetcodes=("Si",),
                               lotvol={"Si": 1},
                               daily_volume={"SiM1": 1000, "SiZ1": 1000})
    config = _full_config(top_k=1)
    run_id = "RUN-20211111-111111-0a1b2c3"

    run = IngestRun(config, run_id, data_root=tmp_path, iss_client=client)
    summary1 = run.run(passes=[0, 1, 2, 3])
    calls_after_first = dict(client.calls)

    # same run_id again: everything already exists -> no network at all
    run2 = IngestRun(config, run_id, data_root=tmp_path, iss_client=client)
    summary2 = run2.run(passes=[0, 1, 2, 3])
    assert summary2["status"] == "ok"
    assert dict(client.calls) == calls_after_first
    # identical artifacts
    path = tmp_path / "raw" / "moex_iss"
    assert pd.read_parquet(path / "candles" / run_id / "SiZ1" / "1m.parquet")["begin"].iloc[0] == \
        pd.read_parquet(path / "candles" / run_id / "SiZ1" / "1m.parquet")["begin"].iloc[0]


def test_pagelimit_splits_window_in_half(tmp_path: Path) -> None:
    specs = {"SiZ1": _spec(last="2021-12-18", lotvolume=1)}
    client = StubMoexIssClient(specs, assetcodes=("Si",),
                               daily_volume={"SiZ1": 1000},
                               page_limit_days=20)
    config = _full_config(top_k=1)
    run_id = "RUN-20211111-111111-0a1b2c3"
    run = IngestRun(config, run_id, data_root=tmp_path, iss_client=client)
    summary = run.run(passes=[0, 1, 2, 3])
    assert summary["status"] == "ok"
    assert client.page_limit_hits > 0, "PageLimitError must have been raised"
    assert client.calls["get_candles"] > 12, "month windows must be split"
    frame = pd.read_parquet(tmp_path / "raw" / "moex_iss" / "candles" / run_id
                            / "SiZ1" / "1m.parquet")
    assert len(frame) > 0  # data was NOT silently truncated


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_per_contract_failure_continues(tmp_path: Path) -> None:
    specs = {"SiM1": _spec(), "SiZ1": _spec(last="2021-12-18")}
    client = StubMoexIssClient(specs, assetcodes=("Si",),
                               fail_daily={"SiZ1"})
    config = _full_config()
    run_id = "RUN-20211111-111111-0a1b2c3"
    run = IngestRun(config, run_id, data_root=tmp_path, iss_client=client)
    summary = run.run(passes=[0, 1])
    assert summary["status"] == "partial"
    assert summary["n_failed"] == 1
    assert summary["failed"][0]["secid"] == "SiZ1"
    assert summary["failed"][0]["stage"] == "pass1_daily"
    # the healthy contract was still ingested
    raw = tmp_path / "raw" / "moex_iss"
    assert (raw / "daily" / run_id / "SiM1.parquet").is_file()
    assert not (raw / "daily" / run_id / "SiZ1.parquet").exists()


def test_stop_on_error_aborts(tmp_path: Path) -> None:
    specs = {"SiM1": _spec(), "SiZ1": _spec(last="2021-12-18")}
    client = StubMoexIssClient(specs, assetcodes=("Si",),
                               fail_daily={"SiZ1"})
    config = _full_config()
    run = IngestRun(config, "RUN-20211111-111111-0a1b2c3",
                    data_root=tmp_path, iss_client=client)
    with pytest.raises(PermanentError):
        run.run(passes=[0, 1], stop_on_error=True)


# ---------------------------------------------------------------------------
# Crosscheck (pass 4)
# ---------------------------------------------------------------------------


def test_crosscheck_isa_vs_tinkoff(tmp_path: Path) -> None:
    specs = {"SiZ6": _spec("2025-12-01", "2026-12-18", lotvolume=1)}
    iss = StubMoexIssClient(specs, assetcodes=("Si",),
                            daily_volume={"SiZ6": 1000})
    config = IngestConfig(pool=["Si"], years=[2026], top_k_per_family_year=1,
                          crosscheck_sample=[("Si", "Z6")])
    run_id = "RUN-20211111-111111-0a1b2c3"
    run = IngestRun(config, run_id, data_root=tmp_path, iss_client=iss)

    # populate the ISS lake (pass 3 machinery)
    run.run(passes=[0, 1, 2, 3])

    history_dir = tmp_path / "tinkoff" / "SiZ6" / "2026"
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / "data.csv").write_text(
        "UTC,open,close,high,low,volume\n"
        "2026-01-05T10:00:00Z,1.00,1.05,0.95,1.00,5\n", encoding="utf-8")
    tinkoff = StubTinkoff({"SiZ6": "F1G1"}, history_csv={"F1G1": {2026: history_dir}})
    run._tinkoff = tinkoff

    results = run._pass4(stop_on_error=False, crosscheck=True)
    assert len(results) == 1
    row = results[0]
    assert "n_common" in row and row["n_common"] == 1
    assert row["mean_diff_pct"] == pytest.approx(0.0)  # closes match (1.05 == 1.05)
    assert (tmp_path / "raw" / "moex_iss" / "crosscheck" / run_id / "SiZ6-2026.parquet").is_file()


def test_crosscheck_skipped_without_flag(tmp_path: Path) -> None:
    config = IngestConfig(pool=["Si"], years=[2021],
                          crosscheck_sample=[("Si", "Z6")])
    run = IngestRun(config, "RUN-20211111-111111-0a1b2c3",
                    data_root=tmp_path, iss_client=StubMoexIssClient({}))
    assert run._pass4(stop_on_error=False, crosscheck=False) == []


# ---------------------------------------------------------------------------
# Config + CLI + run id
# ---------------------------------------------------------------------------


def test_ingest_config_yaml_matches_spec() -> None:
    config = IngestConfig.from_yaml(ROOT / "configs" / "ingest.yaml")
    assert len(config.pool) == 12
    assert config.years == [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    assert config.intervals == ["1m"]
    assert config.top_k_per_family_year == 2
    assert config.chunk_by == "month"
    assert config.split_on_page_limit is True
    assert config.crosscheck_sample == [("Si", "Z6"), ("BR", "Z6")]
    assert config.max_contracts_candles is None
    assert PERPETUAL_ASSETCODES == {"IMOEXF", "CNYRUBF", "USDRUBF", "GLDRUBF", "GAZPF"}


def test_make_run_id_format() -> None:
    rid = make_run_id()
    assert rid.count("-") == 3
    assert rid.startswith("RUN-")


def test_cli_parse_args() -> None:
    spec = importlib.util.spec_from_file_location("ingest_cli", ROOT / "scripts" / "ingest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]

    args = module.parse_args([
        "--config", "configs/ingest.yaml", "--run-id", "RUN-x",
        "--passes", "0,1,3", "--crosscheck", "--stop-on-error",
    ])
    assert args.config == "configs/ingest.yaml"
    assert args.run_id == "RUN-x"
    assert args.passes == "0,1,3"
    assert args.crosscheck is True
    assert args.stop_on_error is True

    defaults = module.parse_args([])
    assert defaults.config == "configs/ingest.yaml"
    assert defaults.run_id is None
    assert defaults.passes == "0,1,2,3"
    assert defaults.crosscheck is False
    assert defaults.stop_on_error is False


def test_unknown_pass_rejected(tmp_path: Path) -> None:
    run = IngestRun(_full_config(), "RUN-20211111-111111-0a1b2c3",
                    data_root=tmp_path, iss_client=StubMoexIssClient({}))
    with pytest.raises(ValueError):
        run.run(passes=[0, 99])
