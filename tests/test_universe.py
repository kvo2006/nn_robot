"""Tests for the universe snapshot (data-ingest-cycle2 §8), fixtures only.

Synthetic DataFrames (securities/daily/specs), no network, no tokens.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data import universe as uv

# Keys expected by the builders


def make_securities() -> pd.DataFrame:
    rows = [
        # SECID, ASSETCODE, SHORTNAME, SECTYPE, LOTVOLUME, INITIALMARGIN, BUYSELLFEE, FRSTTRADE, LASTTRADEDATE
        {"SECID": "SiH7", "ASSETCODE": "Si", "SHORTNAME": "Si", "SECTYPE": "FUT",
         "LOTVOLUME": 1000, "INITIALMARGIN": 12631.31, "BUYSELLFEE": 3.81,
         "FRSTTRADE": "2026-01-01", "LASTTRADEDATE": "2027-03-12"},
        {"SECID": "BRH7", "ASSETCODE": "BR", "SHORTNAME": "Brent", "SECTYPE": "FUT",
         "LOTVOLUME": 10, "INITIALMARGIN": 50000.0, "BUYSELLFEE": 2.0,
         "FRSTTRADE": "2026-01-01", "LASTTRADEDATE": "2027-03-12"},
        {"SECID": "IMOEXF", "ASSETCODE": "IMOEX", "SHORTNAME": "IMOEX", "SECTYPE": "IM",
         "LOTVOLUME": 1, "INITIALMARGIN": 10000.0, "BUYSELLFEE": 1.0,
         "FRSTTRADE": "2021-01-01", "LASTTRADEDATE": None},
    ]
    df = pd.DataFrame(rows)
    for col in ("INITIALMARGIN", "BUYSELLFEE", "LOTVOLUME"):
        df[col] = df[col].astype("float64")
    return df


def make_specs() -> dict[str, dict]:
    return {
        "SiU0": {  # historical contract resolved via ISS, not in live listing
            "SECID": "SiU0", "ASSETCODE": "Si", "SHORTNAME": "Si",
            "LOTVOLUME": 1000, "INITIALMARGIN": 12000.0, "BUYSELLFEE": 3.81,
            "FRSTTRADE": "2019-09-02", "LASTTRADEDATE": "2019-12-16",
        },
    }


def make_daily(secid: str, n: int = 20, close: float = 10000.0,
               volume: int = 5000) -> pd.DataFrame:
    base = date(2026, 10, 1)
    return pd.DataFrame(
        {
            "TRADEDATE": pd.bdate_range(base, periods=n).date,
            "OPEN": [close * 0.99] * n, "HIGH": [close * 1.01] * n,
            "LOW": [close * 0.98] * n, "CLOSE": [close] * n,
            "VOLUME": [volume] * n, "OPENPOSITION": [100] * n,
        }
    )


def test_cluster_and_sectype_classification() -> None:
    assert uv.classify_sectype("IMOEXF") == "perpetual"
    assert uv.classify_sectype("CNYRUBF") == "perpetual"
    assert uv.classify_sectype("SiH7") == "regular"
    # real ISS ASSETCODEs of the perpetuals (A5 VER-20261128-003 regression)
    assert uv.classify_sectype("IMOEX") == "perpetual"
    assert uv.classify_sectype("CNYRUBTOM") == "perpetual"
    assert uv.classify_sectype("USDRUBTOM") == "perpetual"
    assert uv.classify_sectype("GLDRUBTOM") == "perpetual"
    assert uv.classify_sectype("GAZPF") == "perpetual"
    assert uv.classify_sectype("MIX") == "regular"
    # classify_cluster takes the ASSETCODE convention (spec §8)
    assert uv.classify_cluster("SI") == "fx"
    assert uv.classify_cluster("BR") == "energy"
    assert uv.classify_cluster("IMOEXF") == "index"
    assert uv.classify_cluster("IMOEX") == "index"          # real ASSETCODE
    assert uv.classify_cluster("CNYRUBTOM") == "fx"         # real ASSETCODE
    assert uv.classify_cluster("USDRUBTOM") == "fx"         # real ASSETCODE
    assert uv.classify_cluster("GLDRUBTOM") == "metal"      # real ASSETCODE
    assert uv.classify_cluster("GD") == "metal"
    # real front ASSETCODEs of listed section codes (A5 F1 regression): the
    # CR family exposes CNY, GD -> GOLD, GZ -> GAZR, RI -> RTS in securities.parquet
    assert uv.classify_cluster("CNY") == "fx"
    assert uv.classify_cluster("GOLD") == "metal"
    assert uv.classify_cluster("GAZR") == "stock"
    assert uv.classify_cluster("RTS") == "index"
    assert uv.classify_cluster("UNKNOWN", "perpetual") == "perpetual"
    assert uv.classify_cluster("UNKNOWN", "FUT") == "other"
    # ISS perpetual sentinel (A5 U5 regression): a contract whose ASSETCODE is
    # not in the fixed table is still perpetual when LASTTRADEDATE=2100-01-01
    assert uv.classify_sectype("TSLAF", "TS", last_tradedate="2100-01-01") == "perpetual"
    assert uv.classify_sectype("TSLAF", "TS") == "regular"              # no sentinel
    assert uv.classify_sectype("GAZPF", last_tradedate=None) == "perpetual"  # name fallback
    assert uv.classify_cluster("TSLAF", "TS", last_tradedate="2100-01-01") == "perpetual"
    assert uv.classify_cluster("TSLAF", "TS") == "other"


def test_universe_columns_and_resolution() -> None:
    securities = make_securities()
    daily = {"SiH7": make_daily("SiH7", close=10000.0, volume=5000),  # 50M/day
             "SiU0": make_daily("SiU0", close=80000.0, volume=100)}
    specs = make_specs()
    df = uv.build_universe_snapshot(
        securities, daily, specs, reference_date=date(2026, 11, 24)
    )
    assert set(uv.REQUIRED_REPORT_COLUMNS) <= set(df.columns)
    assert set(df.columns) >= {
        "cluster", "median_turnover_rub", "days_to_expiry",
        "tradable", "excluded_reason", "deferred", "data_min", "data_max",
    }
    by_secid = {row["SECID"]: row for _, row in df.iterrows()}

    # historical contract resolved via specs (not in live listing)
    assert by_secid["SiU0"]["source"] == "resolved"
    assert by_secid["SiU0"]["SECTYPE"] == "regular"
    assert by_secid["SiU0"]["cluster"] == "fx"
    assert by_secid["SiU0"]["GO"] == 12000.0

    # perpetual from listing
    assert by_secid["IMOEXF"]["SECTYPE"] == "perpetual"
    assert by_secid["IMOEXF"]["cluster"] == "index"
    assert pd.isna(by_secid["IMOEXF"]["days_to_expiry"])  # no expiry


def test_sentinel_perpetual_in_snapshot() -> None:
    """U5 regression: a contract with the ISS sentinel LASTTRADEDATE=2100-01-01
    and an unknown ASSETCODE must be classified perpetual with no expiry, even
    though it is not in the fixed PERPETUAL_ASSETCODES table."""
    rows = [
        {"SECID": "EURRUBF", "ASSETCODE": "EURRUBTOM", "SHORTNAME": "EUR/RUB perp",
         "SECTYPE": "EU", "LOTVOLUME": 1000, "INITIALMARGIN": 5000.0,
         "BUYSELLFEE": 1.0, "FRSTTRADE": "2022-04-26", "LASTTRADEDATE": "2100-01-01"},
        {"SECID": "SiH0", "ASSETCODE": "Si", "SHORTNAME": "Si",
         "SECTYPE": "FUT", "LOTVOLUME": 1000, "INITIALMARGIN": 12631.31,
         "BUYSELLFEE": 3.81, "FRSTTRADE": "2019-01-01", "LASTTRADEDATE": "2019-03-14"},
    ]
    securities = pd.DataFrame(rows)
    df = uv.build_universe_snapshot(
        securities, {}, {}, reference_date=date(2026, 11, 24)
    )
    by_secid = {row["SECID"]: row for _, row in df.iterrows()}
    assert by_secid["EURRUBF"]["SECTYPE"] == "perpetual"
    assert pd.isna(by_secid["EURRUBF"]["days_to_expiry"])
    assert by_secid["EURRUBF"]["cluster"] == "perpetual"  # no known cluster
    # non-sentinel contract with a real (already passed) expiry stays regular
    assert by_secid["SiH0"]["SECTYPE"] == "regular"
    assert by_secid["SiH0"]["days_to_expiry"] == 0


def test_universe_tradable_filters() -> None:
    securities = make_securities()
    # SiH7 turnovers 50,000,000/day -> tradable; far expiry.
    daily = {
        "SiH7": make_daily("SiH7", close=10000.0, volume=5000),
        "BRH7": make_daily("BRH7", close=50.0, volume=100),          # tiny turnover
        "SiU0": make_daily("SiU0", close=80000.0, volume=700, n=5),  # expiring soon
        "IMOEXF": make_daily("IMOEXF", close=100000.0, volume=1000),  # liquid perpetual
    }
    specs = make_specs()
    df = uv.build_universe_snapshot(
        securities, daily, specs, reference_date=date(2026, 11, 24)
    )
    by_secid = {row["SECID"]: row for _, row in df.iterrows()}

    assert by_secid["SiH7"]["tradable"] == True, by_secid["SiH7"]["excluded_reason"]
    assert by_secid["BRH7"]["tradable"] == False
    assert "turnover<50M" in by_secid["BRH7"]["excluded_reason"]
    # SiU0 expires 2019 -> 0 trading days left -> excluded
    assert by_secid["SiU0"]["tradable"] == False
    assert "expiry<10" in by_secid["SiU0"]["excluded_reason"]
    # perpetual never blocked by expiry (liquid data present)
    assert by_secid["IMOEXF"]["tradable"] == True, by_secid["IMOEXF"]["excluded_reason"]
    assert "expiry" not in by_secid["IMOEXF"]["excluded_reason"]


def test_universe_deferred_marks_present() -> None:
    df = uv.build_universe_snapshot(
        make_securities(), {"SiH7": make_daily("SiH7")},
        make_specs(), reference_date=date(2026, 11, 24),
    )
    deferral_ids = {c["id"] for c in uv.DEFERRED_CRITERIA}
    assert deferral_ids == {"spread", "c_R", "capital_250k"}
    for _, row in df.iterrows():
        assert set(row["deferred"]) == deferral_ids


def test_universe_reference_date_inferred_from_data() -> None:
    daily = {"SiH7": make_daily("SiH7", n=20)}
    df = uv.build_universe_snapshot(
        make_securities(), daily, make_specs(), reference_date=None
    )
    row = df[df["SECID"] == "SiH7"].iloc[0]
    # no exception; expiry computed from inferred (max data date ~ 2026-10-28)
    assert row["days_to_expiry"] is not None


def test_universe_fee_suspicious_excluded() -> None:
    securities = make_securities().copy()
    securities.loc[securities["SECID"] == "SiH7", "BUYSELLFEE"] = None
    df = uv.build_universe_snapshot(
        securities, {"SiH7": make_daily("SiH7")}, {}, reference_date=date(2026, 11, 24)
    )
    row = df[df["SECID"] == "SiH7"].iloc[0]
    assert row["tradable"] == False
    assert "fee_tier" in row["excluded_reason"]


def test_universe_render_markdown() -> None:
    df = uv.build_universe_snapshot(
        make_securities(),
        {"SiH7": make_daily("SiH7"), "BRH7": make_daily("BRH7", close=100.0)},
        make_specs(), reference_date=date(2026, 11, 24),
    )
    md = uv.render_universe_markdown(df, "RUN-20261128-000000-abc1234")
    assert "Universe Snapshot" in md
    assert "Deferred" in md
    assert "15 bps" in md  # deferred spread criterion is rendered


def test_iter_spec_files_excludes_manifest_sidecars(tmp_path: Path) -> None:
    # The ingest client writes <SECID>.manifest.json and missing-probes.json
    # next to the real specs; they must never be treated as contract specs
    # (phantom universe SECIDs, inflated contract counts - VER-20261128-003).
    specs = tmp_path / "specs"
    specs.mkdir()
    (specs / "SiZ6.json").write_text('{"secid": "SiZ6"}', encoding="utf-8")
    (specs / "SiZ6.manifest.json").write_text('{"params": {"secid": "SiZ6"}}', encoding="utf-8")
    (specs / "BRZ6.json").write_text('{"secid": "BRZ6"}', encoding="utf-8")
    (specs / "BRZ6.manifest.json").write_text('{"params": {"secid": "BRZ6"}}', encoding="utf-8")
    (specs / "missing-probes.json").write_text(
        '["CRH7", "GZN7"]', encoding="utf-8")
    (specs / "notes.txt").write_text("noise", encoding="utf-8")
    files = uv.iter_spec_files(specs)
    stems = sorted(p.stem for p in files)
    assert stems == ["BRZ6", "SiZ6"]  # sidecars and service files excluded
