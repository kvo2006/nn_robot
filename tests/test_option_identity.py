"""Tests for the option identity plane helpers (PLAN-20261204 step 2).

Covers SHORTNAME expiry/type parsing (``M<YYMMDD>``), the float coercer, the
best-effort SECID-tail decoder (validation-only) and the expiry-year resolver.
Pure functions, no network.
"""
from __future__ import annotations

from datetime import date

from nn_robot.data.option_identity import (
    ASSET_BY_ASSETCODE,
    OPTIONS_ASSETCODE,
    OPTIONS_ASSETS,
    decode_secid_tail,
    listing_identity_rows,
    parse_secid_strike_type,
    parse_shortname_expiry,
    parse_shortname_type,
    resolve_expiry_year,
    str_to_float,
)


def test_assets_map_consistency():
    assert OPTIONS_ASSETS == list(OPTIONS_ASSETCODE)
    assert ASSET_BY_ASSETCODE["Si"] == "Si"
    assert ASSET_BY_ASSETCODE["RTS"] == "RI"
    assert ASSET_BY_ASSETCODE["CNY"] == "CR"
    assert ASSET_BY_ASSETCODE["SPYF"] == "SF"
    # 13 option-subscribed F4 assets; PT/PD/MMI are deliberately absent.
    assert len(OPTIONS_ASSETS) == 13
    assert "PT" not in OPTIONS_ASSETS and "PD" not in OPTIONS_ASSETS
    assert "MMI" not in OPTIONS_ASSETS


def test_parse_shortname_expiry():
    # Monthly format (verified 2026-12-04: 6 digits are DDMMYY, cross-checked
    # against the independent SECID decoder):
    assert parse_shortname_expiry("Si-6.19M200619CA52000") == date(2019, 6, 20)
    assert parse_shortname_expiry("CNY-12.26M171226CA10.25") == date(2026, 12, 17)
    assert parse_shortname_expiry("BR-7.26M260625PA100000") == date(2025, 6, 26)
    assert parse_shortname_expiry("Si-12.23M211223PA72500") == date(2023, 12, 21)
    assert parse_shortname_expiry("Si-3.19M210319CA51250") == date(2019, 3, 21)
    # Weekly format: P<DDMMYY> (market marker), no -MM.YY prefix (measured).
    assert parse_shortname_expiry("SiP090125CE100.5") == date(2025, 1, 9)
    assert parse_shortname_expiry("SiP061225PE100.5") == date(2025, 12, 6)
    assert parse_shortname_expiry(None) is None
    assert parse_shortname_expiry("no date here") is None
    assert parse_shortname_expiry("M209931") is None  # impossible day -> ValueError
    assert parse_shortname_expiry("P209931") is None


def test_parse_shortname_type():
    assert parse_shortname_type("Si-6.19M200619CA52000") == "C"
    assert parse_shortname_type("CNY-12.26M171226PA10.25") == "P"
    assert parse_shortname_type("BR-7.26M260625PA100000") == "P"
    assert parse_shortname_type("Si-6.19M200619CA52000X") == "C"
    # weekly format: type letter immediately follows P<YYMMDD>.
    assert parse_shortname_type("SiP090125CE100.5") == "C"
    assert parse_shortname_type("SiP090125PE100.5") == "P"
    assert parse_shortname_type(None) is None
    assert parse_shortname_type("Si-6.19M200619AA52000") is None  # neither C nor P


def test_str_to_float():
    assert str_to_float("10.25") == 10.25
    assert str_to_float("95.5") == 95.5
    assert str_to_float("100000") == 100000.0
    assert str_to_float("12,5") == 12.5  # comma decimal from ISS
    assert str_to_float(None) is None
    assert str_to_float("") is None
    assert str_to_float("abc") is None


def test_decode_secid_tail_best_effort():
    # spec-conforming synthetic <letters><digits><L1><L2><Y> decodes.
    assert decode_secid_tail("XQ52000CA0") == ("52000", "CA", "0")
    assert decode_secid_tail("SF100000PC6") == ("100000", "PC", "6")
    # real MOEX lake SECIDs (measured 2026-12-04): compressed integer codes,
    # both 3-char ("Si<digits><L1><L2><Y>") and 4-char tails decode.
    assert decode_secid_tail("Si51250BC9") == ("51250", "BC", "9")
    assert decode_secid_tail("Si100000BA4") == ("100000", "BA", "4")
    assert decode_secid_tail("Si68750BN1A") == ("68750", "BN", "1")
    assert decode_secid_tail("Si86500BS6A") == ("86500", "BS", "6")
    # full-format / decimal / garbage are NOT decodable (desc fallback).
    assert decode_secid_tail("Si-6.19M200619CA52000") == (None, None, None)
    assert decode_secid_tail("CNY-12.26M171226CA10.25") == (None, None, None)
    assert decode_secid_tail("Si84.5CI6") == (None, None, None)
    assert decode_secid_tail(None) == (None, None, None)
    assert decode_secid_tail("short") == (None, None, None)
    assert decode_secid_tail("ABC1X2") == (None, None, None)  # not 2 letters + 1 digit


def test_decode_secid_full_and_month_type():
    from nn_robot.data.option_identity import decode_secid_full
    # BX -> Dec put (verified via Si72500BX3 -> SHORT Si-12.23M211223PA72500).
    d = decode_secid_full("Si72500BX3")
    assert d["ok"] and d["strike"] == 72500.0 and d["type"] == "P"
    assert d["month"] == 12 and d["year_digit"] == "3"
    # BI -> Sep call (Si67500BI3 -> Si-9.23M210923CA67500).
    d = decode_secid_full("Si67500BI3")
    assert d["ok"] and d["strike"] == 67500.0 and d["type"] == "C"
    assert d["month"] == 9 and d["year_digit"] == "3"
    # 4-char tail: same month/type rules, trailing sub-series letter ignored.
    d = decode_secid_full("Si66750BO9A")  # Si-3.19M070319PA66750 (Mar 2019 put)
    assert d["ok"] and d["strike"] == 66750.0 and d["type"] == "P"
    assert d["month"] == 3 and d["year_digit"] == "9"
    # full boundary of the month/type code
    assert decode_secid_full("Si99999BA9")["month"] == 1     # A = Jan call
    assert decode_secid_full("Si99999BL9")["month"] == 12    # L = Dec call
    assert decode_secid_full("Si99999BM9")["month"] == 1     # M = Jan put
    assert decode_secid_full("Si99999BX9")["month"] == 12    # X = Dec put
    # Y/Z letters are undefined -> rejected
    assert decode_secid_full("Si99999BY9")["ok"] is False
    assert decode_secid_full("Si99999BZ9")["ok"] is False
    # decimal / full-format / empty -> not ok
    assert decode_secid_full("Si84.5CI6")["ok"] is False
    assert decode_secid_full("Si84.5CI6")["decimal"] is True
    assert decode_secid_full("Si-6.19M200619CA52000")["ok"] is False
    assert decode_secid_full(None)["ok"] is False
    # strike/type helper agrees
    assert parse_secid_strike_type("Si51250BC9") == (51250.0, "C")
    assert parse_secid_strike_type("Si68750BN1A") == (68750.0, "P")
    assert parse_secid_strike_type("Si84.5CI6") == (None, None)


def test_resolve_expiry_year():
    TODAY = date(2026, 12, 4)
    assert resolve_expiry_year(6, date(2019, 1, 1), TODAY) == 2026
    assert resolve_expiry_year(0, date(2020, 1, 1), TODAY) == 2020
    assert resolve_expiry_year(9, date(2019, 1, 1), TODAY) == 2019
    # Y=9 with first_seen in 2025 gives 2029, which is beyond today+24 months
    # -> unresolvable (would otherwise misread 2026 as 2016).
    assert resolve_expiry_year(9, date(2025, 1, 1), TODAY) is None
    assert resolve_expiry_year(7, date(2024, 1, 1), TODAY) == 2027
    assert resolve_expiry_year("x", date(2019, 1, 1), TODAY) is None
    assert resolve_expiry_year(9, date(2026, 1, 1), TODAY) is None  # 2029 > window


def test_resolve_expiry_year_2019_not_2009():
    # G is capped below by first_seen year, so Y=0 in 2019 data -> 2020, not 2010.
    assert resolve_expiry_year(0, date(2019, 4, 1), date(2026, 12, 4)) == 2020


def test_listing_identity_rows():
    cols = ["SECID", "ASSETCODE", "STRIKE", "OPTIONTYPE", "LASTDELDATE",
            "FRSTTRADE", "SHORTNAME", "EXTRA"]
    rows = [
        ["Si-6.19M200619CA52000", "Si", "52000.0", "C", "2020-06-19",
         "2019-12-02", "Si-6.19M200619CA52000", "ignored"],
    ]
    out = listing_identity_rows(rows, cols)[0]
    assert out["SECID"] == "Si-6.19M200619CA52000"
    assert out["STRIKE"] == 52000.0
    assert out["OPTIONTYPE"] == "C"
    assert out["LASTDELDATE"] == "2020-06-19"
    assert out["FRSTTRADE"] == "2019-12-02"
    assert out["SHORTNAME"] == "Si-6.19M200619CA52000"
    # blank cells -> None
    empty = listing_identity_rows([["", "", "", "", "", "", "", "x"]], cols)[0]
    assert empty["SECID"] == ""
    assert empty["STRIKE"] is None and empty["OPTIONTYPE"] is None
