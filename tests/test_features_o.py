"""Synthetic tests for the O_* 22-feature option-surface block
(PLAN-20261204 step 2, ADR-0023; docs/architecture/options-o-block.md).

Covers: fixed 22-column spec order, 0-drop 1:1 (contract_id, day) alignment,
strict PIT as-of (strictly-last TRADEDATE < D; a decision day equal to a lake
day must use the *previous* surface), NaN-not-drop for missing lake / MMI-PT-PD /
unmatched family, and byte-determinism of ``build_o_features``. No network, no
RNG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_o import O_FEATURES, build_o_features
from nn_robot.data.front_v2 import Family, UniverseV2Config
from nn_robot.data.options_iv import black76_price

BD = pd.bdate_range("2025-01-01", "2025-01-10")  # 8 business days
EXPIRY = "2025-02-21"


def _fam_cfg() -> UniverseV2Config:
    return UniverseV2Config(families=[
        Family(asset="Si", assetcode="Si", secid_prefix="Si", cluster="fx"),
        Family(asset="BR", assetcode="BR", secid_prefix="BR", cluster="cm"),
        Family(asset="MMI", assetcode="MMI", secid_prefix="MA", cluster="ix"),
    ])


def _identity() -> dict[str, dict]:
    out = {}
    for k in (95.0, 100.0, 105.0):
        for typ in ("C", "P"):
            out[f"Si{k:.0f}{typ}"] = {
                "STRIKE": k, "OPTIONTYPE": typ, "LASTDELDATE": EXPIRY,
                "SHORTNAME": f"Si-6.25M250221{typ}CA{k:.0f}",
            }
    return out


def _lake_si(sigmas: dict) -> pd.DataFrame:
    """Si options-lake rows with premiums from Black-76 at per-date sigma."""
    rows = []
    r = 0.10
    for i, d in enumerate(BD[:4]):
        sig = sigmas[d]
        t = (pd.Timestamp(EXPIRY) - d).days / 365.25
        for k in (95.0, 100.0, 105.0):
            for typ in ("C", "P"):
                prem = black76_price(100.0, k, sig, t, r, typ)
                rows.append({
                    "TRADEDATE": d, "SECID": f"Si{k:.0f}{typ}",
                    "SETTLEPRICE": prem, "OPENPOSITION": 1000 + (int(k) % 10) * 10,
                    "VOLUME": 50 + int(k) % 10,
                })
    return pd.DataFrame(rows)


def _front_settle(secid: str = "SiZ6") -> pd.DataFrame:
    return pd.DataFrame({
        "TRADEDATE": BD[:6],
        "SETTLEPRICE": [100.0] * 6,
    })


def _front_calendar() -> pd.DataFrame:
    return pd.DataFrame({"day": BD[:6], "asset": ["Si"] * 6,
                         "secid": ["SiZ6"] * 6})


def _grid() -> pd.DataFrame:
    rows = []
    for cid in ("SiZ6", "BRZ6", "MAH6"):
        for d in BD[1:5]:
            for side in (0, 1):
                rows.append({"contract_id": cid, "day": d, "side": side})
    return pd.DataFrame(rows)


def _build(*, sigmas=None, lakes=None,
           identity=None, daily=None, front_cal=None, grid=None):
    sigmas = sigmas or {}
    cfg = _fam_cfg()
    return build_o_features(
        grid if grid is not None else _grid(),
        front_cal if front_cal is not None else _front_calendar(),
        lakes if lakes is not None else {"Si": _lake_si(sigmas)},
        identity if identity is not None else _identity(),
        daily if daily is not None else {"SiZ6": _front_settle()},
        cfg,
        r=0.10,
    )


def test_o_features_column_contract():
    assert len(O_FEATURES) == 22
    assert len(set(O_FEATURES)) == 22
    out = _build(sigmas={BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35})
    assert list(out.columns) == ["contract_id", "day"] + O_FEATURES


def test_o_0_drop_1_to_1_grid_alignment():
    sigmas = {BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35}
    out = _build(sigmas=sigmas)
    grid_keys = set(zip(_grid()["contract_id"],
                        pd.to_datetime(_grid()["day"]).dt.normalize()))
    out_keys = set(zip(out["contract_id"],
                       pd.to_datetime(out["day"]).dt.normalize()))
    assert out_keys == grid_keys  # 0 left_only / 0 right_only
    assert len(out) == len(out_keys)  # deduped: 12 rows (3 fams x 4 days)
    assert len(out) == 12


def test_o_pit_asof_strictly_before():
    # On D=BD[2] (=== lake day with sigma 0.30) the surface must be the
    # strictly-previous lake day BD[1] (sigma 0.25), not the same day.
    sigmas = {BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35}
    out = _build(sigmas=sigmas)
    si = out[out["contract_id"] == "SiZ6"].copy()
    si["day"] = pd.to_datetime(si["day"])
    atm = si.set_index("day")["o_atm_iv"]
    assert atm[BD[1]] == pytest.approx(0.20, abs=1e-6)
    assert atm[BD[2]] == pytest.approx(0.25, abs=1e-6)  # NOT 0.30 (PIT)
    assert atm[BD[4]] == pytest.approx(0.35, abs=1e-6)  # as-of BD[3] (last < D)


def test_o_nan_not_drop_for_missing_lake_and_no_option_families():
    sigmas = {BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35}
    # BR (options asset, no lake) and MAH6 (MMI, never has options) all-NaN.
    out = _build(sigmas=sigmas)
    for fam, cols in (("BRZ6", O_FEATURES), ("MAH6", O_FEATURES)):
        sub = out[out["contract_id"] == fam]
        assert len(sub) == 4  # not dropped
        assert sub[cols].isna().all().all()
    # Si has finite surface values on the covered days.
    si = out[out["contract_id"] == "SiZ6"]
    assert si["o_atm_iv"].notna().sum() == 4


def test_o_all_nan_before_first_lake_day():
    # grid day before the earliest lake day -> no as-of row -> all-NaN.
    sigmas = {BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35}
    grid = pd.DataFrame({"contract_id": ["SiZ6"],
                         "day": [BD[1] - pd.Timedelta(days=30)],
                         "side": [0]})
    out = _build(sigmas=sigmas, grid=grid)
    assert out["o_atm_iv"].isna().all()
    assert len(out) == 1


def test_o_deterministic_byte_identity():
    sigmas = {BD[0]: 0.20, BD[1]: 0.25, BD[2]: 0.30, BD[3]: 0.35}
    a = _build(sigmas=sigmas)
    b = _build(sigmas=sigmas)
    pd.testing.assert_frame_equal(a, b)
    # column dtype stability for the parquet path
    assert a[O_FEATURES].apply(lambda s: s.dtype == np.dtype("float64")).all()


def test_o_no_crash_on_unmatched_family():
    # contract_id that family_of_secid cannot map -> still one row, all-NaN.
    grid = pd.DataFrame({"contract_id": ["ZZZ9"], "day": [BD[2]], "side": [0]})
    out = _build(sigmas={BD[0]: 0.2, BD[1]: 0.25, BD[2]: 0.3, BD[3]: 0.35},
                 grid=grid)
    assert len(out) == 1
    assert out["contract_id"].tolist() == ["ZZZ9"]
    assert out[O_FEATURES].isna().all().all()
