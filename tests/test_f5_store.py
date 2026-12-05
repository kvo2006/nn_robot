"""Tests for the F5/v1 feature store assembly (PLAN-20261204 step 2 -> 3),
``src/nn_robot/data/f5_store.py``.

Covers: ``F5 = F4 columns + 22 O_* columns`` 1:1 merge on (contract_id, day)
with the side axis preserved, 0-drop / NaN-not-drop, exact O_* spec-order
appending, fail-fast arity guards (right_only/left_only/missing/duplicate O_*
columns), sorted deterministic output.  Synthetic fixtures only, no network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.f5_store import O_FEATURES, assemble_f5


def _frame(days, contracts, sides) -> pd.DataFrame:
    rows = []
    for c in contracts:
        for d in days:
            for s in sides:
                rows.append({"contract_id": c, "day": d, "side": s})
    return pd.DataFrame(rows)


def _f4(n_fake: int = 3) -> pd.DataFrame:
    days = pd.DatetimeIndex(pd.date_range("2025-03-03", periods=4, freq="D"))
    df = _frame(days, ["AFH0", "CRH0"], [0, 1])
    import numpy as _np
    rng = _np.random.default_rng(7)
    df = df.sort_values(["contract_id", "day", "side"]).reset_index(drop=True)
    for i in range(n_fake):
        df[f"f_fake_{i}"] = rng.normal(0.0, 1.0, len(df))
    df["split"] = "train"
    df["y"] = (df.index % 3 == 0).astype(np.int8)
    df["r_multiple"] = np.linspace(1.1, -0.5, len(df))
    df["barrier"] = np.where(df["y"] == 1, "tp", "time")
    df["hazard"] = np.where(df["y"] == 1, 0.5, 0.1)
    return df


def _o_block() -> pd.DataFrame:
    days = pd.DatetimeIndex(pd.date_range("2025-03-03", periods=4, freq="D"))
    df = _frame(days, ["AFH0", "CRH0"], [0])
    df = df.drop(columns=["side"]).drop_duplicates(subset=["contract_id", "day"])
    rng = np.random.default_rng(11)
    for i, c in enumerate(O_FEATURES):
        vals = rng.normal(i * 0.1, 0.05, len(df))
        if i % 3 == 0:
            vals[::2] = np.nan  # inject NaNs to check NaN-not-drop
        df[c] = vals
    return df


def test_assemble_f5_shape_and_order():
    f4 = _f4()
    o = _o_block()
    out = assemble_f5(f4, o)
    assert len(out) == len(f4)  # 0 drop (side axis preserved)
    assert list(out["contract_id"].astype(str).head(4)) == ["AFH0"] * 4
    # 4 days x 2 sides per contract => first two rows are day 2025-03-03.
    assert (pd.to_datetime(out["day"]).dt.strftime("%Y-%m-%d").head(2)
            == "2025-03-03").all()
    assert list(out["side"].astype(int).head(4)) == [0, 1, 0, 1]
    # columns = F4 stored order + O_* spec order
    expected = list(f4.columns) + O_FEATURES
    assert list(out.columns) == expected
    assert [c for c in out.columns if str(c).startswith("o_")] == O_FEATURES
    # sorted by (contract_id, day, side)
    key = list(zip(out["contract_id"], pd.to_datetime(out["day"]), out["side"]))
    assert key == sorted(key, key=lambda t: (str(t[0]), str(t[1]), int(t[2])))


def test_assemble_f5_nan_not_drop():
    f4 = _f4()
    o = _o_block()
    out = assemble_f5(f4, o)
    o_col = O_FEATURES[0]
    assert out[o_col].isna().sum() > 0  # injected NaNs survived the merge
    # every F4 row has exactly one O_* value per (contract_id, day) (not dropped)
    assert len(out) == len(f4)


def test_assemble_f5_arity_fail_fast():
    f4 = _f4()
    o = _o_block()
    # missing a grid key -> right_only (F4 keys not covered by O_*)
    bad = o[~((o["contract_id"] == "CRH0") & (o["day"] == pd.Timestamp("2025-03-05")))]
    with pytest.raises(ValueError):
        assemble_f5(f4, bad)
    # extra block key -> left_only
    extra = pd.concat([o, pd.DataFrame({
        "contract_id": ["BADH9"],
        "day": [pd.Timestamp("2025-03-09")],
        **{c: [0.5] for c in O_FEATURES}})],
        ignore_index=True)
    with pytest.raises(ValueError):
        assemble_f5(f4, extra)
    # wrong O_* feature-list length
    with pytest.raises(ValueError):
        assemble_f5(f4, o, o_features=O_FEATURES[:21])
    # duplicate O_* feature-list entry
    with pytest.raises(ValueError):
        assemble_f5(f4, o, o_features=O_FEATURES + [O_FEATURES[0]])
    # block missing an O_* column
    missing_col = o.drop(columns=[O_FEATURES[5]])
    with pytest.raises(ValueError):
        assemble_f5(f4, missing_col)


def test_assemble_f5_deterministic():
    a = assemble_f5(_f4(), _o_block())
    b = assemble_f5(_f4(), _o_block())
    pd.testing.assert_frame_equal(a, b)


def test_o_features_contract():
    assert len(O_FEATURES) == 22
    assert len(set(O_FEATURES)) == 22
    assert all(str(c).startswith("o_") for c in O_FEATURES)
