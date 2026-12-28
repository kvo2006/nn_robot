"""SURGE-3 S8 (T-20261227-103) — «путь (path)»: QV-метка (билд), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): сборка QV-метки из вложенных
кумулятивных таргетов (seg_1=r1, seg_2=r4-r1, seg_3=r8-r4; QV=sum seg²), NaN где
любая из r1/r4/r8 не конечна, PIT (метка = форвардное окно), 70 фич
= base62+cal8, verbatim-сверка build_folds с r1, ранк/метрики на синтетике,
n_test==0.

Heavy (NNR_HEAVY=1, skip по assets): канон==RERUN payload байт-идентичен,
вердикт по пре-рег планке RankIC_OOF>=0.15 и числа OOF/val из отчёта.
"""
from __future__ import annotations

import json
import os as _os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_r1_20261226 as r1  # noqa: E402
import surge_s8_path_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s8-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s8-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s8-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S8: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S8 heavy: нужны reports/surge-s8-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


def _load():
    return M._load()


def _label_from_panel():
    idx, Y, *_ = _load()
    tn = json.load(open(M.DS / "target_names.json", encoding="utf-8"))
    ti = {k: i for i, k in enumerate(tn)}
    return idx, M.build_path_label(Y, ti)


# ---------------------------------------------------------------------------
# лёгкие: метка / фичи / фолды / детерминизм
# ---------------------------------------------------------------------------

def test_feature_count_70_base_plus_cal():
    with open(M.DS / "feature_names.json", encoding="utf-8") as fh:
        fn = json.load(fh)
    with open(M.DS / "group.json", encoding="utf-8") as fh:
        grp = json.load(fh)
    cols = M.feature_columns_70(fn, grp)
    assert len(cols) == 70
    assert all(grp[c] in ("base", "cal") for c in cols)


def test_label_construction_synthetic_segments():
    # синтетика: верифицируем формулу КАК ДОКУМЕНТИРОВАНО (ADR-0065)
    r1 = np.array([0.01, 0.0, -0.02])
    r4 = np.array([0.03, -0.01, 0.01])
    r8 = np.array([0.05, 0.02, 0.04])
    Y = np.zeros((3, 12), dtype="float32")
    tn = ["ret_net_h1", "ret_net_h4", "ret_net_h8"]
    ti = {k: i for i, k in enumerate(tn)}
    Y[:, ti["ret_net_h1"]] = r1
    Y[:, ti["ret_net_h4"]] = r4
    Y[:, ti["ret_net_h8"]] = r8
    L = M.build_path_label(Y, ti)
    np.testing.assert_allclose(L["seg1"], r1)
    np.testing.assert_allclose(L["seg2"], r4 - r1)
    np.testing.assert_allclose(L["seg3"], r8 - r4)
    exp = (r1 ** 2 + (r4 - r1) ** 2 + (r8 - r4) ** 2).astype("float64")
    np.testing.assert_allclose(L["qv"], exp, rtol=1e-6, atol=1e-12)
    assert np.array_equal(L["fin"], np.array([True, True, True]))
    np.testing.assert_allclose(L["y"], exp, rtol=1e-6, atol=1e-12)  # float32-хранение
    # NaN-обработка: если хоть одна из r1/r4/r8 не конечна -> метка NaN
    Y2 = Y.copy()
    Y2[1, ti["ret_net_h1"]] = np.nan
    L2 = M.build_path_label(Y2, ti)
    assert not L2["fin"][1]
    assert np.isnan(L2["y"][1])
    assert L2["fin"][0] and L2["fin"][2]


def test_label_real_panel_coverage_and_continuous():
    idx, L = _label_from_panel()
    is_train = (idx["split"] == "train").to_numpy()
    fin = L["fin"]
    assert int(fin.sum()) == pytest.approx(1_196_561, abs=2500)
    assert int((fin & is_train).sum()) == pytest.approx(926_752, abs=2000)
    assert int((fin & ~is_train).sum()) == pytest.approx(269_809, abs=1000)
    # непрерывная вещественная, неотрицательная (НЕ бинарная)
    yv = L["y"][fin]
    assert np.any((yv > 0) & (yv < 1))          # есть не-бинарные значения
    assert np.all(yv >= 0.0)
    assert np.all(np.isfinite(yv))
    # PIT: метка построена из форвардных таргетов окна [slot, slot+8ч]
    # (точечное соответствие seg-арифметике на реальной панели)
    r1, r4, r8 = L["r1"][fin], L["r4"][fin], L["r8"][fin]
    np.testing.assert_allclose(L["qv"][fin], r1 ** 2 + (r4 - r1) ** 2 + (r8 - r4) ** 2,
                               rtol=0, atol=1e-14)


def test_label_deterministic():
    L1 = _label_from_panel()[1]
    L2 = _label_from_panel()[1]
    for k in ("seg1", "seg2", "seg3", "qv", "y"):
        assert np.array_equal(L1[k], L2[k], equal_nan=True), k
    assert np.array_equal(L1["fin"], L2["fin"])


def test_build_folds_verbatim_r1():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    hour = idx["hour"].to_numpy(dtype="int64")
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    g = idx.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(M.N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(M.N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    panel = SimpleNamespace(n=M.N_SLOTS, m=M.N_NAMES,
                            slot_day=[pd.Timestamp(d) for d in day_ps],
                            hidx=[pd.Timestamp(h) for h in hidx_ps])
    folds_ref, td_ref, c_ref = r1.build_folds(panel)
    folds, td, c = M.s1.build_folds(day_ps, hidx_ps)
    assert c == [int(x) for x in c_ref]
    assert len(folds) == M.N_FOLDS
    for a, b in zip(folds, folds_ref):
        assert a["f"] == b["f"]
        assert np.array_equal(a["trainmask"], b["trainmask"]), a["f"]
        assert np.array_equal(a["evalmask"], b["evalmask"]), a["f"]
    assert int(folds[0]["trainmask"].sum()) == 0   # fold 0 — warm-up


def test_r2_rankic_synthetic_anchor():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pr = np.array([1.1, 1.9, 3.2, 3.8, 5.1, 5.9])
    r2v, n = M.r2_score(y, pr)
    assert n == 6
    assert r2v == pytest.approx(0.9931, abs=0.003)
    icv, _ = M.rankic(y, pr)
    assert icv == pytest.approx(1.0, abs=1e-9)
    assert M.rankic(y, y)[0] == 1.0
    assert M.rankic(y, -y)[0] == pytest.approx(-1.0, abs=1e-9)


def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert day.max() <= np.datetime64(_VAL_END)
    assert idx["split"].isin(["train", "val"]).all()


# ---------------------------------------------------------------------------
# heavy: канон == RERUN и вердикт
# ---------------------------------------------------------------------------

@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_canon_rerun_payload_byte_identical():
    pa, pb = Path(_CA_A).read_bytes(), Path(_CA_B).read_bytes()
    assert pa == pb, "канон == RERUN: payload-файлы должны быть байт-идентичны"
    ja, jb = json.loads(pa), json.loads(pb)
    assert ja == jb
    assert "generated_utc" not in ja and "elapsed_s" not in ja
    assert ja["step"] == "S8" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s8_metrics_and_verdict():
    ja = json.loads(Path(_CA_A).read_text(encoding="utf-8"))
    o, v, b = ja["oof"], ja["val"], ja["bar"]
    # гейт-числа стабильны в разумных пределах (детерминизм -> точные равенства в payload)
    assert o["n"] > 500_000
    assert o["rankic"] >= 0.15                # пороg: RankIC_OOF >= 0.15 (пре-рег планка)
    assert o["r2"] >= 0.0                     # модель > const-базлайна (R² база = 0)
    assert len(v["by_year"]) >= 2             # val годы 2024/2025
    assert all(v["by_year"][yy]["rankic"] > 0 for yy in v["by_year"])
    assert b["verdict"] == "РЕШАЕТСЯ"
    assert b["ok"] == b["rankic_oof_ok"] and b["rankic_oof_ok"]
