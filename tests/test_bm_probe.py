"""Тесты волны B0 (T-20261221-73): канон-отчёт `reports/bm-b0-20261221.json`.

Проверяет (CPU, без сети/GPU — только чтение отчёта и чистая математика):
payload-детерминизм (канон==RERUN), guard VAL_END / n_test=0, якоря OOF из STATE
(nw 6.96/6.11/8.23/10.12…, EVg 30.0/41.4/17.4/26.8, оракул 178.4/315.6),
масштабно-инвариантный `nw_free = judge.trades_per_month / k`, мост
`need = 3.0/nw×100 + 14.5` (BM-P2 «без пола»), разрыв gap(sc) по BM-P2
(−26.9/−19.1), placebo n≥100 + FDR (BH α=0.2), тариф E11 (10 бп RT).
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from nn_robot.data.hg_hourly import VAL_END

ROOT = pathlib.Path(__file__).resolve().parents[1]
REP_J = ROOT / "reports" / "bm-b0-20261221.json"
REP_MD = ROOT / "reports" / "bm-b0-20261221.md"
CANON = "bm-b0-20261221"
K = 5
COST_RT_BP = 14.5
TARIFF_RT_BP = 10.0
GOAL = 3.0


@pytest.fixture(scope="module")
def rep():
    return json.loads(REP_J.read_text(encoding="utf-8"))


def _full_rows(rep):
    wp = rep["working_point"]
    return {k: wp[k] for k in
            ("full_oof_base", "full_oof_wp", "full_oof_valfav", "full_oof_n3")}


# --------------------------------------------------------------------------- #
# структурные инварианты
# --------------------------------------------------------------------------- #

def test_canon_files_and_marker():
    assert REP_J.exists() and REP_MD.exists()
    rep = json.loads(REP_J.read_text(encoding="utf-8"))
    assert rep["canon"] == CANON
    assert rep["dataset"] == "df-h1-20261220"
    assert len(rep["payload_sha256"]) == 64


def test_payload_deterministic_sha(rep):
    """payload SHA == пересчёт по json минус generated_utc/elapsed_s/payload_sha256."""
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    recomputed = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()
    assert recomputed == rep["payload_sha256"]


def test_val_end_guard_no_test_read(rep):
    """`test` (>=2025-04-24) не читался: max_day <= VAL_END и ни одной сделки из test."""
    assert rep["invariants"]["n_test_in_aggregates"] == 0
    assert rep["invariants"]["max_day"] <= str(VAL_END)
    test_rows = 0
    for name, rows in rep["grid"]["rows"].items():
        for r in rows:
            assert r["audit_lookahead"] is True, f"{name} {r['geo']}: lookahead"
            if r["n_test_in_aggregates"]:
                test_rows += 1
    assert test_rows == 0


def test_nw_scale_invariance(rep):
    """`nw_free = judge.trades_per_month / k` (P0/план-якорь) на full-OOF строках."""
    for key, r in _full_rows(rep).items():
        # допуск на двойное округление (tpm→2dp, nw→2dp): < 0.011
        assert abs(r["nw_free"] - r["trades_per_month"] / K) < 0.011, key
        assert r["trades_per_month"] > 0
        assert r["nw_free"] > 0


# --------------------------------------------------------------------------- #
# числа-якоря (STATE §0 / BM-P2, канон==RERUN ×2)
# --------------------------------------------------------------------------- #

def test_plan_anchors_oof(rep):
    wp = rep["working_point"]
    n1 = {r["geo"]: r for r in rep["grid"]["rows"]["n1"]}
    tp2 = n1["H24/c48/SL2/TP2"]
    tp4 = n1["H24/c48/SL2/TP4"]
    assert tp2["ev_gross_bp"] == 30.0 and abs(tp2["nw_free"] - 6.96) < 0.01
    assert tp4["ev_gross_bp"] == 41.4 and abs(tp4["nw_free"] - 6.11) < 0.01
    assert abs(tp4["mean_pct"] - 1.645) < 0.001
    assert tp4["p5_pct"] == -4.77 and tp4["worst_pct"] == -7.8
    valfav = wp["full_oof_valfav"]
    assert valfav["geo"] == "H24/c48/SL2/TP4"
    assert valfav["ev_gross_bp"] == 41.4 and abs(valfav["nw_free"] - 6.11) < 0.01


def test_base_row_required(rep):
    """База H8/c16/SL2/TP2 (обязательная строка) присутствует; N3-челленджер."""
    rows = {r["geo"]: r for r in rep["grid"]["rows"]["n1"]}
    base = rep["working_point"]["full_oof_base"]
    assert base["geo"] == "H8/c16/SL2/TP2"
    assert base["ev_gross_bp"] == 17.4 and abs(base["nw_free"] - 10.12) < 0.02
    assert "H8/c16/SL2/TP2" in rows and "H16/c32/SL2/TP2" in rows
    n3 = rep["working_point"]["full_oof_n3"]
    assert n3["geo"] == "H16/c32/SL2/TP2"
    assert n3["ev_gross_bp"] == 26.8 and abs(n3["nw_free"] - 8.23) < 0.02


def test_oracle_ceiling(rep):
    o = {r["geo"]: r for r in rep["grid"]["rows"]["oracle_rank8"]}
    assert o["H8/c16/SL2/TP2"]["ev_gross_bp"] == 178.4
    assert o["H24/c48/SL2/TP4"]["ev_gross_bp"] == 315.6
    assert abs(o["H8/c16/SL2/TP2"]["nw_free"] - 8.37) < 0.02


# --------------------------------------------------------------------------- #
# мост и самосогласованный требуемый EV (BM-P2)
# --------------------------------------------------------------------------- #

def test_need_bridge_formula(rep):
    """`need = 3.0/nw×100 + 14.5` (BM-P2 «без пола»)."""
    for key, r in _full_rows(rep).items():
        if r["nw_free"]:
            expect = round(GOAL / r["nw_free"] * 100.0 + COST_RT_BP, 1)
            # допуск на округление nw до 2dp: <= 0.11
            assert abs(r["need_ev_gross_bp"] - expect) <= 0.11, key


def test_gap_sc_anchors(rep):
    """Разрыв к самосогласованному нужному (BM-P2): −26.9 / −19.1."""
    wp = rep["working_point"]
    assert wp["full_oof_wp"]["geo"] == "H24/c48/SL2/TP2"
    assert wp["full_oof_wp"]["gap_sc_ev_bp"] == -26.9
    assert wp["full_oof_valfav"]["gap_sc_ev_bp"] == -19.1
    assert wp["full_oof_base"]["need_evg_sc_bp"] == 42.8


# --------------------------------------------------------------------------- #
# placebo + FDR, тариф E11
# --------------------------------------------------------------------------- #

def test_placebo_n100_fdr(rep):
    pb = rep["placebo"]
    assert pb["n_perms"] >= 100 and pb["seed"] == 20261221
    for label in ("n1 H24/c48/SL2/TP2", "n1 H24/c48/SL2/TP4", "b1 H24/c48/SL2/TP4"):
        assert label in pb["points"]
        pt = pb["points"][label]
        assert pt["n_perms"] == pb["n_perms"]
        assert len(pt["perm_ev_bp"]) == pb["n_perms"]
        assert pt["p_value"] < 0.05
    f = pb["fdr"]
    assert f["alpha"] == 0.2 and f["n_rejected"] == 3
    assert f["significant"] == [True, True, True]


def test_tariff_e11(rep):
    t = rep["tariff"]
    assert t["rt_bp"] == TARIFF_RT_BP
    assert t["canon_rt_bp"] == COST_RT_BP
    assert t["delta_ev_net_bp"] == pytest.approx(COST_RT_BP - TARIFF_RT_BP)
    for key, r in _full_rows(rep).items():
        assert r["ev_net14_bp"] == round(r["ev_gross_bp"] - COST_RT_BP, 1)
        assert r["ev_net10_bp"] == round(r["ev_gross_bp"] - TARIFF_RT_BP, 1)


def test_nested_train_selection_struct(rep):
    n = rep["nested"]["scores"]["n1"]
    fam = ("H24/c48/SL2/TP2", "H24/c48/SL2/TP3", "H24/c48/SL2/TP4")
    assert n["train_selected_geo"] in fam
    assert n["val_selected_geo"] in fam
    assert isinstance(n["coincides"], bool)
    for g in fam:
        assert n["rows"][g]["train"]["trades_in_window"] >= 100
        assert n["rows"][g]["val"]["trades_in_window"] >= 0
