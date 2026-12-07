"""W3 - composite conditional-geometry fold (scripts/geom_fold.py, TRIALS T-20261206-10).

Behavioral tests: (1) pure composite math, (2) tables, (3) FAIL-by-construction verdict,
(4) CLI determinism x2 on hermetic fixtures (no real data, no network).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.geom_fold import (
    B_NET,
    BASE_POOLED,
    DD_P5_SLOTS,
    N_MAX_SLOTS,
    P_STAR_N,
    T_SAW,
    U_COIN,
    coin_requirement_table,
    composite_matrix,
    composite_p,
    ev_from_p,
    lift_from_p,
    main,
    n_max_for_slots,
    n_min_from_ev,
    p_star,
    quarter_pct,
    required_slots,
    slots_capacity_table,
    t_prime_required,
    verdict,
)

# --- verified anchors (pre-registered numbers) ------------------------------
EXPECT = {
    "p": 0.42105263157894735,
    "ev": 0.08170245263470832,
    "lift": 1.1383221437023188,
    "n_min": 91.79650987385288,
    "p_star": {10: 0.6812, 20: 0.5352, 22: 0.5219, 29: 0.4899, 30: 0.4866},
    "n_max_slots": {3: 10.9, 4: 14.5, 6: 21.7, 8: 29.0},
    "dd_p5": {3: -1.4837, 4: -1.5233, 6: -1.5751, 8: -1.4740},
}


@pytest.mark.parametrize("n,want", EXPECT["p_star"].items())
def test_p_star(n: int, want: float) -> None:
    assert p_star(n) == pytest.approx(want, abs=5e-4)


def test_composite_p_and_ev() -> None:
    p = composite_p(T_SAW, U_COIN)
    assert p == pytest.approx(EXPECT["p"], abs=1e-12)
    assert ev_from_p(p) == pytest.approx(EXPECT["ev"], abs=1e-12)


def test_lift_from_p() -> None:
    assert lift_from_p(composite_p(T_SAW, U_COIN)) == pytest.approx(EXPECT["lift"], abs=1e-9)


def test_n_min() -> None:
    assert n_min_from_ev(EXPECT["ev"]) == pytest.approx(EXPECT["n_min"], abs=1e-6)
    assert n_min_from_ev(0.0) == float("inf")
    assert n_min_from_ev(-0.1) == float("inf")


def test_quarter_pct() -> None:
    # %/кв @ N=29 для композита: 100·0.4%·3·29·EV = 2.84 п.п.
    q29 = quarter_pct(EXPECT["ev"], 29.0)
    q20 = quarter_pct(EXPECT["ev"], 20.0)
    assert q29 == pytest.approx(0.4 * 3 * 29 * EXPECT["ev"], abs=1e-9)
    assert q29 == pytest.approx(2.8432, abs=1e-3)
    assert q29 > 0  # composite EV positive
    assert q20 == pytest.approx(0.4 * 3 * 20 * EXPECT["ev"], abs=1e-9)


@pytest.mark.parametrize("slots,want", EXPECT["n_max_slots"].items())
def test_n_max_for_slots(slots: int, want: float) -> None:
    assert round(n_max_for_slots(slots), 1) == want


def test_required_slots() -> None:
    assert required_slots(10.0) == (3, pytest.approx(10.8676, abs=1e-3))
    assert required_slots(20.0) == (6, pytest.approx(21.7353, abs=1e-3))
    # N=22 > 6-slot capacity (21.7) -> needs 8 slots
    assert required_slots(22.0) == (8, pytest.approx(28.9804, abs=1e-3))
    assert required_slots(29.0) == (8, pytest.approx(28.9804, abs=1e-3))
    s, nm = required_slots(29.001)
    assert s == 8 and nm == pytest.approx(28.9804, abs=1e-3)


def test_t_prime_required_at_coin() -> None:
    r29 = t_prime_required(p_star(29), 0.50)
    r20 = t_prime_required(p_star(20), 0.50)
    assert r29 == pytest.approx(EXPECT["p_star"][29] / 0.5, abs=1e-4)
    assert r20 > 1.0  # infeasible at N=20 even at perfect T'


def test_coin_requirement_table() -> None:
    rows = coin_requirement_table()
    by_n = {r["N"]: r for r in rows}
    assert set(by_n) == set(P_STAR_N)
    assert by_n[29]["feasible"] is True
    assert by_n[30]["feasible"] is True
    assert by_n[20]["feasible"] is False
    assert by_n[10]["feasible"] is False


def test_composite_matrix_geometry() -> None:
    tps = [0.7398, 0.8421, 1.00]
    ups = [0.50, 0.60, 1.00]
    rows = composite_matrix(tps, ups)
    assert len(rows) == len(tps) * len(ups)
    worst = rows[0]
    assert worst["T_prime"] == 0.7398 and worst["U_prime"] == 0.50
    assert worst["EV_R"] == pytest.approx(ev_from_p(0.7398 * 0.50), abs=1e-3)
    for r in rows:
        assert r["EV_R"] == pytest.approx(r["precision"] * (1 + B_NET) - 1, abs=2e-4)
        assert r["L"] == pytest.approx(r["precision"] / BASE_POOLED, abs=2e-4)


def test_slots_capacity_table() -> None:
    rows = slots_capacity_table()
    by_s = {r["slots"]: r for r in rows}
    assert list(by_s) == [3, 4, 6, 8]
    for s, r in by_s.items():
        assert r["N_max"] == pytest.approx(N_MAX_SLOTS[s], abs=0.05)
        assert r["dd_p5_pct"] == pytest.approx(DD_P5_SLOTS[s], abs=1e-4)
        assert r["dd_pass_ge_minus3"] is True  # all slots DD-safe (W0)
        assert r["p_star_at_Nmax"] == pytest.approx(p_star(r["N_max"]), abs=1e-4)


def test_verdict_fail_by_construction() -> None:
    p = composite_p(T_SAW, U_COIN)
    ev = ev_from_p(p)
    nm = n_min_from_ev(ev)
    v = verdict(p, ev, nm)
    assert v["result"] == "FAIL by construction"
    assert v["p_below_pstar_all_N"] is True
    assert v["N_min_gt_Nmax_8slots"] is True
    assert all(m > 0 for m in v["margin_pstar_minus_p"].values())
    assert v["N_min"] == pytest.approx(EXPECT["n_min"], abs=1e-2)
    assert v["N_max_8slots"] == pytest.approx(N_MAX_SLOTS[8], abs=1e-6)


def test_verdict_hypothetical_pass_exists() -> None:
    """An unattainable oracle (T'=1.0, U'=1.0) does NOT trigger FAIL - formula is honest."""
    p = composite_p(1.0, 1.0)
    ev = ev_from_p(p)
    nm = n_min_from_ev(ev)
    v = verdict(p, ev, nm)
    assert v["p_below_pstar_all_N"] is False
    assert v["N_min_gt_Nmax_8slots"] is False


# ---------------------------------------------------------------------------
# CLI: hermetic determinism x2 on temp econ/ledger
# ---------------------------------------------------------------------------


def _fake_econ(tmp: Path) -> Path:
    cells = []
    for i in range(576):
        cells.append({
            "k_sl": 1.0, "k_tp": 1.65, "h": 30,
            "gate_ok": i < 278,
            "returns_quarter_pct": -0.1,
            "ev_at_measured_p": None,
            "base_cost_ok": 0.3679361179361179,
            "b_net": 1.569043325007432,
        })
    cells[0]["ev_at_measured_p"] = 0.0370   # max-EV cell
    cells[1]["ev_at_measured_p"] = 0.0336
    ctrl = {"rows": [{
        "k_sl": 1.0, "k_tp": 1.65, "h": 30,
        "base_cost_ok": 0.3679361179361179,
        "b_net": 1.569043325007432,
        "ev_at_measured_p": -0.05475617218706896,
    }]}
    path = tmp / "econ.json"
    path.write_text(json.dumps({"cells": cells, "control_cell_train_val": ctrl}),
                    encoding="utf-8")
    return path


def _fake_ledger(tmp: Path) -> Path:
    path = tmp / "ledger.json"
    path.write_text(json.dumps([
        {"wave": "W4", "channel": "multigeom-576", "d_lift": 0.0},
    ]), encoding="utf-8")
    return path


def run_cli(tmp: Path, run_id: str) -> Path:
    rc = main(["--econ", str(_fake_econ(tmp)), "--ledger", str(_fake_ledger(tmp)),
               "--out", str(tmp / "out"), "--run-id", run_id])
    assert rc == 0
    jp = tmp / "out" / f"geom-fold-{run_id}.json"
    assert jp.is_file()
    return jp


def test_cli_determinism_bytest_repro(tmp_path: Path) -> None:
    j1 = run_cli(tmp_path, "W3FOLD-1")
    j2 = run_cli(tmp_path, "W3FOLD-2")
    p1 = json.loads(j1.read_text(encoding="utf-8"))
    p2 = json.loads(j2.read_text(encoding="utf-8"))
    assert p1 == p2
    assert j1.read_bytes() == j2.read_bytes()


def test_cli_verdict_payload(tmp_path: Path) -> None:
    jp = run_cli(tmp_path, "W3FOLD-V")
    p = json.loads(jp.read_text(encoding="utf-8"))
    assert p["verdict"]["result"] == "FAIL by construction"
    assert p["verdict"]["p_below_pstar_all_N"] is True
    assert p["verdict"]["N_min_gt_Nmax_8slots"] is True
    assert p["composite"]["precision"] == pytest.approx(EXPECT["p"], abs=1e-4)
    assert p["composite"]["EV_R"] == pytest.approx(EXPECT["ev"], abs=1e-4)
    assert p["composite"]["N_min"] == pytest.approx(EXPECT["n_min"], abs=0.1)
    assert p["paths"]["converged"] is True
    assert p["paths"]["P1_pos_quarter"] == 0
    assert p["paths"]["P2_dlift"] == 0.0
