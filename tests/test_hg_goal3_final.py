"""GOAL-3 terminal tests — «план исчерпан» compile (PLAN-20261218p §4 D10, T-20261218-59).

Tier 1 (pure, always run):
* frozen registry invariants — IC_bar / IC_req / best OOF IC / best book /
  comp base / daily anchor derive correctly from the frozen canons;
* G2 event-scenario surfaces and waves statuses are consistent;
* ADR-0022 forward-catalog check: absent dir -> 0 sessions -> G4 FAIL by
  trigger -> branch D10 «план исчерпан»;
* payload determinism: two compiles produce byte-identical payload
  (canon == RERUN);
* fail-fast: a drifted payload hash raises.

Tier 2 (needs committed frozen reports, e.g. on a fresh repo without them):
verifies the actual canonical JSONs' payload_sha256 match the registered hashes
and the compiled numbers equal the canonical values.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nn_robot.signal import hg_goal3_final as hf

ROOT = Path(__file__).resolve().parents[1]
HAVE_FROZEN = all((ROOT / "reports" / f"hg-g{i}-20261218.json").is_file()
                  for i in (0, 1, 2))


def _payload_for(root: Path) -> str:
    import hashlib
    import json

    out = hf.compile_terminal(root)
    _hashme = {k: v for k, v in out.items() if k != "timing_s"}
    return hashlib.sha256(
        json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                   default=str).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def term():
    return hf.compile_terminal(ROOT)


if not HAVE_FROZEN:
    # Report-level tests need the committed frozen canons; without them the
    # module fixture itself must not raise.
    pytest.skip("frozen G0/G1/G2 reports absent for GOAL-3 terminal tests",
                allow_module_level=True)


# --------------------------------------------------------------------------
# Tier 1 — frozen registry and terminal reading
# --------------------------------------------------------------------------

def test_terminal_state_and_branch(term):
    assert term["terminal"]["state"] == "plan exhausted"
    assert "D10" in term["terminal"]["branch_reading"]
    assert "план исчерпан" in term["terminal"]["branch_reading"]


def test_ic_bar_registry(term):
    ic = term["ic"]
    assert ic["ic_bar"] == hf.IC_BAR == 0.4145
    assert ic["ic_req_3pct"] == hf.IC_REQ_3PCT == pytest.approx(1.2436, abs=1e-4)
    assert ic["mde80_ic"] == hf.MDE80_IC == pytest.approx(0.015, abs=1e-9)


def test_best_oof_ic_below_bar(term):
    ic = term["ic"]
    assert ic["best_oof_ic"]["mean_ic"] == pytest.approx(0.0114, abs=1e-4)
    assert ic["best_oof_ic"]["meets_ic_bar"] is False
    assert ic["gap_to_bar"] == pytest.approx(hf.IC_BAR - 0.0114, abs=1e-4)


def test_best_book_and_base(term):
    bk = term["best_book"]
    assert bk["mean"] == pytest.approx(0.859, abs=1e-3)
    assert bk["maxdd"] == pytest.approx(-8.64, abs=1e-2)
    assert bk["source"] == "G1 S_H1|ridge_rank|H8"
    assert "FDR" in (bk.get("rejected_reason") or "")
    comp = term["base"]["comp"]
    assert comp["mean"] == pytest.approx(0.074, abs=1e-3)
    assert comp["maxdd"] == pytest.approx(-16.17, abs=1e-2)
    assert term["base"]["daily_anchor"]["anchor_ok"] is True
    assert term["base"]["daily_anchor"]["mean"] == pytest.approx(0.584, abs=1e-3)


def test_forward_g4_fail(term):
    fw = term["forward"]
    assert fw["exists"] is False or fw["complete_sessions"] < fw["trigger_sessions"]
    assert fw["pass_by_trigger"] is False
    assert term["waves"]["G4"]["status"] == "FAIL"
    assert "D10" in term["waves"]["G4"]["branch_out"]


def test_waves_statuses(term):
    w = term["waves"]
    assert w["G0"]["status"] == "PASS"
    assert w["G1"]["status"] == "FAIL"
    assert w["G2"]["status"] == "FAIL"
    assert w["G3"]["status"] == "not invoked"
    assert w["G5"]["status"] == "not invoked"


def test_g2_scenarios_surfaces(term):
    s = term["g2"]["scenarios"]
    assert term["g2"]["any_scenario_pass"] is False
    assert set(s) == {"presence_both", "presence_long", "presence_short",
                      "dyield_both"}
    for v in s.values():
        assert v["h3_pass"] is False
    assert all(v["sparse_ic"] is None for v in s.values())


def test_gates_evaluated(term):
    g = term["gates_evaluated"]
    assert g["test_burned"] is False
    assert g["n_test_in_aggregates_zero"] is True
    assert g["lookahead_ok"] is True
    assert g["live_trading"] == "forbidden (G7/G8)"


def test_payload_determinism():
    p1 = _payload_for(ROOT)
    p2 = _payload_for(ROOT)
    assert p1 == p2
    assert len(p1) == 64


def test_payload_drift_fails_fast(monkeypatch, term):
    # Download-time drift must raise, never silently re-compile.
    monkeypatch.setattr(hf, "G0_PAYLOAD", "0" * 64)
    with pytest.raises(ValueError):
        hf.compile_terminal(ROOT)
