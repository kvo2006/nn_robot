"""Tests for the label-geometry acceptance contract (W0.4).

The single source of truth is ``configs/label_geometry_acceptance.yaml``:
the active profile ``adr0020`` (values exactly as ADR-0020 §2) and the
``legacy_script`` profile (the pre-W0.4 inline rule from
``scripts/recheck_geometry.py:305-310``, kept for reproduction). The pure
``labels_v2.acceptance(point, profile)`` evaluates only the admissibility flag
and the failed criteria; it never recomputes the metrics numbers. Switching the
profile changes only ``eligible``/``failed``.

No network / no data lake: the known-answer metrics are the committed frozen
``reports/recheck-geometry-RECHECK-FINAL.json`` values for the chosen point
``1.0/1.65/H30`` and the ``1.5/1.55/H30`` point (b_net 1.4997, throughput 6.39).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from nn_robot.data.labels_v2 import (
    DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML,
    acceptance,
    load_label_geometry_acceptance,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"

# Metrics of the chosen ADR-0020 point 1.0/1.65/H30 (committed RECHECK-FINAL.json).
POINT_CHOSEN = {
    "k_sl": 1.0, "ratio": 1.65, "k_tp": 1.65, "h": 30,
    "base_cost_ok": 0.379147, "b_net": 1.584888, "c_R_median": 0.065112,
    "cost_ok_share": 0.671714, "timeout_share": 0.013178,
    "avg_holding_days": 5.782, "throughput_cap_per_month": 10.9,
    "year_base_min": 0.3, "year_base_max": 0.446287,
}
# 1.5/1.55/H30: b_net 1.4997 (fails adr0020), throughput 6.39 (fails both).
POINT_B = {
    "k_sl": 1.5, "ratio": 1.55, "k_tp": 2.325, "h": 30,
    "base_cost_ok": 0.415792, "b_net": 1.499705, "c_R_median": 0.050295,
    "cost_ok_share": 0.887957, "timeout_share": 0.057363,
    "avg_holding_days": 9.856, "throughput_cap_per_month": 6.39,
    "year_base_min": 0.316305, "year_base_max": 0.504443,
}


def _criteria(profile: str) -> dict:
    cfg = load_label_geometry_acceptance()
    return {c["name"]: c for c in cfg["profiles"][profile]["criteria"]}


# --- the rule is read from the YAML -------------------------------------------


def test_active_profile_is_adr0020() -> None:
    cfg = load_label_geometry_acceptance()
    assert cfg["active_profile"] == "adr0020"
    assert set(cfg["profiles"]) == {"adr0020", "legacy_script"}


def test_adr0020_thresholds_match_adr0020_values() -> None:
    """Values exactly as ADR-0020 §2 -- taken from the YAML, not from code."""
    c = _criteria("adr0020")
    assert (c["base"]["op"], c["base"]["low"], c["base"]["high"]) == \
        ("range", 0.33, 0.50)
    assert c["b_net"]["value"] == 1.50
    assert c["c_R"]["value"] == 0.07
    assert c["cost_ok"]["value"] == 0.65
    assert c["timeout"]["value"] == 0.10
    assert c["hold"]["value"] == 6.5
    assert c["throughput"]["value"] == 8.0
    assert c["year_base"]["value"] == 0.28
    # no spread limit under adr0020 (ADR-0020 §2 has none)
    assert "year_spread" not in c


def test_legacy_thresholds_match_pre_w04_inline_rule() -> None:
    """Current values of the removed inline eligible block, for reproduction."""
    c = _criteria("legacy_script")
    assert (c["base"]["op"], c["base"]["low"], c["base"]["high"]) == \
        ("range", 0.33, 0.50)
    assert c["b_net"]["value"] == 1.45
    assert c["c_R"]["value"] == 0.07
    assert c["cost_ok"]["value"] == 0.70
    assert c["timeout"]["value"] == 0.15
    assert c["hold"]["value"] == 8.0
    assert c["throughput"]["value"] == 8.0
    assert c["year_spread"]["op"] == "spread"
    assert c["year_spread"]["value"] == 0.10
    assert "year_base" not in c


# --- known answers (fixed metrics records) -------------------------------------


def test_chosen_point_admissible_under_adr0020() -> None:
    assert acceptance(POINT_CHOSEN, "adr0020") == {
        "eligible": True, "failed": [], "profile": "adr0020",
    }


def test_chosen_point_inadmissible_under_legacy_only_flag_changes() -> None:
    a0 = acceptance(POINT_CHOSEN, "adr0020")
    leg = acceptance(POINT_CHOSEN, "legacy_script")
    assert a0["eligible"] is True
    assert leg["eligible"] is False
    assert leg["failed"] == ["cost_ok", "year_spread"]
    # Switching the profile changed only eligible/failed/profile -- the metrics
    # record is untouched by acceptance (pure function).
    assert POINT_CHOSEN["b_net"] == 1.584888
    assert POINT_CHOSEN["cost_ok_share"] == 0.671714


def test_b_point_inadmissible_under_both_by_b_net_and_throughput() -> None:
    """1.5/1.55/H30: b_net 1.4997 (<1.50) fails adr0020; throughput 6.39
    (<8.0) fails both; hold 9.856 fails both."""
    a0 = acceptance(POINT_B, "adr0020")
    leg = acceptance(POINT_B, "legacy_script")
    assert a0 == {
        "eligible": False,
        "failed": ["b_net", "hold", "throughput"],
        "profile": "adr0020",
    }
    assert leg == {
        "eligible": False,
        "failed": ["hold", "throughput", "year_spread"],
        "profile": "legacy_script",
    }


# --- contract details ----------------------------------------------------------


def test_missing_field_fails_closed() -> None:
    broken = {k: v for k, v in POINT_CHOSEN.items() if k != "avg_holding_days"}
    res = acceptance(broken, "adr0020")
    assert res["eligible"] is False
    assert "hold" in res["failed"]


def test_unknown_profile_raises() -> None:
    with pytest.raises(ValueError, match="unknown acceptance profile"):
        acceptance(POINT_CHOSEN, "no_such_profile")


def test_unknown_op_raises() -> None:
    prof = {"name": "custom", "criteria": [
        {"name": "x", "field": "b_net", "op": "bogus", "value": 1.0},
    ]}
    with pytest.raises(ValueError, match="unknown acceptance criterion op"):
        acceptance(POINT_CHOSEN, prof)


def test_inline_profile_dict_supported() -> None:
    easy = {"name": "custom", "criteria": [
        {"name": "b_net", "field": "b_net", "op": "ge", "value": 0.0},
    ]}
    hard = {"name": "custom", "criteria": [
        {"name": "b_net", "field": "b_net", "op": "ge", "value": 1e9},
    ]}
    assert acceptance(POINT_CHOSEN, easy)["eligible"] is True
    assert acceptance(POINT_CHOSEN, hard)["eligible"] is False


def test_threshold_change_in_yaml_changes_verdict(tmp_path) -> None:
    """The rule really comes from the YAML: tightening a threshold in the file
    flips the verdict (proves no hardcoded thresholds in the function)."""
    raw = yaml.safe_load(
        DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML.read_text(encoding="utf-8"))
    for c in raw["profiles"]["adr0020"]["criteria"]:
        if c["name"] == "hold":
            c["value"] = 1.0
    tmp_yaml = tmp_path / "label_geometry_acceptance.yaml"
    tmp_yaml.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    # via the config_path override: thresholds are read from the file
    res = acceptance(POINT_CHOSEN, "adr0020", config_path=tmp_yaml)
    assert res["eligible"] is False
    assert "hold" in res["failed"]
    # via a profile dict loaded from the same file
    prof = load_label_geometry_acceptance(tmp_yaml)["profiles"]["adr0020"]
    res2 = acceptance(POINT_CHOSEN, prof)
    assert res2["eligible"] is False and "hold" in res2["failed"]


# --- regression: legacy profile == the pre-W0.4 inline rule on real reports ----


@pytest.mark.parametrize("frozen_json", [
    REPORTS / "recheck-geometry-RECHECK-FINAL.json",
    REPORTS / "recheck-geometry-RECHECK-CORRIDOR.json",
])
def test_legacy_profile_reproduces_frozen_eligible(frozen_json) -> None:
    """The ``legacy_script`` profile must reproduce the frozen ``eligible`` flag
    exactly (it is the removed inline rule), on every committed point."""
    if not frozen_json.exists():
        pytest.skip(f"{frozen_json.name} not present")
    data = json.loads(frozen_json.read_text(encoding="utf-8"))
    assert len(data["results"]) > 0
    for r in data["results"]:
        res = acceptance(r, "legacy_script")
        assert res["eligible"] == bool(r["eligible"]), \
            f"{frozen_json.name} {r['k_sl']}/{r['ratio']}/{r['h']}: " \
            f"legacy={res['eligible']} frozen={r['eligible']}"
