"""SURGE-3 кандидат-4 (T-20261228-110) + Stage A скан (T-20261228-108) — лёгкие тесты.

Скор `surge_cand4_mlp70_score_20261228.py`: `G` = frozen mlp70 (тождество значений и
NaN-маски, shape), payload детерминирован, провенанс T-110.
Обёртка `surge_cand4_mlp70_accept_20261228.py`: идентична кандидату-3, переиспользует
FROZEN `run_experiment` батареи кандидата-2 (не копия логики), метаданные T-110.
Скан `surge_frozen_direction_scan_20261228.py`: контракт (множество скоров/якорь).

Data-часть (frozen-источник и/или скор npz) — skipif-гейтед по существованию файлов;
полный canon==RERUN батареи покрыт frozen run_experiment и независимым A1 (VER-20261228-015),
здесь не дублируется (ADR-0043 — тяжёлые вне fast).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_frozen_direction_scan_20261228 as SCAN    # noqa: E402
import surge_cand4_mlp70_accept_20261228 as C4         # noqa: E402
import surge_cand4_mlp70_score_20261228 as S           # noqa: E402

_FROZEN = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_SCORE = ROOT / "reports/surge-cand4-mlp70.S.npz"

_FROZEN_GATE = pytest.mark.skipif(not _FROZEN.exists(), reason="data: нет frozen P2 npz")
_SCORE_GATE = pytest.mark.skipif(not _SCORE.exists(), reason="data: нет скор npz кандидата-4")


# ---------------------------------------------------------------------------
# скан Stage A (T-20261228-108): контракт
# ---------------------------------------------------------------------------


def test_scan_contract_constants():
    assert SCAN.SCORES == ("gbdt70", "mlp70", "gbdt62", "m0b70", "stack70", "n1")
    assert SCAN.KS == (4, 5, 8) and SCAN.K_CI == 8
    assert SCAN.SEED == 20261228 and SCAN.B_BOOT == 2000
    assert SCAN.T106_EXPECTED["top8"] == 70.5  # внешний якорь T-106


def test_scan_non_anchor_excludes_gbdt70():
    assert "mlp70" in SCAN._non_anchor(SCAN.SCORES)
    assert "gbdt70" not in SCAN._non_anchor(SCAN.SCORES)


# ---------------------------------------------------------------------------
# скор: тождество G == frozen mlp70
# ---------------------------------------------------------------------------


@_FROZEN_GATE
@_SCORE_GATE
def test_score_g_equals_frozen_mlp70():
    g = np.asarray(np.load(_SCORE)["G"], dtype=np.float64)
    fz = np.asarray(np.load(_FROZEN)["mlp70"], dtype=np.float64)
    assert g.shape == fz.shape == (20087, 153)
    assert np.array_equal(np.isfinite(g), np.isfinite(fz))
    both = np.isfinite(g) & np.isfinite(fz)
    assert both.any()
    assert np.array_equal(g[both], fz[both])
    assert not np.isfinite(g[~both]).any()


@_FROZEN_GATE
@_SCORE_GATE
def test_score_provenance_ticket_and_shape():
    npz = np.load(_SCORE, allow_pickle=True)
    prov = json.loads(str(npz["provenance"]))
    assert prov.get("ticket") == "T-20261228-110"
    assert prov.get("shape") == [20087, 153]
    assert "frozen mlp70" in prov.get("score", "")


def test_score_main_deterministic_payload(tmp_path):
    """Два независимых запуска сборки скора дают одинаковый payload_sha256."""
    out1 = tmp_path / "s1.S.npz"
    out2 = tmp_path / "s2.S.npz"
    r1 = S.main(["--out", str(out1)])
    r2 = S.main(["--out", str(out2)])
    assert r1 == 0 and r2 == 0
    payloads = []
    for p in (out1, out2):
        npz = np.load(p, allow_pickle=True)
        assert npz["G"].shape == (20087, 153)
        prov = json.loads(str(npz["provenance"]))
        assert prov["ticket"] == "T-20261228-110"
        payloads.append(prov["payload_sha256"])
    assert payloads[0] == payloads[1], \
        f"score payload не детерминирован: {payloads[0]} vs {payloads[1]}"


# ---------------------------------------------------------------------------
# обёртка: переиспользование FROZEN run_experiment, метаданные/out
# ---------------------------------------------------------------------------


def test_wrapper_reuses_frozen_run_experiment():
    """Обёртка импортирует и вызывает run_experiment из батареи кандидата-2
    (тот же объект), а не копию — логика/ворота frozen не могут разойтись."""
    import surge_cand2_accept_20261228 as B
    assert C4.b is B
    assert C4.b.run_experiment is B.run_experiment
    assert callable(B.run_experiment)


def test_wrapper_constant_defaults_match_pre_reg():
    assert C4.DEF_NPZ == ROOT / "reports/surge-cand4-mlp70.S.npz"
    assert C4.TKT == "T-20261228-110"
    assert C4.EXP == "surge-cand4-mlp70-accept-20261228"


def _fake_report():
    """Минимально-реалистичный отчёт (все ключи, которые читает C4._md)."""
    return dict(
        elapsed_s=1.0, score_path="reports/surge-cand4-mlp70.S.npz",
        splits={"n_test_read": 0},
        verdict="FAIL", margin={"val_mean": -0.866, "n_test": 0},
        margin_verdict={"gate_pass": False, "inner_pass": False,
                        "next_pass": False, "failing": ["gate_mean_ge_3"]},
        deployment={"k": 4, "q": 0.85}, gate_thresholds={"q0.85": 0.0},
        canon={"book": {"n": 930}, "segments": {"train": {"mean_pct": -0.193},
                                                "val": {"mean_pct": -0.866}},
               "by_year": {2020: {"mean": 2.9}, 2021: {"mean": None}},
               "by_year_n_positive": 2, "months_lt_3pct": 0,
               "ci": {"B": 2000, "lb": -0.903},
               "n_missed": 5, "n_attempts": 998},
        screens={"d8": {"full": 97.7}},
        placebo={"p_deployment": 0.5546875, "n_perm": 128, "per_config": {}},
        fdr={"significant": False, "q_bh_min": 0.3984},
        pbo={"pbo": 0.4571},
        nested_k={"k_f_list": [4, 3, 4, 5], "k_mode": 4, "stable_in_45": True},
        next={"cluster": {"enforced": True}, "concentration": {"conc_ok": False},
              "sl_worst": {"n_adjusted": 0}, "month_block_placebo": {"p_value": 0.4062}},
        stress={"rt20.0": {"mean": -0.59, "n": 897}},
        audit={"n_test": 0},
    )


def test_wrapper_md_contains_ticket_and_n_test():
    md = C4._md(_fake_report(), "abc")
    assert "T-20261228-110" in md
    assert "n_test_read: 0" in md
    assert "## Вердикт" in md and "FAIL" in md
