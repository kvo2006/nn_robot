"""SURGE-3 кандидат-3 (T-20261228-107) — лёгкие тесты скора и A1-обёртки.

Скор `surge_cand3_gbdt70_score_20261228.py`: `G` = frozen gbdt70 (тождество значений
и NaN-маски, shape), payload детерминирован, провенанс корректен.
Обёртка `surge_cand3_gbdt70_accept_20261228.py`: переиспользует FROZEN `run_experiment`
батареи кандидата-2 (не копия логики), переопределяет только score-path/метаданные/out.

Data-часть (нужен frozen-источник и/или скор npz) — skipif-гейтед по существованию файлов;
полный canon==RERUN батареи покрыт данными кандидата-2 (frozen run_experiment) и независимым
A1-воспроизведением (VER-20261228-014), здесь не дублируется (ADR-0043 — тяжёлые вне fast).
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

import surge_cand3_gbdt70_accept_20261228 as C3  # noqa: E402
import surge_cand3_gbdt70_score_20261228 as S   # noqa: E402

_FROZEN = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_SCORE = ROOT / "reports/surge-cand3-gbdt70.S.npz"

_FROZEN_GATE = pytest.mark.skipif(not _FROZEN.exists(), reason="data: нет frozen gbdt70 npz")
_SCORE_GATE = pytest.mark.skipif(not _SCORE.exists(), reason="data: нет скор npz кандидата-3")


# ---------------------------------------------------------------------------
# скор: тождество G == frozen gbdt70
# ---------------------------------------------------------------------------


@_FROZEN_GATE
def test_score_g_equals_frozen_gbdt70():
    g = np.asarray(np.load(_SCORE)["G"], dtype=np.float64)
    fz = np.asarray(np.load(_FROZEN)["gbdt70"], dtype=np.float64)
    assert g.shape == fz.shape == (20087, 153)
    assert np.array_equal(np.isfinite(g), np.isfinite(fz))
    both = np.isfinite(g) & np.isfinite(fz)
    assert both.any()
    assert np.array_equal(g[both], fz[both])
    assert not np.isfinite(g[(~both)]).any()


@_FROZEN_GATE
def test_score_provenance_ticket_and_shape():
    npz = np.load(_SCORE, allow_pickle=True)
    prov = json.loads(str(npz["provenance"]))
    assert prov.get("ticket") == "T-20261228-107"
    assert prov.get("shape") == [20087, 153]
    assert "frozen gbdt70" in prov.get("score", "")


def test_score_main_deterministic_payload(tmp_path):
    """Два независимых запуска сборки скора дают одинаковый payload_sha256.
    Лёгкий (без проверки тождества с frozen — её покрывает test_score_g_equals_frozen_gbdt70)."""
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
        assert prov["ticket"] == "T-20261228-107"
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
    assert C3.b is B
    assert C3.b.run_experiment is B.run_experiment
    assert callable(B.run_experiment)


def test_wrapper_constant_defaults_match_pre_reg():
    assert C3.DEF_NPZ == ROOT / "reports/surge-cand3-gbdt70.S.npz"
    # кандидат-3 — чистый направленный вход: ключ G, без цепочки
    assert not hasattr(C3, "build_composite") or C3.build_composite is None


def _fake_report():
    """Минимально-реалистичный отчёт (все ключи, которые читает C3._md)."""
    return dict(
        elapsed_s=1.0, score_path="reports/surge-cand3-gbdt70.S.npz",
        splits={"n_test_read": 0},
        verdict="FAIL", margin={"val_mean": 0.894, "n_test": 0},
        margin_verdict={"gate_pass": False, "inner_pass": False,
                        "next_pass": False, "failing": ["gate_mean_ge_3"]},
        deployment={"k": 4, "q": 0.85}, gate_thresholds={"q0.85": 0.0},
        canon={"book": {"n": 1716}, "segments": {"train": {"mean_pct": 2.413},
                                                 "val": {"mean_pct": 0.894}},
               "by_year": {2020: {"mean": 2.9}, 2021: {"mean": None}},
               "by_year_n_positive": 6, "months_lt_3pct": 0,
               "ci": {"B": 2000, "lb": 1.331},
               "n_missed": 0, "n_attempts": 1716},
        screens={"d8": {"full": 61.65}},
        placebo={"p_deployment": 0.0, "n_perm": 128, "per_config": {}},
        fdr={"significant": True, "q_bh_min": 0.0},
        pbo={"pbo": 0.3},
        nested_k={"k_f_list": [4, 5, 3, 3], "k_mode": 3, "stable_in_45": False},
        next={"cluster": {"enforced": True}, "concentration": {"conc_ok": False},
              "sl_worst": {"n_adjusted": 0}, "month_block_placebo": {"p_value": 0.8359}},
        stress={"rt20.0": {"mean": 1.685, "n": 1557}},
        audit={"n_test": 0},
    )


def test_wrapper_md_contains_ticket_and_n_test():
    md = C3._md(_fake_report(), "abc")
    assert "T-20261228-107" in md
    assert "n_test_read: 0" in md
    assert "## Вердикт" in md and "FAIL" in md
