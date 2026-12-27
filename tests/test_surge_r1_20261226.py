"""SURGE-2 R1 (T-20261226-96) — тесты вложенного отбора политики judge v5.

Data-гейтед (`skipif` на отсутствие `.tmp/hg_hourly_300.parquet` ИЛИ
`reports/surge-p2-20261225-real-b.S.npz`) и НЕ входит в fast-гейт (тяжёлый:
1 полный прогон `run_experiment` — вложенный отбор 324 конфигов по 7 фолдам).

Проверяется:
(a) grid_size == 324;
(b) инварианты масок: train/eval блока f попарно не пересекаются; объединение
    eval-блоков 1..7 лежит в train-днях (≤ TRAIN_END); purge/embargo удаляют
    ровно 8/24 слота каждого блока;
(c) parity_control == 3115/64.4/2.376/−3.69/−4.19/−11.21 (допуск 1e-9 — фикс R0);
(d) детерминизм: payload/числа тестового прогона == канон (два независимых
    прогона `run_experiment` — канонный процесс и этот — байт-идентичны;
    сверка с канon-файлом и встроенной константой CANON_PAYLOAD);
(e) audit `n_test_in_aggregates == 0`, слоты ≥ VAL_END не участвуют;
(f) тяжёлый: полный прогон выбора — выбранный конфиг и OOF/val числа == канон
    (допуск 1e-9), g1-гейты консистентны.

Использование: полный прогон данных — отдельно, НЕ в fast-гейте:
    run.ps1 -m pytest tests/test_surge_r1_20261226.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
import surge_r1_20261226 as r1  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_CANON_JSON = ROOT / "reports/surge-r1-20261226.json"

import os as _os  # noqa: E402

pytestmark = [
    pytest.mark.skipif(
        not (_TMP_PQ.exists() and _REAL_S.exists()),
        reason="real-data canon assets missing "
               "(.tmp/hg_hourly_300.parquet / reports/surge-p2-20261225-real-b.S.npz)",
    ),
    pytest.mark.heavy,
    pytest.mark.skipif(
        _os.environ.get("NNR_HEAVY") != "1",
        reason="heavy: полный прогон R1 (324 конфига x 7 фолдов, дважды) — только NNR_HEAVY=1",
    ),
]

# --- канон (зафиксирован по reports/surge-r1-20261226.{json,payload.json}) ------
CANON_PAYLOAD = "0495be466b814fb6f98e423bfcd69f79e43e2bb7facd75b9983fefecb3f6fe0b"
CANON = {
    "selected_config": {"k": 5, "dec": 0.55, "floor": -0.025, "mask": "none", "k_sl": 1.5},
    "oof_selected_config": {"k": 5, "dec": 0.55, "floor": -0.025, "mask": "none", "k_sl": 3.0},
    "oof": {"mean": 4.139, "p5": -2.78, "worst": -3.22, "dd": -12.69, "months": 49},
    "val": {"mean": 4.819, "worst": -3.02, "dd": -9.15, "months": 19},
    "fold_spread_n": 4,
    "n_positive_years": 7,
    "by_year_5of7": True,
    "pass_2025": True,
    "g1_pass": False,
}

_PARITY_EXPECTED = {"n": 3115, "ev_gross_bp": 64.4, "mean_pct": 2.376, "p5_pct": -3.69,
                    "worst_pct": -4.19, "maxdd_pct": -11.21}


@pytest.fixture(scope="module")
def data():
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(_REAL_S).items()}
    return panel, ep, S, atr, mk


@pytest.fixture(scope="module")
def canon(data):
    panel, ep, S, atr, mk = data
    return r1.run_experiment(panel, ep, S, atr, mk)


# ---------------------------------------------------------------------------
# (a) сетка
# ---------------------------------------------------------------------------

def test_grid_size_324():
    assert len(r1.grid_configs()) == 324


# ---------------------------------------------------------------------------
# (б) инварианты масок
# ---------------------------------------------------------------------------

def test_mask_invariants(data):
    panel, ep, S, atr, mk = data
    folds, train_days, c = r1.build_folds(panel)
    day = r1.slot_day_arr(panel)
    assert len(folds) == 8
    # purge/embargo удаляют ровно 8/24 слота каждого обучаемого блока
    for f in folds[1:]:
        assert f["n_train_raw"] - f["n_train_purged"] == 8, f"purge != 8 fold {f['f']}"
    for f in folds:
        assert f["n_eval_raw"] - f["n_eval_embargoed"] == 24, f"embargo != 24 fold {f['f']}"
    # train/eval блока f попарно не пересекаются
    for f in folds:
        assert not bool((f["trainmask"] & f["evalmask"]).any()), \
            f"overlap train/eval fold {f['f']}"
    # объединение eval-блоков 1..7 ⊆ train-дней (≤ TRAIN_END)
    evm = np.zeros(panel.n, bool)
    for f in folds[1:]:
        evm |= f["evalmask"]
    assert not bool((folds[1]["trainmask"] & evm).any()), "eval-union пересекает train"
    assert pd.Timestamp(day[evm].max()).normalize() <= pd.Timestamp(s0.TRAIN_END).normalize()
    # совет: eval-блоки идут строго последовательно без разрывов по дням
    for f in folds[1:]:
        assert f["c0"] == c[f["f"]], f"boundary mismatch fold {f['f']}"


# ---------------------------------------------------------------------------
# (в) parity-контроль
# ---------------------------------------------------------------------------

def test_parity_control(canon):
    pc = canon["parity_control"]
    assert pc["ok"] is True
    for kk, ev in _PARITY_EXPECTED.items():
        got = {"n": pc["n"], "ev_gross_bp": pc["evg_bp"], "mean_pct": pc["mean"],
               "p5_pct": pc["p5"], "worst_pct": pc["worst"], "maxdd_pct": pc["dd"]}[kk]
        assert abs(got - ev) < 1e-9, f"parity {kk}: got {got}, expected {ev}"


# ---------------------------------------------------------------------------
# (e) аудит: test-сегмент не участвует
# ---------------------------------------------------------------------------

def test_audit_n_test_zero(canon, data):
    panel, *_ = data
    assert canon["n_test_read"] == 0
    assert canon["trivial"]["n_test_in_aggregates"] == 0
    day = r1.slot_day_arr(panel)
    assert pd.Timestamp(day.max()).normalize() <= pd.Timestamp(r1.VAL_END).normalize()


# ---------------------------------------------------------------------------
# (г) детерминизм: два независимых прогона run_experiment — payload/числа равны
# ---------------------------------------------------------------------------

def test_determinism_canon_payload(canon, data):
    """Тестовый прогон (fixture canon) == канон: байт-идентичный payload.

    Два прогона `run_experiment` (канонный процесс -> reports/surge-r1-20261226
    and этот in-process) сравниваются побайтово через детерминированный payload
    (`elapsed_s`/`generated_utc` исключены — фикс R0). Сверка и с канон-файлом.
    """
    payload = r1._payload_sha(canon)
    assert payload == CANON_PAYLOAD, f"payload {payload} != canon {CANON_PAYLOAD}"
    if _CANON_JSON.exists():
        stored = json.loads(_CANON_JSON.read_text(encoding="utf-8"))
        assert stored.get("payload_sha256") == CANON_PAYLOAD
        # числа из файла (другой процесс) == числа этого прогона
        assert stored["oof"] == canon["oof"]
        assert stored["val"] == canon["val"]
        assert stored["by_year"] == canon["by_year"]
        assert stored["per_fold_selection"] == canon["per_fold_selection"]


def test_determinism_double_run_equality(canon, data):
    """Два вызова run_experiment в этом же процессе дают одинаковые числа/payload.

    Тяжёлый: второй полный прогон вложенного отбора (~40 мин CPU). Выполняется
    только когда запущена вся тяжёлая data-часть; не в fast-гейте.
    """
    panel, ep, S, atr, mk = data
    again = r1.run_experiment(panel, ep, S, atr, mk)
    assert r1._payload_sha(again) == r1._payload_sha(canon)
    assert again["oof"] == canon["oof"]
    assert again["val"] == canon["val"]
    assert again["by_year"] == canon["by_year"]
    assert again["per_fold_selection"] == canon["per_fold_selection"]
    assert again["parity_control"] == canon["parity_control"]


# ---------------------------------------------------------------------------
# (f) тяжёлый: полный прогон выбора == канон
# ---------------------------------------------------------------------------

def test_full_selection_matches_canon(canon):
    oof = canon["oof"]
    val = canon["val"]
    sel = canon["per_fold_selection"][0]["selected"]
    # выбранный конфиг фолда 1, OOF-применяемый (модальный) конфиг и OOF/val == канон
    for kk in ("k", "mask", "k_sl"):
        assert sel[kk] == CANON["selected_config"][kk], f"sel {kk}"
    for kk in ("dec", "floor"):
        assert sel[kk] == CANON["selected_config"][kk], f"sel {kk}"
    osc = canon["oof"]["selected_config"]
    for kk in ("k", "mask", "k_sl"):
        assert osc[kk] == CANON["oof_selected_config"][kk], f"oof sel {kk}"
    for kk in ("dec", "floor"):
        assert osc[kk] == CANON["oof_selected_config"][kk], f"oof sel {kk}"
    for kk in ("mean", "p5", "worst", "dd", "months"):
        assert abs(oof[kk] - CANON["oof"][kk]) < 1e-9, f"oof {kk}"
    for kk in ("mean", "worst", "dd", "months"):
        assert abs(val[kk] - CANON["val"][kk]) < 1e-9, f"val {kk}"
    assert canon["fold_spread"]["n"] == CANON["fold_spread_n"]
    assert canon["n_positive_years"] == CANON["n_positive_years"]
    assert canon["by_year_5of7"] == CANON["by_year_5of7"]
    assert canon["pass_2025"] == CANON["pass_2025"]
    assert canon["g1"]["pass"] == CANON["g1_pass"]
    # g1-гейты (G1 из плана §1/§6) — консистентность вердикта
    assert canon["g1"]["oof_ok"] == bool(
        oof["mean"] >= r1.G1_OOF_MEAN and oof["p5"] >= r1.G1_OOF_P5
        and oof["worst"] >= r1.G1_OOF_WORST and oof["dd"] >= r1.G1_OOF_DD)
    assert canon["g1"]["val_ok"] == bool(val["mean"] >= r1.G1_VAL_MEAN)
    assert canon["g1"]["byyear_ok"] == canon["by_year_5of7"]
