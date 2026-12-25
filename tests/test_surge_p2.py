"""SURGE P2 — тесты канон-раннера моделей v3 на df-c1 (PLAN-20261224v, P2,
пре-рег T-20261224-84 + AMEND-4; волна <= 12 тестов).

Проверяем (исполняем функции ``scripts/diag/surge_p2_20261225.py`` — импорт
через ``scripts.diag``, как канонический запуск раннера; модельный модуль
``surge_model`` пишет параллельный агент — здесь используются детерминированные
test-doubles ``_make_stub_api()``):
1. **конфиг-маппинг** ``p2_config_indices`` — base / base+cal ровно из
   ``group.json``; micro/cross ИСКЛЮЧЕНЫ (ADR-0053);
2. **D1 (ADR-0053 п.5)** — колонка без группы в group.json -> raise
   (не тихий 'other');
3. **ворота G1/G2** ``gate_verdict`` — логика IC и CI bootstrap;
4. **парный bootstrap** — CI ∌ 0 при устойчивой разнице; CI ∋ 0 при
   тождественных fold-IC (невырожденный путь, B>0, детерминированный seed);
5. **D3** — ``compare_runs_ok`` ловит расхождение IC (fail_fast) и
   ``_payload_p2`` стабилен (исключает gpu/rerun_failed);
6. **вложенный purged-срез** ``nested_inner_split`` — tr/val непустые,
   непересекающиеся, хронология, purge/embargo по own-барам;
7. **детерминизм ×2** — повторный вызов stub-фитов даёт байт-равные прогнозы;
   контрактные имена ``surge_model`` присутствуют в API-наборе.

CPU-only, без сети/GPU и без df-c1 — синтетические структуры в памяти.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.diag import surge_p2_20261225 as p2   # noqa: E402


# ---------------------------------------------------------------------------
# 1. конфиг-маппинг base / base+cal; micro/cross исключены
# ---------------------------------------------------------------------------

def _fn_group(n_base=40, n_cal=8, n_micro=12, n_cross=10) -> tuple:
    fn = [f"f{i:03d}" for i in range(n_base + n_cal + n_micro + n_cross)]
    grp = {}
    for i, c in enumerate(fn):
        if i < n_base:
            grp[c] = "base"
        elif i < n_base + n_cal:
            grp[c] = "cal"
        elif i < n_base + n_cal + n_micro:
            grp[c] = "micro"
        else:
            grp[c] = "cross"
    return fn, grp


def test_p2_config_indices_base_and_base_cal():
    fn, grp = _fn_group()
    p2.assert_all_columns_grouped(fn, grp)
    cfgs = p2.p2_config_indices(fn, grp)
    # base / base+cal ровно из group.json (без хардкода имён)
    assert cfgs["base"] == list(range(40))
    assert cfgs["base_cal"] == list(range(48))
    # micro/cross НЕ входят в рабочие конфиги (ADR-0053)
    for c in cfgs["base"] + cfgs["base_cal"]:
        assert grp[fn[c]] in ("base", "cal")
    assert len(cfgs["base"]) < len(cfgs["base_cal"])


def test_p2_d1_ungrouped_column_raises():
    """D1 (ADR-0053): колонка без группы -> AssertionError, не тихий 'other'."""
    fn, grp = _fn_group()
    del grp[fn[5]]                       # f005 потеряла группу
    with pytest.raises(AssertionError, match="[Dd]1|групп"):
        p2.p2_config_indices(fn, grp)
    # прямой guard тоже поднимает
    with pytest.raises(AssertionError):
        p2.assert_all_columns_grouped(fn, grp)


# ---------------------------------------------------------------------------
# 2. ворота G1/G2 (primary = stack70)
# ---------------------------------------------------------------------------

def test_gate_verdict_g1_g2_logic():
    # PASS: IC >= 0.135 и CI ∌ 0 при ΔIC > 0
    boot = {"delta_ic": 0.02, "ci_lo": 0.008, "ci_hi": 0.033}
    v = p2.gate_verdict(0.1400, boot)
    assert v["g1"] is True and v["g2"] is True
    assert v["ci_excludes_zero"] is True

    # IC ниже G1 -> оба FAIL (G1-провал: §P3 / T8 / options IV)
    v = p2.gate_verdict(0.1100, boot)
    assert v["g1"] is False and v["g2"] is False

    # IC >= G2, но CI ∋ 0 -> G2 FAIL (без bootstrap-значимости)
    boot_inc = {"delta_ic": 0.004, "ci_lo": -0.010, "ci_hi": 0.018}
    v = p2.gate_verdict(0.1360, boot_inc)
    assert v["g1"] is True and v["g2"] is False
    assert v["ci_excludes_zero"] is False

    # IC в [G1, G2) -> G1 PASS, G2 FAIL даже при значимом ΔIC
    v = p2.gate_verdict(0.1200, boot)
    assert v["g1"] is True and v["g2"] is False


# ---------------------------------------------------------------------------
# 3. парный bootstrap: CI ∌ 0 / CI ∋ 0 (невырожденный путь, seed фиксирован)
# ---------------------------------------------------------------------------

def test_paired_bootstrap_ci_excludes_zero():
    base = {f: 0.10 + 0.01 * k for k, f in enumerate(range(2, 8))}   # 6 фолдов
    x = {f: v + 0.05 for f, v in base.items()}                       # устойчиво выше
    b = p2.paired_bootstrap(base, x, B=1000, seed=20261225)
    assert b["n_folds_used"] == 6
    assert b["delta_ic"] == pytest.approx(0.05, abs=1e-4)
    assert b["ci_lo"] > 0.0 and b["ci_hi"] > 0.0                     # CI ∌ 0
    assert b["prop_pos"] == pytest.approx(1.0, abs=1e-4)


def test_paired_bootstrap_ci_includes_zero():
    base = {f: 0.10 for f in range(2, 8)}
    x = dict(base)                                                    # тождественны
    b = p2.paired_bootstrap(base, x, B=1000, seed=20261225)
    assert b["delta_ic"] == pytest.approx(0.0, abs=1e-4)
    assert b["ci_lo"] == 0.0 and b["ci_hi"] == 0.0                    # CI ∋ 0
    # детерминизм семплинга: тот же результат при том же seed
    b2 = p2.paired_bootstrap(base, x, B=1000, seed=20261225)
    assert b == b2


# ---------------------------------------------------------------------------
# 4. D3 (ADR-0053): compare_runs_ok ловит расхождение; payload стабилен
# ---------------------------------------------------------------------------

def test_compare_runs_ok_detects_ic_corruption(tmp_path):
    """D2/D3: RERUN-сверка — и S, и IC сравниваются; расхождение -> fail_fast."""
    rng = np.random.default_rng(0)
    n_slots, m_names = 8, 4
    Ss = {c: rng.normal(size=(n_slots, m_names)).astype(np.float32)
          for c in ("gbdt70", "mlp70", "gbdt62", "m0b70", "stack70", "n1")}
    ic_table = {c: {"ic": round(float(0.12 + 0.01 * i), 4)}
                for i, c in enumerate(Ss)}

    stem = Path(tmp_path) / "other"
    np.savez(stem.parent / f"{stem.name}.S.npz", **Ss)
    rep = {"ic_table": ic_table, "payload_sha256": "abc"}
    (stem.parent / f"{stem.name}.json").write_text(
        pd.io.json.dumps if False else __import__("json").dumps(rep),
        encoding="utf-8")

    # канон: S побайтово == other, IC совпадают -> ok
    ok = p2.compare_runs_ok(Ss, stem, ic_table)
    assert ok["ok"] is True and ok["compare"]["fail_fast"] is False

    # порча: IC другого run отличается материально -> fail_fast (ok=False)
    ic_bad = {k: {"ic": round(v["ic"] + 0.5, 4)} for k, v in ic_table.items()}
    ok = p2.compare_runs_ok(Ss, stem, ic_bad)
    assert ok["ok"] is False and ok["compare"]["fail_fast"] is True
    assert ok["compare"]["ic_ok"] is False
    assert ok["compare"]["s_ok"] is True                  # S не тронуты


def test_payload_p2_is_stable_and_omits_transients():
    """D3: payload исключает gpu (VRAM) и rerun_failed (артефакт сравнения);
    два идентичных результата дают равный SHA."""
    report = {"ic_table": {"stack70": {"ic": 0.1353}},
              "gpu": {"vram_used_mb": 123}, "rerun_failed": True,
              "generated_utc": "x", "elapsed_s": 1.0, "fit_time_s": {"a": 1},
              "run": {"run_id": "r", "git_sha": "s", "fit_time_s": 1}}
    p1, sha1 = p2._payload_p2(report)
    p2_, sha2 = p2._payload_p2(dict(report))               # копия — тот же SHA
    assert sha1 == sha2
    assert "gpu" not in p1 and "rerun_failed" not in p1
    assert "fit_time_s" not in p1                          # вырезает P1-_payload
    assert "ic_table" in p1                                # суть результата есть


# ---------------------------------------------------------------------------
# 5. вложенный purged-срез nested_inner_split
# ---------------------------------------------------------------------------

def _mini_index(ndays: int = 48, nhours: int = 8, nnames: int = 4) -> pd.DataFrame:
    days = pd.date_range("2025-01-01", periods=ndays, freq="D")
    rows = []
    for j in range(nnames):                                # (name, day, hour)-порядок
        for d in days:
            for h in range(nhours):
                rows.append({"name_col": j, "day": d, "hour": h})
    return pd.DataFrame(rows)


def test_nested_inner_split_valid_purged_nonempty():
    idx = _mini_index()
    dr = p2.cvm._day_rank(idx)                              # (48*8*4,) торг-дней
    # train-часть fold 1: 30 торг-дней (inner-val после-блок = 6 дн × 8ч =
    # 48 own-баров/имя > embargo 24 — вложенный срез НЕ пуст, как на df-c1)
    train_rows = np.flatnonzero(dr < 30)
    inner = p2.nested_inner_split(idx, train_rows)

    tr, val = inner["tr"], inner["val"]
    assert len(tr) > 0 and len(val) > 0                     # вложенные не пусты
    assert len(np.intersect1d(tr, val)) == 0                # непересекаются
    # хронология: все tr-дни строго до границы, все val-дни >= границы
    assert dr[tr].max() < inner["boundary_day"] <= dr[val].min()
    # purge/embargo: с каждого имени из tr улетели последние 8 own-баров,
    # из val — первые 24; итоговое число строк без removed
    removed = 4 * (8 + 24)                                # n_names*(purge+embargo)
    assert len(tr) + len(val) == len(train_rows) - removed
    # n_days покрывают все торг-дни train-части fold 1 (день-срез 80/20)
    n_train_days = int(np.unique(dr[train_rows]).size)
    assert inner["n_days_tr"] + inner["n_days_val"] == n_train_days
    assert set(inner) >= {"tr", "val", "boundary_day", "n_days_tr", "n_days_val"}
    # разнородные дикты в отчёте сериализуемы (JSON-safe)
    assert inner["n_days_tr"] > 0 and inner["n_days_val"] > 0


# ---------------------------------------------------------------------------
# 6. детерминизм stub-моделей ×2 + контрактные имена surge_model
# ---------------------------------------------------------------------------

def test_stub_models_deterministic_and_contract_names():
    api = p2._make_stub_api()
    # контрактные имена модуля surge_model присутствуют (8 шт.)
    assert sorted(api) == sorted(p2._MODEL_API_NAMES)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 6)).astype(np.float32)
    y = rng.normal(size=60)
    Xpr = rng.normal(size=(14, 6)).astype(np.float32)
    hp = {"max_depth": 4, "lr": 0.05}
    p_a, _ = api["fit_predict_gbdt_rank_v3"](
        X, y, np.arange(60, dtype=np.int64), Xpr, hp,
        seeds=api["SEEDS_GBDT"], device="cpu")
    p_b, _ = api["fit_predict_gbdt_rank_v3"](
        X, y, np.arange(60, dtype=np.int64), Xpr, hp,
        seeds=api["SEEDS_GBDT"], device="cpu")
    assert np.array_equal(p_a, p_b)                          # детерминизм ×2
    # стек-веса выпуклого симплекса: w >= 0, Σw == 1
    og = rng.normal(size=30).astype(np.float64)
    om = rng.normal(size=30).astype(np.float64)
    yr = rng.normal(size=30)
    w, info = api["stack_simplex_weights"](og, om, yr)
    assert w.shape == (2,) and np.all(np.asarray(w) >= 0.0)
    assert np.sum(np.asarray(w)) == pytest.approx(1.0, abs=1e-9)
    assert info["n_finite"] == 30
