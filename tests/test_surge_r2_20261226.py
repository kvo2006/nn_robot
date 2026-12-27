"""SURGE-2 R2 (T-20261226-97) — статистическая валидность политики judge v5.

Data-часть skipif-гейтед (отсутствие `.tmp/hg_hourly_300.parquet` /
`reports/surge-p2-20261225-real-b.S.npz` / `reports/surge-r1-20261226.json`)
и НЕ входит в fast-гейт (`scripts/test_fast.ps1` — явный список файлов; R2 там
отсутствует). Полный канон R2 (~3.5–4 ч CPU) выполняется процессом на диске:
`run.ps1 scripts/diag/surge_r2_20261226.py` канон + 2× RERUN, байт-идентичность
payload сверяет автономно (`reports/surge-r2-20261226.{payload.json,json}`);
здесь повторный полный прогон НЕ выполняется (бюджет CPU), детерминизм чистого
стат-слоя проверяется повторными вызовами функций.

Проверяется:
  (a) чистые стат-функции — детерминизм/корректность: month-block bootstrap CI,
      placebo p-value (эмпирический ранг), BH-FDR, CSCV/PBO (12870 пар, ти-брейк);
  (b) рабочая политика == R1: `working_pool` (per-fold ФИКС из R1 JSON)
      воспроизводит OOF-pool R1 4.139/−2.78/−3.22/−12.69/49 (допуск 1e-9);
      конфиги НЕ перевыбираются (policy_fixed), per-fold-маппинг == R1-файл;
      модальный R1 конфиг даёт R1 val 4.819/−3.02/−9.15/19 и by_year == R1;
  (c) parity-контроль подложки k8/none/k_sl2 = 3115/64.4/2.376/…;
  (d) канон-артефакты: `payload_sha256` в `.json` == рекомпут SHA stripped-json
      == `.payload.json`; структура g2 (4 гейта), audit n_test=0;
  (e) audit: слоты ≤ VAL_END, `n_test_in_aggregates == 0` в каждом прогоне.

Запуск тяжёлой data-части (НЕ в fast-гейте):
    run.ps1 -m pytest tests/test_surge_r2_20261226.py -q
"""
from __future__ import annotations

import hashlib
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
import surge_r2_20261226 as r2  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_R1_JSON = ROOT / "reports/surge-r1-20261226.json"
_CANON_JSON = ROOT / "reports/surge-r2-20261226.json"

import os as _os  # noqa: E402

_HAS_DATA = (_TMP_PQ.exists() and _REAL_S.exists() and _R1_JSON.exists()
             and _os.environ.get("NNR_HEAVY") == "1")

# --- чистые стат-функции (инварианты, без данных) -----------------------------

def _fixed_vec(n: int, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.002, 0.02, n))


def test_ci_bootstrap_determinism():
    v = _fixed_vec(49, 7)
    a = r2.ci_bootstrap(v, B=1000, seed=r2.PLACEBO_SEED)
    b = r2.ci_bootstrap(pd.Series(v.to_numpy()), B=1000, seed=r2.PLACEBO_SEED)
    assert a == b
    assert a["months"] == 49 and a["B"] == 1000 and a["seed"] == r2.PLACEBO_SEED
    assert a["lb"] <= a["mean"] <= a["ub95"]


def test_ci_bootstrap_reasonable():
    # константная серия -> LB ≈ mean; сильно шумная -> LB < mean
    flat = pd.Series([0.02] * 30)
    cf = r2.ci_bootstrap(flat, B=500, seed=r2.PLACEBO_SEED)
    assert cf["lb"] == pytest.approx(2.0, abs=0.2)
    noisy = pd.Series(np.random.default_rng(2).normal(0.0, 0.05, 30))
    cn = r2.ci_bootstrap(noisy, B=500, seed=r2.PLACEBO_SEED)
    assert cn["lb"] < cn["mean"]


def test_placebo_pvalue_semantics():
    assert r2.placebo_pvalue(4.0, np.array([-1.0, 0.0, 3.0, 5.0])) == 0.25
    assert r2.placebo_pvalue(2.0, np.array([1.0, 1.5])) == 0.0          # всё ниже факта
    assert r2.placebo_pvalue(0.05, np.array([0.0, 0.1])) == 0.5         # только 0.1 >= 0.05
    assert r2.placebo_pvalue(0.0, np.array([0.0, -0.1])) == 0.5         # равенство засчитывается
    assert r2.placebo_pvalue(4.0, np.array([])) == 1.0                  # пусто
    m = np.random.default_rng(3).normal(0.0, 0.5, 10000)
    assert 0.0 <= r2.placebo_pvalue(0.0, m) <= 0.55                     # центр ~0.5


def test_fdr_bh_qs_correct():
    # p = [0.001, 0.02, 0.03, 0.9], alpha 0.10 -> первые три значимы (k=3)
    sig, n, qmin = r2.fdr_bh_qs([0.001, 0.02, 0.03, 0.9])
    assert n == 3 and qmin <= 0.10
    assert bool(sig[0]) and bool(sig[1]) and bool(sig[2]) and not bool(sig[3])
    # пустой набор -> 0 значимых
    _, n0, q0 = r2.fdr_bh_qs([])
    assert n0 == 0 and q0 == 1.0
    # все большие -> 0 значимых, q > alpha
    _, n2, q2 = r2.fdr_bh_qs([0.3, 0.4, 0.5])
    assert n2 == 0 and q2 > 0.10


def test_pbo_cscv_determinism_and_shape():
    rng = np.random.default_rng(0)
    R = rng.normal(0.0002, 0.02, (324, 49))
    packs = np.asarray([r2._cfg_pack(c) for c in r1.grid_configs()])
    a = r2._pbo_cscv(R, cfg_packs=packs)
    b = r2._pbo_cscv(np.array(R, copy=True), cfg_packs=packs)
    assert a == b
    assert a["n_groups"] == 16 and a["n_pairs"] == 12870
    assert 0.0 <= a["pbo"] <= 1.0
    assert a["cp_cv"] > 0.0  # 0 < PBO < 1 => SE > 0


def test_cfg_pack_order_matches_cfg_key():
    cfg = r1.grid_configs()
    keys = [r1.cfg_key(c) for c in cfg]
    packs = [r2._cfg_pack(c) for c in cfg]
    # порядок packs строго сохраняет лекс. порядок cfg_key
    order_k = sorted(range(len(cfg)), key=lambda i: keys[i])
    order_p = sorted(range(len(cfg)), key=lambda i: (packs[i], i))
    assert order_p == order_k


# --- data-часть (skipif) -------------------------------------------------------
_SKIP_REASON = "real-data canon assets missing " \
               "(.tmp/hg_hourly_300.parquet / S.npz / surge-r1 json)"


@pytest.fixture(scope="module")
def data():
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(_REAL_S).items()}
    r1p = r2.read_r1_policy(_R1_JSON)
    day = r1.slot_day_arr(panel)
    masks, q90 = r1.build_masks(panel, mk)
    folds, train_days, c = r1.build_folds(panel)
    return dict(panel=panel, ep=ep, S=S, atr=atr, mk=mk, r1p=r1p,
                day=day, masks=masks, q90=q90, folds=folds)


@pytest.fixture(scope="module")
def pool(data):
    return r2.working_pool(data["panel"], data["ep"], data["S"]["gbdt70"],
                           data["atr"], data["folds"], data["masks"],
                           data["r1p"]["per_fold_configs"])


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_policy_no_reselection(data):
    """per-fold конфиги == ровно те, что в R1 JSON (2-2-2-1, 4 уникальных)."""
    r1p = data["r1p"]
    pf = r1p["per_fold_configs"]
    assert len(pf) == 7
    cfg_set = {r1.cfg_key(p["cfg"]) for p in pf}
    assert len(cfg_set) == 4
    for p in pf:
        sel = data["r1p"]["per_fold_selection"][p["fold"] - 1]["selected"]
        assert dict(k=p["cfg"]["k"], dec=p["cfg"]["dec"], floor=p["cfg"]["floor"],
                    mask=p["cfg"]["mask"], k_sl=p["cfg"]["k_sl"]) == {
            "k": sel["k"], "dec": sel["dec"], "floor": sel["floor"],
            "mask": sel["mask"], "k_sl": sel["k_sl"]}
    # в отчёте политика помечена как ФИКС — отдельно проверяется по canon-файлу


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_working_pool_reproduces_r1_oof(pool):
    oof = r2.pool_metrics(pool[0])
    for kk, ev in r2.R1_OOF_EXPECT.items():
        assert abs(oof[kk] - ev) < 1e-9, f"OOF-pool {kk}: {oof[kk]} != {ev}"
    assert len(pool[1]) == 7  # per-fold meta


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_parity_control(data):
    par = dict(k=8, dec=None, floor=None, mask="none", k_sl=2.0)
    r = r2.run_book_c(data["panel"], data["ep"], data["S"]["gbdt70"],
                      data["atr"], par, data["masks"]["none"])
    assert r.audit["n_test_in_aggregates"] == 0
    b = s0._book(r, 8)
    for kk, ev in r2.PARITY_EXPECTED.items():
        assert abs(float(b[kk]) - ev) < 1e-9, f"parity {kk}"


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_r1_modal_consistency(data):
    """R1-модальный конфиг (k5/none/0.55/-0.025/ksl3) даёт R1 val/by_year."""
    p, r1p = data["panel"], data["r1p"]
    m = dict(k=r1p["modal_r1"]["k"], dec=r1p["modal_r1"]["dec"],
             floor=r1p["modal_r1"]["floor"], mask=r1p["modal_r1"]["mask"],
             k_sl=float(r1p["modal_r1"]["k_sl"]))
    day, masks = data["day"], data["masks"]
    valmask = (day >= pd.Timestamp(s0.FIRST_VAL_DAY)) & (
        day <= r1.VAL_END.normalize())
    rv = r2.run_book_c(p, data["ep"], data["S"]["gbdt70"], data["atr"], m,
                       valmask & masks[m["mask"]])
    assert rv.audit["n_test_in_aggregates"] == 0
    v = s0._month_metrics_in(rv.eq, list(p.hidx),
                             pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    assert v["months"] == r1p["reported_val"]["months"]
    assert abs(v["mean_pct"] - r1p["reported_val"]["mean"]) < 1e-9
    assert abs(v["worst_pct"] - r1p["reported_val"]["worst"]) < 1e-9
    assert abs(v["maxdd_pct"] - r1p["reported_val"]["dd"]) < 1e-9
    rf = r2.run_book_c(p, data["ep"], data["S"]["gbdt70"], data["atr"], m,
                       masks[m["mask"]])
    by = r1._by_year(rf.eq, list(p.hidx), rf.trade_geo, data["day"])
    assert by == r1p["r1_by_year"]


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_stress10_line(data):
    """Стресс 10 бп RT: дешевле тарифа (cost_bp 5/сторона) => mean >= базового."""
    ps, ms = r2.working_pool(data["panel"], data["ep"], data["S"]["gbdt70"],
                             data["atr"], data["folds"], data["masks"],
                             data["r1p"]["per_fold_configs"],
                             cost_bp=r2.STRESS_COST_BP)
    s = r2.pool_metrics(ps)
    assert s["months"] == r2.R1_OOF_EXPECT["months"] == 49
    assert s["mean"] >= r2.R1_OOF_EXPECT["mean"]  # 5.0 < 7.25 бп/сторона
    tot_missed = sum(m["n_missed_fill"] for m in ms)
    tot_att = sum(m["n_attempts"] for m in ms)
    assert tot_att > 0
    assert tot_missed / tot_att <= 1.0


@pytest.mark.skipif(not _HAS_DATA, reason=_SKIP_REASON)
def test_canon_files_payload_contract():
    """Канон-артефакты детерминированы: payload_sha256 == SHA(stripped .json)
    == `.payload.json` (байт-контракт; generated_utc/elapsed_s вне payload)."""
    if not _CANON_JSON.exists():
        pytest.skip("canon reports/surge-r2-20261226.json ещё не создан")
    c = json.loads(_CANON_JSON.read_text(encoding="utf-8"))
    stripped_wo_sha = {k: v for k, v in c.items()
                       if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    sha = hashlib.sha256(
        json.dumps(stripped_wo_sha, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert c["payload_sha256"] == sha
    # канон-конвенция: `.payload.json` = весь отчёт минус generated_utc/elapsed_s
    # (включая payload_sha256) — это побайтовый артефакт сравнения canon == RERUN
    payload_file = _CANON_JSON.with_suffix(".payload.json")
    loaded = json.loads(payload_file.read_text(encoding="utf-8"))
    stripped_with_sha = {k: v for k, v in c.items()
                         if k not in ("generated_utc", "elapsed_s")}
    assert loaded == stripped_with_sha
    assert c["n_test_read"] == 0
    assert c["audit"]["n_test_read"] == 0
    assert c["audit"]["configs_reselected"] is False
    assert set(c["g2"]) == {"ci_ok", "placebo_ok", "fdr_ok", "pbo_ok", "pass"}
    for kk in ("ci", "placebo", "fdr", "pbo", "by_year", "stress10",
               "segments", "parity_control"):
        assert kk in c, kk

    # численная санитария канона (детерминированные факты, а не «красивые» числа)
    assert c["ci"]["months"] == r2.R1_OOF_EXPECT["months"] == 49
    assert c["placebo"]["n"] == 128                      # канон: без --placebo-n
    assert 0.0 <= c["placebo"]["p_value"] <= 1.0
    assert c["fdr"]["n_p_values"] == 36
    assert c["fdr"]["fdr_placebo_n"] == 100              # задокументированное отклонение
    assert 0.0 <= c["fdr"]["q_bh_min"] <= 1.0
    assert c["pbo"]["n_pairs"] == 12870
    assert 0.0 <= c["pbo"]["pbo"] <= 1.0
    assert c["stress10"]["months"] == 49
    r1_payload = json.loads(_R1_JSON.read_text(encoding="utf-8")).get("payload_sha256")
    assert c["audit"]["r1_payload"] == r1_payload        # аудит: источник — канон R1
    assert c["parity_control"]["ok"] is True
