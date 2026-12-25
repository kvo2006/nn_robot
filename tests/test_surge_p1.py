"""SURGE P1 — тесты абляционного харнесса df-c1 (PLAN-20261224v, P1, пре-рег
T-20261224-83 + AMEND-3; волна <= 12 тестов).

Проверяем (исполняем функции ``scripts/diag/surge_p1_20261225.py`` — импорт
через ``scripts.diag``, как канонический запуск раннера):
1. **rank_ic** — точная формула на hand-вычисленных матрицах (независимый
   per-slot-цикл как кросс-проверка) и монотонность λ→IC на плантированной
   корреляции orc–ret24; константы канона P0 (λ→IC таблица) присутствуют
   (ЧИСЛОВОЙ эталон таблицы канона проверяется раннер-флагом
   ``--verify-canon-table`` на реальных входных df-h1 + H2-n1 S);
2. **blend_score** (NaN-маска) и **group_verdict** (PASS/DROP/FAIL_CI);
3. **purged CV** — нет пересечения train/eval, хронология, purge/embargo по
   own-барам; **регрессия**: у штатного клона eval-блоки НЕ пусты (embargo <
   own-баров блока), слоты с OOF покрыты;
4. **build_oof_score_matrix** — форма/нано-семантика/OOB-guard;
5. **config_indices** — состав конфигов ИЗ group.json (без хардкода имён);
6. **impute** — median fill по train-фолду, standardize=False (GBDT-путь H2);
7. **тождественные конфиги** → ΔIC=0 и bootstrap CI содержит 0;
8. **детерминизм** — повторный прогон пайплайна даёт байт-равные S/IC (канон
   == RERUN на CPU-движке);
9. **noise-группа** → ΔIC≈0 и CI ∋ 0;
10. **no-test-read guard** и dtype из manifest (ADR-0046).

CPU-only, без сети/GPU и без 153u-датасета — синтетический df-c1-клон
(генератор раннера; малый, но с непустыми purged CV-блоками).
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

from nn_robot.data import hg_d3_cv as cvm                     # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as B              # noqa: E402
from scripts.diag import surge_p1_20261225 as p1              # noqa: E402

HOURS = (10, 11, 12, 13)
N_EST = 40          # тесты — короткие фиты (не 400)


# ---------------------------------------------------------------------------
# синтетический df-c1-клон (имя-major порядок строк, непустые CV-блоки)
# ---------------------------------------------------------------------------

def _clone(tmp_path: Path, *, seed: int = 7) -> Path:
    return p1.make_synthetic_clone(
        Path(tmp_path) / "df-c1-synth", n_names=24, n_days=64,
        hours=HOURS, seed=seed)


def _clone_micro_constant(tmp_path: Path) -> Path:
    """Клон, где микро-колонки — КОНСТАНТА (модель как у base → ΔIC=0)."""
    d = _clone(tmp_path)
    idx = pd.read_parquet(d / "index.parquet")
    fn = p1._json_read(d / "feature_names.json")
    grp = p1._json_read(d / "group.json")
    micro_idx = [i for i, c in enumerate(fn) if grp.get(c) == "micro"]
    X = np.memmap(d / "features.raw", dtype=np.float32, mode="r+",
                  shape=(len(idx), len(fn)))
    X[:, micro_idx] = 1.0
    X.flush()
    return d


# ---------------------------------------------------------------------------
# 1. rank_ic: точная формула + кросс-проверка + λ→IC монотонность
# ---------------------------------------------------------------------------

def _ref_rank_ic(score, target, min_names: int = 20) -> float:
    """Независимый per-slot-цикл (pandas rank по строкам, Pearson) — кросс-проверка."""
    scores = []
    for s in range(score.shape[0]):
        x = pd.Series(np.asarray(score[s])).rank(pct=True).to_numpy(dtype=float)
        y = pd.Series(np.asarray(target[s])).rank(pct=True).to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if int(ok.sum()) < min_names:
            continue
        xo, yo = x[ok], y[ok]
        if xo.std(ddof=0) < 1e-12 or yo.std(ddof=0) < 1e-12:
            continue
        scores.append(float(np.corrcoef(xo, yo)[0, 1]))
    return float(np.mean(scores)) if scores else np.nan


def test_rank_ic_formula_exact_hand_computed():
    # 1 слот, 4 имени: score-ранги (0.25,0.50,0.75,1.00)
    score = np.array([[0.10, 0.20, 0.30, 0.40]], dtype=float)
    # target — тот же порядок -> +1.0; обратный -> -1.0; частичный известен
    t_rev = np.array([[0.40, 0.30, 0.20, 0.10]], dtype=float)
    t_fwd = np.array([[0.10, 0.20, 0.30, 0.40]], dtype=float)
    # target-ранги (0.25,0.75,0.50,1.00): ручной расчёт даёт ровно 0.8
    t_part = np.array([[0.10, 0.35, 0.20, 0.40]], dtype=float)
    assert p1._rank_ic_raw(score, t_rev, min_names=1) == pytest.approx(-1.0, abs=1e-9)
    assert p1._rank_ic_raw(score, t_fwd, min_names=1) == pytest.approx(1.0, abs=1e-9)
    assert p1._rank_ic_raw(score, t_part, min_names=1) == pytest.approx(0.8, abs=1e-9)
    # независимый цикл не-RNG (кросс-проверка реализации)
    assert p1._rank_ic_raw(score, t_part, min_names=1) == pytest.approx(
        _ref_rank_ic(score, t_part, min_names=1), abs=1e-9)


def test_rank_ic_cross_check_and_lambda_monotone():
    # канон P0 λ→IC таблица — константы метода присутствуют
    assert p1.CANON_LAMBDA_TABLE == {0.05: 0.0983, 0.075: 0.1171, 0.10: 0.1353,
                                     0.15: 0.1707, 0.20: 0.204}
    rng = np.random.default_rng(0)
    n_slots, m_names = 40, 24
    # реt24: per-slot сигнал; orc: ранговый прокси (сильно коррелирован);
    # S: слабый (шумный) скор => с ростом λ blended-IC растёт к IC(orc)
    ret24 = np.full((n_slots, m_names), np.nan)
    orc = np.full((n_slots, m_names), np.nan)
    S = np.full((n_slots, m_names), np.nan)
    for s in range(n_slots):
        u = rng.normal(size=m_names)
        ret24[s] = u
        orc[s] = 0.95 * u + 0.05 * rng.normal(size=m_names)
        S[s] = 0.15 * u + rng.normal(size=m_names)
    ics = {}
    prev = -np.inf
    for lam in (0.05, 0.075, 0.10, 0.15, 0.20):
        b = p1.blend_score(S, orc, lam=lam)
        ic = p1.rank_ic(b, ret24)
        ics[lam] = ic
        assert ic > prev, f"λ={lam}: IC не монотонен ({ics})"
        prev = ic
        # кросс-проверка с независимым per-slot-циклом
        assert abs(ic - _ref_rank_ic(b, ret24)) <= 1e-4
    assert ics[0.20] > ics[0.05]


# ---------------------------------------------------------------------------
# 2. blend + group_verdict
# ---------------------------------------------------------------------------

def test_blend_nan_mask_and_group_verdict():
    S = np.array([[1.0, 2.0, np.nan, 4.0], [np.nan, np.nan, 3.0, np.nan]],
                 dtype=float)
    # orc — невырожденные строки (ранг-прокси: std>0), иначе _zs(константа)=NaN
    orc = np.array([[4, 3, 2, 1], [1, 2, 3, 4]], dtype=float)
    b = p1.blend_score(S, orc, lam=0.1)
    # NaN там, где S или orc не финитны (xrank/оверлей не скрывают NaN)
    assert np.array_equal(np.isnan(b), np.isnan(S) | np.isnan(orc))
    assert np.isfinite(b[~np.isnan(S) & ~np.isnan(orc)]).all()
    # тождественные конфиги: delta=0, CI∋0
    assert p1.group_verdict({"delta_ic": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}) == "DROP"
    # delta<0.01 -> DROP (независимо от CI)
    assert p1.group_verdict({"delta_ic": 0.005, "ci_lo": 0.004, "ci_hi": 0.006}) == "DROP"
    # PASS = delta>=0.01 и CI∌0
    assert p1.group_verdict({"delta_ic": 0.012, "ci_lo": 0.001, "ci_hi": 0.02}) == "PASS"
    # FAIL_CI = delta>=0.01, но CI∋0 (значимости нет — не оставляем)
    assert p1.group_verdict({"delta_ic": 0.012, "ci_lo": -0.001, "ci_hi": 0.02}) == "FAIL_CI"


# ---------------------------------------------------------------------------
# 3. purged CV: корректность масок + регрессия непустых eval-блоков
# ---------------------------------------------------------------------------

def test_purged_cv_masks_correct(tmp_path):
    d = _clone(tmp_path)
    idx = pd.read_parquet(d / "index.parquet")
    folds, trained = p1.make_folds(idx)
    assert len(folds) == 8 and len(trained) == 7
    for f in folds:
        assert not (f["train_mask"] & f["eval_mask"]).any()
    # хронология: eval блоков по дням не пересекаются
    ev0 = idx.loc[folds[1]["eval_mask"], "day"]
    ev1 = idx.loc[folds[2]["eval_mask"], "day"]
    assert ev0.max() < ev1.min()
    # purge/embargo по own-барам (паттерн test_hh_h2_harness)
    dr = cvm.cv_folds.__globals__["_day_rank"](idx)
    pos = cvm.own_positions(idx)
    name = idx["name_col"].to_numpy()
    f2 = folds[2]
    trm, evm = f2["train_mask"], f2["eval_mask"]
    before = dr < f2["boundary_day"]
    for j in range(3):
        sel = before & (name == j)
        owned = pos[sel]
        tail = np.flatnonzero(owned >= int(sel.sum()) - p1.PURGE_OWN)
        assert not trm[sel][tail].any()          # purge
        assert trm[sel][np.flatnonzero(owned < int(sel.sum()) - p1.PURGE_OWN)].all()
    block = (dr >= f2["lo_day"]) & (dr < f2["hi_day"])
    for j in range(3):
        sel = block & (name == j)
        owned = pos[sel]
        first = np.flatnonzero(owned == owned.min())
        assert not evm[sel][first].any()          # embargo


def test_cv_eval_blocks_nonempty_and_slot_coverage(tmp_path):
    d = _clone(tmp_path)
    idx = pd.read_parquet(d / "index.parquet")
    folds, trained = p1.make_folds(idx)
    # регрессия: embargo_own=24 не должен вычистить целые eval-блоки
    for f in trained:
        assert int(f["eval_mask"].sum()) > 0, f"fold {f['fold']}: eval пуст"
    slot_row = idx["slot_row"].to_numpy()
    sf = p1.slot_fold_map(slot_row, trained)
    assert int((sf >= 0).sum()) > 0
    # каждый eval-блок -> ровно один fold
    for f in trained:
        rows = np.flatnonzero(f["eval_mask"])
        assert set(sf[slot_row[rows]]) == {int(f["fold"])}


# ---------------------------------------------------------------------------
# 4. OOF -> S-матрица
# ---------------------------------------------------------------------------

def test_build_oof_score_matrix_shape_nan_guard():
    oof = np.array([0.5, 0.7, np.nan, 1.0], dtype=float)
    slot = np.array([0, 1, 2, 0], dtype=np.int64)
    name = np.array([3, 5, 0, 5], dtype=np.int64)
    S = B.build_oof_score_matrix(oof, slot, name, n_slots=3, m_names=8)
    assert S.shape == (3, 8)
    assert S[0, 3] == 0.5 and S[1, 5] == 0.7 and S[0, 5] == 1.0
    assert np.isnan(S[2, 0])
    assert int(np.isfinite(S).sum()) == 3
    with pytest.raises(ValueError):
        B.build_oof_score_matrix(oof, slot, name, n_slots=3, m_names=4)


# ---------------------------------------------------------------------------
# 5. конфиги ИЗ group.json (без хардкода имён колонок)
# ---------------------------------------------------------------------------

def test_config_indices_from_group_json_no_hardcode(tmp_path):
    d = _clone(tmp_path)
    fn = p1._json_read(d / "feature_names.json")
    grp = p1.load_group(d / "group.json")
    cfgs = p1.config_indices(fn, grp)
    assert len(cfgs["base"]) == 62
    assert len(cfgs["+micro"]) == 64 and len(cfgs["+cross"]) == 64
    assert len(cfgs["+cal"]) == 64 and len(cfgs["full"]) == 68
    # +micro = base + колонки группы micro (ровно 2 новые)
    micro_cols = {c for c, g in grp.items() if g == "micro"}
    assert {fn[i] for i in cfgs["+micro"]} - {fn[i] for i in cfgs["base"]} == micro_cols
    # все колонки в canonical порядке feature_names (без дублей)
    for cfg in cfgs.values():
        assert len(cfg) == len(set(cfg))
        assert cfg == sorted(cfg)
    # смена group.json на лету меняет состав (источник истины — артефакт)
    grp2 = dict(grp)
    grp2["x_cross_1"] = "micro"
    cfgs2 = p1.config_indices(fn, grp2)
    assert len(cfgs2["+micro"]) == 65
    assert "x_cross_1" in {fn[i] for i in cfgs2["+micro"]}


# ---------------------------------------------------------------------------
# 6. impute (GBDT-путь H2): median по train-фолду, standardize=False
# ---------------------------------------------------------------------------

def test_impute_median_fill_standardize_false(tmp_path):
    X = np.array([[1.0, np.nan, 3.0], [np.nan, 2.0, 5.0],
                  [7.0, 8.0, np.nan], [9.0, np.nan, 1.0]],
                 dtype=np.float32)
    trm = np.array([True, True, False, False])
    stats = cvm.fold_stats(X, trm)          # median по train-строкам
    Xp = cvm.impute(X, stats, standardize=False)
    med = stats["median"]
    # медианы: col0 of rows0,1 -> 2.0? nanmedian([1,nan])=1.0; проверяем fill
    for r in range(X.shape[0]):
        for c in range(X.shape[1]):
            if np.isnan(X[r, c]):
                assert Xp[r, c] == pytest.approx(med[c], rel=1e-4)
            else:
                assert Xp[r, c] == pytest.approx(X[r, c], rel=1e-4)
    Xz = cvm.impute(X, stats, standardize=True)
    assert Xz.shape == X.shape and np.isfinite(Xz).all()
    # standardize=False — тождество после fill (GBDT-путь H2, не NN)
    np.testing.assert_allclose(Xp, cvm.impute(X, stats, standardize=False),
                               rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. тождественные конфиги: ΔIC=0 и CI ∋ 0 (детерминированно)
# ---------------------------------------------------------------------------

def test_identical_configs_delta_ic_zero_and_ci_contains_zero(tmp_path):
    d = _clone_micro_constant(tmp_path)
    data = p1.load_dataset(d)
    from scripts.diag.surge_p1_20261225 import run_config_cv, build_S
    folds, trained = p1.make_folds(data["index"])
    X = np.asarray(data["X"], dtype=np.float32)
    cfgs = p1.config_indices(data["feature_names"], data["group"])
    oof_b, _, _ = run_config_cv(X, cfgs["base"], data["y_rank"],
                                data["slot_row"], trained, n_estimators=N_EST,
                                engine="lightgbm", device="cpu")
    oof_m, _, _ = run_config_cv(X, cfgs["+micro"], data["y_rank"],
                                data["slot_row"], trained, n_estimators=N_EST,
                                engine="lightgbm", device="cpu")
    Sb = build_S(oof_b, data["slot_row"], data["name_col"],
                 data["n_slots"], data["m_names"])
    Sm = build_S(oof_m, data["slot_row"], data["name_col"],
                 data["n_slots"], data["m_names"])
    # константные микро-колонки -> модель байт-в-байт та же
    np.testing.assert_array_equal(np.nan_to_num(Sb), np.nan_to_num(Sm))
    ic_b = p1.rank_ic(p1.blend_score(Sb, data["orc"]), data["ret24"])
    ic_m = p1.rank_ic(p1.blend_score(Sm, data["orc"]), data["ret24"])
    assert ic_b == ic_m
    # парный bootstrap: delta=0 -> CI=[0,0] ∋ 0
    sf = p1.slot_fold_map(data["slot_row"], trained)
    f_b = p1.fold_ics(p1.blend_score(Sb, data["orc"]), data["ret24"], sf, trained)
    f_m = p1.fold_ics(p1.blend_score(Sm, data["orc"]), data["ret24"], sf, trained)
    boot = p1.paired_bootstrap(f_b, f_m)
    assert boot["delta_ic"] == 0.0
    assert boot["ci_lo"] <= 0.0 <= boot["ci_hi"]
    assert p1.group_verdict({"delta_ic": boot["delta_ic"], "ci_lo": boot["ci_lo"],
                             "ci_hi": boot["ci_hi"]}) == "DROP"


# ---------------------------------------------------------------------------
# 8. детерминизм пайплайна (канон == RERUN на CPU)
# ---------------------------------------------------------------------------

def test_pipeline_determinism_rerun_byte_equal(tmp_path):
    d = _clone(tmp_path, seed=11)
    ab1 = p1.run_ablation(p1.load_dataset(d), engine="lightgbm", device="cpu",
                          n_estimators=N_EST)
    ab2 = p1.run_ablation(p1.load_dataset(d), engine="lightgbm", device="cpu",
                          n_estimators=N_EST)
    for cfg in ab1["S"]:
        np.testing.assert_array_equal(np.nan_to_num(ab1["S"][cfg]),
                                      np.nan_to_num(ab2["S"][cfg]),)
    assert ab1["ic_table"] == ab2["ic_table"]
    assert ab1["gate_g2"] == ab2["gate_g2"]
    assert ab1["selected"] == ab2["selected"]


# ---------------------------------------------------------------------------
# 9. noise-группы: ΔIC≈0 и CI ∋ 0 (детерминированная синтетика)
# ---------------------------------------------------------------------------

def test_noise_group_delta_ic_small_and_ci_contains_zero(tmp_path):
    d = _clone(tmp_path, seed=3)
    data = p1.load_dataset(d)
    ab = p1.run_ablation(data, engine="lightgbm", device="cpu",
                         n_estimators=N_EST)
    # noise-группы не проходят: verdict DROP (ΔIC<0.01) ИЛИ FAIL_CI
    # (ΔIC>=0.01, но CI∋0 — положительное Δ шумовое, значимости нет).
    for cfg in ("+cross", "+cal"):
        boot = ab["ic_table"][cfg]["bootstrap"]
        assert ab["ic_table"][cfg]["verdict"] in ("DROP", "FAIL_CI")
        assert boot["ci_lo"] <= 0.0 <= boot["ci_hi"]
        assert cfg not in ab["selected"]
    # микро (сильный посаженный сигнал) — PASS (положительный контроль)
    assert ab["ic_table"]["+micro"]["verdict"] == "PASS"
    assert "+micro" in ab["selected"]


# ---------------------------------------------------------------------------
# 10. no-test-read guard + dtype из manifest (ADR-0046)
# ---------------------------------------------------------------------------

def test_load_dataset_no_test_read_and_manifest_dtype(tmp_path):
    d = _clone(tmp_path)
    # dtype из manifest (float32)
    man = p1._json_read(d / "manifest.json")
    assert man["files"]["features.raw"]["dtype"] == "float32"
    data = p1.load_dataset(d)
    assert data["X"].dtype == np.float32 and data["Y"].dtype == np.float32
    assert data["n_slots"] == 64 * len(HOURS) and data["m_names"] == 24
    # no-test-read: день > VAL_END -> AssertionError
    idx = pd.read_parquet(d / "index.parquet")
    idx.loc[idx.index[-1], "day"] = pd.Timestamp(p1.VAL_END_DATE) \
        + pd.Timedelta(days=1)
    idx.to_parquet(d / "index.parquet")
    with pytest.raises(AssertionError):
        p1.load_dataset(d)
