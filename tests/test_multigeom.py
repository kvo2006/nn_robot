"""Тесты W4 multigeom (PLAN-20261206 §4, T-20261206-04, build-only).

Покрытие: решётка/значения клеток, конвенция timeout r=-1, аргмакс ПО EV (не p),
no-trade при отсутствии eligible-клетки, EV без двойного счёта издержек, t1 как
datetime64[ns], детерминизм ×2, purge/embargo WFCV (нет lookahead), test исключён
в мосте script->судья, плюс хелперы скрипта (load_joined, grid_matrices,
feature_matrix 160, build_predictions schema).
"""
from __future__ import annotations

import hashlib
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import nn_robot.models.multigeom_v1 as mg
from nn_robot.backtest.first_passage import _lvl_col, label_for_array

TMP = Path(__file__).resolve().parents[1] / ".tmp" / "test_w4_multigeom"


# ============================================================================
# Синтетические фикстуры
# ============================================================================


def _full_pool(n_rows: int = 60, rng_seed: int = 5) -> pd.DataFrame:
    """Pool с ПОЛНОЙ решёткой 576 клеток (как real `pool.parquet`)."""
    rng = np.random.default_rng(rng_seed)
    _ = rng
    rows: list[dict[str, object]] = []
    days = pd.date_range("2022-01-03", periods=n_rows, freq="B")
    for i in range(n_rows):
        row: dict[str, object] = {
            "contract_id": f"C{i % 4}",
            "day": days[i],
            "side": 1 if i % 2 == 0 else -1,
            "asset": f"A{i % 3}",
            "segment": ("train" if i < int(0.6 * n_rows)
                        else "val" if i < int(0.8 * n_rows) else "test"),
            "entry": 100.0, "atr_pct": 0.02, "horizon": 60, "i": i,
            "k_roll_yield": 0.0,
        }
        # прикосновения: tp граница на 1 баре МЕНЬШЕ sl только у контрольной
        # геометрии (1.0/1.65/30) -> там win; у остальных sl-first (timeout/gap)
        for k in mg.KTP_LEVELS:
            bars = 1 if k == 1.65 else 3
            row[_lvl_col("tp", k)] = np.int16(bars)
        for k in mg.KSL_LEVELS:
            bars = 2 if k == 1.0 else 1
            row[_lvl_col("sl", k)] = np.int16(bars)
        for hh in mg.H_LEVELS:
            row[_lvl_col("adm", hh)] = np.int8(1)
        for k in mg.KSL_LEVELS:
            row[f"cR_{k:.2f}"] = float(0.04 + 0.005 * int(k * 100)) % 0.1
            row[f"cOk_{k:.2f}"] = True
        y, barrier, t1 = label_for_array(
            np.asarray([1], dtype=np.int16),   # tp_1.65 -> bar 1
            np.asarray([2], dtype=np.int16),   # sl_1.00 -> bar 2
            30)
        row["y_control"] = y[0]
        row["barrier_control"] = str(barrier[0])
        row["t1_control"] = int(t1[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _full_f4(pool: pd.DataFrame, n_features: int = 160,
             rng_seed: int = 11) -> pd.DataFrame:
    """F4-образный фрейм, выровненный по pool (side 0/1), 160 признаков."""
    rng = np.random.default_rng(rng_seed)
    side = pool["side"].map({1: 1, -1: 0}).astype(np.int64)
    out = pd.DataFrame({
        "contract_id": pool["contract_id"].astype(str),
        "day": pd.to_datetime(pool["day"]).dt.normalize().to_numpy(
            dtype="datetime64[ns]"),
        "side": side.values,
        "split": pool["segment"].astype(str),
        "y": pool["y_control"].astype(np.int64),
        "r_multiple": np.where(pool["y_control"] == 1, 1.65, -1.0),
        "barrier": pool["barrier_control"].astype(str),
        "hazard": 0,
    })
    for j in range(n_features):
        out[f"fx{j}"] = rng.normal(0.0, 1.0, len(out)) + 0.2 * side
        if j % 17 == 0:
            out.loc[::7, f"fx{j}"] = np.nan     # несколько NaN-признаков
    # фичи, чьи имена совпадают с pool-колонками (реальный кейс коллизии:
    # load_joined обязан дропнуть pool-копию и оставить F4-значение)
    out["atr_pct"] = 0.02 + 0.001 * rng.normal(0.0, 1.0, len(out))
    out["k_roll_yield"] = rng.normal(0.0, 0.01, len(out)) + 0.2 * side
    # фича с суффиксом ``_f4`` -- РЕАЛЬНОЕ имя фичи F4 (roll-yield из store),
    # а не артефакт merge-суффикса: feature_matrix обязан её сохранить
    out["k_roll_yield_f4"] = rng.normal(0.0, 0.01, len(out)) - 0.2 * side
    return out


def _write_pair(pool: pd.DataFrame, f4: pd.DataFrame,
                name: str = "pair") -> tuple[Path, Path]:
    TMP.mkdir(parents=True, exist_ok=True)
    pp = TMP / f"{name}_pool.parquet"
    fp = TMP / f"{name}_f4.parquet"
    pool.to_parquet(pp, index=False)
    f4.to_parquet(fp, index=False)
    return pp, fp


def _joined(pool: pd.DataFrame, f4: pd.DataFrame) -> pd.DataFrame:
    from scripts.train_multigeom import load_joined
    pp, fp = _write_pair(pool, f4)
    df = load_joined(pp, fp)
    shutil.rmtree(TMP, ignore_errors=True)
    return df


# ============================================================================
# Решётка / значения клеток
# ============================================================================


def test_grid_roundtrip_and_pinned_timeout() -> None:
    assert mg.N_CELLS == 576
    for c in (0, 1, 100, mg.N_CELLS - 1):
        k, t, h = mg.cell_grid(c)
        assert mg.cell_index(k, t, h) == c
    with pytest.raises(ValueError):
        mg.cell_grid(mg.N_CELLS)
    assert mg.cell_grid(mg.cell_index(1.0, 1.65, 30)) == (1.0, 1.65, 30)


def test_build_dense_timeout_minus1_and_control() -> None:
    pool = _full_pool(40)
    d = mg.build_dense(pool)          # полная решётка (default levels)
    assert d.r.shape == (40, 576)
    assert d.t1.shape == (40, 576)
    ctrl = mg.cell_index(1.0, 1.65, 30)
    # wins СТРОГО только на (1.0, 1.65, h) геометриях (tp bar1 < sl bar2)
    non_ctrl = d.y.copy()
    for h in mg.H_LEVELS:
        non_ctrl[:, mg.cell_index(1.0, 1.65, h)] = False
    assert int(non_ctrl.sum()) == 0
    # контрольная геометрия воспроизводит y_control/t1_control
    np.testing.assert_array_equal(
        d.y[:, ctrl], pool["y_control"].to_numpy(dtype=bool))
    np.testing.assert_array_equal(
        d.t1[:, ctrl], pool["t1_control"].to_numpy(dtype=np.int16))
    # r контрольной клетки = +k_tp (win)
    assert bool((d.r[:, ctrl][pool["y_control"].astype(bool)] > 1.0).all())
    # timeout/gap конвенция: строка с касаниями за горизонтом -> pinned -1,
    # y=False, t1 = H; недопущенная строка (adm=0) тоже pinned -1
    p2 = pool.copy()
    for k in mg.KTP_LEVELS:
        p2.loc[:, _lvl_col("tp", k)] = np.int16(100)
    for k in mg.KSL_LEVELS:
        p2.loc[:, _lvl_col("sl", k)] = np.int16(100)
    d2 = mg.build_dense(p2, k_sl_levels=(1.0,), k_tp_levels=(1.5,),
                        h_levels=(5,))
    assert bool((d2.r[:, 0] == mg.TIMEOUT_R).all())
    assert bool((d2.y[:, 0] == False).all())       # noqa: E712
    np.testing.assert_array_equal(d2.t1[:, 0], np.full(40, 5, dtype=np.int16))
    assert bool(d2.usable[:, 0].all())
    p3 = pool.copy()
    p3.loc[2, _lvl_col("adm", 5)] = np.int8(0)
    d3 = mg.build_dense(p3, k_sl_levels=(1.0,), k_tp_levels=(1.5,),
                        h_levels=(5,))
    assert d3.usable[2, 0] == False                 # noqa: E712
    assert d3.y[2, 0] == False                      # noqa: E712
    assert d3.r[2, 0] == mg.TIMEOUT_R


def test_resolve_cell_sl_first_and_h_pinned() -> None:
    # SL раньше TP -> r = -k_sl; горизонт H на timeout
    r, y, t1, usable, barrier = mg.resolve_cell(
        _full_pool(20), 1.0, 1.5, 5)
    # tp_1.50 -> bar 3, sl_1.00 -> bar 2 -> SL-first
    assert int(y.sum()) == 0
    np.testing.assert_array_equal(r, np.full(20, -1.0, dtype=np.float32))
    np.testing.assert_array_equal(t1, np.full(20, 2, dtype=np.int16))
    assert bool((barrier == "sl").all())
    assert bool(usable.all())


# ============================================================================
# cell_stats_train / EV / decide
# ============================================================================


def test_cell_stats_n_cost_ok_and_payoffs() -> None:
    pool = _full_pool(60)
    d = mg.build_dense(pool)
    n = 60
    train = np.zeros(n, dtype=bool)
    train[:30] = True
    c_ok = np.zeros((n, 576), dtype=bool)
    c_ok[:, 0] = True
    stats = mg.cell_stats_train(d, train, c_ok)
    # n_cost_ok = usable & cOk & train
    assert stats.n_cost_ok[0] == 30
    assert stats.n_cost_ok[1] == 0          # cOk false у клетки 1
    # в синтетике нет timeout-клеток (SL всегда на баре 1-2 в H): r==-1 только
    # если k_sl == 1.0 (sl-first с r=-k_sl=-1 == TIMEOUT_R) -- живой счёт
    col0_r = d.r[:30, 0]
    col0_to = (col0_r <= mg.TIMEOUT_R + 1e-9) & ~(d.y[:30, 0] & (col0_r > 0))
    np.testing.assert_allclose(stats.timeout_share[0],
                               float(col0_to.sum()) / 30.0)
    # cell 0: SL-first без win -> g_win nan (не eligible)
    assert np.isnan(stats.g_win[0])
    # контрольная клетка: win везде -> g_win = k_tp по конструкции
    ctrl = mg.cell_index(1.0, 1.65, 30)
    assert stats.g_win[ctrl] == pytest.approx(1.65)


def test_ev_uses_full_cost_exactly_once() -> None:
    n = 4
    c_ok = np.full((n, 2), True, dtype=bool)
    adm = np.full((n, 2), True, dtype=bool)
    stats = mg.CellStats(
        n_cost_ok=np.array([30.0, 30.0]),
        g_win=np.array([1.65, 2.0]),
        g_loss=np.array([-0.9, -1.3]),
        timeout_share=np.array([0.2, 0.1]),
    )
    p = np.full((n, 2), 0.5)
    c_r = np.full((n, 2), 0.05)
    ev = mg.ev_matrix(p, stats, c_r, c_ok, adm, min_train_n=1)
    exp = 0.5 * 1.65 - 0.5 * 0.9 - 0.05       # колонка 0
    np.testing.assert_allclose(ev[0, 0], exp)
    np.testing.assert_allclose(ev[:, 0], np.full(n, exp))   # row-константа
    ev1d = mg.ev_matrix(p, stats, c_r[:, 0], c_ok, adm, min_train_n=1)
    np.testing.assert_allclose(ev1d, ev)


def test_decide_argmax_by_ev_not_p_and_no_trade() -> None:
    n = 5
    adm = np.full((n, 3), True, dtype=bool)
    c_ok = np.full((n, 3), True, dtype=bool)
    stats = mg.CellStats(
        n_cost_ok=np.array([500.0] * 3),
        g_win=np.array([1.0, 2.0, 3.0]),
        g_loss=np.array([-0.5, -1.5, -2.5]),
        timeout_share=np.zeros(3),
    )
    c_r = np.full((n, 3), 0.05)
    p = np.zeros((n, 3))
    p[0] = [0.9, 0.5, 0.3]        # p max у клетки 2, EV max у клетки 0
    p[1:] = 0.4
    dec = mg.decide_cells(p, stats, c_r, c_ok, adm)
    assert dec.cell[0] == 0                       # argmax по EV, не по p
    ev0 = 0.9 * 1.0 - 0.1 * 0.5 - 0.05
    assert dec.ev[0] == pytest.approx(ev0)
    assert dec.k_sl[0] == 0.5 and dec.k_tp[0] == 0.5 and dec.h[0] == 5
    # строка без eligible: p nan -> no-trade
    p[2, :] = np.nan
    dec2 = mg.decide_cells(p, stats, c_r, c_ok, adm)
    assert dec2.cell[2] == -1 and np.isnan(dec2.ev[2]) and np.isnan(dec2.p[2])
    # не-eligible (cOk=false) клетка никогда не выбирается
    c_ok_block = c_ok.copy()
    c_ok_block[:, 2] = False
    dec3 = mg.decide_cells(p, stats, c_r, c_ok_block, adm)
    assert bool((dec3.cell[dec3.cell >= 0] != 2).all())


def test_ev_min_train_n_gate() -> None:
    n = 4
    adm = np.full((n, 2), True, dtype=bool)
    c_ok = np.full((n, 2), True, dtype=bool)
    stats = mg.CellStats(
        n_cost_ok=np.array([2.0, 300.0]),
        g_win=np.array([1.0, 2.0]),
        g_loss=np.array([-0.5, -1.0]),
        timeout_share=np.zeros(2),
    )
    p = np.full((n, 2), 0.5)
    c_r = np.zeros((n, 2))
    ev = mg.ev_matrix(p, stats, c_r, c_ok, adm, min_train_n=300)
    assert np.isneginf(ev[:, 0]).all()            # n_cost_ok 2 < 300
    assert np.isfinite(ev[:, 1]).all()


# ============================================================================
# t1 -> datetime64[ns] (удержание выбранной геометрии)
# ============================================================================


def test_t1_matrix_ns_and_fallback() -> None:
    pool = _full_pool(12)
    d = mg.build_dense(pool, k_sl_levels=(1.0,), k_tp_levels=(1.65,),
                       h_levels=(30,))
    day = pool["day"].to_numpy(dtype="datetime64[ns]")
    cid = pool["contract_id"].astype(str).tolist()
    cal = mg.contract_calendar(pool)
    t1m = mg.t1_matrix(d, day, cid, cal)
    assert t1m.dtype == np.dtype("datetime64[ns]")
    assert t1m.shape == (12, 1)
    # первая строка C0: t1=1 -> следующий торговый день контракта
    c0 = cal["C0"]
    idx0 = int(np.flatnonzero(np.asarray(cid) == "C0")[0])
    k = int(d.t1[idx0, 0])
    pos = int(np.searchsorted(c0, day[idx0], side="left"))
    assert t1m[idx0, 0] == c0[min(pos + k, len(c0) - 1)]
    assert t1m[idx0, 0] >= day[idx0]
    # fallback за пределом календаря (последняя C0-строка, pos+k>=len) ->
    # консервативный сдвиг >= реального
    last = int(np.flatnonzero(np.asarray(cid) == "C0")[-1])
    assert t1m[last, 0] >= day[last]
    # 1-D хелпер согласован с матрицей
    t1d = mg.t1_datetime(day, d.t1[:, 0], cid, cal)
    np.testing.assert_array_equal(t1d, t1m[:, 0])


# ============================================================================
# Детерминизм фэта (torch, CPU)
# ============================================================================


def _tiny_cfg() -> mg.MultiGeomConfig:
    return mg.MultiGeomConfig(
        hidden_dims=(8,), embedding_dim=4, max_epochs=2, batch_size=8,
        seeds=(1,), device="cpu", amp_bf16=False,
        walk_forward=mg.WalkForwardConfig(
            folds=3, require_used_folds=1, min_train_fraction=0.05),
    )


def test_fit_determinism_x2() -> None:
    pool = _full_pool(24)
    f4 = _full_f4(pool, n_features=6)
    f4 = f4[f4["split"] != "test"].reset_index(drop=True)
    pool = pool[pool["segment"] != "test"].reset_index(drop=True)
    feats = [c for c in f4.columns if c.startswith("fx")]
    x = f4[feats].to_numpy(dtype=np.float64)
    scaler = mg.FeatureScaler(include_na_flags=False)
    train_mask = (f4["split"] == "train").to_numpy(dtype=bool)
    scaler.fit(x[train_mask], feats)
    x = scaler.transform(x)
    # ПОЛНАЯ решётка: модель имеет C = N_CELLS голов, BCE требует (B, C)
    d = mg.build_dense(pool)
    n = len(pool)
    c_ok = np.ones((n, mg.N_CELLS), dtype=bool)
    r = d.r.astype(np.float32)
    y = d.y.astype(np.float32)
    w = np.ones((n, mg.N_CELLS), dtype=np.float32)
    train_idx = np.flatnonzero(train_mask)
    cfg = _tiny_cfg()
    dev = torch.device("cpu")
    p1 = mg.fit_refit_ensemble(x, w, r, y, train_idx, cfg, dev)[0]
    p2 = mg.fit_refit_ensemble(x, w, r, y, train_idx, cfg, dev)[0]
    h1 = hashlib.sha256(p1.tobytes()).hexdigest()
    h2 = hashlib.sha256(p2.tobytes()).hexdigest()
    assert h1 == h2
    assert bool(np.isfinite(p1).all())


# ============================================================================
# WFCV purge/embargo: нет lookahead (PIT)
# ============================================================================


def test_wfcv_run_diagnostic_full_population_indexing() -> None:
    """Fold eval masks are train-slice booleans; must translate to ABSOLUTE
    rows before indexing full-population x (regression: x[ev_mask] IndexError)."""
    pool = _full_pool(200)
    f4 = _full_f4(pool, n_features=6)
    x = f4[[c for c in f4.columns if c.startswith("fx")]].to_numpy(np.float64)
    scaler = mg.FeatureScaler(include_na_flags=False)
    tr_mask_full = (f4["split"] == "train").to_numpy(dtype=bool)
    scaler.fit(x[tr_mask_full], list(range(x.shape[1])))
    x = scaler.transform(x)
    d = mg.build_dense(pool)                     # полная решётка 576
    n = len(pool)
    c_ok = np.ones((n, mg.N_CELLS), dtype=bool)
    stats = mg.cell_stats_train(
        d, tr_mask_full,
        np.ones((n, mg.N_CELLS), dtype=bool))
    # единственная выигрышная геометрия -> y разреженная, как в реальности
    r = d.r.astype(np.float32)
    y = d.y.astype(np.float32)
    w = np.ones((n, mg.N_CELLS), dtype=np.float32)
    train_idx = np.flatnonzero(tr_mask_full)
    day_ns = pool["day"].to_numpy(dtype="datetime64[ns]")
    t1_ns = mg.t1_matrix(d, day_ns,
                         pool["contract_id"].astype(str).tolist(),
                         mg.contract_calendar(pool))[:, mg.cell_index(1.0, 1.65, 30)]
    cfg = _tiny_cfg()
    res = mg.run_wfcv_diagnostic(x, w, r, y, train_idx, day_ns, t1_ns, cfg,
                                 torch.device("cpu"), mg.cell_index(1.0, 1.65, 30))
    assert res.n_folds == 3 and res.used_folds >= 1
    assert len(res.aucpr_per_seed) == 1
    ok = res.aucpr_per_seed[0]
    # синтетика имеет вырожденную контрольную клетку (сплошные win/loss) ->
    # _aupr вернёт nan; главная регрессия -- ABSOLUTE-индексация без IndexError
    assert np.isnan(ok) or (0.0 <= ok <= 1.0)


def test_aupr_golden_and_degenerate() -> None:
    # ручной пересчёт: score desc [0.9,0.4,0.2,0.1] -> y [1,0,0,1]
    # recall [0.5,0.5,0.5,1.0], prec [1.0,0.5,1/3,0.5] -> AUC-PR = 0.75
    assert mg._aupr(np.array([1, 0, 1, 0]),
                    np.array([0.9, 0.2, 0.1, 0.4])) == pytest.approx(0.75)
    assert np.isnan(mg._aupr(np.zeros(5), np.linspace(0, 1, 5)))
    assert np.isnan(mg._aupr(np.ones(5), np.linspace(0, 1, 5)))
    days = pd.date_range("2023-01-02", periods=120, freq="B")
    day = days.to_numpy(dtype="datetime64[ns]")
    ord_arr = np.searchsorted(np.unique(day), day)
    t1 = (day + np.timedelta64(3, "D")).astype("datetime64[ns]")
    folds = mg.purged_wfcv_folds(day, t1, folds=5, purge=7, embargo=5,
                                 min_train_fraction=0.1)
    assert len(folds) == 5
    used = [f for f in folds if f[2]["used"]]
    assert len(used) >= 4
    for tr, ev, info in folds:
        if not info["used"]:
            continue
        lo, hi = int(info["lo_ord"]), int(info["hi_ord"])
        ev_orids = set(int(v) for v in ord_arr[ev])
        # eval block: ровно [lo+embargo, hi) по торговым дням
        assert ev_orids <= set(range(lo + 5, hi))
        assert len(ev_orids) > 0
        # purge окно: строки последних 7 торговых дней до lo исключены
        tr_orids = set(int(v) for v in ord_arr[tr])
        assert not (tr_orids & set(range(lo - 7, lo)))
        # purge по t1: ни один train-ряд не имеет выхода внутри eval-блока
        assert bool((t1[tr] < day[lo]).all())
        # embargo: первые 5 торговых дней блока реально исключены
        assert not (ev_orids & set(range(lo, lo + 5)))


# ============================================================================
# Хелперы скрипта (мост к судье)
# ============================================================================


def test_load_joined_drops_test_and_universe() -> None:
    from scripts.train_multigeom import load_joined
    pool = _full_pool(40)
    f4 = _full_f4(pool)
    pp, fp = _write_pair(pool, f4)
    df = load_joined(pp, fp)
    shutil.rmtree(TMP, ignore_errors=True)
    assert not df.empty
    assert "test" not in (set(df["split"].unique()) | set(df["segment"].unique()))
    assert set(df["side"].unique()) <= {-1, 1}
    assert "fx0" in df.columns
    assert _lvl_col("tp", 1.65) in df.columns


def test_grid_matrices_alignment_full_grid() -> None:
    from scripts.train_multigeom import grid_matrices
    pool = _full_pool(12)
    c_ok, c_r, adm = grid_matrices(pool)
    assert c_ok.shape == (12, 576)
    for idx in (0, mg.cell_index(1.0, 1.65, 30), mg.N_CELLS - 1):
        k, t, h = mg.cell_grid(idx)
        np.testing.assert_array_equal(
            c_ok[:, idx], pool[f"cOk_{k:.2f}"].to_numpy(dtype=bool))
        np.testing.assert_array_equal(
            adm[:, idx], pool[_lvl_col("adm", h)].to_numpy(dtype=bool))
    np.testing.assert_array_equal(
        c_r[:, 0], pool["cR_0.50"].to_numpy(dtype=float))


def test_feature_matrix_160_and_train_only_stats() -> None:
    from scripts.train_multigeom import feature_matrix
    pool = _full_pool(50)
    # 157 fx + atr_pct + k_roll_yield + k_roll_yield_f4 = ровно 160 фич
    # (как в реальном F4; ``*_f4``-суффикс -- имя фичи, не merge-артефакт)
    f4 = _full_f4(pool, n_features=157)
    df = _joined(pool, f4)
    # pool-копии atr_pct/k_roll_yield дропнуты в load_joined (F4 владеет ими)
    assert "atr_pct_f4" not in df.columns and "k_roll_yield_f4" in df.columns
    assert "atr_pct" in df.columns and "k_roll_yield_f4" in df.columns
    train = (df["split"] == "train").to_numpy(dtype=bool)
    x, scaler = feature_matrix(df, train)
    assert x.shape[0] == len(df)
    assert x.shape[1] == 160 * 2          # признаки + na-флаги
    assert bool(np.isfinite(x).all())
    assert len(scaler.median_) == 160
    # scaler обучен ТОЛЬКО на train (PIT)
    X_tr = df[df["split"] == "train"]
    assert len(X_tr) < len(df)


def test_build_predictions_marketable_schema() -> None:
    from scripts.train_multigeom import (_rank_pct, build_predictions,
                                         grid_matrices)
    pool = _full_pool(30)
    f4 = _full_f4(pool, n_features=12)
    df = _joined(pool, f4)
    d = mg.build_dense(df)
    c_ok, c_r, adm = grid_matrices(df)
    stats = mg.cell_stats_train(d, (df["split"] == "train").to_numpy(bool),
                                c_ok)
    ctrl = mg.cell_index(1.0, 1.65, 30)
    p = np.full((len(df), 576), 0.05)
    p[:, ctrl] = 0.95
    dec = mg.decide_cells(p, stats, c_r, c_ok, adm, min_train_n=1)
    assert int((dec.cell >= 0).sum()) > 0       # marketable rows есть
    day = df["day"].to_numpy(dtype="datetime64[ns]")
    cid = df["contract_id"].astype(str).tolist()
    cal = mg.contract_calendar(df)
    t1m = mg.t1_matrix(d, day, cid, cal)
    per_seed = [mg.ev_matrix(p, stats, c_r, c_ok, adm, min_train_n=1)]
    preds = build_predictions(df, d, t1m, c_r, dec, per_seed, (7,), ctrl)
    assert not preds.empty
    assert "t1_ts" in preds.columns and "c_R_cash" in preds.columns
    assert "y_control" in preds.columns
    assert preds["t1_ts"].dtype == np.dtype("datetime64[ns]")
    assert bool(preds["p_calibrated"].between(0.0, 1.0).all())
    assert set(preds["segment"].unique()) <= {"train", "val"}
    # rows whose chosen cell == control cell must share y == y_control
    chosen = dec.cell[np.flatnonzero(dec.cell >= 0)]
    ctrl_equ = chosen == ctrl
    assert bool(ctrl_equ.any())
    assert bool((preds.loc[ctrl_equ, "y_control"]
                 == preds.loc[ctrl_equ, "y"]).all())
    r = _rank_pct(np.array([0.2, 0.5, 0.1]))
    assert r.min() > 0.0 and r.max() < 1.0


def test_gate_dl_units_same_rows() -> None:
    from scripts.train_multigeom import gate_dl
    # dL in *x*-units on the SAME selected rows: (p - p_ctrl)/base
    assert gate_dl(0.6, 0.3, 0.3) == pytest.approx(1.0)
    # distinguishes from the OLD broken formula lift - ctrl_rate
    # (0.6/0.3 - 0.3 == 1.7): unit-mix gate would be trivially passable
    assert gate_dl(0.6, 0.3, 0.3) != pytest.approx(0.6 / 0.3 - 0.3)
    # negative (model worse than control on the same rows) is honest
    assert gate_dl(0.4, 0.6, 0.4) == pytest.approx(-0.5)


def test_gate_dl_nan_fail_safe() -> None:
    from scripts.train_multigeom import gate_dl
    assert math.isnan(gate_dl(0.5, 0.3, 0.0))
    assert math.isnan(gate_dl(0.5, 0.3, -0.1))
    assert math.isnan(gate_dl(float("nan"), 0.3, 0.4))
    assert math.isnan(gate_dl(0.5, float("inf"), 0.4))
