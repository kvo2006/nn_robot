"""B7 — тесты модуля ``nn_robot.models.bm_b7_ens`` (ансамбль M0a+M0b + политика + судья-форк)
и канон-скрипта ``scripts/diag/bm_b7_20261224.py`` (PLAN-20261221u, пре-рег T-20261221-78
AMEND-1; EXP-20261221-008).  CPU, synthetic-фикстуры, БЕЗ полного датасета, <=12 тестов.

Что проверяем (критерии пре-рега + RULES 7, ADR-0043):
1) ensemble_score: математика (w=1/0 → компонент, только-оба-финитны), валидация w;
2) standard_score / disagreement: стандартизация scale-invariant, |std_a−std_b|;
3) abstain_disagreement: per-slot квантельная маска (conformal), q=0 no-op, min_names;
4) cluster_map_from_sectors: сектор + fallback-кластер (вне 40u);
5) судья-форк B7 all-off == judge v2 бit-in-bit (eq/pos_counts/trades/trade_geo/metrics);
6) судья-форк floor_mode='mtd' + floor == judge v3 floor (бit-in-bit);
7) entry_mask (δ-гейт): замаскированное имя не входит, маска None == v2;
8) cooldown: после выхода имя заблокировано на cooldown_slots, затем снова входит;
9) sizing='magnitude': веса растут с |S−μ| (clip), flat == nav/k;
10) floor_mode='dd21' (T4): пол срабатывает по dd21;
11) floor_mode='two_stage' (T5): стадия-1 (soft) блокирует новые входы без flуша;
12) канон-скрипт guards: n_test=0 / VAL_END / a3df12aa / base=M0b same-day / ΔCI-правила / варианты.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.models import bm_b7_ens as b7
from nn_robot.signal.bm_floor_judge import FLOOR_DEFAULT, judge_hh_floor
from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.hg_portfolio_metrics import VAL_END
from nn_robot.signal.hh_harvest_judge import judge_hh

SCRIPT = (Path(__file__).resolve().parents[1] / "scripts" / "diag" / "bm_b7_20261224.py")
SCRIPT_IS_FILE = SCRIPT.exists()
SCRIPT_TXT = SCRIPT.read_text(encoding="utf-8") if SCRIPT_IS_FILE else ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RNG = np.random.default_rng(0)

DAYS_A = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"),
          pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05"),
          pd.Timestamp("2024-01-08")]
HOURS = list(range(10, 15))
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


def _mk_path(seq, v=1e7):
    out = []
    for b in seq:
        out.append(list(b) + [v] if b is not None else [np.nan] * 5)
    return np.asarray(out, dtype=float)


def _flat(n, p=100.0, v=1e7):
    return _mk_path([(p, p + 0.5, p - 0.5, p)] * n, v=v)


def _hourly_frame(name_ohlcv, days=DAYS_A, hours=None):
    hours = hours or HOURS
    rows = []
    for secid, arr in name_ohlcv.items():
        for i, bar in enumerate(arr):
            o, hi, lo, cl, v = bar
            if not np.isfinite(o):
                continue
            d = days[i // len(hours)]
            rows.append((secid, d.date(), hours[i % len(hours)], o, hi, lo, cl, v, 1.0))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high", "low",
                                     "close", "value", "h_bp"])
    df["day"] = pd.to_datetime(df["day"])
    return df


def _mk_panel_and_ep(name_ohlcv, fill=100.0, days=DAYS_A):
    panel = build_hourly_panels(_hourly_frame(name_ohlcv, days=days))
    ep = {}
    for secid in panel.secids:
        for d in days:
            for hh in HOURS:
                ep[(secid, d, hh)] = fill
    return panel, ep


def _dip_panel(target_mtd=-0.032, months=2):
    days = []
    for mo in range(months):
        base = pd.Timestamp("2024-01-01") + pd.Timedelta(days=mo * 31)
        days += [base + pd.Timedelta(days=i) for i in range(12)]
    n = len(days) * len(HOURS)
    seq = []
    for _ in range(months):
        seq.append((100.0, 100.5, 99.5, 100.0))
        p = 100.0
        for _j in range(15):
            p += target_mtd * 100.0 / 15.0
            seq.append((p, p + 0.6, p - 0.6, p))
        pad = 60 - (len(seq) % 60)
        if pad == 60:
            pad = 0
        for _j in range(pad):
            seq.append((p, p + 0.5, p - 0.5, p))
    seq = seq[:n]
    arr = {"A": _mk_path(seq), "B": _mk_path(seq), "C": _mk_path(seq),
           "D": _mk_path(seq), "E": _mk_path(seq)}
    for nm in NAMES:
        if nm not in arr:
            arr[nm] = _flat(n)
    return _mk_panel_and_ep(arr, days=days)


def _run(panel, ep, scores, judge=b7.judge_hh_b7, **kw):
    S = np.full((panel.n, panel.m), np.nan)
    for nm, val in scores.items():
        col = panel.secids.index(nm)
        S[:, col] = np.asarray(val, dtype=float)
    opts = dict(start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                H=200, signed=False, k=5, liq=True, sl=0.20)
    opts.update(kw)
    return judge(panel, S, entry_map=ep, **opts)


def _top5_scores(top=5):
    return {nm: float(10 - i) for i, nm in enumerate(NAMES[:top])} | {
        nm: 0.0 for nm in NAMES[top:]}


def _core_fields(r):
    return (r.eq, r.pos_counts, r.trades, r.trade_geo, r.metrics, r.costs,
            r.n_entered, r.n_attempts)


# --------------------------------------------------------------------------- #
# 1. ensemble_score: математика + валидация
# --------------------------------------------------------------------------- #

def test_ensemble_score_math():
    Sa = np.full((4, 3), np.nan)
    Sb = np.full((4, 3), np.nan)
    Sa[0, :] = [3.0, -1.0, 2.0]
    Sb[0, :] = [1.0, 1.0, 1.0]
    Sa[1, 0] = 5.0           # только a финитна
    Sb[2, 0] = -2.0          # только b финитна
    w = 0.6
    E = b7.ensemble_score(Sa, Sb, w)
    assert np.isfinite(E[0, :]).all()
    # only-both-finite контракт
    assert not np.isfinite(E[1, 0]) and not np.isfinite(E[2, 0])
    # w=1 → S_a_std; w=0 → S_b_std
    sd_a = b7.nanstd(Sa)
    np.testing.assert_allclose(b7.ensemble_score(Sa, Sb, 1.0)[0, :], Sa[0, :] / sd_a)
    sd_b = b7.nanstd(Sb)
    np.testing.assert_allclose(b7.ensemble_score(Sa, Sb, 0.0)[0, :], Sb[0, :] / sd_b)
    # диапазон w
    with pytest.raises(ValueError):
        b7.ensemble_score(Sa, Sb, 1.1)
    with pytest.raises(ValueError):
        b7.ensemble_score(Sa, Sb, -0.1)


# --------------------------------------------------------------------------- #
# 2. standard_score / disagreement
# --------------------------------------------------------------------------- #

def test_standard_and_disagreement():
    S = np.full((4, 3), np.nan)
    S[0, :] = [2.0, -2.0, 1.0]
    S[1, 0] = 9.0
    std = b7.standard_score(S)
    assert abs(b7.nanstd(std) - 1.0) < 1e-9
    # scale-invariant: S/5 → та же стандартизация
    np.testing.assert_allclose(b7.standard_score(S / 5.0), std)
    Sa = np.full((3, 3), np.nan); Sa[0, :] = [8.0, -8.0, 0.0]
    Sb = np.full((3, 3), np.nan); Sb[0, :] = [1.0, 1.0, 1.0]
    D = b7.disagreement(Sa, Sb)
    assert np.isfinite(D[0, :]).all()
    exp = np.abs(b7.standard_score(Sa)[0, :] - b7.standard_score(Sb)[0, :])
    np.testing.assert_allclose(D[0, :], exp)


# --------------------------------------------------------------------------- #
# 3. abstain_disagreement (conformal-абстенция)
# --------------------------------------------------------------------------- #

def test_abstain_disagreement():
    Sa = np.full((3, 6), np.nan)
    Sb = np.full((3, 6), np.nan)
    Sa[0, :] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0]
    Sb[0, :] = [1.0, 1.0, -1.0, -1.0, -4.0, 4.0]   # idx4 — сильный дизагреемент
    E = b7.ensemble_score(Sa, Sb, 0.5)
    q0 = b7.abstain_disagreement(E, Sa, Sb, q=0.0, min_names=2)
    np.testing.assert_array_equal(np.nan_to_num(q0), np.nan_to_num(E))   # q=0 no-op
    qq = b7.abstain_disagreement(E, Sa, Sb, q=0.5, min_names=2)
    # имя с максимальным |D| замаскировано, остальные целы
    assert not np.isfinite(qq[0, 4])
    assert int(np.isfinite(qq[0]).sum()) == 5
    # слоты с < min_names кандидатов не трогаем
    qq2 = b7.abstain_disagreement(E, Sa, Sb, q=0.5, min_names=7)
    np.testing.assert_array_equal(np.nan_to_num(qq2), np.nan_to_num(E))
    # пустые строки остаются пустыми
    assert int(np.isfinite(qq[1]).sum()) == 0


# --------------------------------------------------------------------------- #
# 4. cluster_map_from_sectors
# --------------------------------------------------------------------------- #

def test_cluster_map_from_sectors():
    secids = ["SBER", "VTBR", "UNKNOWN1", "GAZP"]
    cm = b7.cluster_map_from_sectors(secids, {"SBER": "Финансы", "VTBR": "Финансы",
                                              "GAZP": "НефтьГаз"})
    assert cm["SBER"] == cm["VTBR"] == "Финансы"
    assert cm["GAZP"] == "НефтьГаз"
    assert cm["UNKNOWN1"] == b7._CLUSTER_FALLBACK


# --------------------------------------------------------------------------- #
# 5. судья-форк all-off == judge v2
# --------------------------------------------------------------------------- #

def test_b7_judge_all_off_identical_to_v2():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    scores = {n: (10.0 if n == "A" else 0.0) for n in NAMES}
    r2 = _run(panel, ep, scores, judge=judge_hh, H=4, k=5)
    r7 = _run(panel, ep, scores, H=4, k=5)
    for a, b in zip(_core_fields(r2), _core_fields(r7)):
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(np.nan_to_num(a), np.nan_to_num(b))
        else:
            assert a == b


# --------------------------------------------------------------------------- #
# 6. floor_mode='mtd' == judge v3 floor
# --------------------------------------------------------------------------- #

def test_b7_judge_mtd_identical_to_floor_v3():
    panel, ep = _dip_panel()
    scores = _top5_scores()
    r3 = _run(panel, ep, scores, judge=judge_hh_floor, floor=FLOOR_DEFAULT, H=200)
    r7 = _run(panel, ep, scores, floor_mode="mtd", floor=FLOOR_DEFAULT, H=200)
    for a, b in zip(_core_fields(r3), _core_fields(r7)):
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(np.nan_to_num(a), np.nan_to_num(b))
        else:
            assert a == b
    assert r7.audit["floor_triggers"] >= 1


# --------------------------------------------------------------------------- #
# 7. entry_mask (δ-гейт маской)
# --------------------------------------------------------------------------- #

def test_entry_mask_filters_candidates():
    n = 25
    panel, ep = _mk_panel_and_ep({nm: _flat(n, p=100.0) for nm in NAMES})
    S = np.full((panel.n, panel.m), np.nan)
    sc = {"A": 10.0, "B": 9.0, "C": 8.0}
    for nm in NAMES:
        S[:, panel.secids.index(nm)] = sc.get(nm, 0.0)
    opts = dict(start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"), H=2,
                signed=False, k=5, liq=True, sl=0.20)
    m = np.ones((panel.n, panel.m), dtype=bool)
    m[:, panel.secids.index("A")] = False          # A запрещена
    r_msk = b7.judge_hh_b7(panel, S, entry_map=ep, entry_mask=m, **opts)
    r_no = b7.judge_hh_b7(panel, S, entry_map=ep, entry_mask=None, **opts)
    secids_msk = {g["secid"] for g in r_msk.trade_geo}
    secids_no = {g["secid"] for g in r_no.trade_geo}
    assert secids_msk, "mask-книга пуста"
    assert "A" not in secids_msk and "B" in secids_msk
    assert "A" in secids_no        # без маски A входит


# --------------------------------------------------------------------------- #
# 8. cooldown: блокировка повторного входа после выхода
# --------------------------------------------------------------------------- #

def test_cooldown_blocks_reentry():
    # волна: A растёт первые 12 баров, потом пила — многократные входы/выходы возможны
    n = 3 * len(DAYS_A) * len(HOURS)  # 3 недели
    seq = []
    p = 100.0
    for i in range(n):
        p += 0.8 if (i // 5) % 2 == 0 else -0.8   # вверх-вниз блоки
        seq.append((p, p + 0.5, p - 0.5, p))
    days = [pd.Timestamp("2024-01-02") + pd.Timedelta(days=i) for i in range(15)]
    panel, ep = _mk_panel_and_ep({"A": _mk_path(seq)} | {nm: _flat(n) for nm in NAMES[1:]},
                                 days=days)
    scores = {n: (10.0 if n == "A" else 0.0) for n in NAMES}
    r0 = _run(panel, ep, scores, H=2, k=5, cooldown_slots=0)
    r1 = _run(panel, ep, scores, H=2, k=5, cooldown_slots=10)
    assert len(r1.trade_geo) > 0, "cooldown не должен обнулять книгу (регрессия B7: 0 сделок)"
    assert len(r0.trade_geo) > len(r1.trade_geo), "cooldown не сократил повторные входы"
    # детерминизм cooldown
    r1b = _run(panel, ep, scores, H=2, k=5, cooldown_slots=10)
    assert r1.trade_geo == r1b.trade_geo

    # B7/T6: кулдаун после 2 убыточных выходов подряд (все имена нисходящие → каждый вход убыточный)
    days6 = [pd.Timestamp("2024-01-02") + pd.Timedelta(days=i) for i in range(10)]
    n6 = len(days6) * len(HOURS)
    p6 = 100.0
    seq6 = []
    for i in range(n6):
        p6 -= 0.15                     # монотонный спуск; вход по fill 100 → убыток
        seq6.append((p6, p6 + 0.3, p6 - 0.3, p6))
    all_down = {nm: _mk_path(seq6) for nm in NAMES}
    panel6, ep6 = _mk_panel_and_ep(all_down, days=days6)
    s6 = {nm: float(10 - i) for i, nm in enumerate(NAMES)}
    r0 = _run(panel6, ep6, s6, H=2, k=5, cooldown_losses=0)
    r2 = _run(panel6, ep6, s6, H=2, k=5, cooldown_losses=2)
    assert r2.audit["loss_cool_events"] >= 1, "T6 кулдаун по убыткам не сработал"
    assert len(r2.trade_geo) < len(r0.trade_geo), "T6 не сократил число входов"
    # детерминизм T6
    r2b = _run(panel6, ep6, s6, H=2, k=5, cooldown_losses=2)
    assert r2.trade_geo == r2b.trade_geo


# --------------------------------------------------------------------------- #
# 9. sizing='magnitude'
# --------------------------------------------------------------------------- #

def test_sizing_magnitude_weights():
    n = 25
    panel, ep = _mk_panel_and_ep({nm: _flat(n, p=100.0) for nm in NAMES})
    S = np.full((panel.n, panel.m), np.nan)
    for i, nm in enumerate(NAMES):
        S[:, panel.secids.index(nm)] = float(i)      # монотонные скоры
    opts = dict(start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"), H=3,
                signed=False, k=5, liq=True, sl=0.20)
    r_flat = b7.judge_hh_b7(panel, S, entry_map=ep, sizing="flat", **opts)
    r_mag = b7.judge_hh_b7(panel, S, entry_map=ep, sizing="magnitude", **opts)
    assert r_flat.trade_geo and r_mag.trade_geo, "книги пусты"
    w_flat = np.asarray([g["w"] for g in r_flat.trade_geo])
    w_mag = np.asarray([g["w"] for g in r_mag.trade_geo])
    # flat: веса ≈ nav/k (не зависят от имени) — почти константа
    assert w_flat.max() / w_flat.mean() - 1.0 < 0.02
    # magnitude: сайзинг растёт с |S−μ| до верхнего клипа 2.0 × против плоского
    assert w_mag.max() >= 1.5 * w_flat.max()
    assert w_mag.mean() > w_flat.mean()


# --------------------------------------------------------------------------- #
# 10. floor_mode='dd21' (T4): пол по 21-дневной просадке
# --------------------------------------------------------------------------- #

def test_b7_judge_dd21_floor():
    # дип в конце окна dd21 (dd21 глубже floor при flat-окне)
    days = [pd.Timestamp("2024-01-02") + pd.Timedelta(days=i)
            for i in range(8 + 21)]            # > DD_LOOKBACK_DAYS 21
    n = len(days) * len(HOURS)
    seq = [(100.0, 100.5, 99.5, 100.0)] * (8 * len(HOURS))
    p = 100.0
    for _j in range(25):
        p -= 0.032 * 100.0 / 25.0
        seq.append((p, p + 0.5, p - 0.5, p))
    pad = n - len(seq)
    for _j in range(pad):
        seq.append((p, p + 0.5, p - 0.5, p))
    seq = seq[:n]
    arr = {"A": _mk_path(seq), "B": _mk_path(seq), "C": _mk_path(seq),
           "D": _mk_path(seq), "E": _mk_path(seq)}
    for nm in NAMES:
        if nm not in arr:
            arr[nm] = _flat(n)
    panel, ep = _mk_panel_and_ep(arr, days=days)
    r = _run(panel, ep, _top5_scores(), floor_mode="dd21", floor=0.025, H=200)
    assert r.audit["floor_triggers"] >= 1, "dd21-пол не сработал"
    assert [g["why"] for g in r.trade_geo].count("floor") >= 1


# --------------------------------------------------------------------------- #
# 11. floor_mode='two_stage' (T5): стадия-1 — половинный риск, стадия-2 — кэш
# --------------------------------------------------------------------------- #

def test_b7_judge_two_stage():
    panel, ep = _dip_panel(target_mtd=-0.020)      # просадка −2.0% (≈ −1.5% → стадия-1)
    scores = _top5_scores()
    r = _run(panel, ep, scores, floor_mode="two_stage", floor=0.025,
             floor_soft=0.015, H=2)
    w = [g["w"] for g in r.trade_geo]
    assert r.audit["soft_triggers"] >= 1, "стадия-1 (мягкий пол) не сработала"
    assert w, "книга пуста"
    # стадия-1 входит с половинным весом (не блокирует входы)
    assert min(w) <= 0.62 * max(w)
    # валидация: soft >= hard → ошибка
    with pytest.raises(ValueError):
        _run(panel, ep, scores, floor_mode="two_stage", floor=0.020, floor_soft=0.030, H=2)
    with pytest.raises(ValueError):
        _run(panel, ep, scores, floor_mode="two_stage", floor=0.025, H=2)  # без soft


# --------------------------------------------------------------------------- #
# 12. канон-скрипт: guard (n_test=0 / VAL_END / payload / base / ΔCI / варианты)
# --------------------------------------------------------------------------- #

def test_canon_script_guards():
    if not SCRIPT_IS_FILE:
        pytest.skip("scripts/diag/bm_b7_20261224.py ещё не создан")
    for tok in ("n_test", "VAL_END", "2025-04-24", "a3df12aa3860",
                "bm_b6_control_S_oof.npy", "ensemble_score", "placebo",
                "--ablate", "COST_RT_BP", "14.5"):
        assert tok in SCRIPT_TXT, f"канон-скрипт не содержит {tok!r}"
    assert "bm_b7_ens" in SCRIPT_TXT or "bm_b7" in SCRIPT_TXT
    assert "canon == RERUN" in SCRIPT_TXT
    # константы модуля и скрипта
    assert b7.COST_RT_BP == 14.5
    assert b7.GOAL_PCT_MONTH == 3.0
    assert isinstance(b7.WEIGHT_GRID, tuple) and len(b7.WEIGHT_GRID) > 2
    assert b7.SIZING_MODES == ("flat", "magnitude")
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))
    mod = importlib.import_module("bm_b7_20261224")
    assert mod.MANIFEST_SHA == "a3df12aa3860"
    assert mod.COST_RT_BP == 14.5
