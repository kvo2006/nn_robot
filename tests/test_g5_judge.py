"""G5 судья-харнесс (scripts/diag/g5_judge_20261230.py) — лёгкие контракт-тесты.

Покрывают (быстрый гейт, без тяжёлых данных — панель/ADJ-провайдер НЕ грузятся):
  1. маска корп. действий G3 + shortable-ограничение (деплой скора);
  2. побайтный парити `deploy_score` с канон-цепочкой g3 (mask_gate→mask_score_events
     →restrict_columns);
  3. валидатор: нулевой S (все нули) после деплоя пуст → книга пустая (mean 0/None);
  4. судья-уровень: all-NaN S на синтетической панели — книга пустая (n=0);
  5. отсутствие lookahead: изменение строк S ТОЛЬКО будущих слотов не меняет сделки
     с входом в прошлых слотах (s0 < t);
  6. `directional_auc` (Mann–Whitney) — семантика perfect/anti/0.75;
  7. `book_by_year` — структурная сверка строки ALL с глобальными метриками;
  8. whitelist / данные-константы совпадают с файлами (маска G3, дивиденды, FX).
Тяжёлая РЕГРЕССИЯ gbdt70/oracle на реальной adjusted-панели — отдельно, `--regress`
(не в быстром гейте; числа шага A, ADR-0071). ADR-0043 — тяжёлые вне fast gate.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from nn_robot.signal.hg_hourly_judge import build_hourly_panels      # noqa: E402
from nn_robot.signal.hh_harvest_judge import build_entry_map          # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5                # noqa: E402

SCRIPT = ROOT / "scripts" / "diag" / "g5_judge_20261230.py"
G3_SCRIPT = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
WHITELIST = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
WHITELIST_SHA256 = "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"


@pytest.fixture(scope="module")
def g5j():
    spec = importlib.util.spec_from_file_location("g5_judge", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def g3():
    spec = importlib.util.spec_from_file_location("surge_g3_mask", str(G3_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g3_mask"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. маска корп. действий G3 + shortable
# ---------------------------------------------------------------------------

def test_mask_cells_nulls_only_event_slots(g5j):
    G = np.ones((4, 3), dtype=float)
    es = [{"col": 1, "slots": [0, 2], "n": 2}]
    out = g5j.mask_cells(G, es)
    assert np.isnan(out[0, 1]) and np.isnan(out[2, 1])
    assert np.isfinite(out[1, 1]).all() and np.isfinite(out[3, 1]).all()
    assert np.isfinite(out[:, 0]).all() and np.isfinite(out[:, 2]).all()
    assert np.isfinite(G[0, 1]), "исходная матрица не мутирована"


def test_restrict_columns_drops_outside_universe(g5j):
    G = np.ones((2, 4), dtype=float)
    out = g5j.restrict_columns(G, ["A", "B", "C", "D"], ["A", "B", "D"])
    assert np.isfinite(out[:, 0]).all() and np.isfinite(out[:, 1]).all()
    assert np.isnan(out[:, 2]).all()          # C не в allленной → вся колонка NaN
    assert np.isfinite(out[:, 3]).all()


def test_deploy_score_gate_mask_shortable(g5j):
    secids = ["A", "B", "C", "D"]
    shortable = ["A", "B", "D"]               # C — non-shortable
    es = [{"col": 1, "slots": [0], "n": 1}]   # B на слоте 0 — маска G3
    thr = 0.5
    G = np.array([[0.9, -0.7, 0.3, -1.0],
                  [0.2, 0.8, 0.6, -0.4]], dtype=float)
    dep = g5j.deploy_score(G, thr, es, secids, shortable)
    # |G|<thr → NaN
    assert np.isnan(dep[1, 0]) and np.isnan(dep[0, 2]) and np.isnan(dep[1, 3])
    # C — не шортуемая → вся колонка NaN
    assert np.isnan(dep[:, 2]).all()
    # B слот 0 — замаскирован; B слот 1 — сохранён
    assert np.isnan(dep[0, 1]) and dep[1, 1] == pytest.approx(0.8)
    # прошедшие гейт и сохранившие знак
    assert dep[0, 0] == pytest.approx(0.9)
    assert dep[0, 3] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 2. парити `deploy_score` ↔ канон-цепочка g3 (без тяжёлых данных)
# ---------------------------------------------------------------------------

def test_deploy_score_matches_g3_chain(g5j, g3):
    import importlib.util as _iu
    battery_path = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
    spec = _iu.spec_from_file_location("cand2_battery_g5", str(battery_path))
    mod = _iu.module_from_spec(spec)
    sys.modules["cand2_battery_g5"] = mod
    spec.loader.exec_module(mod)
    b = mod
    rng = np.random.default_rng(42)
    G = rng.normal(size=(20, 8))
    es = [{"col": 3, "slots": [0, 5, 12], "n": 3},
          {"col": 1, "slots": [7], "n": 1}]
    secids = [f"S{i}" for i in range(8)]
    shortable = secids[:6]
    thr = float(np.quantile(np.abs(G), 0.6))
    expect = g3.restrict_columns(
        g3.mask_score_events(b.mask_gate(G, thr), es), secids, shortable)
    np.testing.assert_array_equal(g5j.deploy_score(G, thr, es, secids, shortable),
                                  expect)


# ---------------------------------------------------------------------------
# 3. валидатор: нулевой S → пустой деплой → книга mean 0 / n=0
# ---------------------------------------------------------------------------

def test_validate_null_G_zero_score_empty(g5j):
    G = np.zeros((50, 12), dtype=float)
    v = g5j.validate_null_G(G, thr=0.0001)
    assert v["empty"] is True and v["n_candidates"] == 0
    # при пороге 0 (не бывает на практике: q>0) нулевой скор — кандидаты с G=0,
    # но судья sd=sign(0−0)=0 → входов нет (покрыто judge-тестом ниже)
    v2 = g5j.validate_null_G(G, thr=0.0)
    assert v2["n_candidates"] == G.size


# ---------------------------------------------------------------------------
# синтетическая панель: 12 имён × 3 дня × 3 часа, плоские цены 100
# ---------------------------------------------------------------------------

_NAMES = [f"TST{i:02d}" for i in range(12)]
_DAYS = ("2023-01-03", "2023-01-04", "2023-01-05")
_HOURS = (10, 11, 12)


def _tiny_panel():
    rows = []
    for day in _DAYS:
        for hh in _HOURS:
            for nm in _NAMES:
                rows.append((nm, pd.Timestamp(day), hh, 100.0, 100.0, 100.0, 100.0, 1e7, 2.26))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                     "low", "close", "value", "h_bp"])
    return build_hourly_panels(df)


def _entry_map(panel):
    rows = []
    for nm in panel.secids:
        for day in sorted({pd.Timestamp(d) for d in panel.slot_day}):
            for hh in range(10, 18):
                for dly in (7, 15, 60):
                    rows.append({"secid": nm, "day": day, "hour": hh, "delay_min": dly,
                                 "entry_open": 100.0, "entry_begin_min": None, "has": True})
    return build_entry_map(pd.DataFrame(rows), delay_min=7)


def _run(S, panel, ep):
    n, m = panel.n, panel.m
    atr = np.full((n, m), 0.02)
    return judge_hh_v5(panel, S, entry_map=ep, k=4, sl=0.02, tp_mult=4.0,
                       H=1, wall_cap=2, signed=True, liq=False, guards=True,
                       atr=atr, k_sl=2.0, sl_floor=0.02, tp_rule="4sl",
                       risk_sum_cap=0.05, sizing_dec=0.65, floor_mtd=-0.02,
                       warmup_days=0, cluster=None, risk_cap_nav=True)


def _monotone_score(panel):
    S = np.tile(np.linspace(0.05, 0.95, panel.m)[None, :], (panel.n, 1))
    return S


# ---------------------------------------------------------------------------
# 4. all-NaN (нулевой) score → книга пустая (mean 0 / n=0)
# ---------------------------------------------------------------------------

def test_null_score_book_is_empty(g5j):
    panel = _tiny_panel()
    ep = _entry_map(panel)
    S = np.full((panel.n, panel.m), np.nan)
    res = _run(S, panel, ep)
    assert res.metrics["trades_total"] == 0
    assert res.n_entered == 0
    assert res.audit["n_test_in_aggregates"] == 0
    mean = res.metrics["monthly_mean_pct"]
    assert mean is None or abs(float(mean)) < 1e-9      # mean-0 для нулевого S


# ---------------------------------------------------------------------------
# 5. отсутствие lookahead: строки будущих слотов не влияют на прошлые сделки
# ---------------------------------------------------------------------------

def test_no_lookahead_future_slots_do_not_affect_earlier_entries(g5j):
    panel = _tiny_panel()
    ep = _entry_map(panel)
    S_full = _monotone_score(panel)
    S_part = S_full.copy()
    t_slice = 3
    S_part[t_slice:, :] = np.nan
    r_full = _run(S_full, panel, ep)
    r_part = _run(S_part, panel, ep)

    def past(tg):
        return [d for d in tg if int(d["s0"]) < t_slice]

    full_past, part_past = past(r_full.trade_geo), past(r_part.trade_geo)
    assert len(full_past) > 0, "нужны сделки с входом до t_slice"
    assert len(full_past) == len(part_past)
    for a, b in zip(full_past, part_past):
        assert a == b, f"изменение будущих слотов затронуло прошлую сделку {a}"
    # только будущие слоты: у полного скора сделок больше
    assert r_full.metrics["trades_total"] > r_part.metrics["trades_total"]
    n_slot = t_slice
    np.testing.assert_array_equal(r_full.pos_counts[:n_slot], r_part.pos_counts[:n_slot])
    np.testing.assert_allclose(r_full.eq[:n_slot], r_part.eq[:n_slot], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. directional_auc (Mann–Whitney)
# ---------------------------------------------------------------------------

def test_directional_auc_perfect_anti_mid(g5j):
    # perfect: у pos (fwd>0) score выше всех neg
    assert g5j.directional_auc(np.array([1, 0, 0], bool), np.array([3.0, 2.0, 1.0])) == \
        pytest.approx(1.0)
    # anti — наоборот
    assert g5j.directional_auc(np.array([1, 0, 0], bool), np.array([1.0, 2.0, 3.0])) == \
        pytest.approx(0.0)
    # 3/4 пар правильно
    assert g5j.directional_auc(np.array([1, 0, 1, 0], bool),
                               np.array([3.0, 2.0, 1.0, 0.0])) == pytest.approx(0.75)
    # вырожденные (нет одной группы) → NaN
    assert np.isnan(g5j.directional_auc(np.array([1, 1], bool), np.array([1.0, 2.0])))


# ---------------------------------------------------------------------------
# 7. book_by_year — структурная сверка ALL с глобальными метриками
# ---------------------------------------------------------------------------

def test_book_by_year_all_matches_global_metrics(g5j):
    panel = _tiny_panel()
    ep = _entry_map(panel)
    res = _run(_monotone_score(panel), panel, ep)
    assert res.metrics["trades_total"] > 0, "нужны сделки для by_year"
    sh = {"hidx_dt": pd.to_datetime(np.asarray(panel.hidx))}
    by = g5j.book_by_year(res, sh)
    mm = res.metrics
    assert by["ALL"]["n"] == mm["trades_total"]
    assert by["2023"]["n"] == mm["trades_total"]            # вся панель — 2023
    # r_net ALL = среднее r сделок
    rr = np.array([t["r"] for t in res.trade_geo], dtype=float)
    assert by["ALL"]["r_net_bp"] == pytest.approx(float(rr.mean() * 1e4), abs=0.05)
    # ALL.r_w = (mean_monthly + cost_drag)/T*100·100 бп (ADR-0067 §4)
    T = by["ALL"]["T"]
    rw = (float(mm["monthly_mean_pct"] or 0.0) + float(mm["cost_drag_pct_per_month"] or 0.0)) \
        / max(T, 1e-9) * 100.0
    assert by["ALL"]["r_w_bp"] == pytest.approx(rw, abs=0.05)


# ---------------------------------------------------------------------------
# 8. константы-данные совпадают с файлами (маска G3, дивиденды, FX)
# ---------------------------------------------------------------------------

def test_whitelist_sha256_constant_matches_file(g5j):
    import hashlib
    actual = hashlib.sha256(WHITELIST.read_bytes()).hexdigest()
    assert g5j.G3_SCRIPT is not None
    # белый список G2 — константа из canon G3 (маска хеш-заморожена)
    assert actual == WHITELIST_SHA256


def test_data_links_exist(g5j):
    for attr in ("DIV_PARQUET", "FX_PARQUET", "GBDT70_NPZ", "ORACLE_NPZ", "G3_SCRIPT",
                 "G4S_SCRIPT", "ADJ_SCRIPT"):
        p = Path(getattr(g5j, attr))
        assert p.exists(), f"{attr}: {p} не найден"


# ---------------------------------------------------------------------------
# 9. load_score_matrix: key G / score, fail-fast
# ---------------------------------------------------------------------------

def test_load_score_matrix_key_g_and_score(g5j, tmp_path):
    import numpy as np
    a = np.arange(6, dtype=float).reshape(2, 3)
    p1 = tmp_path / "kG.npz"
    np.savez(p1, G=a)
    np.testing.assert_array_equal(g5j.load_score_matrix(p1, (2, 3)), a)
    p2 = tmp_path / "kscore.npz"
    np.savez(p2, score=a)
    np.testing.assert_array_equal(g5j.load_score_matrix(p2, (2, 3)), a)
    p3 = tmp_path / "kbad.npz"
    np.savez(p3, other=a)              # нет ключей 'G'/'score'
    with pytest.raises(KeyError):
        g5j.load_score_matrix(p3, (2, 3))
    with pytest.raises(ValueError):
        g5j.load_score_matrix(p1, (3, 3))
