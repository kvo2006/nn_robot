"""SURGE-3 NEXT-acceptance battery for candidate-2 (PLAN-20261227x, T-20261228-104).

А1-style приёмка нового кандидата `G = sign(gbdt70_cs)·c` (скор-цепочка S1–S8,
score npz key ``G``), политика: слот-маска ``both`` (M_BOTH), q-гейт train-q на
``|G|`` (имя-уровень: имена с ``|G| >= train-q`` остаются кандидатами топ-k),
k из {4,5} (k=3 ИСКЛЮЧЁН из торгуемого набора, но сохранён для nested-k/PBO
стабильности над {3,4,5}), frozen judge v5 (SL=max(2 %, k_sl·ATR20), TP=4·SL,
веса-кап, Σrisk ≤ 5 % NAV, floor −2 %, dec 0.65, mask both, k_sl=2.0) +
**NEXT-приёмка A5** (cluster ≤1×/кластер, cap концентрации, SL less-favorable fill,
cost-стресс 15/20/25 бп RT, focus: val-mean ≥ 3.0, PBO ≤ 0.2, k_f ∈ {4,5}).

`test` не читается (max день <= 2025-04-23; n_test=0; ADR-0044). Пороги — только
train-квантили. Политика не перевыбирается (пре-рег T-20261228-104).

Структура переиспользует surge_a1_accept_20261227 (CI/placebo, CSCV-PBO, BH-FDR,
D@k, payload-SHA), судья v5 — frozen (cluster-параметр уже есть; вызов как A1).

NEXT-блоки (каждый — независимая unit-testированная функция):
  1. cluster-map: per-name статический сектор из df-c1 ``sector_id`` (0..6; PIT-safe,
     immutable df-c1; 153/153 имён панели) -> judge(``cluster=``) сам применяет
     ≤1 позиция на кластер (surge_judge_v5.py:388-390); книга может недобрать до k.
  2. concentration cap: вес имени ≤ 20 % NAV, сектора ≤ 30 % NAV — по-слотовый
     масштаб (scale-down с сохранением порядка, идемпотентно) -> скорректированная
     книга + отчёт о нарушениях (см. ``concentration_multipliers``).
  3. SL less-favorable fill: ``--sl_fill {marker,worst}`` (default worst). worst =
     exit по худшему из {маркер SL, open бара-триггера (как frozen gap_fill,
     surge_judge_v5.py:255-260), open СЛЕДУЮЩЕГО бара} — пост-обработка книги
     (приближение честно документировано; file:line зеркалятся).
  4. cost-стресс: deployment конфиг при cost_bp/сторона {7.25,10,15,20,25}
     -> RT {14.5,20,30,40,50}; гейт mean ≥ 2.7 %/мес при 20 бп RT (per side 10).
  5. val-приёмка: train (52m) vs val (19m) раздельно, by-year, val-mean ≥ 3.0;
     месяц-блочный placebo (перестановка календарных месяцев >= 100).
  6. PBO/nested-k: CSCV-PBO над 9 конфигами (k{3,4,5}×q3) — гейт PBO ≤ 0.2;
     nested-k (4 train-фолда) над k{3,4,5} при q=0.85 — гейт k_f ∈ {4,5};
     deployment k = k_f (if ∈{4,5}) else 4 (fallback, документирован).
  7. n_test audit: assert res.audit["n_test_in_aggregates"] == 0 в каждом прогоне.

Вердикт — ТОЛЬКО из чисел обученной модели (score npz) против полного маргина.
Консервативный маргин: mean/worst/p5/maxdd — как min по {канон, SL-worst-adj,
concentration-adj}, cost — как max (документировано; без подгонки).

Детерминизм: без RNG-источников кроме зафиксированных сидов (placebo per-perm
gen на месте, rng=default_rng(PLACEBO_SEED*1000+i); месяц-блок rng=default_rng(CI_SEED)).
canon == RERUN x2 (два процесса; payload_sha256 байт-идентичен, без
generated_utc/elapsed_s/payload_sha256). Pool[8] spawn-safe: воркер сам грузит
``_shared()`` (initializer задаёт fixture/score-path).

Запуск (реальный, на артефакте B1):
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand2_accept_20261228.py \\
      --score reports\\surge-cand2-chain-20261228.S.npz --out reports\\surge-cand2-accept-20261228
Смоук-фикстура (синтетический детерминированный скор над срезом панели 2019):
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand2_accept_20261228.py --smoke \\
      --out reports\\surge-cand2-accept-20261228-fixture-a
  (--- ... -fixture-b == RERUN; payload_sha256 должен совпасть)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0            # noqa: E402  (план-константы, _load/_book/_month_metrics_in)
import surge_r1_20261226 as r1            # noqa: E402  (slot_day_arr)
import surge_a1_accept_20261227 as a1     # noqa: E402  (ci_bootstrap, placebo_pvalue, _pbo_cscv,
#                                                    fdr_bh_qs, d_at_k, _by_year_dict, _py, _payload_sha)
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj      # noqa: E402
from nn_robot.signal import hg_hourly_judge as hgj       # noqa: E402
from nn_robot.data import hg_d0_stats                    # noqa: E402

# ---------------------------------------------------------------------------
# пре-рег константы (T-20261228-104; фиксация ДО вычислений)
# ---------------------------------------------------------------------------
DEPLOY_Q = 0.85           # q-гейт кандидата «train-q85»
K_TRADED = (4, 5)         # торгуемые k (k=3 исключён)
K_GRID = (3, 4, 5)        # для nested-k / PBO-стабильности
Q_GRID = (0.85, 0.88, 0.90)
NESTED_Q = 0.85

# frozen-параметры политики (из канона A1/pre-reg)
DEC = 0.65
FLOOR = -0.020
MASK = "both"
K_SL = 2.0

PLACEBO_N = 128           # >= 100 (гейт)
PLACEBO_SEED = 20261228   # общий seed placebo (row-perm; per-perm mix ниже)
CI_SEED = 20261228
B_BOOT = 2000
FDR_ALPHA = 0.10
N_PBO_S = 8
PBO_VALID_WORST = -2.5
N_TRADES_MIN = 100
COST_DRAG_MAX = 0.27      # внутренний маргин cost
MARGIN_WORST = -2.5       # внутренний маргин worst
MARGIN_VAL_MEAN = 3.0     # маргин val-mean (эталон 1.693 < 3.0 => train-dominated)
BY_YEAR_MIN = 5           # >= 5/7
MIN_NAMES = 20
PBO_MAX = 0.2             # маргин PBO
FDR_Q_MAX = 0.10          # маргин FDR BH q
PLACEBO_P_MAX = 0.05
MISSED_MAX = 0.01

# NEXT-капы
NAME_CAP_NAV = 0.20       # вес имени <= 20 % NAV
SECTOR_CAP_NAV = 0.30     # вес сектора <= 30 % NAV

# cost-стресс (восходящий; per-side bps -> RT bps = 2x)
STRESS_PER_SIDE = (7.25, 10.0, 15.0, 20.0, 25.0)
STRESS_20_GATE_MEAN = 2.7   # mean >= 2.7 %/мес при 20 бп RT (per side 10)
STRESS_20_GATE_N = 100

VAL_END_TS = pd.Timestamp("2025-04-23")
DS_DFC1 = ROOT / "data/processed/datasets/df-c1-20261225"
_TMP = ROOT / ".tmp"
_DEF_NPZ = ROOT / "reports/surge-cand2-chain-20261228.S.npz"

# смоук-фикстура (срез реальной панели 2019, синтетический скор)
FIXTURE_SEED = 20261228
SMOKE_D0 = "2019-01-02"
SMOKE_D1 = "2019-12-20"          # до TRAIN_END => срез — train/val фикстуры (не test)
SMOKE_TRAIN_END = "2019-06-30"   # срез-локальный train/val сплит для фикстуры
SMOKE_FIRST_VAL_DAY = "2019-07-01"
SMOKE_WARMUP = 10

# ---------------------------------------------------------------------------
# сетка конфигов (фиксированный порядок: k-major, затем q)
# ---------------------------------------------------------------------------


def _cfg(k: int, q: float) -> dict:
    return dict(k=int(k), q=float(q), dec=DEC, floor=FLOOR, mask=MASK, k_sl=K_SL)


def grid_configs_full() -> list:
    """9 конфигов {k3,4,5 x q0.85,0.88,0.90} — PBO/nested (k=3 снова скорится)."""
    return [_cfg(k, q) for k in K_GRID for q in Q_GRID]


def grid_configs_traded() -> list:
    """6 торгуемых конфигов {k4,5 x q3} — placebo/FDR/кандидат."""
    return [_cfg(k, q) for k in K_TRADED for q in Q_GRID]


def cfg_str(c: dict) -> str:
    return f"k{int(c['k'])}_q{float(c['q']):.2f}"


def cfg_pack(c: dict) -> float:
    """Ти-брейк PBO: k*1000 + q*100."""
    return float(int(c["k"]) * 1000 + int(round(float(c["q"]) * 100)))


# ---------------------------------------------------------------------------
# cluster-map / сектора (PIT-safe, из immutable df-c1)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _dfc1_sector_by_name() -> dict:
    """{secid: sector_label} — статический per-name сектор из df-c1 features.
    ``sector_id`` читается по index.parquet (slot_row/name_col -> secid); сектор
    имени в df-c1 не меняется во времени => PIT-safe. 0 = OTHER (catch-all).
    """
    idx = pd.read_parquet(DS_DFC1 / "index.parquet")
    fn = json.loads((DS_DFC1 / "feature_names.json").read_text(encoding="utf-8"))
    fi = {k: i for i, k in enumerate(fn)}
    if "sector_id" not in fi:
        raise KeyError("df-c1 feature_names.json не содержит 'sector_id'")
    X = np.memmap(DS_DFC1 / "features.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(fn)))
    sid = np.asarray(X[:, fi["sector_id"]])
    secid = idx["secid"].to_numpy()
    out: dict = {}
    for i in range(len(idx)):
        sc = str(secid[i])
        if sc in out:
            continue
        v = sid[i]
        if np.isfinite(v):
            out[sc] = f"s{int(v)}"
    return out


def build_cluster_map(panel) -> dict:
    """{secid: cluster} для judge(``cluster``) — сектор df-c1, иначе 's0'."""
    m = _dfc1_sector_by_name()
    return {str(s): m.get(str(s), "s0") for s in panel.secids}


def map_from_dict(secids, sector_by_name: dict, default: str = "s0") -> dict:
    """Чистая обёртка (для unit-тестов): {secid: sector_by_name.get(secid, default)}."""
    return {str(s): str(sector_by_name.get(str(s), default)) for s in secids}


# ---------------------------------------------------------------------------
# данные (per-process кэш; воркер грузит сам — spawn-safe)
# ---------------------------------------------------------------------------

_SCORE_PATH: str | None = None   # задаётся в initializer (реальные прогоны)
_FIXTURE: dict | None = None     # смоук-фикстура (срез + синтетический скор)


def _init_worker(score_path, fixture):
    global _SCORE_PATH, _FIXTURE
    _SCORE_PATH = score_path
    _FIXTURE = fixture


@lru_cache(maxsize=1)
def _shared():
    """Панель/маски/сектора/скор (read-only). Как A1 ``_shared``, но без M2-гейта:
    слот-маска M_BOTH, q-гейт — на |G| (train-квантиль)."""
    if _FIXTURE is not None:
        panel, ep, atr, mk, ret24m = _smoke_load(_FIXTURE)
        train_end = pd.Timestamp(_FIXTURE["train_end"])
    else:
        panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
        mk = np.asarray(mk, dtype=np.float64)
        ret24m = np.asarray(ret24m, dtype=np.float64)
        train_end = s0.TRAIN_END
    n, m = panel.n, panel.m
    hidx_list = list(panel.hidx)
    hidx_dt = pd.to_datetime(np.asarray(panel.hidx))
    hour = np.asarray(panel.slot_hour)
    day = r1.slot_day_arr(panel)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90 = float(np.nanquantile(v[hidx_dt <= train_end], 0.90))
    M_BOTH = np.where(np.isfinite(v), (hour >= 11) & (v <= q90), True).astype(bool)
    is_train = hidx_dt <= train_end
    cluster_of = build_cluster_map(panel)
    col_of = {str(s): i for i, s in enumerate(panel.secids)}
    if _FIXTURE is not None:
        G = synthetic_score(int(n), int(m), np.asarray(panel.close),
                            seed=int(_FIXTURE["seed"]))
    else:
        G = load_score(Path(_SCORE_PATH), (int(n), int(m)))
    warmup = int(_FIXTURE["warmup"]) if _FIXTURE is not None else 60
    first_val_day = (pd.Timestamp(_FIXTURE["first_val_day"]) if _FIXTURE is not None
                     else s0.FIRST_VAL_DAY)
    val_end = (pd.Timestamp(_FIXTURE["val_end"]) if _FIXTURE is not None and
               _FIXTURE.get("val_end") else s0.VAL_END)
    return dict(panel=panel, ep=ep, atr=atr, ret24m=ret24m, mk=mk, q90=q90,
                M_BOTH=M_BOTH, hidx_list=hidx_list, hidx_dt=hidx_dt, hour=hour,
                day=day, is_train=is_train, train_end=train_end,
                cluster_of=cluster_of, col_of=col_of, G=G, conv=np.abs(G),
                n=int(n), m=int(m), warmup=warmup, first_val_day=first_val_day,
                val_end=val_end)


def load_score(path: Path, shape) -> np.ndarray:
    """Скор ``G`` (n x m float64) из npz — key ``G``; строки=слоты, столбцы=имена.
    Ошибка key/shape — fail-fast."""
    if not Path(path).exists():
        raise FileNotFoundError(f"--score не найден: {path} (реальный прогон; "
                                "смоук использует --smoke)")
    arr = np.load(path)
    if "G" not in arr.keys():
        raise KeyError(f"--score {path} не содержит key 'G' (keys={list(arr.keys())})")
    G = np.asarray(arr["G"], dtype=np.float64)
    if G.shape != tuple(shape):
        raise ValueError(f"score G shape {G.shape} != panel {tuple(shape)}")
    return G


def synthetic_score(n: int, m: int, close: np.ndarray, seed: int = FIXTURE_SEED) -> np.ndarray:
    """Детерминированный синтетический скор-фикстура: |G| = sigmoid(N(0,1)) in (0,1),
    знак Rademacher; NaN вне own-bar (как реальный G из gbdt70-скелета)."""
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n), int(m)))
    conv = 1.0 / (1.0 + np.exp(-z))
    sgn = np.where(rng.standard_normal((int(n), int(m))) >= 0.0, 1.0, -1.0)
    G = sgn * conv
    return np.where(np.isfinite(np.asarray(close)), G, np.nan)


def _compute_atr(panel) -> np.ndarray:
    """Канонический ATR (как s0._load_impl: TR/prev по own-bars, rolling(20,8)), f32."""
    C = np.asarray(panel.close)
    valid = np.asarray(panel.valid)
    n, m = C.shape
    atr = np.full((n, m), np.nan, dtype=np.float32)
    for c in range(m):
        si = np.flatnonzero(valid[:, c])
        if len(si) < 25:
            continue
        cl = C[si, c]
        prev = np.r_[cl[0], cl[:-1]]
        tr = np.maximum(np.asarray(panel.high)[si, c] - np.asarray(panel.low)[si, c],
                        np.maximum(np.abs(np.asarray(panel.high)[si, c] - prev),
                                   np.abs(np.asarray(panel.low)[si, c] - prev))) / prev
        atr[si, c] = pd.Series(tr).rolling(20, min_periods=8).mean().to_numpy()
    return atr


def _smoke_load(fx: dict):
    """Срез реальной панели (не test; 2019) + entry-map + ATR + market-proxy."""
    d0, d1 = pd.Timestamp(fx["d0"]), pd.Timestamp(fx["d1"])
    h = pd.read_parquet(_TMP / "hg_hourly_300.parquet")
    h = h[(h["day"] >= d0) & (h["day"] < d1)].copy()
    panel = hgj.build_hourly_panels(h)
    ent = pd.read_parquet(_TMP / "hg_hourly_entry_300.parquet")
    ent = ent[(ent["day"] >= d0) & (ent["day"] < d1)].copy()
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    atr = _compute_atr(panel)
    # фикстура: market-proxy = слот-среднее own-hourly return (не df-c1 ew_mkt_ret_1h);
    # все-NaN слоты (нет имен) -> NaN (NaN-safe mean)
    oh = hg_d0_stats.own_hourly_returns(np.asarray(panel.close))
    cnt = np.isfinite(oh).sum(axis=1)
    mk = np.where(cnt > 0, np.nansum(np.where(np.isfinite(oh), oh, 0.0), axis=1) / np.maximum(cnt, 1),
                  np.nan)
    ret24m = hg_d0_stats.forward_own_returns(np.asarray(panel.close), 24)
    return panel, ep, atr, mk, ret24m


# ---------------------------------------------------------------------------
# q-гейт (train-квантиль |G|) + маска книги
# ---------------------------------------------------------------------------


def gate_threshold(sh, G, q: float) -> float:
    """train-q квантиль |G| по train-слотам (только конечные |G|). PIT."""
    base = sh["M_BOTH"] & sh["is_train"]
    vals = np.abs(G)[base]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise RuntimeError("нет конечных |G| в train-маске (q-гейт невычислим)")
    return float(np.nanquantile(vals, float(q)))


def mask_gate(G, thr: float) -> np.ndarray:
    """Имена с |G| < thr исключаются из top-k (NaN = не кандидат)."""
    return np.where(np.abs(G) >= thr, G, np.nan).astype(np.float64)


# ---------------------------------------------------------------------------
# книга судьи v5 (frozen; cluster через встроенный параметр) + месячные серии
# ---------------------------------------------------------------------------


def _run_judge(sh, cfg, G, allow=None, cost_bp=None, tag=""):
    """Прогон judge v5 по конфигу политики (как A1 `_run_judge` + cluster param)."""
    kw = dict(signed=True, k=int(cfg["k"]), liq=True, guards=True,
              warmup_days=int(sh["warmup"]), sl=s0.SL_ATR, tp_mult=4.0,
              H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=sh["atr"],
              k_sl=float(cfg["k_sl"]), sl_floor=s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=allow, sizing_dec=cfg["dec"],
              floor_mtd=cfg["floor"], cluster=sh["cluster_of"])
    if cost_bp is not None:
        kw["cost_bp"] = float(cost_bp)
    res = judge_hh_v5(sh["panel"], np.array(G, dtype=np.float64, copy=True),
                      entry_map=sh["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, f"n_test!=0 в {tag}"
    return res


def monthly_series(eq, hidx_dt, d0, d1):
    """Месячные доходности eq (%) на окне [d0, d1]."""
    s = pd.Series(np.asarray(eq, dtype=float), index=hidx_dt).dropna()
    mo = s.resample("ME").last().pct_change().dropna() * 100
    return mo[(mo.index >= pd.Timestamp(d0)) & (mo.index <= pd.Timestamp(d1))]


def book_metrics(res, k):
    return s0._book(res, int(k))


def by_year_dict(mo_pct: pd.Series) -> dict:
    return a1._by_year_dict(mo_pct)


# ---------------------------------------------------------------------------
# NEXT-блок 1: cluster (≤1 позиция на сектор) — через judge(``cluster``)
# ---------------------------------------------------------------------------


def pick_cluster_dedup(order, cluster_of, k: int):
    """Акцепт топ-k имён с ≤1 на кластер (зеркалит судья v5:388-390: входной цикл
    пропускает имя, чей кластер уже в позициях; может недобрать до k). Возвращает
    список принятых индексов (порядок top-k сохранён)."""
    taken: set = set()
    out: list = []
    for ci in order:
        if len(out) >= int(k):
            break
        cl = cluster_of.get(str(ci), str(ci))
        if cl in taken:
            continue
        taken.add(cl)
        out.append(int(ci))
    return out


# ---------------------------------------------------------------------------
# NEXT-блок 2: concentration cap (имя ≤20 % NAV, сектор ≤30 % NAV), идемпотентно
# ---------------------------------------------------------------------------


def concentration_multipliers(groups, name_cap=NAME_CAP_NAV, sector_cap=SECTOR_CAP_NAV):
    """Чистая функция масштаба по-слотовых весов (scale-down, порядок сохранён).

    ``groups``: iterable of dict(id, slot, name, sector, frac); ``frac`` = w/nav на
    слоте входа. Правило (фиксированный порядок, идемпотентно):
      1) name-pass: сумма ``frac`` по (slot, name) > name_cap -> все веса пары
         умножаются на name_cap/sum;
      2) sector-pass: после name-pass сумма по (slot, sector) > sector_cap -> все
         веса сектора на слоте умножаются на sector_cap/sum.
    Возвращает {id: mult} (>= 0). T(T(x)) == T(x): после 1-й итерации все суммы
    <= кап -> 2-я итерация даёт mult=1.
    """
    groups = [{**g, "id": int(g["id"]), "frac": float(g["frac"])} for g in groups]
    name_sum: dict = {}
    for g in groups:
        key = (int(g["slot"]), str(g["name"]))
        name_sum[key] = name_sum.get(key, 0.0) + g["frac"]
    sector_sum: dict = {}
    for g in groups:
        key = (int(g["slot"]), str(g["sector"]))
        sector_sum[key] = sector_sum.get(key, 0.0) + g["frac"]
    mult = {g["id"]: 1.0 for g in groups}
    for g in groups:
        s = name_sum[(int(g["slot"]), str(g["name"]))]
        if s > name_cap + 1e-12:
            mult[g["id"]] *= name_cap / s
    scaled = {g["id"]: g["frac"] * mult[g["id"]] for g in groups}
    sec_scaled: dict = {}
    for g in groups:
        key = (int(g["slot"]), str(g["sector"]))
        sec_scaled[key] = sec_scaled.get(key, 0.0) + scaled[g["id"]]
    for g in groups:
        key = (int(g["slot"]), str(g["sector"]))
        if sec_scaled[key] > sector_cap + 1e-12:
            mult[g["id"]] *= sector_cap / sec_scaled[key]
    return {g["id"]: round(mult[g["id"]], 8) for g in groups}


def _open_intervals(trade_geo):
    """[(s0, e_excl, w, r, name(secid), sector, trade_idx)] — интервалы сделок."""
    out = []
    for i, t in enumerate(trade_geo):
        e = int(t["s0"]) + int(t["held"])   # exclusive end (эмпирический slot exit)
        out.append(dict(i=int(i), s0=int(t["s0"]), e=e, w=float(t["w"]),
                        r=float(t["r"]), name=str(t["secid"]),
                        sector=str(t.get("sector", str(t["secid"])))))
    return out


def concentration_panel_stats(trade_geo, eq, cluster_map, n_slots,
                              name_cap=NAME_CAP_NAV, sector_cap=SECTOR_CAP_NAV):
    """По-слотовые веса открытых позиций (frac = w/eq[s0]) и нарушения капов.
    Возвращает (groups, violations, max_name, max_sector); violations — список
    dict {slot, kind, name, weight, cap}. eq[s0] <= 0/NaN исключаются."""
    groups = []
    for t in _open_intervals(trade_geo):
        if t["e"] <= t["s0"]:
            continue
        eqs = eq[t["s0"]]
        frac = float(t["w"]) / max(float(eqs), 1e-12) \
            if np.isfinite(eqs) and float(eqs) > 0 else 0.0
        groups.append({"id": t["i"], "slot": t["s0"], "name": t["name"],
                       "sector": t["sector"], "frac": frac})
    nm: dict = {}
    sc: dict = {}
    for g in groups:
        k = (int(g["slot"]), str(g["name"]))
        nm[k] = nm.get(k, 0.0) + g["frac"]
        k2 = (int(g["slot"]), str(g["sector"]))
        sc[k2] = sc.get(k2, 0.0) + g["frac"]
    violations = []
    max_name = max(nm.values()) if nm else 0.0
    max_sector = max(sc.values()) if sc else 0.0
    for (slot, name), w in nm.items():
        if w > name_cap + 1e-12:
            violations.append({"slot": int(slot), "kind": "name", "name": name,
                               "weight": round(w, 4), "cap": name_cap})
    for (slot, sector), w in sc.items():
        if w > sector_cap + 1e-12:
            violations.append({"slot": int(slot), "kind": "sector", "name": sector,
                               "weight": round(w, 4), "cap": sector_cap})
    return groups, violations, round(float(max_name), 4), round(float(max_sector), 4)


def apply_weight_multipliers(res, multipliers) -> dict:
    """Скорректированная книга из per-trade мультипликаторов. Приближение (честно):
    shortfall_i = w_i·r_i·(1−mult_i) вычитается из eq на всех слотах >= выхода;
    costs_adj = costs·(Σ mult_i·w_i)/(Σ w_i). eq только уменьшается (консервативно)."""
    trade_geo = list(res.trade_geo)
    eq = np.asarray(res.eq, dtype=float)
    w = np.array([t["w"] for t in trade_geo])
    r = np.array([t["r"] for t in trade_geo])
    mult = np.array([multipliers.get(i, 1.0) for i in range(len(trade_geo))])
    e = np.array([int(t["s0"]) + int(t["held"]) for t in trade_geo])
    shortfall = np.where(mult >= 1.0 - 1e-12, 0.0, w * r * (1.0 - mult))
    eq_adj = eq.copy()
    n = len(eq)
    for i in np.flatnonzero(shortfall != 0.0):
        ei = int(min(n - 1, max(int(e[i]), 0)))
        if ei < n:
            eq_adj[ei:] -= float(shortfall[i])
    costs_adj = float(res.costs) * (np.sum(mult * w) / np.sum(w)) if w.size else float(res.costs)
    return {"eq_adj": eq_adj, "costs_adj": costs_adj,
            "n_scaled": int(np.count_nonzero(np.abs(mult - 1.0) > 1e-9)),
            "shortfall_sum": round(float(np.sum(shortfall)), 8)}


def adjusted_monthly_metrics(eq_adj, costs_adj, sh, d0, d1) -> dict:
    """Месячные метрики скорректированной книги (mean/worst/p5/dd + cost-drag)."""
    mo = monthly_series(eq_adj, sh["hidx_dt"], d0, d1)
    s = pd.Series(np.asarray(eq_adj, dtype=float), index=sh["hidx_dt"]).dropna()
    sl = s[(s.index >= pd.Timestamp(d0)) & (s.index <= pd.Timestamp(d1))]
    dd = (sl / sl.cummax() - 1.0).min() if len(sl) else 0.0
    n_m = max(len(mo), 1)
    avg_eq = float(s.mean()) if np.isfinite(s).any() else 1.0
    cost_drag = float(costs_adj) / max(avg_eq, 1e-9) / n_m * 100
    return {
        "months": int(len(mo)),
        "mean_pct": round(float(mo.mean()), 3) if len(mo) else None,
        "worst_pct": round(float(mo.min()), 2) if len(mo) else None,
        "p5_pct": round(float(mo.quantile(0.05)), 2) if len(mo) else None,
        "maxdd_pct": round(float(dd * 100), 2),
        "cost_drag_pct": round(cost_drag, 3),
    }


# ---------------------------------------------------------------------------
# NEXT-блок 3: SL less-favorable fill (worst(marker, trig-open, next-open))
# ---------------------------------------------------------------------------


def sl_worst_fill(sd, level, op_s, op_next, entry):
    """Худший fill для SL-выхода. Зеркалит frozen gap_fill (surge_judge_v5.py:
    long 255-260: min(level, op_триггера); short 266-270: max(level, op_триггера))
    и распространяет на open СЛЕДУЮЩЕГО бара (консервативно, менее благоприятно).
    Long: worst = min({level, op_s, op_next}∩finite); Short: worst = max(...).
    Возвращает (exit_worst, r_worst)."""
    level = float(level)
    entry = float(entry)
    cand = [level]
    for op in (op_s, op_next):
        if op is not None and np.isfinite(op):
            cand.append(float(op))
    x = min(cand) if int(sd) == 1 else max(cand)
    r = int(sd) * (x / entry - 1.0)
    return x, r


def sl_worst_apply(trade_geo, panel, col_of) -> dict:
    """Per-trade SL-worst: для сделок why=='sl' пересчитывает exit по worst(marker,
    trig-open, next-open). Возвращает {per_trade, shortfall_sum, n_sl, n_adjusted}.
    shortfall_i = w·(r_orig − r_adj) >= 0 (ухудшение P&L)."""
    Op = np.asarray(panel.open)
    n_slots = int(panel.n)
    out = {}
    total_short = 0.0
    n_adj = 0
    for i, t in enumerate(trade_geo):
        if t["why"] != "sl":
            out[i] = {"exit": float(t["exit"]), "r": float(t["r"]), "shortfall": 0.0}
            continue
        col = col_of.get(str(t["secid"]))
        s_trig = int(t["s0"]) + int(t["held"])
        op_s = float(Op[s_trig, col]) if col is not None and s_trig < n_slots else None
        op_next = float(Op[s_trig + 1, col]) if col is not None and s_trig + 1 < n_slots else None
        x, r = sl_worst_fill(int(t["sd"]), t["level"], op_s, op_next, t["entry"])
        short = float(t["w"]) * (float(t["r"]) - r)
        total_short += max(short, 0.0)
        n_adj += int(int(r) != t["r"] or float(x) != t["exit"])
        out[i] = {"exit": float(x), "r": float(r), "shortfall": max(short, 0.0)}
    return {"per_trade": out, "shortfall_sum": round(total_short, 8),
            "n_sl": int(sum(1 for t in trade_geo if t["why"] == "sl")),
            "n_adjusted": int(n_adj)}


def apply_sl_worst_eq(eq, trade_geo, slw, n) -> np.ndarray:
    """eq_adj = eq − Σ shortfall после слота выхода SL-сделки (приближение:
    ухудшение вычитается постфактум; консервативно)."""
    eq_adj = np.asarray(eq, dtype=float).copy()
    for i, t in enumerate(trade_geo):
        sf = slw["per_trade"][i]["shortfall"]
        if sf <= 1e-12:
            continue
        e = int(min(int(n) - 1, max(int(t["s0"]) + int(t["held"]), 0)))
        if e < int(n):
            eq_adj[e:] -= float(sf)
    return eq_adj


# ---------------------------------------------------------------------------
# placebo (row-perm |G| в слоте; per-perm детерминизм) + месяц-блок placebo
# ---------------------------------------------------------------------------


def permuted_score_step(G, seed: int) -> np.ndarray:
    """Одна перестановка внутри каждого слота (destroy cross-sectional rank).
    Детерминировано по (G, seed)."""
    rng = np.random.default_rng(int(seed))
    Gp = np.empty_like(G)
    for s in range(G.shape[0]):
        Gp[s] = rng.permutation(G[s])
    return Gp


def month_block_placebo(mo_pct, n_perm=PLACEBO_N, seed=CI_SEED) -> dict:
    """Перестановка календарных месяцев (>=100); p = P(mean_perm >= mean_fact)."""
    v = np.asarray([float(x) for x in mo_pct])
    n = int(len(v))
    if n == 0:
        return {"p_value": 1.0, "n_perm": int(n_perm), "mean_fact": None,
                "n_above": 0, "seed": int(seed), "months": 0}
    rng = np.random.default_rng(int(seed))
    fact = float(v.mean())
    means = np.empty(int(n_perm))
    for b in range(int(n_perm)):
        means[b] = rng.permutation(v).mean()
    n_above = int(np.count_nonzero(means >= fact))
    return {"p_value": round(n_above / int(n_perm), 4), "n_perm": int(n_perm),
            "mean_fact": round(fact, 4), "n_above": n_above, "seed": int(seed),
            "months": n}


def _book_perm_task(task):
    """Placebo/FDR: permuted G (row-perm в слоте), политика конфига; mean книги (%)."""
    sh = _shared()
    cfg = dict(task["cfg"])
    Gp = permuted_score_step(np.asarray(sh["G"], dtype=np.float64),
                             seed=int(PLACEBO_SEED) * 1000 + int(task["i"]))
    Gg = mask_gate(Gp, float(task["thr"]))
    res = _run_judge(sh, cfg, Gg, allow=sh["M_BOTH"],
                     tag=f"perm i{task['i']} {cfg_str(cfg)}")
    return round(float(res.metrics["monthly_mean_pct"] or 0.0), 6)


# ---------------------------------------------------------------------------
# train-фолды / nested-k (k из {3,4,5}; gate q=NESTED_Q; PIT)
# ---------------------------------------------------------------------------


def build_train_folds(sh, n_folds: int = 4):
    """4 хронологических train-фолда по ~12 мес (дни <= train_end)."""
    te = sh["train_end"]
    train_days = sorted({pd.Timestamp(x).normalize() for x, hh in
                         zip(sh["panel"].slot_day, sh["hidx_dt"]) if hh <= te})
    L = len(train_days)
    if L < 3 * int(n_folds):
        raise RuntimeError(f"train days < 3*{n_folds}: {L} (стратов на nested-k нет)")
    folds = []
    for i, ix in enumerate(np.array_split(np.arange(L), int(n_folds))):
        d0, d1 = train_days[int(ix[0])], train_days[int(ix[-1])]
        folds.append(dict(f=int(i), d0=pd.Timestamp(d0), d1=pd.Timestamp(d1),
                          n_days=int(len(ix))))
    return folds


def nested_fold_select(sh, G_masked, fold):
    """Вложенный выбор k на фолде: книга на eval-окне для k{3,4,5};
    k_f = argmax mean s.t. worst >= -2.5 (fallback max-mean, tie-break меньше k)."""
    in_win = (sh["day"] >= fold["d0"]) & (sh["day"] <= fold["d1"])
    per_k = {}
    for k in K_GRID:
        cfg = _cfg(k, NESTED_Q)
        res = _run_judge(sh, cfg, G_masked, allow=sh["M_BOTH"] & in_win,
                         tag=f"nested f{fold['f']} k{k}")
        mm = s0._month_metrics_in(np.asarray(res.eq, dtype=float),
                                  sh["hidx_list"], fold["d0"], fold["d1"])
        per_k[k] = dict(mean=mm["mean_pct"] if mm else None,
                        worst=mm["worst_pct"] if mm else None,
                        months=int(mm["months"]) if mm else 0,
                        n=int(len(res.trade_geo)))
    good = [k for k in K_GRID if per_k[k]["worst"] is not None
            and per_k[k]["worst"] >= PBO_VALID_WORST]
    pool = good if good else [k for k in K_GRID if per_k[k]["mean"] is not None]
    best = max(pool, key=lambda k: (per_k[k]["mean"], -k)) if pool else None
    return dict(fold=int(fold["f"]), d0=str(fold["d0"].date()),
                d1=str(fold["d1"].date()), n_days=int(fold["n_days"]),
                per_k=per_k, k_f=best,
                rule="argmax mean s.t. worst >= -2.5 (fallback max-mean, "
                     "tie-break меньше k)")


# ---------------------------------------------------------------------------
# cost-стресс
# ---------------------------------------------------------------------------


def cost_stress_gate(mean_at_20bp, n_at_20bp, thr_mean=STRESS_20_GATE_MEAN,
                     thr_n=STRESS_20_GATE_N):
    """Гейт cost-стресса 20 бп RT."""
    return bool(mean_at_20bp is not None and mean_at_20bp >= thr_mean
                and (n_at_20bp or 0) >= thr_n)


# ---------------------------------------------------------------------------
# вердикт / маргин (чистая функция)
# ---------------------------------------------------------------------------


def evaluate_margin(m: dict) -> dict:
    """Полный маргин приёмки (gate + inner + NEXT) из чисел книги."""
    checks = {
        "gate_mean_ge_3": bool(m.get("mean") is not None and m["mean"] >= 3.0),
        "gate_p5_ge_m3": bool(m.get("p5") is not None and m["p5"] >= -3.0),
        "gate_worst_ge_m3": bool(m.get("worst") is not None and m["worst"] >= -3.0),
        "gate_maxdd_ge_m10": bool((m.get("maxdd") or 0.0) >= -10.0),
        "gate_ci_lb_gt_0": bool(m.get("ci_lb") is not None and m["ci_lb"] > 0.0),
        "gate_placebo_p_le_005": bool(m.get("placebo_p") is not None
                                      and m["placebo_p"] <= PLACEBO_P_MAX),
        "gate_n_ge_100": bool((m.get("n") or 0) >= N_TRADES_MIN),
        "inner_worst_ge_m2p5": bool(m.get("worst") is not None and m["worst"] >= MARGIN_WORST),
        "inner_cost_le_027": bool(m.get("cost") is not None and m["cost"] <= COST_DRAG_MAX),
        "inner_val_mean_ge_3": bool(m.get("val_mean") is not None
                                    and m["val_mean"] >= MARGIN_VAL_MEAN),
        "inner_by_year_5of7": bool((m.get("by_year_n_pos") or 0) >= BY_YEAR_MIN),
        "next_pbo_le_02": bool(m.get("pbo") is not None and m["pbo"] <= PBO_MAX),
        "next_kf_in_45": bool(m.get("k_f_in_45")),
        "next_fdr_q_le_010": bool(m.get("fdr_q") is not None and m["fdr_q"] <= FDR_Q_MAX),
        "next_placebo_n_ge_100": bool((m.get("placebo_n") or 0) >= 100),
        "next_month_block_p_le_005": bool(m.get("month_block_p") is not None
                                          and m["month_block_p"] <= PLACEBO_P_MAX),
        "next_cluster_1x": bool(m.get("cluster_enforced")),
        "next_concentration_ok": bool(m.get("conc_ok")),
        "next_stress20_mean_ge_27": bool(m.get("stress20_mean") is not None
                                         and m["stress20_mean"] >= STRESS_20_GATE_MEAN),
        "next_stress20_n_ge_100": bool((m.get("stress20_n") or 0) >= STRESS_20_GATE_N),
        "next_n_test_0": bool(m.get("n_test") == 0),
    }
    gate_keys = ("gate_mean_ge_3", "gate_p5_ge_m3", "gate_worst_ge_m3",
                 "gate_maxdd_ge_m10", "gate_ci_lb_gt_0", "gate_placebo_p_le_005",
                 "gate_n_ge_100")
    inner_keys = ("inner_worst_ge_m2p5", "inner_cost_le_027", "inner_val_mean_ge_3",
                  "inner_by_year_5of7")
    next_keys = ("next_pbo_le_02", "next_kf_in_45", "next_fdr_q_le_010",
                 "next_placebo_n_ge_100", "next_month_block_p_le_005",
                 "next_cluster_1x", "next_concentration_ok",
                 "next_stress20_mean_ge_27", "next_stress20_n_ge_100", "next_n_test_0")
    return {
        "checks": checks,
        "gate_pass": bool(all(checks[k] for k in gate_keys)),
        "inner_pass": bool(all(checks[k] for k in inner_keys)),
        "next_pass": bool(all(checks[k] for k in next_keys)),
        "pass": bool(all(checks[k] for k in gate_keys + inner_keys + next_keys)),
        "failing": [k for k in gate_keys + inner_keys + next_keys if not checks[k]],
    }


# ---------------------------------------------------------------------------
# полный прогон
# ---------------------------------------------------------------------------


def _n_test_days(sh, val_end) -> int:
    """Число слотов-дней панели позже val_end (аудит; должно быть 0)."""
    return int(sum(1 for d0 in set(sh["panel"].slot_day)
                   if pd.Timestamp(d0) > pd.Timestamp(val_end)))


def run_experiment(score_path=None, n_workers: int = 8, use_pool: bool = True,
                   placebo_n: int = PLACEBO_N, sl_fill: str = "worst",
                   fixture: dict | None = None) -> dict:
    """Полный A1+NEXT прогон. Детерминирован; elapsed_s вне payload."""
    t0 = time.time()
    if placebo_n < 100:
        raise ValueError(f"placebo_n {placebo_n} < 100 нарушает гейт")
    if sl_fill not in ("worst", "marker"):
        raise ValueError(f"--sl-fill {sl_fill} вне {('worst', 'marker')}")
    if fixture is None and (score_path is None or not Path(score_path).exists()):
        raise FileNotFoundError("реальный прогон требует --score npz (или --smoke)")
    if fixture is not None and score_path is not None:
        raise ValueError("--smoke и --score одновременно запрещены")

    global _SCORE_PATH, _FIXTURE
    _SCORE_PATH = str(score_path) if score_path else None
    _FIXTURE = fixture
    sh = _shared()
    is_fixture = fixture is not None
    d0 = pd.Timestamp(fixture["d0"]) if is_fixture else pd.Timestamp(sh["hidx_dt"].min())
    d1 = pd.Timestamp(fixture["d1"]) if is_fixture else VAL_END_TS
    train_end = sh["train_end"]
    first_val_day = sh["first_val_day"]
    val_end = sh["val_end"]

    configs = grid_configs_full()            # 9 (факты/PBO/nested)
    traded = grid_configs_traded()           # 6 (placebo/FDR/кандидат)
    assert len(configs) == 9 and len(traded) == 6
    G = np.asarray(sh["G"], dtype=np.float64)

    # q-гейты: порог зависит только от q (train-квантиль |G|) — PIT
    thr_by_q = {float(q): gate_threshold(sh, G, float(q)) for q in Q_GRID}

    # ---- 9 фактов (книга + месячные; PBO-матрица) -----------------------------
    facts = {}
    mo_mats = {}
    for c in configs:
        key = cfg_str(c)
        Gg = mask_gate(G, thr_by_q[float(c["q"])])
        res = _run_judge(sh, c, Gg, allow=sh["M_BOTH"], tag=f"fact {key}")
        b = book_metrics(res, int(c["k"]))
        mo = monthly_series(res.eq, sh["hidx_dt"], d0, d1)
        facts[key] = dict(book=b,
                          mean_mo=round(float(mo.mean()), 6) if len(mo) else None,
                          n_trades=int(len(res.trade_geo)),
                          n_missed=int(res.n_missed_fill),
                          n_attempts=int(res.n_attempts))
        mo_mats[key] = mo

    # ---- deployment-конфиг: k из nested-k (fallback 4), q=DEPLOY_Q -------------
    folds = None
    nested = []
    k_f = None
    try:
        folds = build_train_folds(sh, 4)
        Gcand = mask_gate(G, thr_by_q[NESTED_Q])
        nested = [nested_fold_select(sh, Gcand, f) for f in folds]
        k_fs = [n["k_f"] for n in nested if n["k_f"] is not None]
        cnt = Counter(k_fs)
        k_f = cnt.most_common(1)[0][0] if cnt else None
    except RuntimeError as ex:
        nested = [{"error": str(ex)}]
        k_f = None
    deploy_k = int(k_f) if (k_f in K_TRADED) else 4   # k=3 excluded -> fallback 4
    deploy_cfg = _cfg(deploy_k, DEPLOY_Q)
    dep_key = cfg_str(deploy_cfg)

    # ---- кандидат (deployment): сегменты/by_year/CI/скрины ---------------------
    Gdep = mask_gate(G, thr_by_q[DEPLOY_Q])
    res_dep = _run_judge(sh, deploy_cfg, Gdep, allow=sh["M_BOTH"], tag="deployment")
    dep_book = book_metrics(res_dep, int(deploy_cfg["k"]))
    mo_dep = monthly_series(res_dep.eq, sh["hidx_dt"], d0, d1)
    ci = a1.ci_bootstrap(mo_dep, B=B_BOOT, seed=CI_SEED, q=0.05)
    by_year = by_year_dict(mo_dep)
    n_pos = sum(1 for y in by_year if by_year[y]["mean"] is not None
                and by_year[y]["mean"] > 0)
    months_lt_3 = round(float((mo_dep < -3).mean()), 4) if len(mo_dep) else None
    train_seg = s0._month_metrics_in(np.asarray(res_dep.eq, dtype=float),
                                     sh["hidx_list"], d0, train_end)
    val_seg = s0._month_metrics_in(np.asarray(res_dep.eq, dtype=float),
                                   sh["hidx_list"], first_val_day, val_end)
    d8_full, d8_full_n = a1.d_at_k(G, sh["ret24m"], k=8)
    d8_mask, d8_mask_n = a1.d_at_k(G, sh["ret24m"], k=8, mask=sh["M_BOTH"])
    ic_raw = s0.rank_ic(G, sh["ret24m"])

    # ---- placebo (row-perm) через Pool -----------------------------------------
    tasks = [dict(i=int(i), cfg=dict(traded[j]), thr=thr_by_q[float(traded[j]["q"])])
             for j in range(len(traded)) for i in range(int(placebo_n))]
    if use_pool:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(n_workers), initializer=_init_worker,
                      initargs=(_SCORE_PATH, _FIXTURE)) as pool:
            res_means = list(pool.map(_book_perm_task, tasks, chunksize=2))
    else:
        res_means = [_book_perm_task(t) for t in tasks]
    per_cfg = {cfg_str(c): [] for c in traded}
    for t, val in zip(tasks, res_means):
        per_cfg[cfg_str(t["cfg"])].append(val)
    means = {k: np.asarray(v, dtype=float) for k, v in per_cfg.items()}
    p_vals = {cfg_str(c): a1.placebo_pvalue(
        float(facts[cfg_str(c)]["book"]["mean_pct"] or 0.0), means[cfg_str(c)])
        for c in traded}
    sig_arr, n_sig, q_bh = a1.fdr_bh_qs([p_vals[cfg_str(c)] for c in traded], FDR_ALPHA)
    placebo_p = float(p_vals[dep_key])
    placebo_cfg = {cfg_str(c): means[cfg_str(c)] for c in traded}
    mbp = month_block_placebo(mo_dep, n_perm=placebo_n)

    # ---- PBO (9 конфигов, месяцы) ---------------------------------------------
    idx0 = list(mo_mats.values())[0].index
    n_cols = len(idx0)
    union_used = False
    for key, mo in mo_mats.items():
        if not mo.index.equals(idx0):
            union_used = True
            break
    if union_used:
        uni = idx0
        for mo in mo_mats.values():
            uni = uni.union(mo.index)
        idx0 = uni
        n_cols = len(uni)
    M = np.zeros((len(configs), n_cols), dtype=np.float64)
    for j, c in enumerate(configs):
        key = cfg_str(c)
        M[j, :] = mo_mats[key].reindex(idx0).fillna(0.0).to_numpy(dtype=float)
    pbo = a1._pbo_cscv(M, s_groups=N_PBO_S, valid_worst=PBO_VALID_WORST,
                       cfg_packs=np.asarray([cfg_pack(c) for c in configs],
                                            dtype=np.float64))
    # k_f-стабильность (nested)
    usable = [n_["k_f"] for n_ in nested if isinstance(n_, dict) and n_.get("k_f")]
    cnt2 = Counter(usable)
    k_mode = cnt2.most_common(1)[0][0] if cnt2 else None
    k_f_in_45 = bool(k_mode in K_TRADED)

    # ---- NEXT: cluster (в канонной книге) + concentration + SL-worst -----------
    n_clusters = int(len(set(sh["cluster_of"].values())))
    cluster_enforced = n_clusters >= 2   # judge(``cluster=...``) применяет ≤1/кластер
    grp, conc_viol, max_name_w, max_sector_w = concentration_panel_stats(
        res_dep.trade_geo, np.asarray(res_dep.eq, float), sh["cluster_of"],
        int(sh["n"]), NAME_CAP_NAV, SECTOR_CAP_NAV)
    conc_mult = concentration_multipliers(grp, NAME_CAP_NAV, SECTOR_CAP_NAV)
    conc_adj = apply_weight_multipliers(res_dep, conc_mult)
    conc_metrics = adjusted_monthly_metrics(conc_adj["eq_adj"], conc_adj["costs_adj"],
                                            sh, d0, d1)
    conc_ok = bool(len(conc_viol) == 0)

    slw = sl_worst_apply(res_dep.trade_geo, sh["panel"], sh["col_of"])
    if sl_fill == "worst":
        eq_sl = apply_sl_worst_eq(np.asarray(res_dep.eq, float), res_dep.trade_geo,
                                  slw, int(sh["n"]))
        sl_metrics = adjusted_monthly_metrics(eq_sl, float(res_dep.costs), sh, d0, d1)
        sl_metrics["n_sl_adjusted"] = slw["n_adjusted"]
        sl_metrics["sl_shortfall_sum"] = slw["shortfall_sum"]
    else:   # marker — frozen книга без SL-worst
        sl_metrics = dict(mean_pct=dep_book["mean_pct"], worst_pct=dep_book["worst_pct"],
                          p5_pct=dep_book["p5_pct"], maxdd_pct=dep_book["maxdd_pct"],
                          cost_drag_pct=dep_book["cost_drag_pct"],
                          months=dep_book.get("months") if dep_book.get("months")
                          else len(mo_dep))
    # cost-стресс (deployment; восходящий)
    stress = {}
    for cbp in STRESS_PER_SIDE:
        res_s = _run_judge(sh, deploy_cfg, Gdep, allow=sh["M_BOTH"], cost_bp=float(cbp),
                           tag=f"stress {cbp}")
        bs = book_metrics(res_s, int(deploy_cfg["k"]))
        stress[f"rt{2 * float(cbp):.1f}"] = {
            "cost_bp_per_side": cbp, "cost_bp_rt": round(2 * cbp, 2),
            "mean": bs["mean_pct"], "worst": bs["worst_pct"], "p5": bs["p5_pct"],
            "dd": bs["maxdd_pct"], "n": bs["n"],
            "cost_drag": bs["cost_drag_pct"]}
    stress20 = stress.get("rt20.0", {})

    # ---- маргин (консервативный: min по канон/SL-worst/conc; cost — max) --------
    def _min_lst(*vals):
        finite = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(min(finite)) if finite else None

    def _max_lst(*vals):
        finite = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(max(finite)) if finite else None

    marg_mean = _min_lst(dep_book["mean_pct"], sl_metrics.get("mean_pct"),
                         conc_metrics.get("mean_pct"))
    marg_worst = _min_lst(dep_book["worst_pct"], sl_metrics.get("worst_pct"),
                          conc_metrics.get("worst_pct"))
    marg_p5 = _min_lst(dep_book["p5_pct"], sl_metrics.get("p5_pct"),
                       conc_metrics.get("p5_pct"))
    marg_dd = _min_lst(dep_book["maxdd_pct"], sl_metrics.get("maxdd_pct"),
                       conc_metrics.get("maxdd_pct"))
    marg_cost = _max_lst(dep_book["cost_drag_pct"], sl_metrics.get("cost_drag_pct"),
                         conc_metrics.get("cost_drag_pct"))
    n_test = int(res_dep.audit["n_test_in_aggregates"])
    n_test_days = _n_test_days(sh, val_end)
    margin = {
        "mean": marg_mean, "p5": marg_p5, "worst": marg_worst, "maxdd": marg_dd,
        "cost": marg_cost, "n": dep_book["n"],
        "ci_lb": ci["lb"], "ci_ub": None, "ci_mean": ci["mean"], "ci_months": ci["months"],
        "placebo_p": placebo_p, "placebo_n": int(placebo_n),
        "month_block_p": mbp["p_value"],
        "by_year_n_pos": int(n_pos), "by_year_total": int(len(by_year)),
        "val_mean": float(val_seg["mean_pct"]) if val_seg else None,
        "train_mean": float(train_seg["mean_pct"]) if train_seg else None,
        "pbo": pbo["pbo"], "k_f_in_45": k_f_in_45,
        "fdr_q": round(q_bh, 4) if q_bh is not None else None,
        "cluster_enforced": bool(cluster_enforced),
        "conc_ok": bool(conc_ok),
        "stress20_mean": stress20.get("mean"), "stress20_n": stress20.get("n"),
        "n_test": int(n_test), "n_test_days": int(n_test_days),
    }
    verdict_margin = evaluate_margin(margin)

    # ---- аудит -----------------------------------------------------------------
    audit = {
        "n_test_in_aggregates": int(n_test),
        "n_test_days": int(n_test_days),
        "n_slots": int(sh["n"]), "n_names": int(sh["m"]),
        "n_clusters": int(n_clusters),
        "missed_ratio": round(float(res_dep.n_missed_fill) / max(float(res_dep.n_attempts), 1.0), 6),
        "missed_max": MISSED_MAX,
        "n_attempts": int(res_dep.n_attempts), "n_missed": int(res_dep.n_missed_fill),
        "warmup_days": int(sh["warmup"]),
        "sl_fill": str(sl_fill),
    }

    report = {
        "experiment": "surge-cand2-accept-20261228",
        "pre_reg_ticket": "T-20261228-104",
        "is_fixture": bool(is_fixture),
        "score_path": str(score_path) if score_path else ("fixture synthetic G" if is_fixture else None),
        "splits": {"train_end": str(train_end.date()), "first_val_day": str(first_val_day.date()),
                   "val_end": str(val_end.date()), "n_test_read": int(n_test)},
        "deployment": {"k": int(deploy_k), "q": float(DEPLOY_Q),
                       "k_f": k_f, "k_mode": k_mode, "k_f_in_45": bool(k_f_in_45),
                       "fallback_rule": "k_f if in {4,5} else 4 (k=3 excluded from trading)"},
        "gate_thresholds": {f"q{float(q):.2f}": round(thr_by_q[float(q)], 6) for q in Q_GRID},
        "configs": {cfg_str(c): c for c in configs},
        "facts": facts,
        "screens": {"d8_full_bp": d8_full, "d8_full_n": d8_full_n,
                    "d8_masked_bp": d8_mask, "d8_masked_n": d8_mask_n,
                    "ic_raw": ic_raw},
        "canon": {"book": dep_book,
                  "segments": {"train": train_seg, "val": val_seg},
                  "by_year": {y: {"mean": by_year[y]["mean"], "months": by_year[y]["months"]}
                              for y in by_year},
                  "by_year_n_positive": int(n_pos),
                  "months_lt_3pct": months_lt_3,
                  "ci": ci, "ci_lb": ci["lb"],
                  "n_missed": int(res_dep.n_missed_fill),
                  "n_attempts": int(res_dep.n_attempts)},
        "placebo": {"per_config": {cfg: {"p_value": p_vals[cfg]} for cfg in p_vals},
                    "p_deployment": placebo_p, "n_perm": int(placebo_n),
                    "seed": PLACEBO_SEED, "placebo_cfg": {cfg: means[cfg].tolist()
                                                          for cfg in means}},
        "fdr": {"n_p_values": int(len(p_vals)),
                "p_values": {cfg: p_vals[cfg] for cfg in p_vals},
                "significant": int(n_sig), "q_bh_min": round(q_bh, 4) if q_bh is not None else None,
                "significant_configs": [cfg_str(c) for c, s in zip(traded, sig_arr) if bool(s)]},
        "pbo": pbo,
        "nested_k": {"k_f_list": [n_.get("k_f") if isinstance(n_, dict) else None for n_ in nested],
                     "k_mode": k_mode, "stable_in_45": bool(k_f_in_45),
                     "per_fold": nested},
        "stress": stress,
        "next": {
            "cluster": {"enforced": bool(cluster_enforced), "n_clusters": int(n_clusters)},
            "concentration": {"violations": conc_viol, "max_name": max_name_w,
                              "max_sector": max_sector_w,
                              "n_scaled": conc_adj["n_scaled"],
                              "shortfall_sum": conc_adj["shortfall_sum"],
                              "metrics": conc_metrics,
                              "caps": {"name_nav": NAME_CAP_NAV, "sector_nav": SECTOR_CAP_NAV}},
            "sl_worst": {"n_sl": slw["n_sl"], "n_adjusted": slw["n_adjusted"],
                         "shortfall_sum": slw["shortfall_sum"],
                         "metrics": sl_metrics, "fill": str(sl_fill)},
            "month_block_placebo": mbp,
        },
        "margin": margin,
        "margin_verdict": verdict_margin,
        "audit": audit,
    }

    if verdict_margin["pass"]:
        verdict = "МАРГИН-ПРИЁМКА PASS (gate+inner+NEXT) — кандидат к 3×2-верификации и test"
    else:
        verdict = ("МАРГИН-ПРИЁМКА FAIL — " +
                   ", ".join(verdict_margin["failing"]))
    if is_fixture:
        verdict = "FIXTURE (синтетический скор, НЕ реальная модель): " + verdict
    report["verdict"] = verdict
    report["elapsed_s"] = round(time.time() - t0, 2)
    return report


# ---------------------------------------------------------------------------
# payload/SHA/markdown/CLI
# ---------------------------------------------------------------------------


def _md(report, payload) -> str:
    z = a1._py(report)
    L = [
        f"# surge-cand2-accept-20261228 — NEXT-приёмка кандидата-2 (T-20261228-104)",
        "",
        f"- payload_sha256: `{payload}` · elapsed_s: {z['elapsed_s']} · "
        f"is_fixture: {z['is_fixture']} · score_path: {z['score_path']} · "
        f"n_test_read: {z['splits']['n_test_read']}",
        "",
        "## Вердикт",
        f"- {z['verdict']}",
        f"- маргин: `{json.dumps(z['margin'], ensure_ascii=False)}`",
        f"- gate_pass={z['margin_verdict']['gate_pass']} · "
        f"inner_pass={z['margin_verdict']['inner_pass']} · "
        f"next_pass={z['margin_verdict']['next_pass']} · "
        f"failures=`{z['margin_verdict']['failing']}`",
        "",
        "## Deployment",
        f"- `{json.dumps(z['deployment'], ensure_ascii=False)}` · "
        f"гейты train-q: `{json.dumps(z['gate_thresholds'], ensure_ascii=False)}`",
        "",
        "## Кандидат (канон, deployment)",
        f"- книга: `{json.dumps(z['canon']['book'], ensure_ascii=False)}`",
        f"- сегменты: train `{json.dumps(z['canon']['segments']['train'], ensure_ascii=False)}` · "
        f"val `{json.dumps(z['canon']['segments']['val'], ensure_ascii=False)}`",
        f"- by-year: `{json.dumps({k: v['mean'] for k, v in z['canon']['by_year'].items()}, ensure_ascii=False)}` "
        f"(+)= {z['canon']['by_year_n_positive']}/{sum(1 for v in z['canon']['by_year'].values() if v['mean'] is not None)}"
        f" (non-empty / total {len(z['canon']['by_year'])} лет)",
        f"- месяц<−3%: {z['canon']['months_lt_3pct']} · скрины: `{json.dumps(z['screens'], ensure_ascii=False)}`",
        f"- CI LB (B={z['canon']['ci']['B']}): {z['canon']['ci']['lb']} · "
        f"missed {z['canon']['n_missed']}/{z['canon']['n_attempts']}",
        "",
        "## Placebo + FDR + PBO",
        f"- placebo p(deployment)={z['placebo']['p_deployment']} (n={z['placebo']['n_perm']}) · "
        f"per_config=`{json.dumps(z['placebo']['per_config'], ensure_ascii=False)}`",
        f"- FDR: significant={z['fdr']['significant']} · q_bh_min={z['fdr']['q_bh_min']} · "
        f"significant_configs=`{z['fdr']['significant_configs']}`",
        f"- PBO (CSCV): `{json.dumps(z['pbo'], ensure_ascii=False)}`",
        "",
        "## Nested-k (4 train-фолда, q=0.85)",
        f"- k_f_list=`{z['nested_k']['k_f_list']}` · mode={z['nested_k']['k_mode']} · "
        f"stable_in_45={z['nested_k']['stable_in_45']}",
        "",
        "## NEXT-блоки",
        f"- cluster: `{json.dumps(z['next']['cluster'], ensure_ascii=False)}`",
        f"- concentration: `{json.dumps(z['next']['concentration'], ensure_ascii=False)}`",
        f"- SL worst-fill: `{json.dumps(z['next']['sl_worst'], ensure_ascii=False)}`",
        f"- month-block placebo: `{json.dumps(z['next']['month_block_placebo'], ensure_ascii=False)}`",
        "",
        "## Cost-стресс (RT бп)",
        f"- `{json.dumps({k: v for k, v in z['stress'].items() if v.get('mean') is not None}, ensure_ascii=False)}`"
        f" · gate(20 бп RT): mean≥{STRESS_20_GATE_MEAN} ∧ n≥{STRESS_20_GATE_N}",
        "",
        "## Аудит",
        f"- `{json.dumps(z['audit'], ensure_ascii=False)}`",
        "",
        "> FIXTURE-заметка: этот отчёт — смоук на синтетическом скоре над срезом панели "
        "2019 (не test). Реальная приёмка — на артефакте B1 (`reports/surge-cand2-chain-20261228.S.npz`); "
        "canon==RERUN x2 проверяется по байт-идентичности payload_sha256.", "",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default=str(_DEF_NPZ))
    ap.add_argument("--smoke", action="store_true", help="смоук на синтетическом G (срез 2019)")
    ap.add_argument("--out", default=str(ROOT / "reports/surge-cand2-accept-20261228"))
    ap.add_argument("--placebo-n", type=int, default=PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--sl-fill", choices=("worst", "marker"), default="worst")
    a = ap.parse_args(argv)
    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает гейт 'placebo >= 100'")
    if a.n_workers < 1 or a.n_workers > 8:
        raise SystemExit("--n-workers вне [1,8]")
    if a.smoke:
        fixture = dict(d0=SMOKE_D0, d1=SMOKE_D1, train_end=SMOKE_TRAIN_END,
                       first_val_day=SMOKE_FIRST_VAL_DAY, warmup=SMOKE_WARMUP,
                       seed=FIXTURE_SEED)
        report = run_experiment(n_workers=a.n_workers, use_pool=True,
                                placebo_n=a.placebo_n, sl_fill=a.sl_fill,
                                fixture=fixture)
    else:
        report = run_experiment(score_path=a.score, n_workers=a.n_workers,
                                use_pool=True, placebo_n=a.placebo_n,
                                sl_fill=a.sl_fill)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    payload = a1._payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    out = Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(a1._py(report), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(a1._py(_ph), sort_keys=True, indent=2, ensure_ascii=False,
                   default=str), encoding="utf-8")
    out.with_suffix(".md").write_text(_md(report, payload), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "is_fixture": report["is_fixture"],
        "deployment": a1._py(report["deployment"]),
        "canon_book": a1._py(report["canon"]["book"]),
        "segments": a1._py(report["canon"]["segments"]),
        "by_year": a1._py({k: v["mean"] for k, v in report["canon"]["by_year"].items()}),
        "ci_lb": report["canon"]["ci"]["lb"],
        "placebo_p": report["placebo"]["p_deployment"],
        "fdr_q_min": report["fdr"]["q_bh_min"],
        "pbo": a1._py(report["pbo"]),
        "nested_k": a1._py({"k_f": report["nested_k"]["k_f_list"],
                            "mode": report["nested_k"]["k_mode"]}),
        "stress20": report["stress"].get("rt20.0"),
        "margin": a1._py(report["margin"]),
        "margin_pass": report["margin_verdict"]["pass"],
        "audit": a1._py(report["audit"]),
        "verdict": report["verdict"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
