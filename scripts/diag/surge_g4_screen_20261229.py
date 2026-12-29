"""G4 (PLAN-20261229-goal3): альфа-скрининг механизмов M1–M10 (кроме M3 — фьючерсы).

Шаг G4, пре-рег T-20261229-116 (зарегистрировано ДО кода/прогонов, commit bedaeaa).
Задача: найти ≥1 механизм MOEX-специфики, чей сигнал устойчиво (OOF, FDR по
семейству, ≥5/7 лет) даёт **ΔEV@top-k ≥ +15 %** к текущему скору gbdt70|shortable;
иначе — честный FAIL с числом (kill-критерий G4, ветка → ПЛАН ВЫПОЛНЕН + ADR).

Измерительная схема (ЕДИНАЯ, фиксирована пре-регом):
- метрика `EV@top-k` = `topk_ev_hit.ev_bp_per_trade` (k=5, H=8, cost 14.5 бп RT);
- панель = канон-маска G3 (`masked_panel_copy`+`mask_score_events` из
  `surge_g3_canon_20261229.py`, whitelist `1557d99c…`, 6 событий/87 слотов);
- вселенная shortable 73 (`data/reference/tradable_universe/RUN-20261228-g1/`,
  `restrict_columns`);
- каждый механизм строит собственную скор-матрицу `G_mech` (n,m) с ЕДИНОЙ
  конвенцией: `score=|G|`, `sides=sign(G)` (0 — вне allленной/маски); знак/окно
  зашиты в `G_mech` (side-конвенция варианта), NaN — вне активного слота.
  Затем универсально: `mask_score_events` → `restrict_columns` → `|G|/sign(G)`.

Механизмы этого скрипта: M1 (дивиденды, 4), M4 (US-гэп, 2), M6 (крупный часовой
ход, 2), M9 (розничный поток df-c1, 3), M10 (вола-overlay, 1), M5 (периодичность-
overlay, 1), M7 (экспирации/ребалансы-overlay, 1) = 14 вариантов. M2 (ставка ЦБ)
и M8 (SPO/байбэки) — NO-GO (числа, данные отсутствуют; ADR-0068). M3 (фьючерсы) —
отдельный скрипт `surge_g4_m3_futures_20261229.py`.

Планка PASS: `(EV ≥ EV_base×1.15 И EV ≥ 30 бп) ИЛИ EV ≥ 60 бп` И годы: mean EV
года > 0 в ≥5/7 календарных лет И FDR BH по семейству ≤ 0.10 (BH на p-values
вариантов семейства; p = доля sign-перестановок с EV ≥ факта, B=N_PERM≥100).

OOF: любые параметры (квантили/пороги/μ/σ — только по train-префиксу ≤ TRAIN_END
2023-09-12); rolling-PIT — только по прошлым барам. Никакой подгонки по
валидационному хвосту. `test`/заповедник (≥ 2025-04-24) не читается (assert по
максимальному дню панели, n_test_read=0, ADR-0044).

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_g4_screen_20261229.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import nn_robot.data.hg_d0_stats as hg_d0_stats
from nn_robot.data.hg_d3_metrics import topk_ev_hit

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G3_SCRIPT = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
BATTERY_SCRIPT = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
A1_SCRIPT = ROOT / "scripts" / "diag" / "surge_a1_accept_20261227.py"

GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"
UNIVERSE_JSON = ROOT / "data" / "reference" / "tradable_universe" / "RUN-20261228-g1" / "universe.json"
WHITELIST_JSON = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"
DFC1_DIR = ROOT / "data" / "processed" / "datasets" / "df-c1-20261225"
W1V_DIR = ROOT / "data" / "raw" / "w1_venue" / "RUN-20261203-183500-w1bv"
IMOEX_PARQUET = ROOT / "data" / "raw" / "imoex" / "RUN-20261208-imoex-full" / "imoex_daily.parquet"

TICKET = "T-20261229-116"
K_TOP = 5
H_HORIZON = 8
COST_BP_RT = 14.5
N_PERM = 100
SEED = 20261229
FDR_ALPHA = 0.10

# календарные годы панели (7 лет: 2019..2025)
YEARS = list(range(2019, 2026))
YEARS_MIN = 5

# константы данных (совпадают с каноном G3)
WHITELIST_SHA256 = "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")
TRAIN_END = pd.Timestamp("2023-09-12")

M9_FEATURES = ("vpin_proxy", "ofi_bvc_60", "auc_imb_open")
M7_FEATURES = ("exp_week_flag", "eom_flag")
M4_SCORE_FEATURE = "overnight_gap_z"

# регистрация вариантов (знак/окно зафиксированы пре-регом bedaeaa)
VARIANTS = {
    # family: [(variant_id, label)]
    "M1": [("M1a_s", "M1a pre-ex [−5,−1] short"), ("M1a_l", "M1a pre-ex [−5,−1] long"),
           ("M1b_l", "M1b post-ex [+1,+3] long"), ("M1b_s", "M1b post-ex [+1,+3] short")],
    "M4": [("M4a", "M4a continuation +sign(US o/n)"), ("M4b", "M4b reversal −sign(US o/n)")],
    "M6": [("M6a", "M6a reversal −sign(ret_prev_1h)"), ("M6b", "M6b continuation +sign(ret_prev_1h)")],
    "M9": [("M9a", "M9a vpin_proxy (lag1)"), ("M9b", "M9b ofi_bvc_60 (lag1)"),
           ("M9c", "M9c auc_imb_open (lag1)")],
    "M10": [("M10a", "M10a vol-overlay rv24 ≥ train-q60")],
    "M5": [("M5a", "M5a timing-overlay train top-|mean ret_1h| hours")],
    "M7": [("M7a", "M7a exp/eom-week overlay (train rule)")],
}


# ---------------------------------------------------------------------------
# чистые вспомогательные функции (unit-тестируются, без тяжёлых данных)
# ---------------------------------------------------------------------------

def scatter_cells(n, m, slot_row, name_col, values) -> np.ndarray:
    """(n, m) распред. по (slot_row, name_col): NaN вне клеток."""
    out = np.full((int(n), int(m)), np.nan, dtype=np.float64)
    sr = np.asarray(slot_row, dtype=np.int64)
    nc = np.asarray(name_col, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    out[sr, nc] = v
    return out


def sides_from_G(G: np.ndarray) -> np.ndarray:
    """sides = sign(G) (0 — NaN/вне); score=|G| собирается отдельно."""
    return np.where(np.isfinite(G), np.sign(G), 0).astype(np.int64)


def assemble_side_score(mag: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Сборка G_mech из |G| (=mag, NaN вне) и side ({-1,0,+1}): G=side*|G|."""
    mag = np.asarray(mag, dtype=np.float64)
    fm = np.isfinite(mag)
    return np.where(fm & (np.asarray(side) != 0), mag * np.asarray(side, dtype=np.float64), np.nan)


def zscore_train(vals: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """(n,m) z значений по per-name μ/σ, оценённым по train-маске слотов."""
    vals = np.asarray(vals, dtype=np.float64)
    tr = np.asarray(train_mask, dtype=bool)
    out = np.full_like(vals, np.nan)
    for c in range(vals.shape[1]):
        v = vals[tr, c]
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
        out[:, c] = (vals[:, c] - mu) / max(sd, 1e-9)
    return out


def lag1(vals: np.ndarray) -> np.ndarray:
    """Сигнал на слоте s берётся с предыдущего слота s-1 (PIT, лаг 1)."""
    out = np.full_like(vals, np.nan)
    out[1:, :] = vals[:-1, :]
    return out


def rolling_rv24(r: np.ndarray, window: int = 24, minp: int = 8) -> np.ndarray:
    """rv-фильтр: per-name rolling std |ret_1h| по 24 слотам, shift 1 (только прошлое)."""
    r = np.asarray(r, dtype=np.float64)
    n, m = r.shape
    out = np.full((n, m), np.nan)
    for c in range(m):
        s = pd.Series(r[:, c]).rolling(int(window), min_periods=int(minp)).std().shift(1)
        out[:, c] = s.to_numpy(dtype=np.float64)
    return out


def ex_dividend_days(own_days, last_buy_date) -> tuple:
    """(pre_days, post_days) вокруг ex-date (первый собственный торг. день после
    last_buy_date): pre = 5 дней [d_ex−5, d_ex−1], post = 3 дня [d_ex+1, d_ex+3]."""
    own = np.asarray([pd.Timestamp(d) for d in own_days])
    lb = pd.Timestamp(last_buy_date)
    i = int(np.searchsorted(own, lb, side="left"))
    if i + 1 >= len(own):
        return (), ()
    d_ex = i + 1
    pre = tuple(own[max(d_ex - 5, 0):d_ex])          # 5 торг. дней до ex (−5..−1)
    post = tuple(own[d_ex + 1:d_ex + 4])             # 3 торг. дня после ex (+1..+3)
    return pre, post


def hour_subset_top_abs(mean_by_hour: dict) -> list:
    """Часы с |mean| ≥ медианы |mean| (train-правило M5, справочно)."""
    hrs = sorted(mean_by_hour)
    av = np.asarray([abs(float(mean_by_hour[h])) for h in hrs], dtype=np.float64)
    if not len(av):
        return []
    med = float(np.nanmedian(av)) if np.isfinite(av).any() else 0.0
    return [h for h, a in zip(hrs, av) if np.isfinite(a) and a >= med]


def restrict_by_hours(G: np.ndarray, slot_hour, hours_keep) -> np.ndarray:
    """Overlay: G ограничить на слоты с slot_hour ∈ hours_keep (иначе NaN)."""
    G = np.array(G, dtype=np.float64, copy=True)
    keep = {int(h) for h in hours_keep}
    hh = np.asarray([int(h) for h in slot_hour])
    G[~np.isin(hh, list(keep)), :] = np.nan
    return G


def restrict_by_day_mask(G: np.ndarray, day_mask: np.ndarray) -> np.ndarray:
    """Overlay: G ограничить на слоты, где day_mask=True (иначе NaN)."""
    G = np.array(G, dtype=np.float64, copy=True)
    G[~np.asarray(day_mask, dtype=bool), :] = np.nan
    return G


def day_flag_mask_from_cells(cells_2d: np.ndarray, day_idx: np.ndarray, thr: float = 0.5):
    """Слот-маска дня по клеточным признакам (календарь): день активен, если у
    какого-либо имени в этот день flag ≥ thr."""
    cells_2d = np.asarray(cells_2d, dtype=np.float64)
    out = np.zeros(len(day_idx), dtype=bool)
    per_day = {}
    for s, d in enumerate(day_idx):
        row = cells_2d[s, :]
        f = row[np.isfinite(row)]
        if f.size and float(f.max()) >= thr:
            per_day[int(d)] = per_day.get(int(d), False) or True
    for s, d in enumerate(day_idx):
        out[s] = bool(per_day.get(int(d), False))
    return out


def year_positive_count(per_year: dict) -> int:
    """Сколько календарных лет (2019..2025) с mean EV года > 0."""
    return sum(1 for y in YEARS if per_year.get(str(y)) is not None and per_year.get(str(y)) > 0.0)


def family_fdr(p_values, alpha: float = FDR_ALPHA):
    """BH по p-values семейства: (sig_arr, n_sig, q_bh_min). Заимствовано из A1."""
    import surge_a1_accept_20261227 as a1
    ps = [float(x) if x is not None and np.isfinite(float(x)) else 1.0
          for x in p_values]
    sig_arr, n_sig, q_min = a1.fdr_bh_qs(ps, float(alpha))
    return np.asarray(sig_arr, dtype=bool), int(n_sig), float(q_min)


def plank_verdict(ev: float, ev_base: float, years_pos: int, fdr_sig: bool) -> str:
    """Планка PASS (пре-рег): (EV ≥ EV_base×1.15 И EV ≥ 30 бп) ИЛИ EV ≥ 60 бп,
    И годы ≥5/7 (mean EV года>0), И FDR-значимость варианта в семействе."""
    if not np.isfinite(ev):
        return "FAIL"
    bar = (ev >= ev_base * 1.15 and ev >= 30.0) or (ev >= 60.0)
    solid = (years_pos >= YEARS_MIN) and bool(fdr_sig)
    return "PASS" if (bar and solid) else "FAIL"


def measure(G: np.ndarray, panel) -> dict:
    """Единый замер: score=|G|, sides=sign(G) → topk_ev_hit (k=5,H=8,cost 14.5)."""
    score = np.abs(np.asarray(G, dtype=np.float64))
    sides = sides_from_G(G)
    res = topk_ev_hit(panel, score, sides, k=K_TOP, H=H_HORIZON,
                      cost_bp_rt=COST_BP_RT)
    return {
        "n_bets": int(res["n_bets"]),
        "ev_bp_per_trade": res["ev_bp_per_trade"],
        "hit": res["hit"],
        "precision_k": res["precision_k"],
        "k": int(res["k"]), "H": int(res["H"]), "cost_bp_rt": float(res["cost_bp_rt"]),
        "per_year_net_bp": {str(int(y)): round(float(v), 3) if v is not None else None
                            for y, v in res["per_year_net_bp"].items()},
        "se_year_net_bp": res.get("se_year_net_bp"),
    }


# ---------------------------------------------------------------------------
# загрузка shared (батарея) и канон-маски G3
# ---------------------------------------------------------------------------

def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_g3():
    return load_module(G3_SCRIPT, "surge_g3")


def load_battery():
    return load_module(BATTERY_SCRIPT, "cand2_battery")


def load_a1():
    return load_module(A1_SCRIPT, "surge_a1")


def load_shared(b):
    b._SCORE_PATH = str(GBDT70_NPZ)
    b._shared.cache_clear()
    return b._shared()


def load_universe_shortable() -> list:
    uni = json.loads(UNIVERSE_JSON.read_text(encoding="utf-8"))
    shortable = [str(s) for s in uni["shortable"]]
    assert len(shortable) == uni["n_shortable"] == 73, f"shortable {len(shortable)} != 73"
    return shortable


def build_mask(g3, secids, panel):
    wl_sha = hashlib.sha256(WHITELIST_JSON.read_bytes()).hexdigest()
    assert wl_sha == WHITELIST_SHA256, f"whitelist sha {wl_sha} != {WHITELIST_SHA256}"
    wl = json.loads(WHITELIST_JSON.read_text(encoding="utf-8"))
    m_events = g3.maskable_events(wl, secids)
    eslots = g3.event_slots(secids, panel.slot_day, m_events)
    n_slots = sum(int(ev["n"]) for ev in eslots)
    pm = g3.masked_panel_copy(panel, eslots)
    return wl_sha, m_events, eslots, n_slots, pm


def audit_panel(panel) -> dict:
    max_date = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()
    assert max_date <= MAX_PANEL_DAY.date(), \
        f"панель содержит дни > {MAX_PANEL_DAY.date()}: {max_date} (заповедник до G8)"
    return {"panel_max_date": str(max_date), "n_test_read": 0,
            "train_end": str(TRAIN_END.date())}


# ---------------------------------------------------------------------------
# df-c1 (фичи микроструктуры/календаря) — загрузка + выравнивание
# ---------------------------------------------------------------------------

class DfC1:
    def __init__(self, n: int, m: int, panel):
        idx = pd.read_parquet(DFC1_DIR / "index.parquet")
        fnames = json.loads((DFC1_DIR / "feature_names.json").read_text(encoding="utf-8"))
        raw = np.memmap(DFC1_DIR / "features.raw", dtype="float32", mode="r",
                        shape=(len(idx), len(fnames)))
        self.sr = idx["slot_row"].to_numpy(dtype=np.int64)
        self.nc = idx["name_col"].to_numpy(dtype=np.int64)
        self.fidx = {str(f): int(i) for i, f in enumerate(fnames)}
        self.raw = raw
        self.n, self.m = int(n), int(m)
        self.alignment = self._verify(idx, panel)

    def _verify(self, idx, panel) -> dict:
        n, m = self.n, self.m
        keys = self.sr * m + self.nc
        assert np.unique(keys).size == len(keys), "df-c1 (slot,name) не уникальны"
        valid = np.asarray(panel.valid)
        panel_keys = np.flatnonzero(valid).astype(np.int64)
        ok = set(keys.tolist()) == set(panel_keys.tolist())
        secids = list(panel.secids)
        slot_day = [pd.Timestamp(d) for d in panel.slot_day]
        rng = np.random.default_rng(SEED)
        samples = []
        for r in rng.choice(len(keys), min(3, len(keys)), replace=False).tolist():
            s, c = int(np.asarray(keys)[r]) // m, int(np.asarray(keys)[r]) % m
            samples.append({
                "slot_row": s, "name_col": c, "secid": str(secids[c]),
                "day": str(pd.Timestamp(slot_day[s]).date()),
            })
        return {
            "n_rows": int(len(keys)), "unique_cells_match_panel_valid": bool(ok),
            "panel_valid_bars": int(valid.sum()),
            "spot_rows": samples,
        }

    def scatter(self, feature: str) -> np.ndarray:
        vals = np.asarray(self.raw[:, self.fidx[str(feature)]], dtype=np.float64)
        return scatter_cells(self.n, self.m, self.sr, self.nc, vals)

    def col(self, feature: str) -> np.ndarray:
        return np.asarray(self.raw[:, self.fidx[str(feature)]], dtype=np.float64)


# ---------------------------------------------------------------------------
# механизмы
# ---------------------------------------------------------------------------

def build_m1(panel) -> dict:
    """M1 дивиденды: ex-окна [−5,−1] (short/long) и [+1,+3] (long/short),
    score=|z| train-стандартизованного yield, PIT declared_date ≤ слот."""
    div = pd.read_parquet(DIV_PARQUET)
    div = div[div["secid"].isin([str(s) for s in panel.secids])]
    div = div[(div["declared_date"].notna()) & (div["last_buy_date"].notna())]
    secids = list(panel.secids)
    col_of = {str(s): i for i, s in enumerate(secids)}
    slot_day = pd.DatetimeIndex([pd.Timestamp(d) for d in panel.slot_day])
    valid = np.asarray(panel.valid)
    close = np.asarray(panel.close, dtype=np.float64)

    # per-name собственный календарь торговых дней
    own_days = {}
    for c, s in enumerate(secids):
        own_days[s] = np.unique(slot_day[valid[:, c]])

    # события: (name, d_ex, pre_days, post_days, dyield)
    events = []
    for r in div.itertuples(index=False):
        nm = str(r.secid)
        if nm not in own_days or not len(own_days[nm]):
            continue
        pre, post = ex_dividend_days(own_days[nm], r.last_buy_date)
        if not pre and not post:
            continue
        d_ex = own_days[nm][int(np.searchsorted(own_days[nm], pd.Timestamp(r.last_buy_date),
                                                side="left")) + 1]
        d_ex_i = int(np.searchsorted(own_days[nm], d_ex, side="left"))
        ref_i = max(d_ex_i - 6, 0)
        ref_day = own_days[nm][ref_i]
        si = int(np.flatnonzero(slot_day == ref_day)[0]) if (slot_day == ref_day).any() else None
        pre_price = close[si, col_of[nm]] if si is not None and np.isfinite(close[si, col_of[nm]]) else np.nan
        dnet = float(r.dividend_net) if pd.notna(r.dividend_net) else np.nan
        dyield = dnet / pre_price if (np.isfinite(pre_price) and pre_price > 0 and np.isfinite(dnet)) else np.nan
        if not np.isfinite(dyield) or d_ex > MAX_PANEL_DAY:
            continue
        events.append({"name": nm, "col": col_of[nm], "d_ex": d_ex, "declared": pd.Timestamp(r.declared_date),
                       "pre": pre, "post": post, "dyield": float(dyield)})

    # train z yield (пулинг по train-событиям, d_ex ≤ TRAIN_END)
    tr_yields = np.array([e["dyield"] for e in events if e["d_ex"] <= TRAIN_END], dtype=np.float64)
    if tr_yields.size >= 2:
        l = np.log10(tr_yields[tr_yields > 0])
        mu, sd = float(l.mean()), float(l.std(ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
    else:
        mu, sd = 0.0, 1.0

    def _build(side_conv, pre: bool):
        G = np.full((len(slot_day), len(secids)), np.nan)
        for e in events:
            days = e["pre"] if pre else e["post"]
            if not days:
                continue
            dz = (np.log10(e["dyield"]) - mu) / max(sd, 1e-9) if e["dyield"] > 0 else 0.0
            for d in days:
                if d > MAX_PANEL_DAY or e["declared"] > pd.Timestamp(d):
                    continue
                sels = np.flatnonzero(slot_day == np.datetime64(pd.Timestamp(d)))
                G[sels, e["col"]] = float(side_conv * abs(dz))
        return G

    return {
        "M1a_s": _build(-1.0, True),      # pre-ex short
        "M1a_l": _build(+1.0, True),      # pre-ex long
        "M1b_l": _build(+1.0, False),     # post-ex long
        "M1b_s": _build(-1.0, False),     # post-ex short
    }


def _us_gap_for():
    """Mapping MOEX trading day → US overnight consensus (majority sign spx/ndx/brn).

    US o/n для MOEX-дня D — возврат US-индексов между последними двумя US-закрытиями,
    которые произошли строго до открытия MOEX в день D (последний US-день < D)."""
    arrs = {}
    for s in ("spx", "ndx", "brn"):
        df = pd.read_parquet(W1V_DIR / f"{s}.parquet").sort_values("TRADEDATE")
        arrs[s] = (np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in df["TRADEDATE"]],
                              dtype="datetime64[D]"),
                   df["CLOSE"].to_numpy(dtype=np.float64))
    us_ret = {}   # us_date(D) -> [returns рядов, доступных в этот день]
    for _s, (dd, cc) in arrs.items():
        for i in range(1, len(dd)):
            us_ret.setdefault(pd.Timestamp(dd[i]), []).append(cc[i] / cc[i - 1] - 1.0)
    us_dates = sorted(us_ret)
    us_arr = np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in us_dates],
                        dtype="datetime64[D]")

    cache = {}

    def gap_for(day: pd.Timestamp):
        d = pd.Timestamp(day)
        if d in cache:
            return cache[d]
        i = int(np.searchsorted(us_arr, np.datetime64(d, "D"), side="left")) - 1  # US-день < D
        out = None
        if i >= 1:
            rets = np.asarray(us_ret[us_dates[i]], dtype=np.float64)
            rets = rets[np.isfinite(rets)]
            if len(rets):
                out = {"sign": float(np.sign(np.mean(rets))), "n": int(len(rets)),
                       "mean": float(np.mean(rets))}
        cache[d] = out
        return out
    return gap_for


def _imoex_overnight_map() -> dict:
    """IMOEX daily o/n (закрытие MOEX-дня / предыдущее закрытие) — диагностика M4."""
    df = pd.read_parquet(IMOEX_PARQUET).sort_values("TRADEDATE")
    days = [pd.Timestamp(d) for d in df["TRADEDATE"]]
    close = df["CLOSE"].to_numpy(dtype=np.float64)
    return {days[i]: close[i] / close[i - 1] - 1.0 for i in range(1, len(days))}


def build_m4(panel, dfc1) -> dict:
    """M4 US-гэп: side = ±sign(US o/n consensus spx/ndx/brn), score = |overnight_gap_z|.

    Диагностика: доля согласия знака US-консенсуса с IMOEX-overnight (прозрачность,
    в сторону механизма не входит)."""
    gap_for = _us_gap_for()
    imoex_ov = _imoex_overnight_map()
    ovz = dfc1.scatter(M4_SCORE_FEATURE)
    slot_day = [pd.Timestamp(d) for d in panel.slot_day]
    G_cont = np.full_like(ovz, np.nan)
    G_rev = np.full_like(ovz, np.nan)
    n_days, n_agree = 0, 0
    for s, day in enumerate(slot_day):
        g = gap_for(day)
        if g is None or g["sign"] == 0.0:
            continue
        n_days += 1
        im = imoex_ov.get(day)
        if im is not None and np.sign(im) == g["sign"]:
            n_agree += 1
        mask = np.isfinite(ovz[s, :])
        if not mask.any():
            continue
        mag = np.abs(ovz[s, mask])
        G_cont[s, mask] = float(g["sign"]) * mag
        G_rev[s, mask] = float(-g["sign"]) * mag
    return {
        "M4a": G_cont, "M4b": G_rev,
        "diagnostic": {
            "us_gap_days": int(n_days),
            "imoex_sign_agreement_pct": round(100.0 * n_agree / n_days, 1) if n_days else None,
        },
    }


def build_m6(panel, is_train_slots) -> dict:
    """M6 крупный часовой ход: signal=ret_prev_1h (лаг 1), |z|≥1 (train σ), both signs."""
    r = hg_d0_stats.own_hourly_returns(np.asarray(panel.close, dtype=np.float64))
    sig = lag1(r)
    z = zscore_train(sig, is_train_slots)
    active = np.abs(z) >= 1.0
    mag = np.where(active, np.abs(z), np.nan)
    side_ret = np.where(active & np.isfinite(sig), np.sign(sig), 0)
    G_rev = assemble_side_score(mag, -side_ret)
    G_cont = assemble_side_score(mag, side_ret)
    return {"M6a": G_rev, "M6b": G_cont}


def build_m9(dfc1, is_train_slots) -> dict:
    """M9 розничный поток: фичи df-c1, лаг 1 слот, side=sign(flow), score=|z| (train)."""
    ids = {"vpin_proxy": "M9a", "ofi_bvc_60": "M9b", "auc_imb_open": "M9c"}
    out = {}
    for feat, vid in ids.items():
        f = dfc1.scatter(feat)
        sig = lag1(f)
        z = zscore_train(sig, is_train_slots)
        side_f = np.where(np.isfinite(sig), np.sign(sig), 0)
        out[vid] = assemble_side_score(np.abs(z), side_f)
    return out


def build_m10(panel, is_train_slots, base_gr, q60: float | None = None) -> np.ndarray:
    """M10 вола-overlay: rv24 (rolling |ret_1h| 24 сл., strictly-past), слоты с
    rv ≥ train-q60 → базовый скор (sides вне слотов = 0 через NaN)."""
    r = hg_d0_stats.own_hourly_returns(np.asarray(panel.close, dtype=np.float64))
    rv = rolling_rv24(r)
    if q60 is None:
        tr = np.asarray(is_train_slots, dtype=bool)
        q60 = float(np.nanquantile(rv[tr], 0.60))
    G = np.array(base_gr, dtype=np.float64, copy=True)
    G[~(rv >= q60)] = np.nan
    return G


def build_m5(panel, is_train_slots, base_gr) -> np.ndarray:
    """M5 периодичность-overlay: базовый скор на train-лучших часах (|mean ret_1h|)."""
    r = hg_d0_stats.own_hourly_returns(np.asarray(panel.close, dtype=np.float64))
    hh = np.array([int(h) for h in panel.slot_hour])
    tr = np.asarray(is_train_slots, dtype=bool)
    mean_by = {}
    for h in sorted(set(hh)):
        sel = tr & (hh == h)
        if not sel.any():
            continue
        rows = r[sel, :]
        row_fin = np.isfinite(rows).sum(axis=1) > 0
        cs = np.full(rows.shape[0], np.nan)
        if row_fin.any():
            cs[row_fin] = np.nanmean(rows[row_fin], axis=1)
        if not np.isfinite(cs).any():
            continue
        mean_by[h] = float(np.nanmean(cs))
    keep = hour_subset_top_abs(mean_by)
    return restrict_by_hours(base_gr, hh, keep)


def build_m7(panel, dfc1, base_gr) -> np.ndarray:
    """M7 экспирации/ребалансы-overlay: базовый скор на exp/eom-неделях (train-правило)."""
    G = np.array(base_gr, dtype=np.float64, copy=True)
    day_idx = [int(pd.Timestamp(d).toordinal()) for d in panel.slot_day]
    masks = []
    for f in M7_FEATURES:
        cells = dfc1.scatter(f)
        masks.append(day_flag_mask_from_cells(cells, day_idx))
    day_mask = np.logical_or(masks[0], masks[1])
    return restrict_by_day_mask(G, day_mask)


# ---------------------------------------------------------------------------
# прогон + отчёт
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(x) for x in o]
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def _placebo_p(panel, gr, fact_ev, n_perm: int, seed: int) -> float:
    """p = P(placebo EV ≥ fact EV), sign-перестановки активных клеток (B=n_perm).

    Возвращает NaN, если у варианта нет сделок (fact EV не определён) — такой
    вариант помечается NOT-RUN и в семейном FDR учитывается как p=1.0."""
    if fact_ev is None or not np.isfinite(float(fact_ev)):
        return float("nan")
    mag = np.abs(gr)
    active = np.isfinite(gr)
    rng = np.random.default_rng(int(seed))
    n_good = 0
    for _ in range(int(n_perm)):
        sgn = np.where(rng.random(gr.shape) < 0.5, 1.0, -1.0)
        Gp = np.where(active, mag * sgn, np.nan)
        ev = measure(Gp, panel)["ev_bp_per_trade"]
        if ev is not None and ev >= fact_ev:
            n_good += 1
    return max(float(n_good) / int(n_perm), 1.0 / int(n_perm))


def _stable_seed(vid: str) -> int:
    """Детерминированный seed варианта (hash() в Python рандомизирован)."""
    return 1000003 + (int.from_bytes(vid.encode("utf-8"), "little") % 1000003)


def main() -> int:
    ap = argparse.ArgumentParser(description="G4: alpha-screen M1-M10 (screen part)")
    ap.add_argument("--out", default="reports/g4-screen-20261229")
    ap.add_argument("--n-perm", type=int, default=N_PERM, help="перестановок placebo (>=100)")
    args = ap.parse_args()
    n_perm = max(int(args.n_perm), 100)
    t0 = time.time()

    g3 = load_g3()
    b = load_battery()
    load_a1()
    sh = load_shared(b)
    panel = sh["panel"]
    secids = list(panel.secids)
    n, m = panel.n, panel.m
    is_train = np.asarray(sh["is_train"], dtype=bool)
    slot_hour = np.asarray(sh["hour"])  # noqa: F841 (справочно)

    a = audit_panel(panel)
    shortable = load_universe_shortable()
    assert {str(s) for s in shortable} <= {str(s) for s in secids}, "shortable вне панели"

    wl_sha, m_events, eslots, n_mask_slots, pm = build_mask(g3, secids, panel)

    # база: gbdt70 |shortable на канон-маске
    G_base = np.asarray(sh["G"], dtype=np.float64)
    Gr_base = g3.restrict_columns(g3.mask_score_events(G_base, eslots), secids, shortable)
    base_row = measure(Gr_base, pm)
    ev_base = base_row["ev_bp_per_trade"]
    assert ev_base is not None, "EV_base = None (нет сделок базы по top-k)"

    # df-c1 (микроструктура/календарь); выравнивание — жёсткий assert
    dfc1 = DfC1(n, m, panel)
    assert dfc1.alignment["unique_cells_match_panel_valid"], "df-c1 не выровнен с панелью"

    # строим механизмы (все параметры — только train/rolling-PIT)
    mech = {}
    mech.update(build_m1(panel))
    m4 = build_m4(panel, dfc1)
    mech.update({k: v for k, v in m4.items() if k != "diagnostic"})
    mech.update(build_m6(panel, is_train))
    mech.update(build_m9(dfc1, is_train))
    mech["M10a"] = build_m10(panel, is_train, Gr_base)
    mech["M5a"] = build_m5(panel, is_train, Gr_base)
    mech["M7a"] = build_m7(panel, dfc1, Gr_base)

    # измеряем все варианты
    results = {"EV_base": {**base_row,
                           "years_pos": year_positive_count(base_row["per_year_net_bp"]),
                           "years_total": len(YEARS), "p_value": None, "fdr_sig": None,
                           "verdict": "BASE", "delta_ev_rel_pct": 0.0,
                           "n_finite_score_cells": int(np.isfinite(Gr_base).sum())}}
    variant_ids = [vid for _, vids in VARIANTS.items() for vid, _ in vids]
    p_values = {}
    for vid in variant_ids:
        G_mech = mech[vid]
        Gm = g3.mask_score_events(G_mech, eslots)
        Gr = g3.restrict_columns(Gm, secids, shortable)
        row = measure(Gr, pm)
        ev = row["ev_bp_per_trade"]
        nf = int(np.isfinite(Gr).sum())
        pv = _placebo_p(pm, Gr, ev, n_perm, _stable_seed(vid))
        p_values[vid] = pv
        results[vid] = {
            **row, "n_finite_score_cells": nf,
            "delta_ev_rel_pct": round((ev - ev_base) / abs(ev_base) * 100.0, 3) if ev is not None else None,
            "years_pos": year_positive_count(row["per_year_net_bp"]),
            "years_total": len(YEARS),
            "years_ge_5_of_7": year_positive_count(row["per_year_net_bp"]) >= YEARS_MIN,
            "p_value": round(pv, 4),
            "n_perm": int(n_perm), "seed": int(SEED),
            "fdr_sig": None, "family": None,
        }

    # FDR BH по семействам
    fdr = {}
    for fam, vids in VARIANTS.items():
        ids = [vid for vid, _ in vids]
        ps = [p_values[vid] for vid in ids]
        sig_arr, n_sig, q_min = family_fdr(ps)
        for k, vid in enumerate(ids):
            results[vid]["fdr_sig"] = bool(sig_arr[k])
            results[vid]["family"] = fam
        fdr[fam] = {"n": len(ids), "n_sig": int(n_sig), "q_bh_min": round(q_min, 4),
                    "p_values": {vid: results[vid]["p_value"] for vid in ids},
                    "pass_le_010": bool(n_sig > 0 and q_min <= FDR_ALPHA),
                    "sig_variants": [vid for vid, sg in zip(ids, sig_arr) if sg]}

    # планка PASS
    for vid in variant_ids:
        r = results[vid]
        ev = r["ev_bp_per_trade"]
        if ev is None:
            r["verdict"] = "NOT-RUN"
            continue
        r["verdict"] = plank_verdict(float(ev), float(ev_base),
                                     int(r["years_pos"]), bool(r["fdr_sig"]))
        r["bar_ev"] = round(float(max(ev_base * 1.15, 30.0)), 2)

    n_pass = sum(1 for vid in variant_ids if results[vid].get("verdict") == "PASS")
    n_fail = sum(1 for vid in variant_ids if results[vid].get("verdict") == "FAIL")
    n_notrun = sum(1 for vid in variant_ids if results[vid].get("verdict") == "NOT-RUN")

    no_go = {
        "M2": {"status": "NO-GO", "reason": "заседаний ЦБ в данных нет",
               "detail": "configs/calendar_v3.yaml cbr_meeting_dates: [] (пусто); "
                         "x_key_rate `None`; RGBI/OFZ daily без сектор-привязки (ADR-0068)"},
        "M8": {"status": "NO-GO", "reason": "SPO/байбэков в данных нет",
               "detail": "grep по raw = 0; сплиты/консолидации уже закрыты маской G2/G3, "
                         "дивиденды — M1"},
    }

    summary = {
        "n_variants": len(variant_ids), "n_pass": int(n_pass), "n_fail": int(n_fail),
        "n_not_run": int(n_notrun), "n_no_go": 2,
        "ev_base_bp": round(float(ev_base), 3),
        "plank": "PASS = (EV≥EV_base*1.15 И EV≥30 бп) ИЛИ EV≥60 бп, И годы≥5/7 (mean EV года>0), "
                 "И FDR BH семейства ≤0.10",
        "kill_criterion": "ни один механизм не прошёл планку → честный FAIL с числом, "
                          "ADR, ПЛАН ВЫПОЛНЕН (ветвь §4a PLAN-20261229)",
        "overall_verdict": "PASS" if n_pass >= 1 else "FAIL",
    }

    out = {
        "kind": "G4 alpha-screen M1-M10 (screen part; M3=futures separate) PLAN-20261229-goal3",
        "ticket": TICKET, "universe": "shortable 73 (freeze G1)",
        "metric": f"topk_ev_hit k={K_TOP} H={H_HORIZON} cost={COST_BP_RT}bp RT",
        "mask": "canon-mask G3 (split/consolidation whitelist)",
        "audit": {
            **a,
            "whitelist_sha256": wl_sha,
            "mask_events": m_events,
            "mask_slots_total": int(n_mask_slots),
            "git_sha": git_rev(),
            "script_sha256": sha256_of(Path(__file__).resolve()),
            "df_c1_alignment": dfc1.alignment,
            "m4_diagnostic": m4.get("diagnostic"),
            "data_sources": {
                "panel": "surge_cand2_accept_20261228::_shared (hg_hourly_300, ≤2025-04-23)",
                "score_base": str(GBDT70_NPZ.relative_to(ROOT)),
                "dividends": str(DIV_PARQUET.relative_to(ROOT)),
                "w1_venue": str(W1V_DIR.relative_to(ROOT)),
                "imoex": str(IMOEX_PARQUET.relative_to(ROOT)),
                "dfc1": str(DFC1_DIR.relative_to(ROOT)),
                "universe": str(UNIVERSE_JSON.relative_to(ROOT)),
            },
        },
        "fdr": {k: _py(v) for k, v in fdr.items()},
        "results": _py(results),
        "no_go": no_go,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    payload = json.dumps({k: v for k, v in out.items() if k not in ("generated_utc", "elapsed_s")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = _render_md(out, ev_base, results)
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"payload_sha256 {out['payload_sha256']}")
    print(f"EV_base {ev_base:.3f} bp · n_bets {base_row['n_bets']}")
    print(f"variants {len(variant_ids)} · PASS {n_pass} · FAIL {n_fail} · NOT-RUN {n_notrun}")
    for vid in variant_ids:
        r = results[vid]
        ev = r["ev_bp_per_trade"]
        print(f"  {vid:6s} {r['verdict']:7s} n={r['n_bets']:6d} EV={ev if ev is None else round(ev,2)} bp "
              f"Δ={r['delta_ev_rel_pct']}% hit={r['hit']} p={r['p_value']} "
              f"yrs={r['years_pos']}/{r['years_total']} fdr={r['fdr_sig']}")
    print("overall:", summary["overall_verdict"])
    return 0


def _render_md(out, ev_base, results) -> list:
    md = [
        "# G4 — альфа-скрининг механизмов M1–M10 (PLAN-20261229-goal3)",
        f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 (панель ≤ 2025-04-23) · "
        f"CPU {out['elapsed_s']} s · metric `topk_ev_hit` k=5/H=8/cost 14.5 бп RT · "
        f"universe shortable 73 (freeze G1) · канон-маска G3 (whitelist `{out['audit']['whitelist_sha256'][:8]}…`)",
        "",
        f"**EV_base = {ev_base:.3f} бп/сделку** (gbdt70|shortable, n_bets={results['EV_base']['n_bets']}). "
        "Планка PASS: `(EV ≥ EV_base×1.15 И EV ≥ 30 бп) ИЛИ EV ≥ 60 бп` И годы ≥5/7 И FDR BH семейства ≤0.10.",
        "",
        "| вариант | механизм | n_bets | EV бп | ΔEV_rel % | hit | prec@k | годы>0/7 | p | fdr.sig | вердикт |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    order = [("EV_base", "gbdt70-база (справочно)")]
    for _fam, vids in VARIANTS.items():
        order += [(vid, lbl) for vid, lbl in vids]
    for vid, lbl in order:
        r = results[vid]
        ev = r.get("ev_bp_per_trade")
        evs = "—" if ev is None else f"{ev:.3f}"
        dlt = "—" if r.get("delta_ev_rel_pct") is None else f"{r['delta_ev_rel_pct']:+.1f}"
        md.append(f"| {vid} | {lbl} | {r['n_bets']} | {evs} | {dlt} | "
                  f"{r.get('hit', '—')} | {r.get('precision_k', '—')} | "
                  f"{r['years_pos']}/{r['years_total']} | {r.get('p_value', '—')} | "
                  f"{r.get('fdr_sig', '—')} | {r['verdict']} |")
    md += ["", "## FDR по семействам (BH, α=0.10)", "| семейство | n | q_bh_min | sig-варианты | pass≤0.10 |",
           "|---|---:|---:|---|---|"]
    for fam, v in out["fdr"].items():
        md.append(f"| {fam} | {v['n']} | {v['q_bh_min']} | {', '.join(v['sig_variants']) or '—'} | {v['pass_le_010']} |")
    md += ["", "## NO-GO (зарегистрированы числом)", ""]
    for k, v in out["no_go"].items():
        md.append(f"- **{k}**: {v['status']} — {v['reason']}. {v['detail']}")
    md += ["", "## Итог", f"- вариантов **{out['summary']['n_variants']}**: PASS {out['summary']['n_pass']} · "
           f"FAIL {out['summary']['n_fail']} · NOT-RUN {out['summary']['n_not_run']} · NO-GO 2.",
           f"- **overall: {out['summary']['overall_verdict']}** — "
           + ("есть механизм(ы) с ΔEV≥+15 % устойчиво → G5." if out["summary"]["n_pass"] >= 1
              else "ни один механизм не прошёл планку → честный FAIL с числом → ПЛАН ВЫПОЛНЕН + ADR (kill-гейт G4)."),
           f"- audit: script `{out['audit']['script_sha256'][:8]}…`, git `{out['audit']['git_sha'][:8]}…`, "
           f"mask sha `{out['audit']['whitelist_sha256'][:8]}…`, panel_max_date `{out['audit']['panel_max_date']}`, "
           f"n_test_read `{out['audit']['n_test_read']}`."]
    return md


if __name__ == "__main__":
    raise SystemExit(main())
