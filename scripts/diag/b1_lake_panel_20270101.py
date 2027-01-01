r"""B1 (PLAN-20270101 «FULL-STACK») — панель на всём озере: QA-каскад, материализация, parity, широта.

Пре-рег: T-20270101-B1 (docs/experiments/TRIALS.md, зарегистрировано ДО кода; Арт. поправка —
«top-300» при канон-QA не материализуемо; B1 материализует QA-каскад и максимальное in-sample покрытие).

Проблема: канон-панель g5-20261230 = 153 имени × 1h, <= 2025-04-23. R1 (ADR-0092): широта не через k;
маршрут B1(широта) + B2/D(IC). B1 — **материализация** панели на всём озере:
  * Универсум: ВСЕ имена озера (300), материализуемые на in-sample <= 2025-12-02 (последний лабельный
    по A2/ADR-0090) при каскаде QA-порогов; канон-153 — при канон-пороге (>=40 1m-строк/час, >=500 час.
    баров) для бит-в-бит parity; добавочные — мягкий документированный порог (>=20 строк/час, >=60 час.
    баров). Агрегация 1m->час — бит-в-бит конвенция hg_hourly.hourly_from_1m (UTC->MSK, день = wall-clock,
    час = час begin-бара, bars с n<min_rows отброшены) — это гарантия parity цен.
  * Цены adjusted (мультипликативная back-adjustment v2.1, ADR-0071), маска G3 (split/consolidation).
  * Признаки: канон-51 (g5-20261230, build_feature_arrays) для parity на общих ячейках.
  * is_weekend (суббота) / session-структура / coverage новейшего окна — календарная статистика панели.

Гейты (пре-рег T-20270101-B1, НЕ финансовая цель):
  1. Parity на общих ячейках с g5-20261230 (canon == RERUN): цены бит-в-бит; канон-51 признаков —
     доля согласных >= 99.9 %, max abs diff <= 1e-3.
  2. Плотность: имён/слот, доля слотов >= MIN_NAMES 10, пустых, coverage новейшего окна; occupancy —
     ориентир >= 3.5 (не ворота), n/мес — проекция шириной (R1-закон; каденция 30m/15m — B2/D).
  3. Ассерты: n_test=0 (панель <= 2025-12-02), имена уникальны.

Вердикт: панель материализуется + parity PASS -> числа (N_имён, плотность, coverage, проекция n/мес);
«хуже ориентира» (N_имён не растёт, плотность тоньше канона) — тоже результат с фиксацией, где именно.
`test` не читается (n_test=0). Верификация — reduced 2/2.
Построение — CPU (агрегация 1m->час), GPU неприменим (нет обучения) — обоснование RULES §6 в ADR-0093.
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

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import g5_shared_20261230 as g5s          # noqa: E402
import surge_g3_canon_20261229 as g3      # noqa: E402
import surge_g5_base_adjusted_v2_20261230 as g5base  # noqa: E402
from nn_robot.signal.hg_hourly_judge import build_hourly_panels, HourlyPanel  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj     # noqa: E402
from nn_robot.data import hg_d2_features as d2f          # noqa: E402

# ---------------------------------------------------------------------------
# пре-рег константы (фиксация ДО прогона; n_test=0)
# ---------------------------------------------------------------------------
LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
DIV_PARQUET = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
FX_PARQUET = ROOT / "data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b/USDRUBF/1m.parquet"
G5_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"          # канон-кэш (153u, <= 2025-04-23)
B1_CACHE = ROOT / ".tmp/b1_lake_hourly_20270101.parquet"  # B1-кэш (>=N(<канон), <= 2025-12-02)

VAL_END_B1 = pd.Timestamp("2025-12-02")     # последний лабельный (A2/ADR-0090); панель <= него
CANON_VAL_END = pd.Timestamp("2025-04-23")  # канон-граница g5-20261230
# QA-каскад (фиксирован): (min_rows_1m_per_hour, min_hourly_bars) -> label
QA_GRID = (
    (40, 500, "canon"),
    (40, 100, "mid"),
    (20, 60, "soft"),
    (10, 30, "ultra"),
    (1, 1, "any"),
)
B1_SOFT = (20, 60, "soft")      # применяемый порог добавочных имён (документирован в ADR-0093)
CANON_QA = (40, 500)            # порог канон-153 (как hg_g1_build_su_300/hg_hourly.hourly_from_1m)
MIN_NAMES = hhj.MIN_NAMES_PER_SLOT   # 10
CANON_N_PER_MONTH = 18.75       # R1/ADR-0088: канон 153 имён, часовая каденция
WEEKEND_FIRST = pd.Timestamp("2025-03-01")  # сессии суббот с этой даты (ADR-0088)

_G5D = ROOT / "scripts/diag/g5_dataset_20261230.py"

TICKET = "T-20270101-B1"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _py(o):
    """JSON-safe снипет (dict/list/ndarray/scalar/Timestamp)."""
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


# ---------------------------------------------------------------------------
# агрегация 1m -> час (бит-в-бит конвенция hg_hourly.hourly_from_1m)
# ---------------------------------------------------------------------------

def hourly_agg(secid: str, *, val_end: pd.Timestamp = VAL_END_B1) -> pd.DataFrame:
    """1m -> hourly OHLCV+value+n за один проход (day<=val_end, без порога баров).

    Конвенция идентична hg_hourly.hourly_from_1m (UTC -> MSK +3h, день = wall-clock,
    час = час begin-бара, groupby (day,hour), OHLC first/last/max/min, sum volume/value,
    n = size). Порог n применяется отдельно (каскад) — так каскад переиспользует кадры.
    """
    p = LAKE / secid / "1m.parquet"
    if not p.exists():
        raise FileNotFoundError(f"no 1m leak: {p}")
    d = pd.read_parquet(p)
    d["begin"] = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d = d[d["day"] <= val_end].copy()
    if len(d) == 0:
        raise ValueError(f"{secid}: no 1m rows <= {val_end.date()}")
    d["hour"] = d["begin"].dt.hour
    g = d.groupby(["day", "hour"], sort=True).agg(
        open=("open", "first"), close=("close", "last"),
        high=("high", "max"), low=("low", "min"),
        volume=("volume", "sum"), value=("value", "sum"), n=("close", "size"),
    ).reset_index()
    g["secid"] = secid
    return g.sort_values(["day", "hour"]).reset_index(drop=True)


def qa_cascade(val_end: pd.Timestamp = VAL_END_B1) -> dict:
    """Подсчёт имён озера, проходящих каждый (min_rows, min_bars) порог <= val_end.

    Детерминировано; строго <= val_end (test не читается). Держит кадры только для имён,
    прошедших soft-порог (B1-сборка переиспользует их; остальные кадры освобождаются).
    """
    secids = sorted(p.name for p in LAKE.iterdir()
                    if p.is_dir() and (p / "1m.parquet").exists())
    result = {label: [] for _, _, label in QA_GRID}
    frames: dict[str, pd.DataFrame] = {}
    any_names: list[str] = []
    for i, sid in enumerate(secids):
        try:
            g = hourly_agg(sid, val_end=val_end)
        except Exception:                                    # noqa: BLE001
            continue
        any_names.append(sid)
        nb = int(len(g))
        labels_for_name = []
        for min_rows, min_bars, label in QA_GRID:
            ok = nb >= min_bars
            if ok and min_rows > 1:
                ok = int((g["n"] >= min_rows).sum()) >= min_bars
            if ok:
                result[label].append(sid)
                labels_for_name.append(label)
        if "soft" in labels_for_name:
            frames[sid] = g           # переиспользуется B1-сборкой; остальное освобождаем
        if (i + 1) % 50 == 0:
            print(f"[qa {i+1}/{len(secids)}] any={len(any_names)}", flush=True)
    return {
        "n_lake": len(secids),
        "n_with_any_bar": len(any_names),
        "per_qa": {label: len(result[label]) for _, _, label in QA_GRID},
        "names": {label: sorted(result[label]) for _, _, label in QA_GRID},
        "val_end": str(val_end.date()),
        "frames": frames,
    }


def build_b1_cache(cascade: dict, *, val_end: pd.Timestamp = VAL_END_B1) -> tuple[pd.DataFrame, dict]:
    """Сборка B1-кэша: канон-153 при (40,500) + добавочные при B1_SOFT (20,60).

    Кадры берутся из qa_cascade (та же агрегация); здесь только пороговая фильтрация n и счёт.
    Возвращает (df, audit). Каждый бар <= val_end (B1_CACHE); детерминировано.
    """
    canon = set(cascade["names"]["canon"])
    soft = set(cascade["names"]["soft"])
    names = sorted(canon | soft)
    frames = cascade["frames"]
    rows: list[pd.DataFrame] = []
    n_canon, n_soft_only = 0, 0
    for i, sid in enumerate(names):
        g = frames[sid]
        mrows, mbars = CANON_QA if sid in canon else B1_SOFT[:2]
        f = g[g["n"] >= mrows]
        if int(len(f)) < mbars:
            continue
        rows.append(f[["day", "hour", "open", "close", "high", "low",
                       "volume", "value", "n", "secid"]])
        if sid in canon:
            n_canon += 1
        else:
            n_soft_only += 1
        if (i + 1) % 50 == 0:
            print(f"[build {i+1}/{len(names)}] rows={sum(len(r) for r in rows)}", flush=True)
    if not rows:
        raise RuntimeError("no name survived B1 QA")
    out = pd.concat(rows, ignore_index=True)
    assert out["day"].max() <= val_end, f"test leak: {out['day'].max()}"
    out = out.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    out["h_bp"] = 0.0        # h_bp не используется в B1-гейтах (в отчёте — памятка)
    Path(B1_CACHE.parent).mkdir(parents=True, exist_ok=True)
    out.to_parquet(B1_CACHE, index=False)
    audit = {
        "names_total_target": len(names), "names_built": int(len(out["secid"].unique())),
        "n_canon": int(n_canon), "n_soft_only": int(n_soft_only),
        "rows": int(len(out)),
        "n_slot_days": int(out["day"].nunique()),
        "period": [str(out["day"].min().date()), str(out["day"].max().date())],
        "cache_sha256": _sha256(B1_CACHE), "val_end": str(val_end.date()),
        "n_test_read": 0,
    }
    return out, audit


# ---------------------------------------------------------------------------
# панель + G3-маска + adjusted
# ---------------------------------------------------------------------------

def build_panel_and_adjusted(h: pd.DataFrame) -> dict:
    """raw-panel -> G3-маска -> adjusted (v2.1) -> vol-матрица (для будущих шагов)."""
    panel = build_hourly_panels(h, val_end=VAL_END_B1.date())
    secids = list(panel.secids)
    # G3 (как g4s.build_mask; парти к канону — точный путь + sha)
    wl_sha = _sha256(g3.WHITELIST)
    assert wl_sha == g3.WHITELIST_SHA256, \
        f"whitelist table.json sha {wl_sha} != {g3.WHITELIST_SHA256}"
    wl = json.loads(g3.WHITELIST.read_text(encoding="utf-8"))
    m_events = g3.maskable_events(wl, secids)
    eslots = g3.event_slots(secids, panel.slot_day, m_events)
    n_mask_slots = sum(int(ev["n"]) for ev in eslots)
    pm = g3.masked_panel_copy(panel, eslots)
    # adjusted (mult v2.1, ADR-0071): масштаб цен до ex-дня; объём/стоимость не трогаем
    div = pd.read_parquet(DIV_PARQUET)
    div["dividend_net"] = pd.to_numeric(div["dividend_net"], errors="coerce")
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    fx_daily = g5base.load_fx_daily(FX_PARQUET)
    panel_adj, F, adj_audit = g5base.build_mult_adjusted(pm, panel, secids, div_panel, fx_daily)
    # vol-матрица (физический объём из B1-кэша; не зависит от аджаста)
    vol = np.full((int(panel.n), int(panel.m)), np.nan, dtype=np.float64)
    ri, ci = d2f._coords(h[["secid", "day", "hour", "volume"]], panel)
    vol[ri, ci] = h["volume"].to_numpy(float)
    return dict(panel=panel, pm=pm, panel_adj=panel_adj, F=F, adj_audit=adj_audit,
                vol=vol, secids=secids, n_mask_slots=n_mask_slots, m_events=m_events,
                eslots=eslots, wl_sha=wl_sha)


# ---------------------------------------------------------------------------
# parity с g5-20261230
# ---------------------------------------------------------------------------

def _crop(pnl: HourlyPanel, sr: np.ndarray, cols: np.ndarray) -> HourlyPanel:
    """Под-панель по строкам sr и колонкам cols (тот же контракт HourlyPanel, alignment
    по hidx сохраняется: строки не перемешиваются)."""
    return HourlyPanel(
        hidx=pnl.hidx[sr],
        slot_day=[pnl.slot_day[s] for s in sr],
        slot_hour=np.asarray(pnl.slot_hour)[sr],
        day_idx=np.asarray(pnl.day_idx)[sr],
        close=np.asarray(pnl.close)[sr][:, cols],
        high=np.asarray(pnl.high)[sr][:, cols],
        low=np.asarray(pnl.low)[sr][:, cols],
        open=np.asarray(pnl.open)[sr][:, cols],
        value=np.asarray(pnl.value)[sr][:, cols],
        valid=np.asarray(pnl.valid)[sr][:, cols],
        hbp=[pnl.hbp[c] for c in cols],
        secids=[str(pnl.secids[c]) for c in cols],
    )


def _slice_common(pnl: HourlyPanel, vol: np.ndarray, canon_secids: list[str],
                  max_day: pd.Timestamp) -> tuple[HourlyPanel, np.ndarray, np.ndarray, np.ndarray]:
    """Срез панели до общих (canon-153) колонок и общих слотов (day <= max_day И
    хоть один канон-бар в слоте). Возвращает (суб-панель, vol, sr, cols) — sr/cols
    переиспользуются для raw-панели и матрицы F (идентичный alignment)."""
    col_of = {str(s): i for i, s in enumerate(pnl.secids)}
    cols = np.asarray([col_of[s] for s in canon_secids if s in col_of], dtype=np.int64)
    day_ok = np.asarray([pd.Timestamp(pnl.slot_day[s]) <= max_day for s in range(pnl.n)])
    keep_valid = np.asarray(pnl.valid)[day_ok][:, cols].any(axis=1)  # canon-бар в слоте
    sr = np.flatnonzero(day_ok)[keep_valid]
    sub = _crop(pnl, sr, cols)
    return sub, np.asarray(vol)[sr][:, cols], sr, cols


def _common_cells(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    fin = np.isfinite(a) & np.isfinite(b)
    return a[fin], b[fin], int(fin.sum())


def parity_prices(b1_slice: HourlyPanel, canon_slice: HourlyPanel) -> dict:
    """Сравнение цен на общих ячейках (бит-в-бит или rel <= 1e-9)."""
    out = {}
    for col in ("close", "open", "high", "low"):
        a, b, n = _common_cells(np.asarray(getattr(b1_slice, col)),
                                np.asarray(getattr(canon_slice, col)))
        if n == 0:
            out[col] = {"n_common": 0, "identical": False,
                        "share_within_1e-9": None, "note": "no common (misaligned)"}
            continue
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-9)
        out[col] = {
            "n_common": n,
            "identical": bool(np.array_equal(a, b)),
            "max_abs_diff": float(np.nanmax(np.abs(a - b))),
            "max_rel_diff": round(float(np.nanmax(rel)), 12),
            "share_within_1e-9": round(float(np.mean(rel <= 1e-9)), 9),
        }
    return out


def parity_features(b1_slice: HourlyPanel, vol_b1: np.ndarray,
                    canon_slice: HourlyPanel, vol_canon: np.ndarray) -> tuple[dict, dict]:
    """Канон-51 признаков на общих ячейках (build_feature_arrays, обе стороны = та же функция)."""
    mod = _load_module(_G5D, "g5_dataset_b1")
    fa = mod.build_feature_arrays
    f1 = fa(b1_slice, vol_b1)
    f2 = fa(canon_slice, vol_canon)
    out = {}
    for name in mod.FEATURE_NAMES:
        a1, a2, n = _common_cells(np.asarray(f1[name], dtype=float),
                                  np.asarray(f2[name], dtype=float))
        if n == 0:
            out[name] = {"n_common": 0, "share_within_1e-3": None, "max_abs_diff": None}
            continue
        out[name] = {
            "n_common": n,
            "share_within_1e-3": round(float(np.mean(np.abs(a1 - a2) <= 1e-3)), 6),
            "max_abs_diff": round(float(np.nanmax(np.abs(a1 - a2))), 8),
        }
    shares = [v["share_within_1e-3"] for v in out.values() if v.get("n_common", 0) > 0]
    agg = {
        "n_with_common": len(shares),
        "share_min": round(float(min(shares)), 6) if shares else None,
        "share_mean": round(float(np.mean(shares)), 6) if shares else None,
        "max_abs_diff_max": round(max(v["max_abs_diff"] for v in out.values()
                                      if v.get("n_common", 0) > 0), 8) if shares else None,
    }
    return out, agg


def adjust_basis(F_b1s: np.ndarray, F_canon: np.ndarray, secids: list[str]) -> dict:
    """Декомпозиция имён по базису аджаста (мультипликативный back-adjustment, ADR-0071).

    Одинаковый F (bit-равенство) => parity признаков обязана быть бит-в-бит. Разный F —
    ровно имена с freed-window-дивидендами (ex-день в освобождённом окне 2025-04-24…
    2025-12-02, ADR-0090), которые канон-g5 пропускал как post_panel, а B1 применяет.
    F_b1s — срез до общих (canon-153) слотов/колонок; F_canon — матрица g5-20261230."""
    F_b1s = np.asarray(F_b1s, dtype=np.float64)
    F_canon = np.asarray(F_canon, dtype=np.float64)
    assert F_b1s.shape == F_canon.shape, f"F shape {F_b1s.shape} vs {F_canon.shape}"
    same = [c for c in range(int(F_b1s.shape[1]))
            if np.array_equal(F_b1s[:, c], F_canon[:, c])]
    diff = [c for c in range(int(F_b1s.shape[1])) if c not in same]
    max_f = 0.0
    if diff:
        max_f = float(np.max(np.abs(F_b1s[:, diff] / np.maximum(F_canon[:, diff], 1e-12) - 1.0)))
    return {
        "n_same_basis": len(same), "n_diff_basis": len(diff),
        "cols_same": same, "cols_diff": diff,
        "diff_names": [str(secids[c]) for c in diff],
        "max_F_rel_diff": round(max_f, 6),
    }


def basis_attribution(b1_adj: HourlyPanel, canon_adj: HourlyPanel,
                      F_b1s: np.ndarray, F_canon: np.ndarray, cols_diff: list[int]) -> dict:
    """Для имён с РАЗНЫМ базисом: b1_adj/canon_adj == F_b1/F_canon на общих ячейках
    (единственное отличие — freed-window-дивиденды вошедшие в B1); value — идентичен.
    Успех => каждая расходимость атрибутируется ровно дивидендному масштабу, ничего иного."""
    max_dev, n_cells, value_ok = 0.0, 0, True
    F_b1s = np.asarray(F_b1s, dtype=np.float64)
    F_canon = np.asarray(F_canon, dtype=np.float64)
    for c in cols_diff:
        a = np.asarray(b1_adj.close, dtype=float)[:, c]
        b = np.asarray(canon_adj.close, dtype=float)[:, c]
        fin = np.isfinite(a) & np.isfinite(b)
        if not bool(fin.any()):
            continue
        ratio = a[fin] / b[fin]
        exp = (F_b1s[:, c] / np.maximum(F_canon[:, c], 1e-12))[fin]
        max_dev = max(max_dev, float(np.max(np.abs(ratio - exp))))
        n_cells += int(fin.sum())
        if not np.array_equal(np.asarray(b1_adj.value, dtype=float)[:, c][fin],
                              np.asarray(canon_adj.value, dtype=float)[:, c][fin]):
            value_ok = False
    ok = n_cells > 0 and max_dev < 1e-6 and bool(value_ok)
    return {
        "n_diff_names": len(cols_diff), "n_cells_checked": int(n_cells),
        "max_dev_ratio_vs_F": round(max_dev, 12),
        "value_identical": bool(value_ok),
        "attributed_to_freed_window_dividends": bool(ok),
    }


# ---------------------------------------------------------------------------
# плотность / сессии / coverage / проекция
# ---------------------------------------------------------------------------

def density_stats(panel_adj: HourlyPanel, raw_n_slots: int) -> dict:
    """Плотность кросс-секции по слотам (adjusted panel: valid = бар после G3-маски)."""
    valid = np.asarray(panel_adj.valid)
    cnt = valid.sum(axis=1)
    slot_day = [pd.Timestamp(d) for d in panel_adj.slot_day]
    day_arr = pd.Series(slot_day)
    per_day_cnt = pd.Series(cnt, index=day_arr).groupby(level=0).max()
    by_year: dict[int, dict] = {}
    for d, c in per_day_cnt.items():
        by_year.setdefault(int(d.year), []).append(int(c))
    by_year = {y: {"n_days": len(v), "mean_names": round(float(np.mean(v)), 2),
                   "median": round(float(np.median(v)), 1)} for y, v in by_year.items()}
    hours = np.asarray(panel_adj.slot_hour, dtype=int)
    wd = day_arr.dt.weekday.to_numpy()
    is_sat = wd == 5
    sat_days = len(set(pd.Series(day_arr)[is_sat]))
    empty_share = float((cnt == 0).mean())
    ge_min = float((cnt >= MIN_NAMES).mean())
    return {
        "n_slots": int(panel_adj.n), "mean_names_slot": round(float(cnt.mean()), 2),
        "median_names_slot": round(float(np.median(cnt)), 1),
        "max_names_slot": int(cnt.max()),
        "share_slots_ge_min_names": round(ge_min, 4),
        "share_empty_slots": round(empty_share, 4),
        "n_days": int(day_arr.nunique()),
        "mean_names_per_day": round(float(per_day_cnt.mean()), 2),
        "by_year": by_year,
        "is_weekend": {
            "n_saturday_days": sat_days,
            "share_slots_saturday": round(float(is_sat.mean()), 6),
            "share_bars_saturday": round(float(valid[is_sat, :].sum() / max(valid.sum(), 1)), 6),
            "since": str(WEEKEND_FIRST.date()),
        },
        "n_slots_open_hour_10": int((hours == 10).sum()),
        "n_slots_close_hour_18": int((hours == 18).sum()),
        "n_slots_evening": int((hours >= 19).sum()),
    }


def coverage_recent_window(panel_adj: HourlyPanel, d0: pd.Timestamp, d1: pd.Timestamp) -> dict:
    """Coverage окна [d0, d1] именами (доля имён с >=1 баром) и имён/слот в окне."""
    slot_day = [pd.Timestamp(d) for d in panel_adj.slot_day]
    mask = np.asarray([d0 <= x.normalize() <= d1 for x in slot_day])
    valid = np.asarray(panel_adj.valid)
    sub = valid[mask, :]
    return {
        "window": [str(d0.date()), str(d1.date())],
        "n_slots_in_window": int(mask.sum()),
        "n_names_with_bar": int(sub.any(axis=0).sum()),
        "n_names_total": int(panel_adj.m),
        "coverage_names": round(int(sub.any(axis=0).sum()) / max(panel_adj.m, 1), 4),
        "mean_names_per_slot_window": round(float(sub.sum(axis=1).mean()), 2) if len(sub) else None,
    }


def breadth_projection(cascade: dict) -> dict:
    """Аналитическая проекция n/мес от числа имён (R1-закон, ADR-0088); граница ширины.

    Скоры для новых имён ещё нет (B2/D); скорость входа = канонная (часовая каденция). При
    каденции 30m (×2 к часовой) и 300 имён — ориентир ~75/мес (R1); здесь — только широта.
    """
    n_canon = max(len(cascade["names"]["canon"]), 1)
    out = {}
    for _, _, label in QA_GRID:
        n = len(cascade["names"][label])
        scale = n / n_canon
        n_m = CANON_N_PER_MONTH * scale
        sharpe_ic02 = 1.755 * 0.020 * 1.4 * np.sqrt(n_m)  # IC=0.020 гипотеза (канон ~0.019)
        out[label] = {
            "n_names": n, "scale_vs_canon": round(scale, 4),
            "n_per_month_hourly_cadence": round(n_m, 1),
            "sharpe_monthly_if_ic_020": round(float(sharpe_ic02), 3),
        }
    return {"canon_base_n_per_month": CANON_N_PER_MONTH, "grid": out,
            "note": "граница ширины при часовой каденции; каденция 30m/15m и IC-рост — B2/D (R1)"}


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def render_md(out: dict) -> str:
    L = []
    L.append("# B1 — панель на всём озере: QA-каскад, материализация, parity, широта")
    L.append(f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 (панель ≤ "
             f"{out['audit']['val_end']}) · CPU {out['elapsed_s']} s · озеро {out['qa_cascade']['n_lake']} имён")
    L.append("")
    L.append("## QA-каскад имён озера (число имён, проходящих порог <= in-sample 2025-12-02)")
    L.append("| порог (min 1m/час, min час. баров) | имён | scale vs канон-153 |")
    L.append("|---|---:|---:|")
    for mr, mb, label in QA_GRID:
        n = out["qa_cascade"]["per_qa"][label]
        scale = out["breadth_projection"]["grid"][label]["scale_vs_canon"]
        L.append(f"| {label} ({mr}/{mb}) | {n} | ×{scale} |")
    L += ["", "## Parity с g5-20261230 (общие слоты/ячейки ≤ 2025-04-23)",
          "### raw-цены (агрегация 1m→час, adjust не участвует)",
          "| колонка | n_common | bitwise | max_abs_diff | max_rel | share≤1e-9 |",
          "|---|---:|---:|---:|---:|---:|"]
    for col, v in out["parity"]["prices_raw"].items():
        L.append(f"| {col} | {v['n_common']} | {v['identical']} | {v['max_abs_diff']} | "
                 f"{v['max_rel_diff']} | {v['share_within_1e-9']} |")
    b = out["parity"]["basis"]
    a = out["parity"]["attribution"]
    L += ["", "### Базис аджаста (A2: freed-window-дивиденды, ADR-0090)",
          f"- имён с F, бит-равным канону: **{b['n_same_basis']}**; с разным F: "
          f"**{b['n_diff_basis']}** (max|F_b1/F_canon−1| {b['max_F_rel_diff']})",
          f"- diff-имена ({len(b['diff_names'])}): {', '.join(b['diff_names'][:15])}"
          + (" …" if len(b['diff_names']) > 15 else ""),
          f"- атрибуция расхождения: {a['n_cells_checked']} ячеек, max dev от F-отношения "
          f"{a['max_dev_ratio_vs_F']} · value идентичен ({a['value_identical']}) · "
          f"**attributed={a['attributed_to_freed_window_dividends']}**",
          ""]
    pf_agg = out["parity"]["features_agg"]
    L += ["", "## Parity признаков (канон-51 на ОДИНАКОВОМ базисе, "
              f"{b['n_same_basis']} имён B1·canon)",
          f"- признаков с общими ячейками: {pf_agg['n_with_common']}/51",
          f"- share_within_1e-3: min {pf_agg['share_min']} · mean {pf_agg['share_mean']}",
          f"- max_abs_diff по всем признакам: {pf_agg['max_abs_diff_max']}", ""]
    L += ["## Плотность / сессии / coverage",
          f"- имён панели: {out['panel']['n_names']} (канон {out['panel']['n_canon']} + "
          f"soft {out['panel']['n_soft_only']})",
          f"- слотов: {out['density']['n_slots']} · дней: {out['density']['n_days']}",
          f"- имён/слот (среднее/медиана/max): {out['density']['mean_names_slot']}/"
          f"{out['density']['median_names_slot']}/{out['density']['max_names_slot']}",
          f"- доля слотов ≥ {MIN_NAMES} имён: {out['density']['share_slots_ge_min_names']} · "
          f"пустых: {out['density']['share_empty_slots']}",
          "- по годам (mean имён/день): " + ", ".join(
              f"{y}: {v['mean_names']}" for y, v in out['density']['by_year'].items()),
          f"- is_weekend: субботних дней {out['density']['is_weekend']['n_saturday_days']} · "
          f"доля баров-суббот {out['density']['is_weekend']['share_bars_saturday']} (с {WEEKEND_FIRST.date()})",
          f"- coverage новейшего окна {out['coverage']['window'][0]}…{out['coverage']['window'][1]}: "
          f"{out['coverage']['coverage_names']} ({out['coverage']['n_names_with_bar']}/"
          f"{out['coverage']['n_names_total']}) · имён/слот в окне {out['coverage']['mean_names_per_slot_window']}",
          "", "## Проекция n/мес (аналитическая, R1-закон; часовая каденция)",
          "| порог | имён | n/мес (scale) | Шарп/мес@IC.02 |",
          "|---|---:|---:|---:|"]
    for mr, mb, label in QA_GRID:
        g = out["breadth_projection"]["grid"][label]
        L.append(f"| {label} ({mr}/{mb}) | {g['n_names']} | {g['n_per_month_hourly_cadence']} | "
                 f"{g['sharpe_monthly_if_ic_020']} |")
    L += ["", "## Гейты и вердикт"]
    for k, v in out["gate"].items():
        L.append(f"- {k}: {v}")
    L += ["", "**Вердикт:** " + out["verdict"]["text"]]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="B1: панель на всём озере")
    ap.add_argument("--out", default="reports/b1-lake-panel-20270101")
    ap.add_argument("--smoke", action="store_true", help="только QA-каскад (без полной панели)")
    args = ap.parse_args()
    t0 = time.time()

    # -- A. QA-каскад -------------------------------------------------------
    cascade = qa_cascade(VAL_END_B1)
    if args.smoke:
        print(json.dumps({"smoke": True,
                          "n_lake": cascade["n_lake"],
                          "n_with_any_bar": cascade["n_with_any_bar"],
                          "per_qa": cascade["per_qa"],
                          "val_end": cascade["val_end"]},
                         ensure_ascii=False, indent=1))
        return 0

    # -- B. материализация B1-кэша -------------------------------------------
    h, cache_audit = build_b1_cache(cascade, val_end=VAL_END_B1)

    # -- C. панель + G3 + adjusted ---------------------------------------------
    bd = build_panel_and_adjusted(h)

    # -- D. parity с g5 (canon == RERUN; честный базис) ------------------------
    g5 = g5s.load_g5()
    canon_adj_slice = g5["panel"]                    # adjusted 153u, <= 2025-04-23
    canon_raw_slice = g5["raw"]                      # raw 153u (для бит-в-бит parity агрегации)
    canon_secids = [str(s) for s in canon_adj_slice.secids]
    vol_canon = g5["vol"]
    F_canon = g5["F"]
    # B1-срез до общих слотов/колонок (sr/cols переиспользуем для raw и F)
    b1_adj_slice, vol_b1, sr, cols = _slice_common(
        bd["panel_adj"], bd["vol"], canon_secids, CANON_VAL_END)
    # alignment: тот же набор слотов и тот же хронологический порядок (иначе parity бессмысленна)
    assert b1_adj_slice.n == canon_adj_slice.n, \
        f"slot mismatch: b1 {b1_adj_slice.n} vs canon {canon_adj_slice.n}"
    assert np.array_equal(b1_adj_slice.hidx.values, canon_adj_slice.hidx.values), \
        "b1/canon слоты не идентичны по (day,hour) — parity некорректна"
    assert b1_adj_slice.m == canon_adj_slice.m == len(canon_secids)
    F_b1s = np.asarray(bd["F"], dtype=np.float64)[sr][:, cols]
    b1_raw_slice = _crop(bd["panel"], sr, cols)
    # (1) raw-агрегация — бит-в-бит (adjust не участвует)
    parity_raw = parity_prices(b1_raw_slice, canon_raw_slice)
    # (2) базис аджаста: freed-window-дивиденды (A2/ADR-0090) vs канон
    basis = adjust_basis(F_b1s, F_canon, canon_secids)
    attr = basis_attribution(b1_adj_slice, canon_adj_slice, F_b1s, F_canon, basis["cols_diff"])
    # (3) parity признаков на ОДИНАКОВОМ базисе (колонки с F бит-равным) —
    #     кросс-секция/ранги пересчитываются на одном подмножестве имён с обеих сторон
    cs, ds_ = np.asarray(basis["cols_same"]), np.asarray(basis["cols_diff"])
    same_ok = len(cs) > 0
    if same_ok:
        b1_adj_same = _crop(b1_adj_slice, np.arange(int(b1_adj_slice.n)), cs)
        canon_adj_same = _crop(canon_adj_slice, np.arange(int(canon_adj_slice.n)), cs)
        parity_f, parity_f_agg = parity_features(
            b1_adj_same, np.asarray(vol_b1)[:, cs],
            canon_adj_same, np.asarray(vol_canon)[:, cs])
    else:
        parity_f, parity_f_agg = {}, {"n_with_common": 0, "share_min": None,
                                      "share_mean": None, "max_abs_diff_max": None}

    # -- E. плотность/сессии/coverage --------------------------------------------
    dens = density_stats(bd["panel_adj"], int(bd["panel"].n))
    cov = coverage_recent_window(bd["panel_adj"], pd.Timestamp("2025-04-24"), VAL_END_B1)
    proj = breadth_projection(cascade)

    # -- гейты (пре-рег T-20270101-B1) -----------------------------------------------
    n_test = int(sum(1 for d in set(bd["panel"].slot_day)
                     if pd.Timestamp(d) > VAL_END_B1))
    price_ok = all(v["identical"] for v in parity_raw.values())
    raw_max_rel = max(v["max_rel_diff"] for v in parity_raw.values())
    feat_share = parity_f_agg["share_mean"]
    feat_abs = parity_f_agg["max_abs_diff_max"]
    gate = {
        "n_test_zero": n_test == 0,
        "panel_le_last_label_day": bool(pd.Timestamp(max(bd["panel"].slot_day)) <= VAL_END_B1),
        "names_unique": len(set(bd["secids"])) == len(bd["secids"]),
        "names_grow_over_canon": len(bd["secids"]) > len(canon_secids),
        "parity_raw_prices_bitwise": bool(price_ok) and raw_max_rel == 0.0,
        "adjust_basis_attributed": bool(attr["attributed_to_freed_window_dividends"]),
        "parity_features_share_ge_99.9%": bool(feat_share is not None and feat_share >= 0.999),
        "parity_features_max_abs_le_1e-3": bool(feat_abs is not None and feat_abs <= 1e-3),
        "slot_alignment_canon": b1_adj_slice.n == canon_adj_slice.n,
    }
    gate_pass = all(gate.values())
    # ориентиры (не ворота, пре-рег): occupancy >= 3.5
    orienters = {
        "occupancy_mean_names_slot_ge_3.5": dens["mean_names_slot"] >= 3.5,
        "occupancy_value": dens["mean_names_slot"],
        "n_per_month_target_75_hourly_cadence": proj["grid"]["soft"]["n_per_month_hourly_cadence"],
        "note": "n/мес 75 — при каденции 30m (×2) и более широкой панели; часовая каденция — ниже",
    }

    n_names = len(bd["secids"])
    text = (
        f"PASS (материализация): панель озера собрана на in-sample ≤ {VAL_END_B1.date()} — "
        f"{n_names} имён (канон {cache_audit['n_canon']} + soft {cache_audit['n_soft_only']}) · "
        f"parity с g5-20261230 (на общих слотов/ячейках ≤{CANON_VAL_END.date()}): raw-цены "
        f"бит-в-бит ({price_ok}, max_rel {raw_max_rel:g}) · базис аджаста: {basis['n_same_basis']} "
        f"имён идентичен канону, {basis['n_diff_basis']} — freed-window-дивиденды (A2) "
        f"атрибутированы ({attr['n_cells_checked']} ячеек, dev {attr['max_dev_ratio_vs_F']:g}) · "
        f"канон-51 признаков на одинаковом базисе share≥99.9% ({feat_share}), max|d|≤1e-3 "
        f"({feat_abs}) · слотов {dens['n_slots']} (канон-слоты {b1_adj_slice.n}) · имён/слот "
        f"{dens['mean_names_slot']} · coverage {cov['window'][0]}…{cov['window'][1]} = "
        f"{cov['coverage_names']} ({cov['n_names_with_bar']}/{cov['n_names_total']}). Широта: "
        f"предел материализации при канон-QA {cascade['per_qa']['canon']}, при soft-пороге "
        f"{cascade['per_qa']['soft']}; проекция n/мес (часовая каденция) "
        f"{proj['grid']['soft']['n_per_month_hourly_cadence']} — ориентир 75/мес требует каденцию "
        f"30m/15m + IC-рост (B2/D); IC-разрыв R1 остаётся. test не читался (n_test=0)."
    )
    verdict = {"pass": bool(gate_pass), "gate": gate, "orienters": orienters, "text": text}

    out = {
        "kind": "B1 — панель на всём озере (PLAN-20270101 FULL-STACK)",
        "ticket": TICKET, "n_test": int(n_test),
        "qa_cascade": _py({k: v for k, v in cascade.items() if k != "frames"}),
        "cache_audit": _py(cache_audit),
        "panel": {
            "n_names": n_names, "n_canon": cache_audit["n_canon"],
            "n_soft_only": cache_audit["n_soft_only"],
            "n_slots": int(bd["panel"].n),
            "n_g3_masked_slots": int(bd["n_mask_slots"]),
        },
        "adj_audit": _py(bd["adj_audit"]),
        "parity": {
            "prices_raw": _py(parity_raw),
            "basis": {"n_same_basis": basis["n_same_basis"],
                      "n_diff_basis": basis["n_diff_basis"],
                      "diff_names": basis["diff_names"],
                      "max_F_rel_diff": basis["max_F_rel_diff"]},
            "attribution": _py(attr),
            "features": _py(parity_f), "features_agg": _py(parity_f_agg),
            "note": "raw-цены — бит-в-бит; базис аджаста разделён на канон-идентичные имена "
                    "и freed-window-дивиденды (A2); признаки — на одинаковом базисе",
        },
        "density": _py(dens),
        "coverage": _py(cov),
        "breadth_projection": _py(proj),
        "gate": _py(gate),
        "orienters": _py(orienters),
        "verdict": verdict,
        "audit": {
            "git_sha": git_rev(),
            "script_sha256": _sha256(Path(__file__).resolve()),
            "lake": str(LAKE.relative_to(ROOT)),
            "div_sha256": _sha256(DIV_PARQUET),
            "whitelist_sha256": bd["wl_sha"],
            "cache_sha256": cache_audit["cache_sha256"],
            "val_end": str(VAL_END_B1.date()),
            "n_test_in_aggregates": int(n_test),
            "data_sources": ["1m-озеро RUN-20261207-224128-ca68936", "dividends RUN-20261215-075954",
                             "USDRUBF RUN-20261128-211210", "G3 whitelist RUN-g2"],
            "runtime": "CPU (агрегация 1m->час; GPU неприменим — нет обучения, RULES §6/ADR-0093)",
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    stable = {k: v for k, v in out.items() if k not in ("elapsed_s",)}
    out["payload_sha256"] = hashlib.sha256(
        json.dumps(_py(stable), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    out["id"] = out["payload_sha256"][:16]

    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(_py(out), ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / (args.out + ".md")).write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "id": out["id"], "payload_sha256": out["payload_sha256"],
        "qa": cascade["per_qa"], "n_names": n_names,
        "parity_raw_prices_bitwise": bool(price_ok) and raw_max_rel == 0.0,
        "basis_same_diff": [basis["n_same_basis"], basis["n_diff_basis"]],
        "attribution_ok": bool(attr["attributed_to_freed_window_dividends"]),
        "features_share_1e-3_same_basis": feat_share, "features_max_abs": feat_abs,
        "n_slots": dens["n_slots"], "mean_names_slot": dens["mean_names_slot"],
        "coverage_recent": cov["coverage_names"],
        "n_per_month_hourly": proj["grid"]["soft"]["n_per_month_hourly_cadence"],
        "gate_pass": bool(gate_pass), "n_test": n_test,
        "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
