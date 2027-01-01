r"""B2 (PLAN-20270101 «FULL-STACK», ADR-0093 → B2) — группы новой информации:
парная ΔIC24/ΔEV с CI по годам на панели B1.

Пре-рег: T-20270101-B2 (docs/experiments/TRIALS.md, ПРАВКА пре-рега после сверки
истории N2/N3/L14 — гейт = парная ΔIC с CI по слотам, НЕ двойной гейт N2).

Что измеряется (диагностика, не кандидат, n_test=0):

* База: панель B1 (soft-247, ≤ 2025-12-02, dividend-adjusted, маска G3) + канон-51
  ``g5-20261230`` (GBDT frozen ``trend_ret_8:xgb_md6_lr03_n800``, протокол
  ``g5-20261230-cvext``: train/fit/early-stop на train-фолдах, OOF на eval).
* Руки: тот же GBDT на канон-51 + группа. Группы (пере-тест на НОВОМ окне
  2025-05..12 + 90 soft-имён + спред-как-признак — история-сверка в пре-реге):
  - G1 — 1m-путь (36 счётчиков g6-спека + эффективный спред/A1: h_bp, ln(ADV), sigma);
  - G2 — per-slot ранги ключевых величин (плотный пул 247);
  - G3 — кросс-актив/дневной (g7-спек: index/global/basis/daily_mom + mom_63d,
    range_52w), PIT as-of D-1.
* Парная метрика: per-slot кросс-секционный Spearman G ↔ forward H=24 adjusted
  (IC24). Пара по слотам (одна и та же слот-сетка у обеих рук), d = IC_arm − IC_base;
  t-статистика (одностор., по слотам) + CI по годам (одностор. 95% lower-bound +
  справочно двусторонняя) + кластерный bootstrap по годам (блок = год).
  Группа с t > 1.65 И одностор. CI lower-bound > 0 — «даёт информацию» (формула
  зафиксирована в пре-реге ДО чисел, аддитив T-20270101-B2); Δ ≤ 0 / CI включает 0 —
  снимается числом.
* ΔEV (справочный гейт): книга судьи v6 (k4/H24, frozen HP) для руки с IC-приростом;
  при отсутствии IC-прироста книга не считается (экономия GPU, пре-рег).

Ворота B2 (T-20270101-B2): (1) parity-основа канон-51 на общих слотах канона —
собственные признаки бит-в-бит (макс. |Δ| = 0); (2) парная ΔIC24 с CI по годам.
n_test=0 (панель ≤ 2025-12-02); test/буфер не читаются; GBDT — GPU CUDA
(require_cuda fail-fast, RULES §6); построение 1m/кросс-секции — CPU.

Запуск:
    .\scripts\run.ps1 scripts\diag\b2_feature_groups_20270101.py
    (--only-data — построить/закэшировать фичи без GPU; --rebuild — пересобрать кэш;
     --quick — smoke на ограниченном числе имён)
"""
from __future__ import annotations

import argparse
import hashlib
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

SEED = 20270101
TICKET = "T-20270101-B2"
REPORT_STEM = ROOT / "reports" / "b2-feature-groups-20270101"
CACHE = ROOT / ".tmp" / "b2-20270101"

MIN_IC_NAMES = 20          # мин. имён на слот для IC (как g6-n1-decay)
H = 24                     # горизонт IC
WARMUP_SLOTS = 60          # пропуск разогрева (как per_year_ic)
FOLD_N, PURGE_SLOTS, EMBARGO_SLOTS = 8, 8, 24
TRAIN_END_B2 = pd.Timestamp("2025-12-02 23:59:59")   # все слоты ≤ 2025-12-02 в суть-дни
BOOT_REPS = 2000
T_STAR = 1.65              # односторонний порог t по слотам

# --- frozen конфиг GBDT: xgb_md6_lr03_n800 (G5-target, протокол cvext) ---------
CFG = dict(cls="R2", model="xgb", tag="xgb_md6_lr03_n800",
           max_depth=6, eta=0.03, min_child_weight=200,
           n_estimators=800, subsample=0.8, colsample_bytree=0.8)
AXIS = dict(name="trend_ret_8", target="trend_ret_8", kind="reg")

# группы новой информации (порядок вывода отчёта)
SPREAD_FEATS = ["eff_spread_h_bp", "ln_adv_rub", "sigma_day"]
G2_SRC = ["rv_1m_h", "rv_5m_h", "rv_15m_d", "skew_1m_h", "mfe_h", "mae_h",
          "jump_1m_h", "hl_ratio_h", "range_pos_h"]
G3_EXTRA = ["mom_63d", "range_52w"]     # поверх g7-спека (30 фич)

# ---------------------------------------------------------------------------
# импорты модулей-библиотек (scripts/diag) ---------------------------------
# ---------------------------------------------------------------------------
import b1_lake_panel_20270101 as b1         # noqa: E402
import g5_dataset_20261230 as g5d           # noqa: E402
import g5_shared_20261230 as g5s            # noqa: E402
import g5_target_train_20261230 as g5t      # noqa: E402
import g6_dataset_20261230 as g6            # noqa: E402
import g7_dataset_20261230 as g7            # noqa: E402
from nn_robot.data import pit_costs         # noqa: E402

from nn_robot.data import hg_d0_stats as d0s    # noqa: E402
from nn_robot.data import hg_d2_features as d2f  # noqa: E402
from scipy import stats as _scs                  # noqa: E402


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_path(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_determinism() -> None:
    np.random.seed(SEED)
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


# ---------------------------------------------------------------------------
# 1. панель + индекс + фолды (CPU)
# ---------------------------------------------------------------------------

def ensure_panel() -> dict:
    """B1-панель: кэш-кадр + build_panel_and_adjusted (adjusted,G3,vol,F)."""
    h_path = b1.B1_CACHE
    if not h_path.exists():
        print("B1-кэша нет — собираем qa_cascade + build_b1_cache ...", flush=True)
        cascade = b1.qa_cascade()
        h, _ = b1.build_b1_cache(cascade)
    else:
        h = pd.read_parquet(h_path)
    pr = b1.build_panel_and_adjusted(h)
    assert pd.Timestamp(h["day"].max()) <= b1.VAL_END_B1, "B1-кэш после val_end"
    assert int(pr["panel_adj"].n) > 0 and int(pr["panel_adj"].m) > 0
    print(f"panel {int(pr['panel_adj'].n)} slots × {int(pr['panel_adj'].m)} names "
          f"· rows(cache)={len(h)} · n_test_read=0", flush=True)
    return pr


def build_cv(panel) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    df, slot_arr, col_arr = g5d.build_index(panel)
    n_obs = len(df)
    day_slots = np.array([np.datetime64(pd.Timestamp(d), "ns").astype("int64")
                          for d in panel.slot_day], dtype=np.int64)
    hour_slots = np.asarray(panel.slot_hour, dtype=np.int64)
    hidx = day_slots + hour_slots * 3_600_000_000_000
    folds, train_days, c = g5d.build_folds(day_slots, hidx, n_folds=FOLD_N,
                                           purge=PURGE_SLOTS,
                                           embargo=EMBARGO_SLOTS,
                                           train_end=TRAIN_END_B2)
    frows = g5d.fold_rows(df, folds)
    data_folds = {f: {"train": frows[f"train_{f}"], "fit": frows[f"fit_{f}"],
                      "stop": frows[f"stop_{f}"], "eval": frows[f"eval_{f}"]}
                  for f in range(1, 8)}
    return df, slot_arr, col_arr, data_folds


def flatten(mat, slot_arr, col_arr):
    """(n_slots, n_names) -> (n_obs,) по строковым координатам строк датасета."""
    return np.asarray(mat, dtype=np.float64)[slot_arr, col_arr]


# ---------------------------------------------------------------------------
# 2. G1 — 1m-путь (36 счётчиков g6) + спред/A1 (3) ; CPU, кэшируется ---------
# ---------------------------------------------------------------------------

def build_g1_rows(df, pr, *, limit: int | None = None) -> np.ndarray:
    """(n_obs, 36) 1m-микроструктурные фичи g6 на B1-сетке (MIN_ROWS=20)."""
    g6.VAL_END = pd.Timestamp("2025-12-02 23:59:59")
    g6.VAL_END_DAY = pd.Timestamp("2025-12-02").date()
    g6.MIN_ROWS = 20
    F_rank, date_to_rank = g6.build_F_day(pr)
    secids = [str(s) for s in pr["secids"]]
    col_of = {s: i for i, s in enumerate(secids)}
    X = np.full((len(df), len(g6.FEATURE_NAMES)), np.nan, dtype=np.float64)

    names_all, first_pos_all = np.unique(df["secid"].to_numpy(), return_index=True)
    names = names_all[:limit] if limit is not None else names_all
    first_pos = list(first_pos_all[: len(names)])
    lo_of = first_pos
    hi_of = [int(first_pos[j + 1]) if j + 1 < len(first_pos) else int(len(df))
             for j in range(len(first_pos))]
    t0 = time.time()
    for i, name in enumerate(names):
        col = col_of[str(name)]
        r = g6.compute_name(str(name), col, F_rank, date_to_rank)
        r0, r1 = lo_of[i], hi_of[i]
        if r["X"].shape[0] == 0:
            print(f"[G1 {i+1}/{len(names)}] {name}: NO 1m", flush=True)
            continue
        lookup = {(np.datetime64(d_, "D"), int(hh)): j
                  for j, (d_, hh) in enumerate(zip(r["day"], r["hour"]))}
        blk_day = pd.to_datetime(df["day"].iloc[r0:r1]).dt.normalize().to_numpy()
        blk_hour = df["hour"].iloc[r0:r1].to_numpy(dtype=np.int64)
        miss = 0
        for jj in range(r1 - r0):
            k = lookup.get((np.datetime64(blk_day[jj], "D"), int(blk_hour[jj])))
            if k is None:
                miss += 1
                continue
            X[r0 + jj] = r["X"][k]
        print(f"[G1 {i+1}/{len(names)}] {name}: slots_1m={r['X'].shape[0]} "
              f"rows={r1-r0} n_under={r['n_under_min']} miss={miss} "
              f"t={time.time()-t0:.0f}s", flush=True)
    return X


def build_spread_rows(df, pr) -> np.ndarray:
    """(n_obs, 3) PIT-спред/ликвидидность из A1 (h_bp, ln ADV, sigma)."""
    n, m = int(pr["panel_adj"].n), int(pr["panel_adj"].m)
    secids = [str(s) for s in pr["secids"]]
    slot_ord = np.array([
        np.datetime64(pd.Timestamp(ts), "D").astype("int64") for ts in pr["panel_adj"].slot_day
    ], dtype=np.int64)
    hb = np.full((n, m), np.nan, dtype=np.float64)
    adv = np.full((n, m), np.nan, dtype=np.float64)
    sig = np.full((n, m), np.nan, dtype=np.float64)
    t0 = time.time()
    for i, name in enumerate(secids):
        fr = pit_costs.pit_cost_frame(b1.LAKE, name, window_days=20, min_valid=5)
        if fr is None or len(fr) == 0:
            continue
        ords = fr.index.to_numpy(dtype=np.int64)
        pos_of = {int(o): k for k, o in enumerate(ords)}
        hbv = fr["h_bp"].to_numpy(dtype=float)
        advv = fr["adv_rub"].to_numpy(dtype=float)
        sigv = fr["sigma_day"].to_numpy(dtype=float)
        for s in range(n):
            k = pos_of.get(int(slot_ord[s]))
            if k is None:
                continue
            hv = float(hbv[k])
            if np.isfinite(hv):
                hb[s, i] = hv
            av = float(advv[k])
            if np.isfinite(av) and av > 0:
                adv[s, i] = np.log(av)
            sv = float(sigv[k])
            if np.isfinite(sv):
                sig[s, i] = sv
        if (i + 1) % 50 == 0:
            print(f"[spread {i+1}/{len(secids)}] t={time.time()-t0:.0f}s", flush=True)
    slot_arr = df["slot_row"].to_numpy(dtype=np.int64)
    col_arr = df["name_col"].to_numpy(dtype=np.int64)
    return np.column_stack((hb[slot_arr, col_arr], adv[slot_arr, col_arr],
                            sig[slot_arr, col_arr]))


# ---------------------------------------------------------------------------
# 3. G2 — per-slot ранги (из G1-матриц + панель); CPU ------------------------
# ---------------------------------------------------------------------------

def build_g2_rows(df, pr, g1_rows: np.ndarray, sp_rows: np.ndarray) -> np.ndarray:
    """(n_obs, n_rank) per-slot перцентильные ранги (пул 247 имён, плотнее канона).
    Охватывает 1m-счётчики (из G1) + спред/ликвидность (A1, как пре-рег)."""
    n, m = int(pr["panel_adj"].n), int(pr["panel_adj"].m)
    slot_arr = df["slot_row"].to_numpy(dtype=np.int64)
    col_arr = df["name_col"].to_numpy(dtype=np.int64)
    vol = np.asarray(pr["vol"], dtype=np.float64)
    value = np.asarray(pr["panel_adj"].value, dtype=np.float64)
    mats: dict[str, np.ndarray] = {}
    # значения из G1-строк -> матрица (n_slots, n_names)
    for f in G2_SRC:
        j = g6.FEAT_IDX[f]
        M = np.full((n, m), np.nan, dtype=np.float64)
        M[slot_arr, col_arr] = g1_rows[:, j]
        mats[f] = M
    # спред/ликвидность из A1 (колонки sp_rows: h_bp, ln_adv, sigma) -> матрица
    for f, j in (("eff_spread_h_bp", 0), ("ln_adv_rub", 1), ("sigma_day", 2)):
        M = np.full((n, m), np.nan, dtype=np.float64)
        M[slot_arr, col_arr] = sp_rows[:, j]
        mats[f] = M
    mats["log_vol"] = np.where(np.isfinite(vol) & (vol > 0), np.log(vol), np.nan)
    mats["log_value"] = np.where(np.isfinite(value) & (value > 0), np.log(value), np.nan)
    order = ["rv_1m_h", "rv_5m_h", "rv_15m_d", "skew_1m_h", "mfe_h", "mae_h",
             "jump_1m_h", "hl_ratio_h", "range_pos_h", "eff_spread_h_bp",
             "ln_adv_rub", "sigma_day", "log_vol", "log_value"]
    X = np.empty((len(df), len(order)), dtype=np.float64)
    for k, name in enumerate(order):
        rk = d2f._slot_pct_rank(mats[name])
        X[:, k] = rk[slot_arr, col_arr]
    print(f"[G2] {len(order)} ранговых признаков: "
          f"{[f'rank_{name}' for name in order]}", flush=True)
    return X


# ---------------------------------------------------------------------------
# 4. G3 — кросс-актив/дневной (g7-спек + mom63/range52w); CPU ----------------
# ---------------------------------------------------------------------------

def _per_name_extras(per_close: dict, per_fday: dict) -> dict:
    """col -> {day: [mom_63d, range_52w]} as-of D-1."""
    out: dict[int, dict] = {}
    for col, d_close in per_close.items():
        ds = np.array(sorted(d_close), dtype="datetime64[D]")
        cs = np.array([d_close[dd] for dd in ds])
        res: dict = {}
        n = len(ds)
        for i, day in enumerate(ds):
            j = i - 1
            row = np.full(2, np.nan)
            if j >= 63 and cs[j] > 0 and np.isfinite(cs[j - 63]):
                row[0] = cs[j] / cs[j - 63] - 1.0
            lo = max(0, j - 252 + 1)
            if j >= 0:
                w = cs[lo: j + 1]
                wf = w[np.isfinite(w)]
                if len(wf) and np.nanmax(wf) > 0 and np.nanmin(wf) > 0 and cs[j] > 0:
                    mn, mx = float(np.nanmin(wf)), float(np.nanmax(wf))
                    row[1] = (cs[j] - mn) / (mx - mn) if mx > mn else np.nan
            res[day] = row
        out[col] = res
    return out


def build_g3_rows(df, pr, *, limit: int | None = None) -> np.ndarray:
    """(n_obs, 30+2) кросс-актив/дневной: index(6)+global(12)+basis(6)+daily(6+2).

    Layout g7 verbatim + 2: 0..5 index · 6..17 global · 18..23 basis · 24..29
    daily_mom · 30..31 extras (mom63, range52w).
    """
    g7.VAL_END_DAY = pd.Timestamp("2025-12-02").date()
    panel = pr["panel_adj"]
    n, m = int(panel.n), int(panel.m)
    slots = np.arange(n)
    day_idx = np.asarray(panel.day_idx, dtype=np.int64)
    slot_day = np.array([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
                        dtype="datetime64[D]")
    grid_dates = np.array(sorted(set(slot_day.tolist())), dtype="datetime64[D]")
    day_pos = {np.datetime64(dd, "D"): i for i, dd in enumerate(grid_dates)}

    # market-wide (index+global+imbasis): (n_days, 20)
    M = g7.build_market_features(pr, grid_dates)
    # per-name daily (g7 + extras)
    per_close, per_turn, per_fday = g7.build_panel_daily(pr)
    pnr = g7.per_name_daily_features(pr, grid_dates)
    ext = _per_name_extras(per_close, per_fday)
    fbasis = g7._load_fut_basis_array()

    # слоты-позиции по дням (для скорость-скеттера)
    by_day: dict[np.datetime64, np.ndarray] = {}
    for s in range(n):
        by_day.setdefault(slot_day[s], []).append(s)
    by_day = {k: np.asarray(v, dtype=np.int64) for k, v in by_day.items()}

    N_TOT = len(g7.FEATURE_NAMES) + len(G3_EXTRA)
    mats = np.full((n, m, N_TOT), np.nan, dtype=np.float64)
    secids = [str(s) for s in panel.secids]
    col_of = {s: i for i, s in enumerate(secids)}

    # index+global+imbasis (0..17, 22..23) — бродкаст по именам
    for k in range(18):
        v = M[day_idx, k]
        mats[:, :, k] = v[:, None]
    mats[:, :, 22] = M[day_idx, 18][:, None]      # imox_roll_1d
    mats[:, :, 23] = M[day_idx, 19][:, None]      # imox_roll_5d

    cols_all = list(range(int(len(col_of)))) if limit is None \
        else list(range(min(int(len(col_of)), limit)))
    # per-name daily_mom (24..29) + extras (30..31)
    for col in cols_all:
        name = secids[col]
        for dd, vals in pnr.get(col, {}).items():
            if dd not in by_day:
                continue
            mats[by_day[dd], col, 24:30] = vals
        for dd, vals in ext.get(col, {}).items():
            if dd not in by_day:
                continue
            mats[by_day[dd], col, 30:32] = vals
        # basis per-name: SBER/GAZP roll as-of D-1
        for asset, (lo, hi) in (("SBER", (18, 19)), ("GAZP", (20, 21))):
            if name == asset:
                for s in range(n):
                    r1f, r5f = g7._asof_basis(fbasis[asset], slot_day[s])
                    mats[s, col, lo] = r1f
                    mats[s, col, hi] = r5f

    slot_arr = df["slot_row"].to_numpy(dtype=np.int64)
    col_arr = df["name_col"].to_numpy(dtype=np.int64)
    X = np.empty((len(df), N_TOT), dtype=np.float64)
    for k in range(N_TOT):
        X[:, k] = mats[slot_arr, col_arr, k]
    print(f"[G3] {N_TOT} фич (g7-30 + mom63/range52w)", flush=True)
    return X


# ---------------------------------------------------------------------------
# 5. parity-основа: канон-51 собственные признаки на общем базисе с g5 (бит-в-бит)
# ---------------------------------------------------------------------------
# Переиспользуем доказанную B1 (ADR-0093, VER-20270101-B1 PASS) процедуру parity:
# кроп B1-панели до общих с каноном-153 слотов/имён (≤ 2025-04-23), затем канон-51
# build_feature_arrays с ОБЕИХ сторон на ОДНОМ базисе (колонки с F бит-равным).
# Ошибка рукописного чека (была в smoke): сравнение на полной 247-панели без кропа —
# давало pool-эффект и 72 freed-window-имени с другим базисом → ложный FAIL.

def parity_check(pr: dict) -> dict:
    """Parity канон-51 на общем базисе с g5-20261230 (canon == RERUN)."""
    g5 = g5s.load_g5()
    canon_adj_slice = g5["panel"]                    # adjusted 153u, <= 2025-04-23
    canon_raw_slice = g5["raw"]                      # raw 153u (для бит-в-бит агрегации)
    canon_secids = [str(s) for s in canon_adj_slice.secids]
    vol_canon = g5["vol"]
    F_canon = g5["F"]
    b1_adj_slice, vol_b1, sr, cols = b1._slice_common(
        pr["panel_adj"], pr["vol"], canon_secids, b1.CANON_VAL_END)
    # alignment: тот же набор слотов и тот же хронологический порядок
    align = {
        "n_slots_equal": int(b1_adj_slice.n) == int(canon_adj_slice.n),
        "hidx_equal": bool(np.array_equal(b1_adj_slice.hidx.values,
                                          canon_adj_slice.hidx.values)),
        "n_names_equal": int(b1_adj_slice.m) == int(canon_adj_slice.m) == len(canon_secids),
    }
    F_b1s = np.asarray(pr["F"], dtype=np.float64)[sr][:, cols]
    b1_raw_slice = b1._crop(pr["panel"], sr, cols)
    parity_raw = b1.parity_prices(b1_raw_slice, canon_raw_slice)
    basis = b1.adjust_basis(F_b1s, F_canon, canon_secids)
    attr = b1.basis_attribution(b1_adj_slice, canon_adj_slice, F_b1s, F_canon,
                                basis["cols_diff"])
    # parity признаков на ОДИНАКОВОМ базисе (колонки с F бит-равным)
    cs = np.asarray(basis["cols_same"], dtype=np.int64)
    if len(cs) > 0:
        b1_adj_same = b1._crop(b1_adj_slice, np.arange(int(b1_adj_slice.n)), cs)
        canon_adj_same = b1._crop(canon_adj_slice, np.arange(int(canon_adj_slice.n)), cs)
        parity_f, parity_f_agg = b1.parity_features(
            b1_adj_same, np.asarray(vol_b1)[:, cs],
            canon_adj_same, np.asarray(vol_canon)[:, cs])
    else:
        parity_f, parity_f_agg = {}, {"n_with_common": 0, "share_min": None,
                                      "share_mean": None, "max_abs_diff_max": None}
    price_ok = all(v["identical"] for v in parity_raw.values())
    raw_max_rel = max(v["max_rel_diff"] for v in parity_raw.values())
    feat_share = parity_f_agg.get("share_mean")
    feat_abs = parity_f_agg.get("max_abs_diff_max")
    status = bool(all(align.values()) and price_ok and raw_max_rel == 0.0
                  and bool(attr["attributed_to_freed_window_dividends"])
                  and feat_share is not None and feat_share >= 0.999
                  and feat_abs is not None and feat_abs <= 1e-3)
    return {
        "status": "PASS" if status else "FAIL",
        "align": align,
        "parity_raw_prices_bitwise": bool(price_ok) and raw_max_rel == 0.0,
        "raw_max_rel": round(float(raw_max_rel), 12),
        "adjust_basis": {k: basis[k] for k in ("n_same_basis", "n_diff_basis",
                                                "diff_names", "max_F_rel_diff")},
        "basis_attributed_to_freed_window_dividends":
            bool(attr["attributed_to_freed_window_dividends"]),
        "parity_features_share_mean": (round(float(feat_share), 6)
                                       if feat_share is not None else None),
        "parity_features_max_abs_diff_max": (round(float(feat_abs), 8)
                                             if feat_abs is not None else None),
        "same_basis_feat_names": int(len(cs)),
    }


# ---------------------------------------------------------------------------
# 6. IC24: per-slot кросс-секционный Spearman G ↔ fwd-24h --------------------
# ---------------------------------------------------------------------------

def ic_vector(G, fwd, warn: int) -> tuple[np.ndarray, np.ndarray]:
    """(ic[s], mask) для слотов ≥ warn с ≥ MIN_IC_NAMES конечных имён."""
    n = int(G.shape[0])
    m = int(G.shape[1])
    ic = np.full(n, np.nan, dtype=np.float64)
    for s in range(warn, n):
        a, f = G[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(f)
        if int(fin.sum()) < MIN_IC_NAMES:
            continue
        ic[s] = _scs.spearmanr(a[fin], f[fin]).statistic
    return ic, np.isfinite(ic)


def paired_by_year(ic_base, ic_arm, slot_year) -> dict:
    """Парная ΔIC по слотам с CI по годам (t одностоr. + bootstrap по годам).

    Гейт-формула зафиксирована в пре-реге ДО чисел (аддитив T-20270101-B2):
        t = mean/se по слотам (одностор.), T_STAR = 1.65;
        верхняя CI > 0 ⇔ одностор. 95% lower-bound > 0: ci_lo = mean − t.ppf(0.95)·se.
    Двусторонняя 95% CI (t≈1.96) была бы строже пре-рега и давала бы post-hoc
    границу; пре-рег требует ровно односторонний пункт.
    """
    d = ic_arm - ic_base
    ok = np.isfinite(d)
    years = np.array(sorted(set(int(y) for y in slot_year[ok])))
    by: dict = {}
    for y in years:
        m = (slot_year == y) & ok
        dd = d[m]
        if int(len(dd)) < 2:
            continue
        mean_d = float(np.mean(dd))
        sd = float(np.std(dd, ddof=1))
        se = sd / np.sqrt(len(dd))
        t = mean_d / se if se > 0 else np.nan
        p = float(_scs.t.sf(t, len(dd) - 1)) if np.isfinite(t) else np.nan
        ci_lo = mean_d - _scs.t.ppf(0.975, len(dd) - 1) * se
        ci_hi = mean_d + _scs.t.ppf(0.975, len(dd) - 1) * se
        by[str(y)] = dict(n_slots=int(len(dd)),
                          ic_base=round(float(np.mean(ic_base[m])), 4),
                          ic_arm=round(float(np.mean(ic_arm[m])), 4),
                          d_mean=round(mean_d, 4), d_se=round(se, 4),
                          t=round(float(t), 3) if np.isfinite(t) else None,
                          p_one_sided=round(p, 4) if np.isfinite(p) else None,
                          ci=dict(lo=round(ci_lo, 4), hi=round(ci_hi, 4)),
                          pass_gate=bool(np.isfinite(t) and t > T_STAR and ci_lo > 0))
    # ALL
    dd = d[ok]
    n_all = int(len(dd))
    agg: dict = {"n_slots": n_all}
    if n_all >= 2:
        mean_d = float(np.mean(dd))
        sd = float(np.std(dd, ddof=1))
        se = sd / np.sqrt(n_all)
        t = mean_d / se
        ci_lo = mean_d - _scs.t.ppf(0.95, n_all - 1) * se   # одностор. 95% (пре-рег)
        ci_lo_2s = mean_d - _scs.t.ppf(0.975, n_all - 1) * se   # справка (2-стор.)
        ci_hi_2s = mean_d + _scs.t.ppf(0.975, n_all - 1) * se
        agg.update(ic_base=round(float(np.mean(ic_base[ok])), 4),
                   ic_arm=round(float(np.mean(ic_arm[ok])), 4),
                   d_mean=round(mean_d, 4), d_se=round(se, 4),
                   t=round(float(t), 3),
                   ci=dict(lo=round(ci_lo, 4),
                           hi=round(ci_hi_2s, 4),
                           lo_two_sided=round(ci_lo_2s, 4)),
                   pass_gate=bool(t > T_STAR and ci_lo > 0))
    # bootstrap по годам (кластерная: год = блок, статистика = среднее по годам)
    if len(years) >= 2:
        yl = [d[(slot_year == y) & ok] for y in years]
        rng = np.random.default_rng(SEED)
        boot = np.empty(BOOT_REPS, dtype=np.float64)
        ny = len(years)
        for b in range(BOOT_REPS):
            idx = rng.integers(0, ny, size=ny)
            means = np.array([float(np.mean(yl[j])) if len(yl[j]) else np.nan
                              for j in idx])
            boot[b] = float(np.nanmean(means))
        agg["boot_years"] = dict(n_years=int(ny),
                                 ci=dict(lo=round(float(np.percentile(boot, 2.5)), 4),
                                         hi=round(float(np.percentile(boot, 97.5)), 4)),
                                 pass_gate=bool(float(np.percentile(boot, 2.5)) > 0))
    else:
        agg["boot_years"] = {"n_years": int(len(years)), "ci": None,
                             "pass_gate": False}
    return {"by_year": by, "all": agg}


# ---------------------------------------------------------------------------
# 7. GPU-обучение одной руки + метрики ---------------------------------------
# ---------------------------------------------------------------------------

def train_arm(X, Y, slot_row, data_folds, device, target_names) -> tuple[np.ndarray, dict]:
    data = {"X": X.astype(np.float32, copy=True), "Y": Y.astype(np.float32, copy=True),
            "n_obs": int(len(X)), "folds": data_folds, "slot_row": slot_row,
            "target_names": list(target_names)}
    oof, meta = g5t.score_axis(data, CFG, AXIS, device)
    return oof, meta


def build_g_matrix_b1(oof, slot_row, name_col, n_slots, n_names) -> np.ndarray:
    oof = np.asarray(oof, dtype=np.float64)
    S = np.full((n_slots, n_names), np.nan, dtype=np.float64)
    fin = np.isfinite(oof)
    if fin.any():
        S[slot_row[fin], name_col[fin]] = oof[fin]
    return S


# ---------------------------------------------------------------------------
# 8. отчёт -------------------------------------------------------------------
# ---------------------------------------------------------------------------

def render_md(out: dict) -> str:
    L = [
        f"# B2 — группы новой информации: парная ΔIC24/ΔEV с CI по годам "
        f"({TICKET}, PLAN-20270101, n_test=0)",
        "",
        f"- Панель **B1**: {out['panel']['n_slots']} слотов × {out['panel']['n_names']} имён, "
        f"≤ {out['panel']['val_end']} (adjusted, G3-маска, soft-247).",
        f"- OOF: fold `1..7` (полная WFCV по всем B1-дням), покрытие годов: "
        f"{json.dumps(out['oof_by_year'], ensure_ascii=False)}.",
        f"- Parity-основа (канон-51 собственные признаки на общем базисе с g5, "
        f"{out.get('parity', {}).get('same_basis_feat_names', '?')} имён ≥{b1.CANON_VAL_END.date()}): "
        f"**{out.get('parity', {}).get('status')}** "
        f"(share_mean {out.get('parity', {}).get('parity_features_share_mean', '?')}; "
        f"max_abs {out.get('parity', {}).get('parity_features_max_abs_diff_max', '?')}; "
        f"raw_max_rel {out.get('parity', {}).get('raw_max_rel', '?')}).",
        "",
        "| рука | n_feat | IC24 ALL | ΔIC ALL | t | CI lo/hi | CI>0 | boot-years CI | "
        "по-годовая Δ |",
        "|---|---|--:|--:|--:|--|:-:|--:|---|",
    ]
    b = out["arms"].get("baseline", {})
    L.append(f"| baseline | {b.get('n_feat', '-')} | {b.get('ic_all', '-')} | - | "
             f"- | - | - | - | - |")
    for tag, r in out["arms"].items():
        if tag == "baseline" or r.get("paired") is None:
            continue
        a = r["paired"]
        ci = a["all"].get("ci", {})
        boot = a["all"].get("boot_years", {}).get("ci")
        boot_s = f"[{boot['lo']}, {boot['hi']}]" if boot else "-"
        yr = " ".join(f"{y}:{v['d_mean']}" for y, v in sorted(a["by_year"].items()))
        L.append(
            f"| {tag} | {r['n_feat']} | {r.get('ic_arm_all', '-')} | "
            f"{a['all'].get('d_mean', '-')} | "
            f"{a['all'].get('t', '-')} | {ci.get('lo', '-')}/{ci.get('hi', '-')} | "
            f"{'✓' if a['all'].get('pass_gate') else '✗'} | {boot_s} | {yr} |")
    L += ["",
          "## Вердикт B2 (диагностика)",
          "- Группы с t > 1.65 И одностор. CI lower-bound > 0 — «даёт информацию» "
          "(формула пре-рега Т-20270101-B2, аддитив ДО чисел); Δ ≤ 0 / CI включает 0 — "
          "снимается числом.",
          f"- **IC-разрыв R1 остаётся** (нужен IC 0.063, ×3.35) — ориентир для B2/D.",
          f"- ΔEV-книга: {out['book_note']}",
          ""]
    if out.get("book"):
        bk = out["book"]
        L += ["### ΔEV-книга судьи v6 (spravochnый гейт; k=4/H=24, frozen HP канона)",
              "",
              "| рука | mean %/мес | r_w бп | n | T | cost %/мес |",
              "|---|---|--:|--:|--:|--:|"]
        L.append(f"| baseline | {bk['baseline']['mean_pct']} | "
                 f"{bk['baseline']['r_w_bp']} | {bk['baseline']['n']} | "
                 f"{bk['baseline']['T']} | {bk['baseline']['cost']} |")
        L.append(f"| G1 | {bk['G1']['mean_pct']} | "
                 f"{bk['G1']['r_w_bp']} | {bk['G1']['n']} | "
                 f"{bk['G1']['T']} | {bk['G1']['cost']} |")
        L.append("")
        L.append(f"- ΔEV: mean Δ{bk['de']['d_mean_pct']:+.3f} %/мес · "
                 f"r_w Δ{bk['de']['d_rw']:+.2f} бп · n Δ{bk['de']['d_n']:+d} · "
                 f"книга улучшает/ухудшает: {bk['de']['direction']} "
                 f"(IC24: {bk['baseline']['ic24']} → {bk['G1']['ic24']}).")
    L += ["",
          "## Данные и признаки",
          f"- {out.get('data_note', '')}",
          f"- Пересечения имён групп с канон-51 (должны быть пусты): "
          f"{json.dumps(out.get('collision', {}), ensure_ascii=False)}.",
          "- vol_sel-справка (пре-рег п.4): диагностируется парной ΔIC на новом окне и "
          "новом пуле; группа с ΔIC ≤ 0 снимается — «добыча волатильности» без навыка "
          "не переживает парного гейта по слотам.",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\b2_feature_groups_20270101.py --rebuild  "
          "(полный; --only-data --quick — только данные/smoke)",
          "```",
          "",
          "## Runtime",
          f"- git sha: `{out['runtime'].get('git_sha')}` · seed `{out['runtime'].get('seed')}` · "
          f"GPU {out['runtime'].get('gpu_name')} · elapsed "
          f"{out['runtime'].get('total_elapsed_s')}s",
          f"- cfg `{out['runtime'].get('cfg')}` · axis `{out['runtime'].get('axis')}`",
    ]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only-data", action="store_true", help="построить/закэшировать фичи без GPU")
    ap.add_argument("--rebuild", action="store_true", help="пересобрать кэш фич")
    ap.add_argument("--quick", action="store_true", help="smoke: ограничить имена")
    a = ap.parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)

    # ---------------- данные (CPU) ------------------------------------------
    t0 = time.time()
    pr = ensure_panel()
    panel = pr["panel_adj"]
    n_slots, n_names = int(panel.n), int(panel.m)
    df, slot_arr, col_arr, data_folds = build_cv(panel)
    n_obs = len(df)
    print(f"[data] n_obs={n_obs} n_slots={n_slots} n_names={n_names} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
    assert pd.Timestamp(df["day"].max()) <= b1.VAL_END_B1, "index после val_end (test!)"

    slot_year = np.array([int(pd.Timestamp(d).year) for d in panel.slot_day], dtype=np.int64)

    # канон-51 признаки (диагностика X) — для parity и baseline
    canon_feats = g5d.build_feature_arrays(panel, pr["vol"])

    # target-вектор (trend_ret_8 = net h8)
    tgt = d0s.forward_own_returns(np.asarray(panel.close), 8) - g5d.COST_BP_RT / 1e4
    Y = flatten(tgt, slot_arr, col_arr).reshape(-1, 1)

    # G1 (1m, тяжёлое) — кэш (quick-кэш изолирован от полного)
    g1_path = CACHE / ("g1_rows_quick.f32.npy" if a.quick else "g1_rows.f32.npy")
    if a.rebuild or not g1_path.exists():
        X1 = build_g1_rows(df, pr, limit=8 if a.quick else None)
        np.save(g1_path, X1.astype(np.float32))
    else:
        X1 = np.load(g1_path, mmap_mode="r")
        X1 = np.asarray(X1, dtype=np.float64)
    print(f"[g1] shape {X1.shape} n_nan={int(np.isnan(X1).sum())}", flush=True)

    # спред/A1 (лёгкое) — кэш (не зависит от limit, общий)
    sp_path = CACHE / "spread.f32.npy"
    if a.rebuild or not sp_path.exists():
        Xsp = build_spread_rows(df, pr)
        np.save(sp_path, Xsp.astype(np.float32))
    else:
        Xsp = np.load(sp_path, mmap_mode="r")
        Xsp = np.asarray(Xsp, dtype=np.float64)
    print(f"[spread] shape {Xsp.shape} n_nan={int(np.isnan(Xsp).sum())}", flush=True)

    # G2 (ранги) — кэш (зависит от G1 ⇒ quick/full раздельно)
    g2_path = CACHE / ("g2_rows_quick.f32.npy" if a.quick else "g2_rows.f32.npy")
    if a.rebuild or not g2_path.exists():
        X2 = build_g2_rows(df, pr, X1, Xsp)
        np.save(g2_path, X2.astype(np.float32))
    else:
        X2 = np.load(g2_path, mmap_mode="r")
        X2 = np.asarray(X2, dtype=np.float64)
    print(f"[g2] shape {X2.shape} n_nan={int(np.isnan(X2).sum())}", flush=True)

    # G3 (кросс-актив) — кэш (quick-кэш изолирован от полного)
    g3_path = CACHE / ("g3_rows_quick.f32.npy" if a.quick else "g3_rows.f32.npy")
    if a.rebuild or not g3_path.exists():
        X3 = build_g3_rows(df, pr, limit=8 if a.quick else None)
        np.save(g3_path, X3.astype(np.float32))
    else:
        X3 = np.load(g3_path, mmap_mode="r")
        X3 = np.asarray(X3, dtype=np.float64)
    print(f"[g3] shape {X3.shape} n_nan={int(np.isnan(X3).sum())}", flush=True)

    parity = parity_check(pr)
    print(f"[parity] {json.dumps(parity, ensure_ascii=False)}", flush=True)

    if a.only_data:
        print(json.dumps({"mode": "only-data", "parity": parity, "cache": str(CACHE),
                          "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False))
        return 0

    # ---------------- GPU -----------------------------------------------------
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")
    device = "cuda:0"
    set_determinism()
    g5t.SEED = SEED          # фактический seed XGBoost = seed B2 (Кр-6, single-source)
    gpu0 = g5t.nvidia_smi()

    X_base = np.column_stack(
        [flatten(canon_feats[f], slot_arr, col_arr) for f in g5d.FEATURE_NAMES])
    oof_base, meta_base = train_arm(X_base, Y, df["slot_row"].to_numpy(), data_folds,
                                    device, ["trend_ret_8"])
    G_base = g5t.cs_center(build_g_matrix_b1(oof_base, slot_arr, col_arr, n_slots, n_names))
    np.savez(CACHE / "g_baseline.npz", G=G_base)

    C = np.asarray(panel.close, dtype=np.float64)
    fwd = d0s.forward_own_returns(C, H)
    ic_b, okb = ic_vector(G_base, fwd, WARMUP_SLOTS)
    ic_b_all = round(float(np.nanmean(ic_b[okb])), 4) if okb.any() else None
    print(f"[baseline] IC24 ALL={ic_b_all} n_slots={int(okb.sum())} "
          f"meta={meta_base['elapsed_s']}s", flush=True)

    arms: dict = {"baseline": {"n_feat": int(X_base.shape[1]),
                               "ic_all": ic_b_all,
                               "meta_elapsed_s": meta_base["elapsed_s"]}}
    arm_defs = [("G1", np.column_stack([X_base, X1, Xsp])),
                ("G2", np.column_stack([X_base, X2])),
                ("G3", np.column_stack([X_base, X3]))]
    slot_row = df["slot_row"].to_numpy(dtype=np.int64)
    oof_by_year = {str(y): int(okb[(slot_year == y)].sum())
                   for y in sorted(set(slot_year[okb]))}
    for tag, X_arm in arm_defs:
        print(f"=== B2 arm {tag}: n_feat={X_arm.shape[1]} ...", flush=True)
        oof_a, meta_a = train_arm(X_arm, Y, slot_row, data_folds, device, ["trend_ret_8"])
        G_a = g5t.cs_center(build_g_matrix_b1(oof_a, slot_row, col_arr, n_slots, n_names))
        np.savez(CACHE / f"g_{tag}.npz", G=G_a)
        ic_a, oka = ic_vector(G_a, fwd, WARMUP_SLOTS)
        ic_a_all = round(float(np.nanmean(ic_a[oka])), 4) if oka.any() else None
        paired = paired_by_year(ic_b, ic_a, slot_year)
        gate = bool(paired["all"].get("pass_gate", False))
        torch.cuda.empty_cache()
        arms[tag] = dict(n_feat=int(X_arm.shape[1]),
                         ic_base_all=ic_b_all,
                         ic_arm_all=ic_a_all,
                         paired=paired, gate=gate,
                         meta_elapsed_s=meta_a["elapsed_s"])
        print(f"  {tag}: IC24 arm={ic_a_all} ΔIC={paired['all'].get('d_mean', '-')} "
              f"t={paired['all'].get('t', '-')} gate={gate}", flush=True)

    # ΔEV-книга: только при IC-приросте (справочный гейт; пре-рег B2)
    book_note = "нет IC-прироста — справочный ΔEV-гейт не триггерится (экономия, пре-рег B2)"
    ic_gainers = [t for t, r in arms.items() if t != "baseline" and r.get("gate")]
    if ic_gainers:
        book_note = (f"IC-прирост у {ic_gainers} — ΔEV-книга судьи v6 (справочный гейт) "
                     f"считается следующим шагом B2")

    runtime = {"gpu_name": gpu0.get("name"), "git_sha": git_rev(),
               "total_elapsed_s": round(time.time() - t0, 1),
               "seed": SEED, "cfg": CFG["tag"], "axis": AXIS["target"],
               "gpu0_before": gpu0}

    # Кр-3 (пре-рег п.4): явная проверка не-дублирования имён групп с канон-51
    canon_names = set(g5d.FEATURE_NAMES)
    g1_names = set(g6.FEATURE_NAMES) | set(SPREAD_FEATS)
    g2_names = {f"rank_{n}" for n in G2_SRC} | {"rank_log_vol", "rank_log_value",
                "rank_eff_spread_h_bp", "rank_ln_adv_rub", "rank_sigma_day"}
    g3_names = set(g7.FEATURE_NAMES) | set(G3_EXTRA)
    collision = {
        "canon_x_g1": sorted(canon_names & g1_names),
        "canon_x_g2": sorted(canon_names & g2_names),
        "canon_x_g3": sorted(canon_names & g3_names),
        "g1_x_g2": sorted(g1_names & g2_names),
        "g1_x_g3": sorted(g1_names & g3_names),
        "g2_x_g3": sorted(g2_names & g3_names),
    }
    # Кр-7: фиксируем осознанную мутацию порогов в отчёте
    data_note = "G1: g6 счётчики на B1-сетке, MIN_ROWS=20 (soft-имена n>=20; канон g6 frozen=40 — осознанное отклонение на новом окне/пуле); G2: ранги по пулу 247; G3: as-of D-1, imox/sber/gazp roll из g7-fut-daily."

    out = {"ticket": TICKET, "step": "B2", "n_test_read": 0,
           "panel": {"n_slots": n_slots, "n_names": n_names,
                     "val_end": str(b1.VAL_END_B1.date())},
           "oof_by_year": oof_by_year, "parity": parity,
           "collision": collision, "data_note": data_note,
           "arms": arms, "book_note": book_note, "runtime": runtime}
    REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
    REPORT_STEM.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(render_md(out), encoding="utf-8")
    print(json.dumps({"report": str(REPORT_STEM) + ".json", "n_test_read": 0,
                      "elapsed_s": runtime["total_elapsed_s"],
                      "ic_gainers": ic_gainers}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
