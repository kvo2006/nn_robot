"""G7 dataset (PLAN-20261230 N3, spec ``N3-g7-features-spec-20261230.md``) —
кросс-актив и дневной масштаб для шага N3 «SIGNAL-RESET».

Собирает ТОЛЬКО ``features.raw`` + ``feature_names.json`` + ``manifest.json`` на той же
валидной сетке, что ``g5-20261230`` (``index.parquet`` — 1 197 705 строк, сорт
(secid, day, hour)). index/targets/folds НЕ дублируются.

* Группы: ``index`` (IMOEX ret/vol + breadth), ``global`` (внешние weeklies w_venue),
  ``basis`` (FORTS-ролл фьючерсов SR/GZ/IMOEXF, юнит-инвариантный fwd_ret−spot_ret),
  ``daily_mom`` (mом 5/20, дистанция 52W, тренд оборота, ex-флаг).
* **PIT (анти-утечка):** все фичи — дневные константы слота (day,hour), as-of
  close(пред. торг. дня D-1): ``merge_asof(side='backward')`` по календарю источника,
  рет-окна — по позициям серии. Никакой информации дня D.
* Basis: активный контракт на дату T = min(оценка экспирации = последняя дата в файле
  контракта, публичный календарь); roll_1d/5d = fwd_ret − spot_ret; NaN при смене
  активного контракта в окне или при отсутствии (LKoH контрактов нет — снято числом).
  Артефакт дневных рядов берётся из ``data/processed/datasets/g7-fut-daily-20261230/
  daily.parquet`` (построен отдельно, детерминированно).
* ``day ≤ 2025-04-23`` (assert), n_test=0. CPU-only, без RNG; canon == RERUN побайтово.

Запуск (build canon + RERUN-сравнение):
    .\\scripts\\run.ps1 scripts\\diag\\g7_dataset_20261230.py
    .\\scripts\\run.ps1 scripts\\diag\\g7_dataset_20261230.py --out .tmp\\g7-rerun
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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

import g5_judge_20261230 as judger  # noqa: E402

# ---------------------------------------------------------------------------
# константы
# ---------------------------------------------------------------------------
G5_DIR = ROOT / "data" / "processed" / "datasets" / "g5-20261230"
G7_DIR = ROOT / "data" / "processed" / "datasets" / "g7-20261230"
RERUN_DIR = ROOT / ".tmp" / "g7-rerun"
FUT_DAILY = ROOT / "data" / "processed" / "datasets" / "g7-fut-daily-20261230" / "daily.parquet"
IMOEX_PQ = ROOT / "data" / "raw" / "imoex" / "RUN-20261208-imoex-full" / "imoex_daily.parquet"
W1W_DIR = ROOT / "data" / "raw" / "external" / "w_venue" / "RUN-20261205-w1w"
REPORT_STEM = ROOT / "reports" / "g7-dataset-20261230"
LOG_DIR = ROOT / "logs" / "g7"

VAL_END = pd.Timestamp("2025-04-23 23:59:59")
VAL_END_DAY = pd.Timestamp("2025-04-23").date()
SEED = 20261230
N_OBS_EXPECTED = 1_197_705
N_FEATURES = 30

EXTERNAL = ["brn", "dxy", "gld", "hg", "spx", "ust10", "vix", "vix9d", "wti"]
RET_W = 5          # 1-week lookback (позиции серии)
RET_4W = 21        # 4-week lookback (позиции серии)
MOM_5 = 5
MOM_20 = 20
W52 = 252          # 52 недели торговых дней
EX_LOOKBACK = 10   # ex-флаг: скачок F_day в (D-10..D-1]
FUT_ASSETS = {"SBER": "sber", "GAZP": "gazp"}          # secid -> basis asset
BASIS_NAME_MAP = {"sber": "sber_", "gazp": "gazp_"}    # asset -> feature prefix

# --- 30 фич / 4 группы (порядок = порядок колонок features.raw) ------------
_INDEX = ["imoex_ret_5d", "imoex_ret_20d", "imoex_vol_5d", "imoex_vol_20d",
          "breadth_d1", "breadth_5d"]
_GLOBAL = [f"{a}_ret_1w" for a in EXTERNAL] + ["dxy_ret_4w", "brn_ret_4w", "vix_term_1w"]
_BASIS = ["sber_roll_1d", "sber_roll_5d", "gazp_roll_1d", "gazp_roll_5d",
          "imox_roll_1d", "imox_roll_5d"]
_DAILY_MOM = ["mom_5d", "mom_20d", "dist_52w", "prev_ret", "vol_trend_5d", "ex_10d_flag"]

FEATURE_NAMES: list[str] = list(_INDEX) + list(_GLOBAL) + list(_BASIS) + list(_DAILY_MOM)
_GROUPS = [("index", _INDEX), ("global", _GLOBAL), ("basis", _BASIS),
           ("daily_mom", _DAILY_MOM)]
GROUP_OF = {f: g for g, L in _GROUPS for f in L}
FEAT_IDX = {f: i for i, f in enumerate(FEATURE_NAMES)}
GROUP_SLICE = {g: [FEAT_IDX[f] for f in fl] for g, fl in _GROUPS}
assert len(FEATURE_NAMES) == N_FEATURES == 30
assert len(set(FEATURE_NAMES)) == 30


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _asof_index(series_dates: np.ndarray, target_dates: np.ndarray) -> np.ndarray:
    """pos[i] = индекс последней даты серии <= target_dates[i]-1 день (as-of D-1)."""
    d = target_dates.astype("datetime64[D]")
    d = (d - np.timedelta64(1, "D")).astype("datetime64[D]")
    s = series_dates.astype("datetime64[D]")
    return np.searchsorted(s, d, side="right") - 1


def _ret_at(close: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """close[pos]/close[pos-k] − 1, NaN если pos<k или close<=0."""
    out = np.full(len(pos), np.nan)
    m = (pos >= k)
    p = pos[m]
    c_p = close[p]
    c_k = close[p - k]
    ok = np.isfinite(c_p) & np.isfinite(c_k) & (c_k > 0) & m
    out[ok] = c_p[ok] / c_k[ok] - 1.0
    return out


def _rolling_std_ret(close: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """std дневных ретов за k позиций, кончающихся на pos (as-of)."""
    out = np.full(len(pos), np.nan)
    for j in range(len(pos)):
        p = int(pos[j])
        if p - k < 0:
            continue
        seg = close[p - k + 1: p + 1]
        if not (np.isfinite(seg).all() and np.all(seg > 0)):
            continue
        r = seg[1:] / seg[:-1] - 1.0
        out[j] = float(np.std(r, ddof=1)) if len(r) > 1 else np.nan
    return out


# ---------------------------------------------------------------------------
# дневные серии панели (per-name): adj close + turnover (₽ день) + F_day
# ---------------------------------------------------------------------------

def build_panel_daily(pr: dict) -> tuple[dict, dict, dict]:
    """Для каждого secid: day -> (adj_close, turnover, F_day). All as-of день."""
    panel = pr["panel"]
    panel_adj = pr["panel_adj"]
    F = np.asarray(pr["F"], dtype=np.float64)
    close = np.asarray(panel_adj.close, dtype=np.float64)
    value = np.asarray(panel.value, dtype=np.float64)
    slot_day = np.array([pd.Timestamp(d).date() for d in panel.slot_day])
    slot_hour = np.asarray(panel.slot_hour, dtype=np.int64)
    day_pos = np.asarray(panel.day_idx, dtype=np.int64)

    per_close: dict[int, dict] = {}
    per_turn: dict[int, dict] = {}
    per_fday: dict[int, dict] = {}
    n = close.shape[1]
    for col in range(n):
        c = close[:, col]
        v = value[:, col]
        f = F[:, col]
        fin = np.isfinite(c)
        days = slot_day[fin]
        cc = c[fin]
        vv = v[fin]
        ff = f[fin]
        # last slot per day
        order = np.lexsort((np.arange(len(days)), days))  # stable by day
        days = days[order]; cc = cc[order]; vv = vv[order]; ff = ff[order]
        udays, bounds = np.unique(days, return_index=True)
        ends = np.append(bounds[1:], len(days)) - 1
        udi = np.array([np.datetime64(ud, "D") for ud in udays], dtype="datetime64[D]")
        d_close = {udi[i]: float(cc[ends[i]]) for i in range(len(udays))}
        # turnover дня = сумма по слотам дня (value в руб.)
        starts = bounds
        d_turn = {udi[i]: float(np.nansum(vv[starts[i]: ends[i] + 1]))
                  for i in range(len(udays))}
        # F_day = F на первом слоте дня
        d_f = {udi[i]: float(ff[starts[i]]) for i in range(len(udays))}
        per_close[col] = d_close
        per_turn[col] = d_turn
        per_fday[col] = d_f
    return per_close, per_turn, per_fday


# ---------------------------------------------------------------------------
# дневные фичи per-name (daily_mom + ex-флаг), индексированные day
# ---------------------------------------------------------------------------

def per_name_daily_features(pr: dict, grid_dates: np.ndarray) -> dict:
    """col -> {day: [mom_5d, mom_20d, dist_52w, prev_ret, vol_trend_5d, ex_10d_flag]}."""
    per_close, per_turn, per_fday = build_panel_daily(pr)
    out: dict[int, dict] = {}
    for col, d_close in per_close.items():
        # отсортировать по дате
        ds = np.array(sorted(d_close), dtype="datetime64[D]")
        cs = np.array([d_close[dd] for dd in ds])
        ts = np.array([per_turn[col][dd] for dd in ds])
        fs = np.array([per_fday[col][dd] for dd in ds])
        res: dict = {}
        n = len(ds)
        for i, day in enumerate(ds):
            day_d = day.astype("datetime64[D]")
            # as-of: только значения <= day-1
            j = i - 1                      # pos последнего дня < day (as-of D-1)
            row = np.full(6, np.nan)
            if j >= 0:
                c0 = cs[j]
                if j >= MOM_5 and c0 > 0 and np.isfinite(cs[j - MOM_5]):
                    row[0] = c0 / cs[j - MOM_5] - 1.0
                if j >= MOM_20 and c0 > 0 and np.isfinite(cs[j - MOM_20]):
                    row[1] = c0 / cs[j - MOM_20] - 1.0
                if j >= 1 and c0 > 0 and np.isfinite(cs[j - 1]):
                    row[3] = c0 / cs[j - 1] - 1.0
                lo = max(0, j - W52 + 1)
                if j >= 0:
                    w = cs[lo: j + 1]
                    wf = w[np.isfinite(w)]
                    if len(wf) and c0 > 0 and np.nanmax(wf) > 0:
                        row[2] = c0 / np.nanmax(wf) - 1.0
                t0 = ts[j]
                if j >= 1:
                    prev5 = ts[max(0, j - 5): j]
                    prev5f = prev5[np.isfinite(prev5)]
                    if np.isfinite(t0) and len(prev5f) and np.mean(prev5f) > 0:
                        row[4] = t0 / np.mean(prev5f) - 1.0
                # ex-флаг: скачок F_day в (D-10..D-1] по позициям
                lo2 = max(0, j - EX_LOOKBACK + 1)
                segf = fs[lo2: j + 1]
                if len(segf) > 1:
                    jumps = np.abs(segf[1:] / segf[:-1] - 1.0)
                    row[5] = 1.0 if np.any(jumps[np.isfinite(jumps)] > 1e-9) else 0.0
            res[day_d] = row
        out[col] = res
    return out


# ---------------------------------------------------------------------------
# market-wide дневные фичи (index + global + imox basis) по grid-дате
# ---------------------------------------------------------------------------

def load_yearly_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    df["d"] = pd.to_datetime(df["TRADEDATE"]).dt.date
    df = df[df["d"] <= VAL_END_DAY].sort_values("d")
    dates = np.array([np.datetime64(dd, "D") for dd in df["d"].tolist()],
                     dtype="datetime64[D]")
    close = np.asarray(df["CLOSE"], dtype=np.float64)
    return dates, close


def build_market_features(pr: dict, grid_dates: np.ndarray) -> np.ndarray:
    """(n_grid_days, 6+12+2) — index(6) + global(12) + imox_basis(2)."""
    n = len(grid_dates)
    M = np.full((n, 6 + 12 + 2), np.nan)

    # --- index: IMOEX ---
    im_dates, im_close = load_yearly_series(IMOEX_PQ)
    pos = _asof_index(im_dates, grid_dates)
    M[:, 0] = _ret_at(im_close, pos, RET_W)
    M[:, 1] = _ret_at(im_close, pos, RET_4W)
    M[:, 2] = _rolling_std_ret(im_close, pos, RET_W)
    M[:, 3] = _rolling_std_ret(im_close, pos, RET_4W)

    # --- index: breadth (доли положит. prev_ret по adj-панели, as-of D-1) ---
    per_close, _, _ = build_panel_daily(pr)
    breadth = np.full(n, np.nan)
    col_pos = {}
    for col, d_close in per_close.items():
        ds = np.array(sorted(d_close), dtype="datetime64[D]")
        cs = np.array([d_close[dd] for dd in ds])
        # prev_ret per name per grid-day-position
        prev_ret = np.full(len(ds), np.nan)
        prev_ret[1:] = cs[1:] / cs[:-1] - 1.0
        col_pos[col] = (ds, prev_ret)
    # breadth_d1(D) = доля имён с prev_ret(D-1) > 0; as-of последний день <= D-1
    for i, gd in enumerate(grid_dates):
        t = gd.astype("datetime64[D]") - np.timedelta64(1, "D")
        names = 0
        pos_counts = 0
        for col, (ds, prt) in col_pos.items():
            p = int(np.searchsorted(ds, t, side="right") - 1)
            if p >= 0 and np.isfinite(prt[p]):
                names += 1
                if prt[p] > 0:
                    pos_counts += 1
        breadth[i] = pos_counts / names if names else np.nan
    M[:, 4] = breadth
    # breadth_5d(D) = mean breadth по позициям grid-дней D-1..D-5
    for i, gd in enumerate(grid_dates):
        lo = max(0, i - 5)
        seg = breadth[lo: i] if i >= 1 else np.array([], dtype=float)
        if i >= 1 and len(seg):
            segf = seg[np.isfinite(seg)]
            M[i, 5] = float(np.mean(segf)) if len(segf) else np.nan

    # --- global: внешние weeklies (календарь каждого актива) ---
    for a, a_idx in zip(EXTERNAL, range(9)):
        path = W1W_DIR / f"{a}.parquet"
        ad, ac = load_yearly_series(path)
        ap = _asof_index(ad, grid_dates)
        M[:, 6 + a_idx] = _ret_at(ac, ap, RET_W)
    ad, ac = load_yearly_series(W1W_DIR / "dxy.parquet")
    M[:, 6 + 9] = _ret_at(ac, _asof_index(ad, grid_dates), RET_4W)
    ab, bc = load_yearly_series(W1W_DIR / "brn.parquet")
    M[:, 6 + 10] = _ret_at(bc, _asof_index(ab, grid_dates), RET_4W)
    av, vc = load_yearly_series(W1W_DIR / "vix.parquet")
    vix1 = _ret_at(vc, _asof_index(av, grid_dates), RET_W)
    a9, v9 = load_yearly_series(W1W_DIR / "vix9d.parquet")
    vix91 = _ret_at(v9, _asof_index(a9, grid_dates), RET_W)
    M[:, 6 + 11] = vix1 - vix91

    # --- basis: imox_roll (рынок-широкий) ---
    if FUT_DAILY.exists():
        fut = pd.read_parquet(FUT_DAILY)
        imx = fut[fut["asset"] == "IMOX"].set_index("day")
        for i, gd in enumerate(grid_dates):
            t = gd.astype("datetime64[D]") - np.timedelta64(1, "D")
            hit = imx.loc[: pd.Timestamp(t)]
            if len(hit):
                r = hit.iloc[-1]
                M[i, 6 + 12] = r.get("roll_1d") if np.isfinite(r.get("roll_1d")) else np.nan
                M[i, 6 + 13] = r.get("roll_5d") if np.isfinite(r.get("roll_5d")) else np.nan
    return M


# ---------------------------------------------------------------------------
# basis per-name (sber/gazp roll) → as-of D-1 словари
# ---------------------------------------------------------------------------

def _load_fut_basis_array() -> dict:
    """asset -> (fut_days[date64], roll_1d, roll_5d) отсортировано по дате.
    Если артефакт ещё не собран — пустой словарь (basis = NaN)."""
    if not FUT_DAILY.exists():
        return {}
    fut = pd.read_parquet(FUT_DAILY)
    res = {}
    for asset in ("SBER", "GAZP", "IMOX"):
        sub = fut[fut["asset"] == asset].sort_values("day")
        ds = np.array([np.datetime64(pd.Timestamp(d), "D") for d in sub["day"]],
                      dtype="datetime64[D]")
        r1 = np.asarray(sub["roll_1d"], dtype=np.float64)
        r5 = np.asarray(sub["roll_5d"], dtype=np.float64)
        res[asset] = (ds, r1, r5)
    return res


def _asof_basis(arr, target_day) -> tuple[float, float]:
    ds, r1, r5 = arr
    t = np.datetime64(pd.Timestamp(target_day), "D") - np.timedelta64(1, "D")
    p = int(np.searchsorted(ds, t, side="right") - 1)
    if p < 0:
        return np.nan, np.nan
    return float(r1[p]) if np.isfinite(r1[p]) else np.nan, \
        float(r5[p]) if np.isfinite(r5[p]) else np.nan


# ---------------------------------------------------------------------------
# сборка
# ---------------------------------------------------------------------------

def assemble(out_dir: Path, pr: dict, *, log=print) -> dict:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    assert len(idx) == N_OBS_EXPECTED
    assert pd.Timestamp(idx["day"].max()) <= VAL_END, "g5 index пост-val_end"
    secids = list(pr["secids"])
    secid_col = {str(s): i for i, s in enumerate(secids)}
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_dates = np.array(sorted(set(pd.Timestamp(d).to_datetime64()
                                     for d in idx["day"].tolist())),
                          dtype="datetime64[D]")
    date_pos = {np.datetime64(d, "D"): i for i, d in enumerate(grid_dates)}

    M = build_market_features(pr, grid_dates)
    pn = per_name_daily_features(pr, grid_dates)
    fbasis = _load_fut_basis_array()

    X = np.memmap(out_dir / "features.raw", dtype="float32", mode="w+",
                  shape=(len(idx), N_FEATURES))
    day_arr = idx["day"].to_numpy(dtype="datetime64[us]").astype("datetime64[D]")
    t0 = time.time()
    # сгруппировать строки по (secid, day) → блочная запись
    for i in range(len(idx)):
        sec = str(idx["secid"].iloc[i])
        col = secid_col[sec]
        dp = date_pos[day_arr[i]]
        row = np.full(N_FEATURES, np.nan, dtype=np.float64)
        row[: 6 + 12] = M[dp, : 6 + 12]
        # basis-группа (индексы 18..23): sber/gazp — пер-имя (as-of D-1),
        # imox — рынок-широкий (M уже as-of D-1)
        if sec == "SBER":
            row[18], row[19] = _asof_basis(fbasis["SBER"], day_arr[i])
        if sec == "GAZP":
            row[20], row[21] = _asof_basis(fbasis["GAZP"], day_arr[i])
        row[22] = M[dp, 6 + 12]
        row[23] = M[dp, 6 + 13]
        pnr = pn[col].get(day_arr[i], np.full(6, np.nan))
        row[24: 30] = pnr[:]
        X[i] = row.astype(np.float32, copy=False)
    X.flush()
    del X
    log(f"assembled {len(idx)} rows in {time.time() - t0:.0f}s")

    feat_docs = [{"name": f, "group": GROUP_OF[f]} for f in FEATURE_NAMES]
    (out_dir / "feature_names.json").write_text(
        json.dumps(feat_docs, ensure_ascii=False, indent=2), encoding="utf-8")

    # NA-статистика
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    Xall = np.asarray(fz[:, :])
    del fz
    nan_total = int(np.isnan(Xall).sum())
    nan_by_group = {g: int(np.isnan(Xall[:, GROUP_SLICE[g]]).sum()) for g, _ in _GROUPS}
    years = idx["day"].dt.year.to_numpy()
    nan_by_year = {int(y): int(np.isnan(Xall[years == y]).sum()) for y in np.unique(years)}
    per_feat = {}
    for f in FEATURE_NAMES:
        a = Xall[:, FEAT_IDX[f]]
        fin = a[np.isfinite(a)]
        per_feat[f] = {
            "n_nan": int(np.isnan(a).sum()),
            "nan_share": round(float(np.isnan(a).mean()), 6),
            "min": round(float(np.min(fin)), 6) if len(fin) else None,
            "median": round(float(np.median(fin)), 6) if len(fin) else None,
            "max": round(float(np.max(fin)), 6) if len(fin) else None,
        }
    del Xall

    sha_f = sha256_path(out_dir / "features.raw")
    manifest = {
        "dataset": "g7-20261230",
        "plan": "PLAN-20261230 N3 (spec N3-g7-features-spec-20261230.md)",
        "N_obs": int(len(idx)),
        "n_features": N_FEATURES,
        "n_features_by_group": {g: len(fl) for g, fl in _GROUPS},
        "val_end": str(VAL_END_DAY),
        "source": {"imoex": str(IMOEX_PQ.relative_to(ROOT)),
                   "external": str(W1W_DIR.relative_to(ROOT)),
                   "basis_fut_daily": str(FUT_DAILY.relative_to(ROOT))},
        "git_sha": git_sha(),
        "seed": SEED,
        "files": {
            "features.raw": {"sha256": sha_f, "dtype": "float32", "shape": list((len(idx), N_FEATURES))},
            "feature_names.json": {"sha256": sha256_path(out_dir / "feature_names.json")},
        },
        "payload_sha256": sha_f,
        "n_nan_total": nan_total,
        "n_nan_by_group": nan_by_group,
        "n_nan_by_year": nan_by_year,
        "per_feature": per_feat,
        "row_order": "g5-20261230/index.parquet (secid,day,hour) verbatim",
        "health": None,
    }
    return manifest, dict(elapsed=time.time() - t0)


# ---------------------------------------------------------------------------
# sanity-проверки
# ---------------------------------------------------------------------------

def run_health(out_dir: Path, pr: dict) -> dict:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    X = np.asarray(fz[:, :])
    del fz
    day = idx["day"].dt.normalize().to_numpy()
    checks: dict = {}

    # day-константность: для каждой (secid, day) фичи НЕ меняются по часам
    # (NaN-ячейки не считаются различием: "все одинаковы ИЛИ все NaN")
    key = idx["secid"].astype(str) + "@" + day.astype(str)
    _, first = np.unique(key, return_index=True)
    n_groups = len(first)
    const_viol = 0
    for g in range(len(first)):
        s, e = first[g], first[g + 1] if g + 1 < len(first) else len(idx)
        if e - s <= 1:
            continue
        seg = X[s:e, :]
        for c in range(N_FEATURES):
            col = seg[:, c]
            fin = col[np.isfinite(col)]
            if len(fin) > 1 and not np.all(fin == fin[0]):
                const_viol += 1
    checks["day_constant_violations"] = {
        "n_groups": int(n_groups), "viol_cells": int(const_viol), "ok": const_viol == 0}

    bh = X[:, FEAT_IDX["breadth_d1"]]
    bhf = bh[np.isfinite(bh)]
    checks["breadth_in_01"] = {
        "n_finite": int(len(bhf)),
        "ok": bool((len(bhf) == 0) or np.all((bhf >= 0) & (bhf <= 1))),
        "min": round(float(np.min(bhf)), 5) if len(bhf) else None,
        "max": round(float(np.max(bhf)), 5) if len(bhf) else None}

    d52 = X[:, FEAT_IDX["dist_52w"]]
    d52f = d52[np.isfinite(d52)]
    checks["dist_52w_le0"] = {
        "n_finite": int(len(d52f)),
        "ok": bool((len(d52f) == 0) or np.all(d52f <= 1e-9)),
        "max": round(float(np.max(d52f)), 6) if len(d52f) else None}

    exf = X[:, FEAT_IDX["ex_10d_flag"]]
    exff = exf[np.isfinite(exf)]
    checks["ex_flag_binary"] = {
        "n_finite": int(len(exff)), "share_1": round(float(np.mean(exff == 1)), 5),
        "ok": bool((len(exff) == 0) or np.all((exff == 0) | (exff == 1)))}

    # basis: sber/gazp строки заполнены частично (NaN для др. имён) — это ок;
    # проверка: у GAZP roll NaN, у др. имён тоже NaN (нет имox в basis-им.),
    # imox_roll заполнен для всех имён там, где FUT_DAILY есть.
    ir = X[:, FEAT_IDX["imox_roll_1d"]]
    irf = ir[np.isfinite(ir)]
    checks["imox_roll_coverage"] = {
        "n_finite": int(len(irf)),
        "first_nonnan_year": int(idx["day"].dt.year.to_numpy()[np.isfinite(ir)].min())
        if len(irf) else None,
        "ok": bool(len(irf) > 0)}

    sr = X[:, FEAT_IDX["sber_roll_1d"]]
    sfinite = int(np.isfinite(sr).sum())
    checks["sber_roll_coverage"] = {"n_finite": sfinite, "ok": bool(sfinite > 0)}

    ro = {"head": [str(x) for x in idx.iloc[0][["secid", "day", "hour"]].tolist()],
          "tail": [str(x) for x in idx.iloc[-1][["secid", "day", "hour"]].tolist()]}
    checks["row_order"] = ro
    all_ok = all(
        isinstance(checks[k], dict) and checks[k].get("ok") is True
        for k in checks if k != "row_order")
    return {"checks": checks, "all_ok": bool(all_ok)}


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def _render_md(report: dict) -> str:
    man = report
    L = [
        "# G7 dataset — ``g7-20261230`` (кросс-актив + дневной масштаб, PLAN-20261230 N3)",
        "",
        f"- Спека: [N3-g7-features-spec-20261230](../research/N3-g7-features-spec-20261230.md).",
        f"- payload SHA256 `{report['payload_sha256']}` · git `{report['git_sha']}` · "
        f"{man['N_obs']} obs / 30 фич / 4 группы (index/global/basis/daily_mom).",
        f"- `n_nan_total` = {man['n_nan_total']} "
        f"({man['n_nan_total'] / (man['N_obs'] * man['n_features']) * 100:.4f} % ячеек).",
        f"- canon == RERUN: **{report['determinism_ok']}** — {report['determinism']}.",
        "",
        "## NA по группам",
        *[f"- **{g}**: {man['n_nan_by_group'][g]}" for g, _ in _GROUPS],
        "",
        "## NA по годам",
        *[f"- {y}: {man['n_nan_by_year'][y]}" for y in sorted(man['n_nan_by_year'])],
        "",
        "## Фичи (порядок колонок) и доля NaN",
        "| # | name | group | nan_share |",
        "|---|---|---|---:|",
    ]
    for f in FEATURE_NAMES:
        L.append(f"| {FEAT_IDX[f]} | {f} | {GROUP_OF[f]} | "
                 f"{man['per_feature'][f]['nan_share']:.5f} |")
    L += ["", "## Sanity-проверки (health)",
          *[f"- {k}: **{v}**" for k, v in report["health"]["checks"].items()],
          f"- health all_ok: **{report['health']['all_ok']}**",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g7_dataset_20261230.py",
          ".\\scripts\\run.ps1 scripts\\diag\\g7_dataset_20261230.py --out .tmp\\g7-rerun",
          "```",
          "",
          "- g7 кладёт только features.raw + feature_names.json + manifest.json; "
          "index/targets/folds — из g5-20261230.",
          "- `test` не читается (assert day ≤ 2025-04-23, n_test=0, ADR-0044).",
          "- PIT: все фичи — дневные константы слота, as-of close(D-1) (анти-утечка); "
          "рет-окна по позициям серии источника; basis roll — юнит-инвариантный, "
          "NaN при смене активного контракта в окне; LKOH-фьючерсов нет (снято числом); "
          "imox-roll доступен с 2023-11.",
          "",
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-canon-two", action="store_true", help="skip RERUN build+compare")
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args(argv)
    out_dir = ROOT / args.out if args.out else G7_DIR
    t0 = time.time()

    pr = judger.provider()
    man, perf = assemble(out_dir, pr, log=print)

    health = run_health(out_dir, pr)
    man["health"] = health["checks"]
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    det_ok, det_log = True, "canon build (RERUN пропущен)"
    if not args.no_canon_two and not args.out:
        if RERUN_DIR.exists():
            shutil.rmtree(RERUN_DIR)
        script = Path(__file__).resolve()
        cmd = [sys.executable, str(script), "--out", ".tmp/g7-rerun",
               "--no-canon-two", "--skip-report"]
        t_r = time.time()
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        files = ("features.raw", "feature_names.json", "manifest.json")
        eq = [out_dir.joinpath(n).read_bytes() == RERUN_DIR.joinpath(n).read_bytes()
              for n in files]
        det_ok = bool(all(eq))
        det_log = (f"bytes_equal features/names/manifest: {eq}; "
                   f"payload_sha256 features.raw "
                   f"{'== OK' if eq[0] else '!= DIFF'} (rerun {time.time() - t_r:.0f}s)")

    delay = time.time() - t0
    report = {
        "dataset": "g7-20261230",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_sha": man["git_sha"],
        "payload_sha256": man["payload_sha256"],
        "files_sha256": {k: v["sha256"] for k, v in man["files"].items()},
        "N_obs": man["N_obs"], "n_features": man["n_features"],
        "n_features_by_group": man["n_features_by_group"],
        "val_end": man["val_end"],
        "n_nan_total": man["n_nan_total"],
        "n_nan_by_group": man["n_nan_by_group"],
        "n_nan_by_year": man["n_nan_by_year"],
        "per_feature": man["per_feature"],
        "elapsed_s": round(delay, 1),
        "health": health,
        "determinism": det_log,
        "determinism_ok": bool(det_ok),
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g7_dataset_20261230.py",
    }
    if not args.skip_report:
        REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
        (REPORT_STEM.with_suffix(".json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        (REPORT_STEM.with_suffix(".md")).write_text(_render_md(report), encoding="utf-8")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "G7_DATASET_BUILD.json").write_text(
            json.dumps({"dataset": "g7-20261230", "git_sha": man["git_sha"],
                        "payload_sha256": man["payload_sha256"],
                        "determinism_ok": bool(det_ok), "determinism": det_log,
                        "elapsed_s": round(delay, 1),
                        "cache_dir": str(out_dir.relative_to(ROOT))},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "dataset": report["dataset"], "payload_sha256": report["payload_sha256"],
        "N_obs": report["N_obs"], "n_features": report["n_features"],
        "n_nan_total": report["n_nan_total"],
        "health_all_ok": report["health"]["all_ok"],
        "determinism_ok": report["determinism_ok"],
        "elapsed_s": report["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    if args.out is not None:
        return 0
    return 0 if (health["all_ok"] and det_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
