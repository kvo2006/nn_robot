"""G6 dataset (PLAN-20261230 N2, spec ``N2-g6-features-spec-20261230.md``) —
1m-микроструктурные фичи для шага N2 «SIGNAL-RESET».

Собирает ТОЛЬКО ``features.raw`` + ``feature_names.json`` + ``manifest.json`` на
той же валидной сетке, что ``g5-20261230`` (``index.parquet`` оттуда — 1 197 705
строк, сортировка (secid, day, hour)). index/targets/folds НЕ дублируются.

* Источник 1m: ``data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet``
  (begin UTC us; open/high/low/close/volume/value). MSK = UTC+3; day = стен-часовой
  MSK день, hour = MSK час начала слота; слот (day,hour) = бары begin_MSK ∈
  [hour:00, hour+1:00) того же стен-дня.
* Adjusted: ``p_adj = p_raw × F_day(secid, day)`` — поддневной фактор back-adjustment
  v2.1 из ``g5_judge_20261230.provider()["F"]`` ((20087×153), константа в пределах дня).
* PIT: фичи слота считаются строго из баров ≤ закрытия слота (+ dtd от 10:00);
  профиль объёма/интенсивность prev-day — известны к началу дня.
* **VWAP в базисе close (отступление от буквы спеки):** ``vwap = Σ(close×vol)/Σvol``,
  не ``Σvalue/Σvolume`` — колонка ``value`` в raw-1m в raw-периодном базисе, а ``close`` —
  back-adjusted (сплиты); для имён со сплитами (VTBR ×5000, PLZL ×10, GMKN ×100)
  ``Σvalue/Σvolume ≠ цене``, поэтому VWAP считается по взвешенной цене (совпадает с true
  VWAP, базис-консистентно с close). `inten` остаётся value-based (деньги в руб./мин).
* MIN_ROWS = 40 (канонический порог пробника покрытия от 2026-12-30; слот с
  n_1m < 40 → все фичи NaN). ``day ≤ 2025-04-23`` (assert), n_test=0.
* CPU-only, без RNG; итог — canon == RERUN побайтово (payload_sha256 features.raw).

Запуск (build canon + RERUN-сравнение; второй прогон — отдельно):
    .\\scripts\\run.ps1 scripts\\diag\\g6_dataset_20261230.py
    .\\scripts\\run.ps1 scripts\\diag\\g6_dataset_20261230.py --out .tmp\\g6-rerun

Никакого git-commit/kwargs; только артефакт + отчёт.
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
# константы (канон; пробник покрытия 2026-12-30)
# ---------------------------------------------------------------------------
SOURCE = "RUN-20261207-224128-ca68936"
CANDLES = ROOT / "data" / "raw" / "moex_shares" / SOURCE / "candles"
G5_DIR = ROOT / "data" / "processed" / "datasets" / "g5-20261230"
G6_DIR = ROOT / "data" / "processed" / "datasets" / "g6-20261230"
RERUN_DIR = ROOT / ".tmp" / "g6-rerun"
HG_CACHE = ROOT / ".tmp" / "hg_hourly_300.parquet"
REPORT_STEM = ROOT / "reports" / "g6-dataset-20261230"
LOG_DIR = ROOT / "logs" / "g6"

VAL_END = pd.Timestamp("2025-04-23 23:59:59")
VAL_END_DAY = pd.Timestamp("2025-04-23").date()
M3 = pd.Timedelta(hours=3)
SEED = 20261230
MIN_ROWS = 40            # порог минут-на-слот (пробник: n>=40 = 1.0000, медиана 58)
N_OBS_EXPECTED = 1_197_705
N_FEATURES = 36
SOL = 10 * 60            # сессия открывается 10:00 MSK (минута дня)
SESSION_MIN = 480        # базовая сессия 8ч

MIN_Z_DAYS = 5           # inten_z: минимум дней в истории часа
Z_HIST_DAYS = 20         # inten_z: ≤20 прошлых дней
VOLPROF_BINS = 40        # бинки профиля объёма (≤40)
VAH_TARGET = 0.70        # value area 70 % от POC наружу
VOLNEAR_TOL = 0.015      # volnear_pd: ±1.5 % от close_h

# --- 36 фич / 9 групп (порядок = порядок колонок features.raw) --------------
_MICRO_RET = ["ret_1h_h", "ret_5m_lh", "ret_15m_lh", "ret_30m_h"]
_RV = ["rv_1m_h", "rv_5m_h", "rv_15m_d", "rv_1m_d", "rv_ratio"]
_DIST = ["skew_1m_h", "kurt_1m_h", "jump_1m_h", "n0ret_min_h", "n0vol_min_h",
         "maxret_1m_h", "minret_1m_h"]
_EXCURSION = ["mfe_h", "mae_h", "range_pos_h", "hl_ratio_h"]
_VWAP = ["vwap_dev_h", "vwap_dev_d", "vwap_path_d"]
_VOLPROF = ["poc_dist_pd", "vah_pos_pd", "volnear_pd", "ret_pd"]
_AUCTION = ["auc_first15_ret", "auc_share_d", "sess_phase"]
_FLOW = ["bvc_h", "ofi_h", "bvc_d"]
_INTENSITY = ["inten_h", "inten_z", "inten_ratio"]

FEATURE_NAMES: list[str] = (
    list(_MICRO_RET) + list(_RV) + list(_DIST) + list(_EXCURSION) +
    list(_VWAP) + list(_VOLPROF) + list(_AUCTION) + list(_FLOW) +
    list(_INTENSITY))
_GROUPS = [
    ("micro_ret", _MICRO_RET), ("rv", _RV), ("dist", _DIST),
    ("excursion", _EXCURSION), ("vwap", _VWAP), ("volprof", _VOLPROF),
    ("auction", _AUCTION), ("flow", _FLOW), ("intensity", _INTENSITY),
]
GROUP_OF = {f: g for g, L in _GROUPS for f in L}
assert len(FEATURE_NAMES) == N_FEATURES == 36
assert len(set(FEATURE_NAMES)) == 36
assert sorted(GROUP_OF) == sorted(FEATURE_NAMES)
assert sum(len(g) for _, g in _GROUPS) == 36

FEAT_IDX = {f: i for i, f in enumerate(FEATURE_NAMES)}
GROUP_SLICE = {g: [FEAT_IDX[f] for f in fl] for g, fl in _GROUPS}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _skew(x: np.ndarray) -> float:
    """Adjusted Fisher–Pearson G1 (как pandas Series.skew bias=False). NaN при n<3."""
    n = len(x)
    if n < 3:
        return float("nan")
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if not (s > 0):
        return float("nan")
    z = (x - m) / s
    return float(np.sum(z ** 3) * n / ((n - 1) * (n - 2)))


def _kurt(x: np.ndarray) -> float:
    """Adjusted Fisher–Pearson G2 (как pandas Series.kurt bias=False). NaN при n<4."""
    n = len(x)
    if n < 4:
        return float("nan")
    m = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    if not (s > 0):
        return float("nan")
    z = (x - m) / s
    g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * float(np.sum(z ** 4)) \
        - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return float(g2)


def _lookback_close(t: np.ndarray, c: np.ndarray, k_min: int) -> float:
    """close k минут назад от последнего бара (внутри часа): latest bar with
    begin <= last_begin - kmin; NaN если раньше первого бара часа."""
    target = t[-1] - np.timedelta64(k_min, "m")
    i = int(np.searchsorted(t, target, side="right") - 1)
    if i < 0:
        return float("nan")
    return float(c[i])


# ---------------------------------------------------------------------------
# F_day: поддневной фактор (из provider()["F"], константа в пределах дня)
# ---------------------------------------------------------------------------

def build_F_day(pr: dict) -> tuple[np.ndarray, dict]:
    F = np.asarray(pr["F"], dtype=np.float64)            # (n_slots, 153)
    panel = pr["panel"]
    day_idx = np.asarray(panel.day_idx, dtype=np.int64)
    slot_day = np.array([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
                        dtype="datetime64[D]")
    first_of_rank: dict[int, int] = {}
    for s in range(len(day_idx)):
        r = int(day_idx[s])
        if r not in first_of_rank:
            first_of_rank[r] = s
    ranks = sorted(first_of_rank)
    F_rank = np.stack([F[first_of_rank[r], :] for r in ranks])        # (n_rank, 153)
    rank_date = np.array([slot_day[first_of_rank[r]] for r in ranks], dtype="datetime64[D]")
    date_to_rank = {np.datetime64(dd, "D"): int(i) for i, dd in enumerate(rank_date)}
    return F_rank, date_to_rank


def _F_per_bar(day_s: pd.Series, F_rank: np.ndarray, col: int,
               date_to_rank: dict) -> np.ndarray:
    """F[bar] по датам (NaN для дней вне панели)."""
    rank_s = pd.Series(list(date_to_rank.values()),
                       index=pd.DatetimeIndex(list(date_to_rank.keys())))
    rk = rank_s.reindex(pd.DatetimeIndex(day_s)).to_numpy(float)
    return np.where(np.isfinite(rk), F_rank[rk.astype(np.int64), col], np.nan)


# ---------------------------------------------------------------------------
# профиль объёма одного дня (POC/VAH/VAL + бин-объёмы) — PIT к концу дня
# ---------------------------------------------------------------------------

def day_vol_profile(hi, lo, close, vol) -> dict:
    vol = np.asarray(vol, dtype=np.float64)
    if not (np.isfinite(hi) and np.isfinite(lo) and hi > lo
            and len(vol) > 0 and np.nansum(vol) > 0):
        return dict(ok=False, POC=np.nan, VAH=np.nan, VAL=np.nan,
                    hi=float(hi), lo=float(lo), totvol=float(np.nansum(vol)) if len(vol) else np.nan,
                    edges=None, binvol=None, centers=None)
    nb = VOLPROF_BINS
    edges = np.linspace(float(lo), float(hi), nb + 1)
    raw_bin = np.clip(((close - lo) / (hi - lo) * nb).astype(np.int64), 0, nb - 1)
    binvol = np.bincount(raw_bin, weights=np.where(np.isfinite(vol), vol, 0.0),
                         minlength=nb).astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2.0
    tot = float(binvol.sum())
    if tot <= 0:
        return dict(ok=False, POC=np.nan, VAH=np.nan, VAL=np.nan,
                    hi=float(hi), lo=float(lo), totvol=float("nan"),
                    edges=None, binvol=None, centers=None)
    poc_i = int(np.argmax(binvol))
    sel = np.zeros(nb, dtype=bool)
    sel[poc_i] = True
    acc = float(binvol[poc_i])
    left, right = poc_i - 1, poc_i + 1
    while acc < VAH_TARGET * tot and (left >= 0 or right < nb):
        g_l = float(binvol[left]) if left >= 0 else -1.0
        g_r = float(binvol[right]) if right < nb else -1.0
        if g_l >= g_r and left >= 0:
            sel[left] = True
            acc += g_l
            left -= 1
        elif right < nb:
            sel[right] = True
            acc += g_r
            right += 1
        else:
            break
    ids = np.flatnonzero(sel)
    return dict(ok=True, POC=float(centers[poc_i]), VAH=float(edges[ids.max() + 1]),
                VAL=float(edges[ids.min()]), hi=float(hi), lo=float(lo), totvol=tot,
                edges=edges, binvol=binvol, centers=centers)


def volnear_share(prof: dict, close_h: float) -> float:
    if not prof["ok"] or prof["binvol"] is None or not np.isfinite(close_h):
        return float("nan")
    inband = np.abs(prof["centers"] - close_h) <= VOLNEAR_TOL * abs(close_h)
    return float(np.sum(prof["binvol"][inband])) / max(prof["totvol"], 1e-30)


# ---------------------------------------------------------------------------
# чтение 1m одного имени (MSK-стены, cut ≤ val_end, сортировка)
# ---------------------------------------------------------------------------

def read_1m(secid: str) -> pd.DataFrame | None:
    """DataFrame с колонками o/h/l/c/v/val (raw), day (datetime64[us] стена-день),
    hour (int), minute (int, minute-of-day), t (datetime64[us] naive MSK)."""
    path = CANDLES / secid / "1m.parquet"
    if not path.exists():
        return None
    d = pd.read_parquet(path)
    t = pd.to_datetime(d["begin"])
    local = (t + M3).dt.tz_localize(None)                # MSK wall clock
    day = local.dt.normalize()
    keep = day <= pd.Timestamp(VAL_END)
    if not bool(keep.any()):
        return None
    d = d.loc[keep.to_numpy()].copy()
    order = np.argsort(local.loc[keep].to_numpy(), kind="stable")
    d = d.iloc[order].reset_index(drop=True)
    ls = local.loc[keep]
    ls = ls.iloc[order]
    d["day"] = ls.dt.normalize().to_numpy(dtype="datetime64[us]")
    d["hour"] = ls.dt.hour.to_numpy(dtype=np.int64)
    d["minute"] = (ls.dt.hour * 60 + ls.dt.minute).to_numpy(dtype=np.int64)
    d["t"] = ls.to_numpy(dtype="datetime64[us]")
    d.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c",
                      "volume": "v", "value": "val"}, inplace=True)
    return d


# ---------------------------------------------------------------------------
# вычисление фич одного имени -> (day,hour)-сортированные 36 фич + n_min
# ---------------------------------------------------------------------------

def compute_name(secid: str, col: int, F_rank: np.ndarray,
                 date_to_rank: dict) -> dict:
    """Слоты (day,hour) → X (k,36) float64 + n_min. k = все слоты дня с n>=MIN_ROWS
    (плюс слоты с n<MIN_ROWS как NaN-строки, если такие встретились)."""
    d = read_1m(secid)
    if d is None or len(d) == 0:
        return dict(day=np.array([], dtype="datetime64[us]"),
                    hour=np.array([], dtype=np.int64),
                    X=np.empty((0, 36)), n_min=np.array([], dtype=np.int64),
                    n_under_min=0)
    day_s = pd.to_datetime(d["day"])
    Fbar = _F_per_bar(day_s, F_rank, col, date_to_rank)
    o = np.asarray(d["o"], dtype=np.float64)
    h = np.asarray(d["h"], dtype=np.float64)
    l = np.asarray(d["l"], dtype=np.float64)
    c = np.asarray(d["c"], dtype=np.float64)
    v = np.asarray(d["v"], dtype=np.float64)
    val = np.asarray(d["val"], dtype=np.float64)
    oa, ha, la, ca = o * Fbar, h * Fbar, l * Fbar, c * Fbar
    va = val * Fbar
    minute_of_day = d["minute"].to_numpy()
    minute = minute_of_day % 60                          # минута внутри часа
    t_np = d["t"].to_numpy(dtype="datetime64[us]")
    hour = d["hour"].to_numpy(dtype=np.int64)
    dcode, duniq = pd.factorize(day_s)                   # коды в хрон. порядке

    # --- внутридневные ряды ---------------------------------------------------
    prev_ca = pd.Series(ca).groupby(dcode).shift(1).to_numpy()
    r1 = np.where(np.isfinite(prev_ca) & (prev_ca > 0), ca / prev_ca - 1.0, np.nan)
    down = np.where(np.isfinite(prev_ca), ca < prev_ca, False)
    vdown = np.where(down, v, 0.0)

    main = minute_of_day >= SOL                          # dtd-окно от 10:00
    r1sq = np.where(main & np.isfinite(r1) & np.isfinite(ca), r1 * r1, 0.0)
    c1 = pd.Series(r1sq).groupby(dcode).cumsum().to_numpy()
    cvol = pd.Series(np.where(main, v, 0.0)).groupby(dcode).cumsum().to_numpy()
    # VWAP в базисе close: Σ(close×volume)/Σvolume (value-колонка в raw-базисе,
    # close — split-adjusted ⇒ Σvalue/Σvolume ≠ цене для имён со сплитами; ADR-0071)
    cpv = pd.Series(np.where(main, ca * v, 0.0)).groupby(dcode).cumsum().to_numpy()
    vafin = np.where(main & np.isfinite(va), va, 0.0)
    cval = pd.Series(vafin).groupby(dcode).cumsum().to_numpy()
    cvd = pd.Series(vdown * main).groupby(dcode).cumsum().to_numpy()

    # 15m-block closes (day-to-date), r15 только по main-блокам (>=10:00)
    b15 = minute_of_day // 15
    blk = pd.DataFrame({"d": dcode, "b": b15, "ca": ca})
    bc = blk.groupby(["d", "b"], sort=False)["ca"].last().reset_index()
    bc["prev"] = bc.groupby("d")["ca"].shift(1)
    bc["r15"] = np.where(np.isfinite(bc["prev"]) & (bc["prev"] > 0),
                         bc["ca"] / bc["prev"] - 1.0, np.nan)
    merge = blk.merge(bc[["d", "b", "r15"]], on=["d", "b"], how="left")
    r15_bar = merge["r15"].to_numpy()
    r15sq = np.where(np.isfinite(r15_bar) & (b15 * 15 >= SOL), r15_bar * r15_bar, 0.0)
    c15 = pd.Series(r15sq).groupby(dcode).cumsum().to_numpy()

    # --- день-константы (цикл по дням имени) ----------------------------------
    n_days = int(len(duniq))
    open_d = np.full(n_days, np.nan)
    auc_close15 = np.full(n_days, np.nan)                # close(10:15)
    auc_numv = np.zeros(n_days)
    last_close = np.full(n_days, np.nan)
    inten_d = np.full(n_days, np.nan)
    prof = [None] * n_days
    for di in range(n_days):
        msk = np.flatnonzero(dcode == di)
        mm = minute_of_day[msk] >= SOL
        idx = msk
        if mm.any():
            fi = int(np.flatnonzero(mm)[0])
            open_d[di] = float(oa[idx[fi]])
            m15 = (minute_of_day[msk] >= SOL) & (minute_of_day[msk] <= SOL + 15)
            if m15.any():
                li = int(np.flatnonzero(m15)[-1])
                auc_close15[di] = float(ca[idx[li]])
                auc_numv[di] = float(v[idx][m15].sum())
        else:
            auc_numv[di] = 0.0
        hh = np.asarray(h[msk], dtype=np.float64)
        ll = np.asarray(l[msk], dtype=np.float64)
        prof[di] = day_vol_profile(float(np.nanmax(hh)), float(np.nanmin(ll)),
                                   ca[msk], v[msk])
        last_close[di] = float(ca[idx[-1]]) if idx.size else np.nan
        mm_vol = idx[mm]
        if mm_vol.size:
            vals_ = np.asarray(va[mm_vol], dtype=np.float64)
            s = float(np.nansum(vals_))
            inten_d[di] = s / float(len(mm_vol)) if np.isfinite(s) else np.nan

    # prev-day: профиль/inten/посл. close; ret_pd = last(di-1)/last(di-2)-1
    prev_prof = {di: (prof[di - 1] if di >= 1 else None) for di in range(n_days)}
    prev_inten = np.roll(inten_d, 1)                     # inten[d-1] (day0 = NaN-ish)
    prev_inten[0] = np.nan
    prev_last = np.roll(last_close, 1)
    prev_last[0] = np.nan
    ret_pd = np.full(n_days, np.nan)
    for di in range(2, n_days):
        if np.isfinite(prev_last[di]) and np.isfinite(last_close[di - 2]) \
                and last_close[di - 2] > 0:
            ret_pd[di] = prev_last[di] / last_close[di - 2] - 1.0

    inten_hist: dict[int, list[float]] = {}              # hour -> [inten] prev days

    # --- per-slot -------------------------------------------------------------
    slots_day: list[np.datetime64] = []
    slots_hour: list[int] = []
    X_rows: list[np.ndarray] = []
    n_min: list[int] = []
    n_under = 0
    for di in range(n_days):
        msk = np.flatnonzero(dcode == di)
        uh = np.unique(hour[msk])                        # часы дня (сортир.)
        # слот: (g0..g1] индексы баров часа
        bnds = []
        for hh in uh:
            sl = msk[hour[msk] == hh]
            bnds.append((int(hh), int(sl[0]), int(sl[-1])))
        for (hh, g0, g1) in bnds:
            n = int(g1 - g0 + 1)
            n_min.append(n)
            if n < MIN_ROWS:
                n_under += 1
                X_rows.append(np.full(36, np.nan))
                slots_day.append(duniq[di].to_datetime64())
                slots_hour.append(int(hh))
                continue
            is_main = bool(minute_of_day[g1] >= SOL)     # слот в/после 10:00
            t = t_np[g0:g1 + 1]
            og = oa[g0:g1 + 1]
            hg = ha[g0:g1 + 1]
            lg = la[g0:g1 + 1]
            cg = ca[g0:g1 + 1]
            vg = v[g0:g1 + 1]
            vag = va[g0:g1 + 1]
            r1g = r1[g0:g1 + 1]
            c1g = c1[g0:g1 + 1]
            c15g = c15[g0:g1 + 1]
            cvolg = cvol[g0:g1 + 1]
            cpg = cpv[g0:g1 + 1]
            cvalg = cval[g0:g1 + 1]
            cvdg = cvd[g0:g1 + 1]

            open_h = float(og[0])
            close_h = float(cg[-1])
            high_h = float(np.max(hg))
            low_h = float(np.min(lg))
            vol_h = float(np.sum(vg))
            val_h = float(np.sum(vag))
            rng = high_h - low_h

            # rv_1m_d_prev: c1[последний бар предыдущего часа дня]
            if bnds[0][0] == hh:
                rv_d_prev_sq = np.nan
            else:
                for (hp, _, hp1) in reversed(bnds):
                    if hp < hh:
                        rv_d_prev_sq = c1[hp1] if minute_of_day[hp1] >= SOL else np.nan
                        break
                else:
                    rv_d_prev_sq = np.nan
            rv_d_prev = float(np.sqrt(rv_d_prev_sq)) if np.isfinite(rv_d_prev_sq) else np.nan

            row = np.full(36, np.nan)
            # -- micro_ret --
            if open_h > 0:
                row[FEAT_IDX["ret_1h_h"]] = close_h / open_h - 1.0
                row[FEAT_IDX["mfe_h"]] = high_h / open_h - 1.0
                row[FEAT_IDX["mae_h"]] = low_h / open_h - 1.0
                row[FEAT_IDX["hl_ratio_h"]] = rng / open_h
            ck = _lookback_close(t, cg, 5)
            if np.isfinite(ck):
                row[FEAT_IDX["ret_5m_lh"]] = close_h / ck - 1.0
            ck = _lookback_close(t, cg, 15)
            if np.isfinite(ck):
                row[FEAT_IDX["ret_15m_lh"]] = close_h / ck - 1.0
            ck = _lookback_close(t, cg, 30)
            if np.isfinite(ck):
                row[FEAT_IDX["ret_30m_h"]] = close_h / ck - 1.0
            # -- rv --
            r1v = r1g[np.isfinite(r1g)]
            if len(r1v) >= 1:
                row[FEAT_IDX["rv_1m_h"]] = float(np.sqrt(np.sum(r1v * r1v)))
            m5 = minute[g0:g1 + 1] // 5
            bc5 = pd.DataFrame({"b": m5, "ca": cg}).groupby("b", sort=True)["ca"].last()
            ca5 = bc5.to_numpy()
            r5 = ca5[1:] / ca5[:-1] - 1.0
            if len(r5) >= 1:
                row[FEAT_IDX["rv_5m_h"]] = float(np.sqrt(np.sum(r5 * r5)))
            if is_main and np.isfinite(c15g[-1]):
                row[FEAT_IDX["rv_15m_d"]] = float(np.sqrt(c15g[-1]))
            if is_main and np.isfinite(c1g[-1]):
                row[FEAT_IDX["rv_1m_d"]] = float(np.sqrt(c1g[-1]))
            if np.isfinite(row[FEAT_IDX["rv_1m_h"]]) and np.isfinite(rv_d_prev) \
                    and rv_d_prev > 0:
                row[FEAT_IDX["rv_ratio"]] = row[FEAT_IDX["rv_1m_h"]] / rv_d_prev
            # -- dist --
            if len(r1v) >= 2:
                row[FEAT_IDX["skew_1m_h"]] = _skew(r1v)
            if len(r1v) >= 4:
                row[FEAT_IDX["kurt_1m_h"]] = _kurt(r1v)
            if len(r1v) >= 2:
                med = float(np.median(r1v))
                mad = float(np.median(np.abs(r1v - med)))
                row[FEAT_IDX["jump_1m_h"]] = float(np.max(np.abs(r1v - med))) / (1e-9 + mad)
            if len(r1v) >= 1:
                row[FEAT_IDX["n0ret_min_h"]] = float(np.mean(np.abs(r1v) == 0.0))
                row[FEAT_IDX["maxret_1m_h"]] = float(np.max(r1v))
                row[FEAT_IDX["minret_1m_h"]] = float(np.min(r1v))
            row[FEAT_IDX["n0vol_min_h"]] = float(np.sum(vg == 0)) / n
            # -- excursion -- range_pos
            row[FEAT_IDX["range_pos_h"]] = (close_h - low_h) / max(1e-9, rng)
            # -- vwap -- (VWAP в базисе close: Σ(close×volume)/Σvolume, см. cpv)
            if vol_h > 0:
                vwap_h = float(np.sum(cg * vg)) / vol_h
                if np.isfinite(vwap_h) and vwap_h > 0:
                    row[FEAT_IDX["vwap_dev_h"]] = close_h / vwap_h - 1.0
                if is_main and np.isfinite(cvolg[-1]) and cvolg[-1] > 0 \
                        and np.isfinite(cpg[-1]):
                    vwap_d = float(cpg[-1]) / cvolg[-1]
                    if vwap_d > 0:
                        row[FEAT_IDX["vwap_dev_d"]] = close_h / vwap_d - 1.0
                        if np.isfinite(open_d[di]) and open_d[di] > 0:
                            row[FEAT_IDX["vwap_path_d"]] = (vwap_d - open_d[di]) / open_d[di]
            # -- volprof (prev day) --
            pf = prev_prof[di]
            if pf is not None:
                if pf["ok"] and pf["hi"] > pf["lo"]:
                    row[FEAT_IDX["poc_dist_pd"]] = (close_h - pf["POC"]) / max(1e-9, pf["hi"] - pf["lo"])
                    vv = pf["VAH"] - pf["VAL"]
                    row[FEAT_IDX["vah_pos_pd"]] = (close_h - pf["VAL"]) / max(1e-9, vv)
                row[FEAT_IDX["volnear_pd"]] = volnear_share(pf, close_h)
            row[FEAT_IDX["ret_pd"]] = ret_pd[di]
            # -- auction --
            if hh >= 10:
                row[FEAT_IDX["auc_first15_ret"]] = (auc_close15[di] / open_d[di] - 1.0) \
                    if (np.isfinite(auc_close15[di]) and np.isfinite(open_d[di])
                        and open_d[di] > 0) else np.nan
            if is_main and np.isfinite(cvolg[-1]) and cvolg[-1] > 0:
                row[FEAT_IDX["auc_share_d"]] = auc_numv[di] / cvolg[-1]
            row[FEAT_IDX["sess_phase"]] = (int(hh) * 60 - SOL) / SESSION_MIN
            # -- flow --
            if vol_h > 0:
                dn = down[g0:g1 + 1] & np.isfinite(ca[g0:g1 + 1])
                row[FEAT_IDX["bvc_h"]] = float(np.sum(np.where(dn, vg, 0.0))) / vol_h
                sgn = np.where(cg > og, 1.0, np.where(cg < og, -1.0, 0.0))
                row[FEAT_IDX["ofi_h"]] = float(np.sum(sgn * vg)) / vol_h
            if is_main and np.isfinite(cvolg[-1]) and cvolg[-1] > 0:
                row[FEAT_IDX["bvc_d"]] = cvdg[-1] / cvolg[-1]
            # -- intensity --
            inten_h = val_h / n if (n > 0 and np.isfinite(val_h)) else np.nan
            row[FEAT_IDX["inten_h"]] = inten_h
            if np.isfinite(inten_h):
                vals_ = inten_hist.get(int(hh), [])[-Z_HIST_DAYS:]
                if len(vals_) >= MIN_Z_DAYS:
                    med = float(np.median(vals_))
                    sd = float(np.std(np.asarray(vals_, dtype=float), ddof=1))
                    row[FEAT_IDX["inten_z"]] = (inten_h - med) / sd if (np.isfinite(sd) and sd > 0) else 0.0
                pi = prev_inten[di]
                if np.isfinite(pi) and pi > 0:
                    row[FEAT_IDX["inten_ratio"]] = inten_h / pi
            X_rows.append(row)
            slots_day.append(duniq[di].to_datetime64())
            slots_hour.append(int(hh))

        # после дня: добавить inten каждого часа в историю (для будущих дней)
        for hh in uh:
            sl = msk[hour[msk] == hh]
            if len(sl) < MIN_ROWS:
                continue
            vh = float(np.sum(va[sl]))
            if np.isfinite(vh):
                inten_hist.setdefault(int(hh), []).append(vh / float(len(sl)))

    X = np.asarray(X_rows, dtype=np.float64)
    return dict(day=np.array(slots_day, dtype="datetime64[us]"),
                hour=np.array(slots_hour, dtype=np.int64), X=X,
                n_min=np.array(n_min, dtype=np.int64), n_under_min=int(n_under))


# ---------------------------------------------------------------------------
# сборка артефакта
# ---------------------------------------------------------------------------

def assemble(out_dir: Path, pr: dict, F_rank, date_to_rank, *, log=print,
             limit: int | None = None) -> tuple[dict, dict]:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    assert len(idx) == N_OBS_EXPECTED
    assert idx["day"].max() <= pd.Timestamp(VAL_END), "g5 index пост-val_end"
    names, first_pos = np.unique(idx["secid"].to_numpy(), return_index=True)
    if limit is not None:
        names = names[:limit]
    bounds = list(first_pos[: len(names)]) + [len(idx)]
    secids = list(pr["secids"])
    col_of = {str(s): i for i, s in enumerate(secids)}

    out_dir.mkdir(parents=True, exist_ok=True)
    X = np.memmap(out_dir / "features.raw", dtype="float32", mode="w+",
                  shape=(len(idx), N_FEATURES))
    names_no1m: list[str] = []
    per_name = {}
    t_read = t_feat = 0.0
    t0 = time.time()
    for i, name in enumerate(names):
        col = col_of[str(name)]
        t1 = time.time()
        r = compute_name(str(name), col, F_rank, date_to_rank)
        t_read += time.time() - t1
        if r["X"].shape[0] == 0:
            names_no1m.append(str(name))
        r0, r1 = bounds[i], bounds[i + 1]
        if r["X"].shape[0] > 0:
            lookup = {(np.datetime64(day_, "D"), int(hh)): j
                      for j, (day_, hh) in enumerate(zip(r["day"], r["hour"]))}
            blk_day = idx["day"].iloc[r0:r1].dt.normalize().to_numpy()
            blk_hour = idx["hour"].iloc[r0:r1].to_numpy(dtype=np.int64)
            t2 = time.time()
            out = np.full((r1 - r0, N_FEATURES), np.nan, dtype=np.float64)
            miss = 0
            for jj in range(r1 - r0):
                k = lookup.get((np.datetime64(blk_day[jj], "D"), int(blk_hour[jj])))
                if k is None:
                    miss += 1
                    continue
                out[jj] = r["X"][k]
            t_feat += time.time() - t2
            X[r0:r1] = out.astype(np.float32, copy=False)
            X.flush()
            log(f"[{i + 1}/{len(names)}] {name}: slots_1m={r['X'].shape[0]} "
                f"index_rows={r1 - r0} n_under={r['n_under_min']} "
                f"miss={miss} t={time.time() - t0:.0f}s")
        else:
            log(f"[{i + 1}/{len(names)}] {name}: NO 1m")
        per_name[str(name)] = int(r["X"].shape[0])
    X.flush()
    del X

    feat_docs = [{"name": f, "group": GROUP_OF[f]} for f in FEATURE_NAMES]
    (out_dir / "feature_names.json").write_text(
        json.dumps(feat_docs, ensure_ascii=False, indent=2), encoding="utf-8")

    # NA-статистика
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    Xall = np.asarray(fz[:, :])
    del fz
    nan_total = int(np.isnan(Xall).sum())
    n_cells_allnan = int(np.isnan(Xall).all(axis=1).sum())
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
        "dataset": "g6-20261230",
        "plan": "PLAN-20261230 N2 (spec N2-g6-features-spec-20261230.md)",
        "N_obs": int(len(idx)),
        "n_features": N_FEATURES,
        "n_features_by_group": {g: len(fl) for g, fl in _GROUPS},
        "MIN_ROWS": MIN_ROWS,
        "val_end": str(VAL_END_DAY),
        "source": SOURCE,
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
        "n_names_without_1m": names_no1m,
        "n_cells_under_minrows": int(n_cells_allnan),
        "health": None,
    }
    return manifest, dict(t_read=t_read, t_feat=t_feat, per_name=per_name,
                          names_no1m=names_no1m,
                          n_cells_under_minrows=int(n_cells_allnan))


# ---------------------------------------------------------------------------
# sanity-проверки (validation #2/#3/#4 из задачи)
# ---------------------------------------------------------------------------

def run_health(out_dir: Path, pr: dict) -> dict:
    idx = pd.read_parquet(G5_DIR / "index.parquet")
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), N_FEATURES))
    X = np.asarray(fz[:, :])
    del fz
    year = idx["day"].dt.year.to_numpy()
    hh = idx["hour"].to_numpy()
    checks: dict = {}

    def fin(col_name, fn):
        a = X[:, FEAT_IDX[col_name]]
        m = np.isfinite(a)
        if m.sum() == 0:
            return {"n_finite": 0, "ok": True, "detail": "no finite"}
        return {"n_finite": int(m.sum()), "ok": bool(fn(a[m]))}

    checks["rv_1m_h_nonneg"] = fin("rv_1m_h", lambda a: bool(np.all(a >= 0)))
    checks["rv_1m_d_nonneg"] = fin("rv_1m_d", lambda a: bool(np.all(a >= 0)))
    rv1 = X[:, FEAT_IDX["rv_1m_h"]][np.isfinite(X[:, FEAT_IDX["rv_1m_h"]])]
    checks["rv_1m_h_gt0_share"] = {
        "n_finite": int(len(rv1)),
        "share_gt0": round(float(np.mean(rv1 > 0)), 6) if len(rv1) else None}

    bvc = X[:, FEAT_IDX["bvc_h"]][np.isfinite(X[:, FEAT_IDX["bvc_h"]])]
    checks["bvc_h_in_01"] = {
        "n_finite": int(len(bvc)), "ok": bool(np.all((bvc >= 0) & (bvc <= 1))),
        "min": round(float(np.min(bvc)), 6) if len(bvc) else None,
        "max": round(float(np.max(bvc)), 6) if len(bvc) else None}
    ofi = X[:, FEAT_IDX["ofi_h"]][np.isfinite(X[:, FEAT_IDX["ofi_h"]])]
    checks["ofi_h_in_ne11"] = {
        "n_finite": int(len(ofi)), "ok": bool(np.all((ofi >= -1) & (ofi <= 1))),
        "min": round(float(np.min(ofi)), 6) if len(ofi) else None,
        "max": round(float(np.max(ofi)), 6) if len(ofi) else None}
    wdf = np.abs(X[:, FEAT_IDX["vwap_dev_d"]])
    wdf = wdf[np.isfinite(wdf)]
    checks["vwap_dev_d_lt05"] = {
        "n_finite": int(len(wdf)),
        "ok": bool(np.mean(wdf < 0.5) > 0.999),
        "share_lt05": round(float(np.mean(wdf < 0.5)), 6) if len(wdf) else None}
    n0vf = X[:, FEAT_IDX["n0vol_min_h"]]
    n0vf = n0vf[np.isfinite(n0vf)]
    checks["n0vol_in_01"] = {
        "n_finite": int(len(n0vf)), "ok": bool(np.all((n0vf >= 0) & (n0vf <= 1))),
        "share_gt0": round(float(np.mean(n0vf > 0)), 6) if len(n0vf) else None}

    auc = X[:, FEAT_IDX["auc_share_d"]]
    aucf = auc[np.isfinite(auc)]
    checks["auc_share_in_01"] = {
        "n_finite": int(len(aucf)), "ok": bool(np.all((aucf >= 0) & (aucf <= 1))),
        "min": round(float(np.min(aucf)), 6) if len(aucf) else None,
        "max": round(float(np.max(aucf)), 6) if len(aucf) else None}
    by_hour = []
    for h in sorted(set(hh.tolist())):
        m = (hh == h) & np.isfinite(auc)
        if m.sum():
            by_hour.append([int(h), round(float(np.mean(auc[m])), 6), int(m.sum())])
    checks["auc_share_by_hour"] = by_hour
    mids = [r[1] for r in by_hour]
    checks["auc_share_hourly_decreasing"] = bool(
        all(mids[i] <= mids[i - 1] + 1e-6 for i in range(1, len(mids))))

    sk = X[:, FEAT_IDX["skew_1m_h"]][np.isfinite(X[:, FEAT_IDX["skew_1m_h"]])]
    ku = X[:, FEAT_IDX["kurt_1m_h"]][np.isfinite(X[:, FEAT_IDX["kurt_1m_h"]])]
    checks["skew_finite_bounds"] = {
        "n_finite": int(len(sk)),
        "ok": bool(np.percentile(sk, 99) < 1e4),
        "p1": round(float(np.percentile(sk, 1)), 4) if len(sk) else None,
        "p99": round(float(np.percentile(sk, 99)), 4) if len(sk) else None}
    checks["kurt_finite_bounds"] = {
        "n_finite": int(len(ku)),
        "ok": bool(np.percentile(ku, 99) < 1e5),
        "p1": round(float(np.percentile(ku, 1)), 3) if len(ku) else None,
        "p99": round(float(np.percentile(ku, 99)), 3) if len(ku) else None}

    # --- sanity: hourly OHLC из 1m == .tmp/hg_hourly_300.parquet (raw) --------
    cache_sanity = {}
    if HG_CACHE.exists():
        cache = pd.read_parquet(HG_CACHE)
        for sid in ["SBER", "GAZP", "LKOH", "VTBR", "AFLT"]:
            d = read_1m(sid)
            if d is None:
                continue
            agg = d.groupby(["day", "hour"]).agg(
                open=("o", "first"), close=("c", "last"), high=("h", "max"),
                low=("l", "min")).reset_index()
            c = cache[cache["secid"] == sid]
            mrg = c.merge(agg, on=["day", "hour"], suffixes=("_c", "_1m"))
            worst = {}
            for col in ("open", "close", "high", "low"):
                if len(mrg) and f"{col}_1m" in mrg.columns:
                    bp = float(np.nanmax((mrg[f"{col}_1m"] - mrg[f"{col}_c"]).abs()
                                         / mrg["close_c"].replace(0, np.nan) * 1e4))
                    worst[col] = round(bp if np.isfinite(bp) else np.nan, 4)
                else:
                    worst[col] = None
            cache_sanity[sid] = worst
    # все колонки/имена сравнимы и < 0.5 bp (источник один — 1m)
    _bps = [b for per in cache_sanity.values() for b in per.values() if b is not None]
    checks["cache_hourly_1m_max_bp"] = {
        "ok": bool(len(cache_sanity) > 0 and len(_bps) > 0 and all(
            np.isfinite(b) and b < 0.5 for b in _bps)),
        "by_name_max_bp": cache_sanity}

    # --- sanity: SBER ex-день: adj 1m close слота ≈ panel_adj close (<5 bp) ---
    F = np.asarray(pr["F"], dtype=np.float64)
    panel = pr["panel"]
    panela = pr["panel_adj"]
    col = int(pr["secids"].index("SBER"))
    Fcol = F[:, col]
    day_idx = np.asarray(panel.day_idx, dtype=np.int64)
    slot_day = np.array([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
                        dtype="datetime64[D]")
    Pclose = np.asarray(panela.close, dtype=np.float64)      # adjusted-панель
    Pslot_hour = np.asarray(panel.slot_hour, dtype=np.int64)
    ranks = np.unique(day_idx)
    ex_day = None
    for r in ranks[:-1]:
        s1 = int(np.flatnonzero(day_idx == r)[0])
        s2 = int(np.flatnonzero(day_idx == (r + 1))[0])
        if abs(Fcol[s1] - Fcol[s2]) > 1e-9:
            ex_day = pd.Timestamp(slot_day[s2])
            break
    sber_check = {"ex_day": str(ex_day.date()) if ex_day is not None else None}
    if ex_day is not None:
        d = read_1m("SBER")
        d = d[d["day"] == np.datetime64(ex_day, "D")]
        agg = d.groupby("hour")["c"].last().reset_index()
        devs = []
        n_hours = 0
        for _, rr in agg.iterrows():
            hh_s = int(rr["hour"])
            s = np.flatnonzero((slot_day == np.datetime64(ex_day, "D"))
                               & (Pslot_hour == hh_s))
            if len(s) == 0:
                continue
            s = int(s[0])
            fval = float(Fcol[s])
            my_adj = float(rr["c"]) * fval
            pas = float(Pclose[s, col])
            if np.isfinite(my_adj) and np.isfinite(pas) and pas > 0:
                n_hours += 1
                devs.append(abs(my_adj - pas) / pas * 1e4)
        sber_check["n_hours"] = n_hours
        if devs:
            sber_check["max_abs_dev_bp"] = round(float(np.max(devs)), 4)
        else:
            sber_check["max_abs_dev_bp"] = None
    sber_check["ok_lt5bp"] = bool(sber_check.get("max_abs_dev_bp") is not None
                                  and sber_check["max_abs_dev_bp"] < 5.0)
    sber_check["ok"] = sber_check["ok_lt5bp"]
    checks["sber_exday_adj_1m_vs_panel_adj"] = sber_check

    ro = {"head": [str(x) for x in idx.iloc[0][["secid", "day", "hour"]].tolist()],
          "tail": [str(x) for x in idx.iloc[-1][["secid", "day", "hour"]].tolist()]}
    checks["row_order"] = ro
    all_ok = all(
        isinstance(checks[k], dict) and checks[k].get("ok") is True
        for k in checks if k not in ("rv_1m_h_gt0_share", "auc_share_by_hour",
                                     "auc_share_hourly_decreasing", "row_order"))
    return {"checks": checks, "all_ok": bool(all_ok)}


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def _render_md(report: dict) -> str:
    man = report
    L = [
        "# G6 dataset — ``g6-20261230`` (1m-микроструктура, PLAN-20261230 N2)",
        "",
        f"- Спека: [N2-g6-features-spec-20261230](../research/N2-g6-features-spec-20261230.md).",
        f"- payload SHA256 `{report['payload_sha256']}` · git `{report['git_sha']}` · "
        f"{man['N_obs']} obs / 36 фич / 9 групп / MIN_ROWS={man['MIN_ROWS']}.",
        f"- `n_nan_total` = {man['n_nan_total']} "
        f"({man['n_nan_total'] / (man['N_obs'] * man['n_features']) * 100:.4f} % ячеек).",
        f"- canon == RERUN: **{report['determinism_ok']}** — {report['determinism']}.",
        "",
        "## NA по группам (n_nan_by_group)",
        *[f"- **{g}**: {man['n_nan_by_group'][g]}" for g, _ in _GROUPS],
        "",
        "## NA по годам (NaN-ячейки)",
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
          "## Производительность",
          f"- elapsed build {report['elapsed_s']} с (read {report['t_read_s']}с, "
          f"фичи+маппинг {report['t_feat_write_s']}с).",
          f"- имён без 1m: {report['n_names_without_1m']} · "
          f"ячеек с n<MIN_ROWS в index: {report['n_cells_under_minrows']}.",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g6_dataset_20261230.py",
          ".\\scripts\\run.ps1 scripts\\diag\\g6_dataset_20261230.py --out .tmp\\g6-rerun",
          "```",
          "",
          "- g6 кладёт только features.raw + feature_names.json + manifest.json; "
          "index/targets/folds — из g5-20261230.",
          "- `test` не читается (assert day ≤ 2025-04-23, n_test=0, ADR-0044).",
          "- Интерпретации спеки (детерминированные, PIT): sess_phase=(hour*60-600)/480 "
          "(start слота); skew/kurt — adjusted Fisher-Pearson (как pandas bias=False); "
          "ret_{5,15,30}m_lh — minute-lookback по фактическим минутам (NaN при нехватке "
          "в часе); rv_5m_h — 5m-блоки внутри часа (блок=5 минут, close=последний бар "
          "блока); r15d/r1d/bvc_d/vwap_d/auc_share — dtd от 10:00 (слоты часа <10:00 → NaN); "
          "auc_first15_ret/auc_share для часа <10:00 → NaN (PIT: данные открытия неизвестны "
          "до 10:00); VWAP — Σ(close×volume)/Σvolume в базисе close (вместо Σvalue/Σvolume: "
          "value raw, close adjusted ⇒ для имён со сплитами Σvalue/Σvolume≠цене; inten — "
          "value-based, деньги); профиль объёма: 40 бинков, bar price=close, POC=центр бинка макс. "
          "объёма, VAH/VAL=value area 70% от POC поочерёдно к стороне большего объёма, "
          "volnear = доля объёма в бинках в ±1.5% от close_h; inten_z — медиана/std "
          "(ddof=1) за ≤20 прошлых дней того же часа, минимум 5 дней.",
          "",
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only first N names (dev/smoke)")
    ap.add_argument("--no-canon-two", action="store_true", help="skip RERUN build+compare")
    ap.add_argument("--skip-report", action="store_true")
    args = ap.parse_args(argv)
    out_dir = ROOT / args.out if args.out else G6_DIR
    t0 = time.time()

    pr = judger.provider()
    F_rank, date_to_rank = build_F_day(pr)
    man, perf = assemble(out_dir, pr, F_rank, date_to_rank, log=print,
                         limit=args.limit)

    health = run_health(out_dir, pr)
    man["health"] = health["checks"]
    man["n_cells_under_minrows"] = perf["n_cells_under_minrows"]
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    # canon == RERUN: второй прогон в .tmp/g6-rerun (субпроцесс того же скрипта)
    det_ok, det_log = True, "canon build (RERUN пропущен)"
    if not args.no_canon_two and not args.out:
        if RERUN_DIR.exists():
            shutil.rmtree(RERUN_DIR)
        script = Path(__file__).resolve()
        cmd = [sys.executable, str(script), "--out", ".tmp/g6-rerun",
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
        "dataset": "g6-20261230",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_sha": man["git_sha"],
        "payload_sha256": man["payload_sha256"],
        "files_sha256": {k: v["sha256"] for k, v in man["files"].items()},
        "N_obs": man["N_obs"], "n_features": man["n_features"],
        "n_features_by_group": man["n_features_by_group"],
        "val_end": man["val_end"], "MIN_ROWS": man["MIN_ROWS"],
        "n_nan_total": man["n_nan_total"],
        "n_nan_by_group": man["n_nan_by_group"],
        "n_nan_by_year": man["n_nan_by_year"],
        "per_feature": man["per_feature"],
        "n_names_without_1m": man["n_names_without_1m"],
        "n_cells_under_minrows": man["n_cells_under_minrows"],
        "per_name_slots": perf["per_name"],
        "elapsed_s": round(delay, 1),
        "t_read_s": round(perf["t_read"], 1),
        "t_feat_write_s": round(perf["t_feat"], 1),
        "health": health,
        "determinism": det_log,
        "determinism_ok": bool(det_ok),
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g6_dataset_20261230.py",
    }
    if not args.skip_report:
        REPORT_STEM.parent.mkdir(parents=True, exist_ok=True)
        (REPORT_STEM.with_suffix(".json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        (REPORT_STEM.with_suffix(".md")).write_text(_render_md(report), encoding="utf-8")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "G6_DATASET_BUILD.json").write_text(
            json.dumps({
                "dataset": "g6-20261230", "git_sha": man["git_sha"],
                "payload_sha256": man["payload_sha256"],
                "determinism_ok": bool(det_ok), "determinism": det_log,
                "elapsed_s": round(delay, 1),
                "cache_dir": str(out_dir.relative_to(ROOT)),
            }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "dataset": report["dataset"], "payload_sha256": report["payload_sha256"],
        "N_obs": report["N_obs"], "n_features": report["n_features"],
        "n_nan_total": report["n_nan_total"],
        "n_nan_by_group": report["n_nan_by_group"],
        "health_all_ok": report["health"]["all_ok"],
        "determinism_ok": report["determinism_ok"],
        "elapsed_s": report["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    if args.out is not None:
        return 0     # сборка в --out (в т.ч. RERUN-субпроцесс): exit не значим для byte-compare
    return 0 if (health["all_ok"] and det_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
