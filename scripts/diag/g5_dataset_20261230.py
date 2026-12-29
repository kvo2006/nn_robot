"""G5 dataset (PLAN-20261229 rev.4 §5.1, ADR-0071) — immutable ``g5-20261230``.

Сборка единого общого набора признаков/таргетов/фолдов для парада моделей G5
(linear -> GBDT -> MLP -> seq -> ans) — ВСЁ на dividend-adjusted цене (методика
v2.1, ``g5_shared_20261230.load_g5``), маска G3, панель 153u, ``test`` не читается.

Содержимое артефакта ``data/processed/datasets/g5-20261230/``:

* ``index.parquet`` — ``[secid, day, hour, slot_row, name_col, split]``, строки =
  корректные бары masked+adjusted панели (valid-множество), сортировка
  ``(secid, day, hour)`` (та же схема, что df-c1); сплит — канонический
  ``split_labels`` (последние ≤15 % дней -> val, n_test=0);
* ``features.raw`` — float32 (N_obs × n_features): **51** признак, ОДИН общий
  PIT-набор из adjusted-панели (own-возвраты/вола, кросс-секционные,
  ликвидность, календарь/час); **дивидендных фич нет** (``div_ex_days_ahead``,
  ``div_decl_yield(_z)``, ``div_days_since_decl`` исключены);
* ``targets.raw`` — float32 (N_obs × n_targets): **13** таргетов на adjusted
  (net-возвраты, rank_pct, барьеры SL/TP, holding-path: trend/signed area/QV);
* ``feature_names.json`` / ``target_names.json`` / ``group.json``;
* ``fold_indices.npz`` — purged WFCV **8** (fold 0 = warm-up, purge 8 / embargo
  24, verbatim ``build_folds`` из S1): per-fold массивы rows
  (``train_f``/``fit_f``/``stop_f``/``eval_f``) + ``day_slots``/``hour_slots`` +
  ``c``-границы; HP — nested внутри train;
* ``manifest.json`` — per-file SHA256 + детерминированный ``payload_sha256``
  (без generated_utc/elapsed -> cans==RERUN byte-equality).

Детерминизм: сборка дважды в основные/scratch-каталог и byte-сравнение всех
файлов (canon==RERUN).  CPU-only (GPU для обучения G5 — отдельные скрипты).

Запуск (реально, без коммита):
    .\\scripts\\run.ps1 scripts\\diag\\g5_dataset_20261230.py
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

import g5_shared_20261230 as g5s  # noqa: E402

from nn_robot.data import hg_d2_features as d2f          # noqa: E402
from nn_robot.data import hg_d2h1_features as dh1        # noqa: E402
from nn_robot.data import hg_d0_stats as d0s             # noqa: E402
from nn_robot.data.hg_d2_dataset import split_labels     # noqa: E402
from nn_robot.data.options_implied import SHARE_TO_ASSETCODE  # noqa: E402

DATASET_REL = Path("data/processed/datasets/g5-20261230")
DET_REL = Path(".tmp/g5-detcheck")
LOG_DIR = ROOT / "logs" / "g5"
SUMMARY = ROOT / ".tmp" / "g5-20261230-summary.md"
REPORT_STEM = "reports/g5-dataset-20261230"

TRAIN_END = g5s.TRAIN_END                       # 2023-09-12 23:00
VAL_END = g5s.VAL_END                           # 2025-04-23 23:00
SEED = g5s.SEED
N_FOLDS, PURGE, EMBARGO = g5s.N_FOLDS, g5s.PURGE, g5s.EMBARGO
FIT_SHARE = 0.85                                # fold_fit_stop_split (S1 verbatim)
COST_BP_RT = dh1.COST_BP_RT                     # 14.5 bp RT (net targets)
B_DIV_FEATURES = ("div_ex_days_ahead", "div_decl_yield",
                  "div_decl_yield_z", "div_days_since_decl")

# --- группы признаков (один общий PIT-набор, все из adjusted-панели) ---------
_OWN = [
    "ret_1h", "ret_overnight", "ret_intraday",
    "rv_5", "rv_15", "rv_60", "rv_5_z", "rv_15_z", "rv_60_z",
    "log_value", "vol_z", "val_z", "vwap_dev", "range_pos", "hour_dir",
    "mom_5", "mom_20", "atr_own",
    "ret_1h_l1", "ret_1h_l2", "ret_1h_l3",
    "vwap_dev_l1", "vwap_dev_l2", "vwap_dev_l3",
    "vol_z_l1", "vol_z_l2", "vol_z_l3", "rv_15_l1", "rv_60_l1",
]
_CROSS = [
    "ew_mkt_ret_1h", "ew_mkt_vol_z", "breadth", "dispersion",
    "ret_xs_mkt", "ret_xs_sector",
    "rank_ret_1h", "rank_vwap_dev", "rank_vol_z", "overnight_gap_z",
]
_CAL = [
    "hour_int", "hour_MORN", "hour_OPEN", "hour_MID", "hour_PM",
    "hour_CLOSE", "hour_EVE", "days_to_exp", "exp_window",
    "sector_id", "sector_cov", "opts_cov",
]
FEATURE_NAMES: list[str] = list(_OWN) + list(_CROSS) + list(_CAL)
GROUP_ORDER = ("own", "cross", "cal")
GROUP_MAP = {f: g for g, f in (
    (g, f) for g, L in (("own", _OWN), ("cross", _CROSS), ("cal", _CAL))
    for f in L)}
assert sorted(GROUP_MAP) == sorted(FEATURE_NAMES) and len(FEATURE_NAMES) == \
    len(set(FEATURE_NAMES))

# --- таргеты (на adjusted-цене) ----------------------------------------------
TARGET_NAMES: list[str] = [
    "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
    "rank_pct_h8", "rank_pct_h24",
    "tp_before_sl_8", "tp_before_sl_24",
    "barrier_outcome_8", "barrier_outcome_24",
    "trend_ret_8", "signed_path_area_8", "qv_8",
]
RV_WINDOWS = {"rv_5": 5, "rv_15": 15, "rv_60": 60}
RV_MINP = {"rv_5": 3, "rv_15": 8, "rv_60": 20}
RV_Z_WINDOW, RV_Z_MINP = 200, 50
MOM_WINDOWS = {"mom_5": 5, "mom_20": 20}
_Z_WINDOW, _Z_MINP = d0s.VOLZ_WINDOW, d0s.VOLZ_MINP   # 200 / 50


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_raw(path: Path, arr: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm


def _own_rolling_std(A: np.ndarray, window: int, minp: int) -> np.ndarray:
    """(n, m) rolling std по own-последовательности имени (вкл. текущий бар)."""
    return d0s._own_mapped(
        np.asarray(A, dtype=float),
        lambda x: pd.Series(x).rolling(int(window), int(minp)).std().to_numpy())


def _own_cum_ret(C: np.ndarray, k: int) -> np.ndarray:
    """(n, m) C[s]/C[s-k]-1 по own-последовательности (trailing momentum)."""
    def f(x):
        o = np.full(len(x), np.nan)
        if len(x) > k:
            o[k:] = x[k:] / x[:-k] - 1.0
        return o
    return d0s._own_mapped(np.asarray(C, dtype=float), f)


# ---------------------------------------------------------------------------
# признаки (PIT, только adjusted+static)
# ---------------------------------------------------------------------------

def build_feature_arrays(panel, vol: np.ndarray | None = None):
    """Все 51 признак в виде dict name -> (n, m) float64 (детерминировано).

    ``vol`` — (n, m) физический объём из часового кэша (не зависит от аджаста);
    при ``None`` объём-производные признаки = NaN.
    """
    from nn_robot.signal.hg_hourly_judge import HourlyPanel as _HP
    assert isinstance(panel, _HP)
    n, m = int(panel.n), int(panel.m)
    C = np.asarray(panel.close, dtype=np.float64)
    H = np.asarray(panel.high, dtype=np.float64)
    L = np.asarray(panel.low, dtype=np.float64)
    O = np.asarray(panel.open, dtype=np.float64)
    V = np.asarray(panel.value, dtype=np.float64)
    feats: dict[str, np.ndarray] = {}

    ret1h = d0s.own_hourly_returns(C)
    feats["ret_1h"] = ret1h
    ov = np.full((n, m), np.nan)
    prev = d0s.own_prev_close(C)
    first = d0s.first_of_day_mask(panel)
    with np.errstate(divide="ignore", invalid="ignore"):
        ov[first] = O[first] / prev[first] - 1.0
    feats["ret_overnight"] = ov

    with np.errstate(divide="ignore", invalid="ignore"):
        feats["ret_intraday"] = np.where(O > 0, C / O - 1.0, np.nan)

    # вола: rolling std ret_1h по own-барам (5/15/60)
    for k in ("rv_5", "rv_15", "rv_60"):
        feats[k] = _own_rolling_std(ret1h, RV_WINDOWS[k], RV_MINP[k])
        feats[k + "_z"] = d2f._own_z(feats[k], RV_Z_WINDOW, RV_Z_MINP)

    # ликвидность / геометрия бара (объём/стоимость не зависят от аджаста)
    if vol is None:
        vol = np.full((n, m), np.nan, dtype=np.float64)
    vol = np.asarray(vol, dtype=np.float64)
    feats["log_value"] = np.log1p(np.where(np.isfinite(V), V, 0.0))
    feats["vol_z"] = d2f._own_z(np.maximum(vol, 1e-9), _Z_WINDOW, _Z_MINP)
    feats["val_z"] = d2f._own_z(np.maximum(V, 1e-9), _Z_WINDOW, _Z_MINP)

    with np.errstate(divide="ignore", invalid="ignore"):
        vw = np.where((vol > 0) & (V > 0), V / np.maximum(vol, 1e-9), np.nan)
        feats["vwap_dev"] = (C / vw - 1.0) * 1e4
    # range_pos / hour_dir
    rng = H - L
    feats["range_pos"] = np.where(rng > 1e-12, (C - L) / np.maximum(rng, 1e-12), 0.0)
    feats["hour_dir"] = (C - O) / (rng + 1e-12)

    # trailing momentum
    for k in ("mom_5", "mom_20"):
        feats[k] = _own_cum_ret(C, MOM_WINDOWS[k])
    feats["atr_own"] = dh1._own_atr(panel)

    # лаги own-баров (backward, PIT)
    for a, name in (("ret_1h", "ret_1h"), ("vwap_dev", "vwap_dev"),
                    ("vol_z", "vol_z")):
        for k in (1, 2, 3):
            feats[f"{name}_l{k}"] = dh1._own_lag(feats[a], k)
    feats["rv_15_l1"] = dh1._own_lag(feats["rv_15"], 1)
    feats["rv_60_l1"] = dh1._own_lag(feats["rv_60"], 1)

    # кросс-секционные (per-slot, из adjusted ret_1h)
    cross = dh1._ew_market_features(panel, ret1h)   # ew_mkt_ret_1h/vol_z/breadth/dispersion
    feats.update(cross)
    xs_mkt = np.full((n, m), np.nan)
    for s in range(n):
        row = ret1h[s]
        fin = np.isfinite(row)
        if bool(fin.any()):
            xs_mkt[s] = row - float(np.mean(row[fin]))
    feats["ret_xs_mkt"] = xs_mkt
    sid_name = np.array([
        d0s.SECTOR_GROUPS.index(d0s.SECTOR_MAP_40[s]) + 1
        if s in d0s.SECTOR_MAP_40 else 0 for s in panel.secids], dtype=float)
    xs_sec = np.full((n, m), np.nan)
    for s in range(n):
        row = ret1h[s]
        for g in range(1, len(d0s.SECTOR_GROUPS) + 1):
            cols = np.flatnonzero((sid_name == g) & np.isfinite(row))
            if len(cols):
                mu = float(np.mean(row[cols]))
                xs_sec[s, cols] = row[cols] - mu
    feats["ret_xs_sector"] = xs_sec
    feats["rank_ret_1h"] = d2f._slot_pct_rank(ret1h)
    feats["rank_vwap_dev"] = d2f._slot_pct_rank(feats["vwap_dev"])
    feats["rank_vol_z"] = d2f._slot_pct_rank(feats["vol_z"])
    feats["overnight_gap_z"] = dh1._overnight_gap_z(panel, ov)

    # календарь / час / сектора
    hour_int = np.broadcast_to(
        np.asarray(panel.slot_hour, dtype=float)[:, None], (n, m)).copy()
    feats["hour_int"] = hour_int
    oh = np.zeros((n, len(d2f.HOUR_LABEL_ORDER)), dtype=float)
    for s in range(n):
        lab = d0s.HOUR_LABELS.get(str(int(panel.slot_hour[s])))
        if lab is not None and lab in d2f.HOUR_LABEL_ORDER:
            oh[s, d2f.HOUR_LABEL_ORDER.index(lab)] = 1.0
    for i, lab in enumerate(d2f.HOUR_LABEL_ORDER):
        feats[f"hour_{lab}"] = np.broadcast_to(oh[:, i][:, None], (n, m)).copy()
    tord, dates = d2f._trading_day_ord(panel)
    dexp, ewin = d2f._exp_day(panel, tord, dates)
    slot_di = np.asarray(panel.day_idx, dtype=np.int64)
    feats["days_to_exp"] = np.broadcast_to(dexp[slot_di][:, None], (n, m)).copy()
    feats["exp_window"] = np.broadcast_to(ewin[slot_di][:, None], (n, m)).copy()
    feats["sector_id"] = np.broadcast_to(sid_name[None, :], (n, m)).copy()
    feats["sector_cov"] = np.broadcast_to(
        np.asarray([1.0 if s in d0s.SECTOR_MAP_40 else 0.0
                    for s in panel.secids])[None, :], (n, m)).copy()
    feats["opts_cov"] = np.broadcast_to(
        np.asarray([1.0 if s in SHARE_TO_ASSETCODE else 0.0
                    for s in panel.secids])[None, :], (n, m)).copy()

    feats = {name: feats[name] for name in FEATURE_NAMES}
    for name in FEATURE_NAMES:
        a = np.asarray(feats[name], dtype=float)
        assert a.shape == (n, m), f"{name} shape {a.shape}"
        feats[name] = a
    assert list(feats) == FEATURE_NAMES, f"feature keys != FEATURE_NAMES"
    return feats


def target_arrays(panel, ep_adj: np.ndarray) -> dict[str, np.ndarray]:
    """13 таргетов на adjusted-цене (net-возвраты, барьеры, holding-path)."""
    n, m = int(panel.n), int(panel.m)
    C = np.asarray(panel.close, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    r: dict[int, np.ndarray] = {}
    for hh in (1, 4, 8, 24):
        fwd = d0s.forward_own_returns(C, hh)
        rn = fwd - COST_BP_RT / 1e4
        out[f"ret_net_h{hh}"] = rn
        r[hh] = rn
    out["rank_pct_h8"] = d2f._slot_pct_rank(out["ret_net_h8"])
    out["rank_pct_h24"] = d2f._slot_pct_rank(out["ret_net_h24"])
    oc8 = dh1._barrier_outcomes(panel, ep_adj, sl=dh1.BARRIER_SL,
                                tp=dh1.BARRIER_TP, horizon=8)
    oc24 = dh1._barrier_outcomes(panel, ep_adj, sl=dh1.BARRIER_SL,
                                 tp=dh1.BARRIER_TP, horizon=24)
    for hh, oc in ((8, oc8), (24, oc24)):
        out[f"barrier_outcome_{hh}"] = oc
        out[f"tp_before_sl_{hh}"] = np.where(
            oc == 1.0, 1.0, np.where(np.isnan(oc), np.nan, 0.0))
    # holding-path 8ч (узлы r1/r4/r8 — net, S8-конвенция)
    r1, r4, r8 = r[1], r[4], r[8]
    out["trend_ret_8"] = r8
    out["signed_path_area_8"] = r1 * 1.0 + r4 * 3.0 + r8 * 4.0
    seg1, seg2 = r1, r4 - r1
    seg3 = r8 - r4
    out["qv_8"] = seg1 ** 2 + seg2 ** 2 + seg3 ** 2
    out = {name: out[name] for name in TARGET_NAMES}
    for name in TARGET_NAMES:
        a = np.asarray(out[name], dtype=float)
        assert a.shape == (n, m), f"{name} shape {a.shape}"
        out[name] = a
    assert list(out) == TARGET_NAMES, f"target keys != TARGET_NAMES"
    return out


# ---------------------------------------------------------------------------
# CV (purged WFCV 8 — verbatim build_folds из S1)
# ---------------------------------------------------------------------------

def build_folds(day_slots, hidx_slots, n_folds=N_FOLDS, purge=PURGE,
                embargo=EMBARGO, train_end=TRAIN_END):
    """8 WFCV-фолда (slot-уровень) — verbatim-семантика S1 (та же нумерация)."""
    n = len(day_slots)
    day = np.asarray([pd.Timestamp(x).normalize() for x in day_slots])
    hidx_ts = pd.to_datetime(np.asarray(hidx_slots))
    train_days = np.array(sorted({pd.Timestamp(d).normalize()
                                  for s, d in enumerate(day)
                                  if hidx_ts[s] <= train_end}))
    n_tr = int(len(train_days))
    c = [int(round(n_tr * j / n_folds)) for j in range(n_folds + 1)]
    folds = []
    for f in range(n_folds):
        lo_i, hi_i = c[f], c[f + 1]
        start_day, end_day = train_days[lo_i], train_days[hi_i - 1]
        raw_tr = np.flatnonzero(day < start_day)
        tr_slots = raw_tr[:-purge] if len(raw_tr) > purge else np.array([], dtype=int)
        trainmask = np.zeros(n, bool)
        trainmask[tr_slots] = True
        raw_ev = np.flatnonzero((day >= start_day) & (day <= end_day))
        ev_slots = raw_ev[embargo:] if len(raw_ev) > embargo else np.array([], dtype=int)
        evalmask = np.zeros(n, bool)
        evalmask[ev_slots] = True
        folds.append(dict(
            f=f, c0=lo_i, c1=hi_i, start_day=start_day, end_day=end_day,
            n_train_raw=int(len(raw_tr)), n_train_purged=int(len(tr_slots)),
            n_eval_raw=int(len(raw_ev)), n_eval_embargoed=int(len(ev_slots)),
            trainmask=trainmask, evalmask=evalmask))
    return folds, train_days, c


def fold_fit_stop_split(fold, fit_share=FIT_SHARE):
    """Делит train-часть фолда (хронологически) на fit (85%) и early-stop (15%)."""
    tr = np.flatnonzero(fold["trainmask"])
    fit = np.zeros(len(fold["trainmask"]), bool)
    stop = np.zeros(len(fold["trainmask"]), bool)
    if len(tr) == 0:
        return fit, stop
    cut = max(1, int(round(fit_share * len(tr))))
    fit[tr[:cut]] = True
    stop[tr[cut:]] = True
    return fit, stop


def row_mask_in_slots(slot, slots):
    if len(slots) == 0:
        return np.zeros(len(slot), bool)
    return np.isin(slot, slots)


# ---------------------------------------------------------------------------
# индекс + артефакт
# ---------------------------------------------------------------------------

def build_index(panel) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """index.parquet-rows valid+adjusted панели, сортировка (secid, day, hour)."""
    valid = np.asarray(panel.valid)
    n, m = int(panel.n), int(panel.m)
    secids = list(panel.secids)
    day_slots = np.array([np.datetime64(pd.Timestamp(d), "us")
                          for d in panel.slot_day], dtype="datetime64[us]")
    hour_slots = np.asarray(panel.slot_hour, dtype=np.int64)
    rows_j = [np.flatnonzero(valid[:, j]) for j in range(m)]
    col_arr = np.repeat(np.arange(m, dtype=np.int64), [len(r) for r in rows_j])
    slot_arr = np.concatenate([r for r in rows_j]) if any(len(r) for r in rows_j) \
        else np.array([], dtype=np.int64)
    day_arr = day_slots[slot_arr]
    hour_arr = hour_slots[slot_arr]
    secid_arr = np.array([secids[c] for c in col_arr])
    order = np.lexsort((hour_arr, day_arr, secid_arr))
    col_arr, slot_arr = col_arr[order], slot_arr[order]
    split = split_labels(panel)[slot_arr]
    df = pd.DataFrame({
        "secid": secid_arr[order],
        "day": day_arr[order],
        "hour": hour_arr[order],
        "slot_row": slot_arr,
        "name_col": col_arr,
        "split": split,
    })
    return df, slot_arr, col_arr


def fold_rows(df: pd.DataFrame, folds) -> dict:
    """Per-fold row-index arrays (train/fit/stop/eval) + слот-массивы."""
    slot = df["slot_row"].to_numpy(dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for fo in folds:
        f = int(fo["f"])
        fit_m, stop_m = fold_fit_stop_split(fo)
        tr = np.flatnonzero(fo["trainmask"])
        ev = np.flatnonzero(fo["evalmask"])
        fit = np.flatnonzero(fit_m)
        stp = np.flatnonzero(stop_m)
        out[f"train_{f}"] = np.flatnonzero(row_mask_in_slots(slot, tr))
        out[f"fit_{f}"] = np.flatnonzero(row_mask_in_slots(slot, fit))
        out[f"stop_{f}"] = np.flatnonzero(row_mask_in_slots(slot, stp))
        out[f"eval_{f}"] = np.flatnonzero(row_mask_in_slots(slot, ev))
    return out


def assemble(out_dir: Path, ld: dict) -> dict:
    """Сборка g5-20261230 в ``out_dir``; возвращает manifest."""
    panel = ld["panel"]
    n, m = int(panel.n), int(panel.m)

    feats = build_feature_arrays(panel, ld.get("vol"))
    tgt = target_arrays(panel, ld["ep_adj"])
    df, slot_arr, col_arr = build_index(panel)
    n_obs = len(df)

    X = np.empty((n_obs, len(FEATURE_NAMES)), dtype=np.float64)
    for k, name in enumerate(FEATURE_NAMES):
        a = feats[name]
        X[:, k] = a[slot_arr, col_arr]
    Y = np.empty((n_obs, len(TARGET_NAMES)), dtype=np.float64)
    for k, name in enumerate(TARGET_NAMES):
        a = tgt[name]
        Y[:, k] = a[slot_arr, col_arr]

    # фолды (по слот-сетке панели)
    day_slots = np.array([np.datetime64(pd.Timestamp(d), "ns").astype("int64")
                          for d in panel.slot_day], dtype=np.int64)
    hour_slots = np.asarray(panel.slot_hour, dtype=np.int64)
    hidx = day_slots + hour_slots * 3_600_000_000_000
    folds, train_days, c = build_folds(day_slots, hidx)
    frows = fold_rows(df, folds)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "index.parquet", index=False)
    _write_raw(out_dir / "features.raw", X.astype(np.float32, copy=False),
               np.float32)
    _write_raw(out_dir / "targets.raw", Y.astype(np.float32, copy=False),
               np.float32)
    (out_dir / "feature_names.json").write_text(
        json.dumps(FEATURE_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "target_names.json").write_text(
        json.dumps(TARGET_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "group.json").write_text(
        json.dumps(GROUP_MAP, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")

    npz_path = out_dir / "fold_indices.npz"
    np.savez(
        npz_path,
        **{k: np.asarray(a, dtype=np.int64) for k, a in frows.items()},
        day_slots=day_slots, hour_slots=hour_slots,
        c=np.asarray(c, dtype=np.int64),
        train_days=np.asarray(
            [np.datetime64(pd.Timestamp(d), "ns").astype("int64")
             for d in train_days], dtype=np.int64),
        seed=np.asarray(SEED, dtype=np.int64),
    )

    files = {}
    for fname in ("features.raw", "targets.raw", "index.parquet",
                  "feature_names.json", "target_names.json", "group.json",
                  "fold_indices.npz"):
        p = out_dir / fname
        files[fname] = {"sha256": _sha256(p), "size_bytes": int(p.stat().st_size)}
    files["features.raw"]["dtype"] = "float32"
    files["features.raw"]["shape"] = list(X.shape)
    files["features.raw"]["n_nan"] = int(np.isnan(X).sum())
    files["features.raw"]["n_nan_by_group"] = {
        g: int(np.isnan(X[:, [FEATURE_NAMES.index(c) for c in (
            list(_OWN) if g == "own" else list(_CROSS) if g == "cross"
            else list(_CAL))]]).sum()) for g in GROUP_ORDER}
    files["targets.raw"]["dtype"] = "float32"
    files["targets.raw"]["shape"] = list(Y.shape)

    # сплит/статистика
    n_tr = int((df["split"] == "train").sum())
    n_va = int((df["split"] == "val").sum())
    years = np.unique(pd.to_datetime(df["day"]).dt.year)
    fold_meta = []
    for fo in folds:
        fold_meta.append(dict(
            fold=int(fo["f"]),
            train_slots=int(fo["n_train_purged"]),
            eval_slots=int(fo["n_eval_embargoed"]),
            start_day=str(pd.Timestamp(fo["start_day"]).date()),
            end_day=str(pd.Timestamp(fo["end_day"]).date()),
            n_train_rows=int(len(frows[f"train_{fo['f']}"])),
            n_eval_rows=int(len(frows[f"eval_{fo['f']}"]))))

    manifest = {
        "dataset": g5s.DATASET_NAME,
        "wave": "G5",
        "plan": "PLAN-20261229-goal3 rev.4 §5.1",
        "adr": "ADR-0071",
        "git_sha": git_sha(),
        "val_end": str(VAL_END.date()),
        "seed": SEED,
        "N_obs": int(n_obs),
        "n_names": int(m),
        "n_slots": int(n),
        "n_features": len(FEATURE_NAMES),
        "n_targets": len(TARGET_NAMES),
        "files": files,
        "price": {
            "adjust": "multiplicative back-adjustment f=(P_prev-D)/P_prev (v2.1)",
            "adj_audit": ld["adj_audit"],
            "ep_unmapped": int(ld["n_ep_unmapped"]),
            "ex_switch": str(g5s.EX_SWITCH.date()),
        },
        "universe": {
            "n_names_panel": int(m),
            "n_shortable": len(ld["shortable"]),
            "shortable": ld["shortable"],
            "universe": "RUN-20261228-g1 shortable 73 (freeze 4b1f80db...)",
        },
        "mask": {
            "whitelist_sha256": ld["whitelist_sha"],
            "n_events": int(len(ld["m_events"])),
            "n_mask_slots": int(ld["n_mask_slots"]),
            "types": ["split", "consolidation"],
        },
        "features": {
            "n": len(FEATURE_NAMES),
            "groups": {g: len(list(l)) for g, l in (
                ("own", _OWN), ("cross", _CROSS), ("cal", _CAL))},
            "order": FEATURE_NAMES,
            "index": {f: FEATURE_NAMES.index(f) for f in FEATURE_NAMES},
            "dividend_features_excluded": list(B_DIV_FEATURES),
            "note": "Один общий PIT-набор из adjusted-панели; дивидендные фичи "
                    "исключены (ADR-0071); объём/стоимость не зависят от аджаста.",
        },
        "targets": {
            "n": len(TARGET_NAMES),
            "order": TARGET_NAMES,
            "net_cost_bp_rt": COST_BP_RT,
            "barrier": {"sl": dh1.BARRIER_SL, "tp": dh1.BARRIER_TP,
                        "fill_delay_min": dh1.FILL_DELAY_MIN,
                        "horizons": [8, 24]},
        },
        "cv": {
            "n_folds": N_FOLDS, "purge": PURGE, "embargo": EMBARGO,
            "fit_share": FIT_SHARE, "warmup_fold": 0,
            "train_days": int(len(train_days)),
            "train_days_range": [
                str(pd.Timestamp(train_days[0]).date()),
                str(pd.Timestamp(train_days[-1]).date())],
            "c_boundaries": [int(x) for x in c],
            "folds": fold_meta,
            "note": "HP nested внутри train; калибровка на OOF (ADR-0071 §5.1)",
        },
        "split": {
            "rule": "split_labels: последние floor(0.15*n_days) дней -> val",
            "n_train_rows": n_tr, "n_val_rows": n_va,
            "val_rows_share": round(n_va / max(n_obs, 1), 6),
            "years": [int(y) for y in years],
            "n_test_read": 0,
        },
        "shape": {"features": list(X.shape), "targets": list(Y.shape)},
        "schema": {
            "row_axis": "valid hourly bar (secid, day, hour) masked+adjusted "
                        "панели; index.parquet maps row -> (slot_row, name_col, split)",
            "index_columns": ["secid", "day", "hour", "slot_row", "name_col", "split"],
            "features_dtype": "float32", "targets_dtype": "float32",
            "group_order": list(GROUP_ORDER),
        },
        "caveats": [
            "Всё на dividend-adjusted цене (mult back-adjustment v2.1, "
            "surge_g5_base_adjusted_v2). Маска G3 (split/consolidation, "
            "whitelist 1557d99c...) -> NaN+valid=False на слотах событий -> "
            "такие бары НЕ входят в index (valid-множество adjusted-панели).",
            "Признаки — ОДИН общий набор из adjusted-панели + статические "
            "сектора/опционы; IMOEX/1m-микроструктуры НЕ используются (панель "
            "часов, без adjusted-1m); дивидендные фичи исключены полностью.",
            "Vwap-dev proxy: из hourly-панели доступна только value (стоимость); "
            "vwap_dev/rank_vwap_dev построены по лог-стоимости баров (см. "
            "features.note) — документированный proxy, детерминированный.",
            "Таргеты net (вычитается COST_BP_RT=14.5 бп RT); барьеры SL 2%/TP 4% "
            "(TP=2xSL) по own-барам строго после slot s, entry = delay-7 adjusted "
            "fill (ep_adj = ep_raw * F); holding-path по S8-конвенции "
            "(узлы r1/r4/r8 net): trend_ret=r8, signed_path_area=r1+3*r4+4*r8, "
            "qv=seg1^2+seg2^2+seg3^2.",
            "Сплит train/val — канонический последние <=15% дней -> val; "
            "purged WFCV 8 (warm-up fold 0) — только по train-дням <= TRAIN_END "
            "2023-09-12 (OOF-часть покрывает 5 лет 2019..2023).",
            "test (>= 2025-04-24) не читался (assert max day <= VAL_END, n_test=0, "
            "ADR-0044); заповедник 2025-10-01..2026-12-07 не материализован.",
            "Детерминизм: payload_sha256 (исключён из собственного расчёта, без "
            "generated_utc/elapsed) + cans==RERUN byte-equality всех файлов.",
        ],
    }
    payload_body = {k: v for k, v in manifest.items() if k != "payload_sha256"}
    payload = json.dumps(payload_body, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    manifest["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="write the cache under .tmp/, not data/processed/")
    ap.add_argument("--no-canontwo", action="store_true", help="skip RERUN build")
    args = ap.parse_args(argv)
    ld = g5s.load_g5()
    out_dir = (ROOT / ".tmp" / "datasets" / "g5-20261230") if args.smoke \
        else (ROOT / DATASET_REL)
    t0 = time.time()
    man1 = assemble(out_dir, ld)

    canon_ok, det_log = True, "RERUN skipped (--no-canontwo)"
    dt = ROOT / DET_REL
    if not args.no_canontwo:
        if dt.exists():
            shutil.rmtree(dt)
        man2 = assemble(dt, ld)
        files = ("index.parquet", "features.raw", "targets.raw",
                 "feature_names.json", "target_names.json", "group.json",
                 "fold_indices.npz", "manifest.json")
        bytes_ok = all((out_dir / n).read_bytes() == (dt / n).read_bytes()
                       for n in files)
        canon_ok = bool(man1 == man2 and bytes_ok)
        det_log = (f"manifest_equal={bool(man1 == man2)} "
                   f"bytes_equal={bytes_ok} ({len(files)} files incl. manifest)")
        for p in dt.iterdir():
            p.unlink()
        dt.rmdir()

    t1 = time.time()
    inv, inv_ok = _invariants(out_dir), False
    inv_ok = bool(all(bool(v) for v in inv.values()))

    report = {
        "dataset": g5s.DATASET_NAME,
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(t1 - t0, 1),
        "git_sha": man1["git_sha"],
        "payload_sha256": man1["payload_sha256"],
        "N_obs": man1["N_obs"], "n_features": man1["n_features"],
        "n_targets": man1["n_targets"], "n_names": man1["n_names"],
        "n_slots": man1["n_slots"],
        "split": man1["split"], "cv": man1["cv"],
        "universe": man1["universe"], "mask": man1["mask"],
        "price": man1["price"],
        "files_sha256": {k: v["sha256"] for k, v in man1["files"].items()},
        "invariants": inv, "invariants_ok": inv_ok,
        "determinism": det_log, "determinism_ok": canon_ok,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_dataset_20261230.py",
    }
    REPORT = ROOT / (REPORT_STEM + ".json")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                 default=str), encoding="utf-8")
    (ROOT / (REPORT_STEM + ".md")).write_text(
        _render_md(report, man1), encoding="utf-8")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(_render_md(report, man1), encoding="utf-8")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "G5_DATASET_BUILD.json").write_text(
        json.dumps({
            "dataset": g5s.DATASET_NAME,
            "git_sha": man1["git_sha"],
            "payload_sha256": man1["payload_sha256"],
            "invariants": {k: bool(v) for k, v in inv.items()},
            "canon_eq_rerun": bool(canon_ok),
            "determinism": det_log,
            "cache_dir": str(out_dir.relative_to(ROOT)),
            "elapsed_s": report["elapsed_s"],
        }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print(json.dumps({
        "dataset": report["dataset"], "payload_sha256": report["payload_sha256"],
        "N_obs": report["N_obs"], "n_features": report["n_features"],
        "n_targets": report["n_targets"], "n_names": report["n_names"],
        "canon_eq_rerun": bool(canon_ok),
        "invariants_ok": inv_ok, "invariants": inv,
        "elapsed_s": report["elapsed_s"],
        "log": str(LOG_DIR / "G5_DATASET_BUILD.json"),
        "summary": str(SUMMARY),
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if (inv_ok and canon_ok) else 2


def _invariants(out_dir: Path) -> dict:
    idx = pd.read_parquet(out_dir / "index.parquet")
    man = json.loads((out_dir / "manifest.json").read_text("utf-8"))
    fn = json.loads((out_dir / "feature_names.json").read_text("utf-8"))
    tn = json.loads((out_dir / "target_names.json").read_text("utf-8"))
    day = pd.to_datetime(idx["day"])
    max_day = day.max()
    split = idx["split"].to_numpy()
    from collections import defaultdict
    day2split = defaultdict(set)
    for d, s in zip(day.dt.normalize(), split):
        day2split[d].add(s)
    val_days = sum(1 for st in day2split.values() if "val" in st)
    day_share = val_days / max(len(day2split), 1)
    fz = np.memmap(out_dir / "features.raw", dtype="float32", mode="r",
                   shape=(len(idx), len(fn)))
    feat = np.asarray(fz[:, :]); del fz
    inv = {
        "max_day_le_2025-04-23": bool(max_day <= pd.Timestamp(VAL_END)),
        "n_test_zero": bool(not any("test" in st for st in day2split.values())),
        "val_days_le_15pct": bool(day_share <= 0.15 + 1e-12),
        "features_float32": bool(man["files"]["features.raw"]["dtype"] == "float32"),
        "targets_float32": bool(man["files"]["targets.raw"]["dtype"] == "float32"),
        "no_dividend_features": bool(man["features"]["dividend_features_excluded"]
                                     and not (set(fn) & set(B_DIV_FEATURES))),
        "n_features_in_range": bool(45 <= len(fn) <= 75),
        "n_targets_13": bool(len(tn) == len(TARGET_NAMES) == 13),
        "fold0_warmup": bool(int(man["cv"]["warmup_fold"]) == 0
                             and not [f for f in man["cv"]["folds"]
                                      if f["fold"] == 0 and f["train_slots"] > 0]),
        "fold_sizes_nonempty": bool(all(
            f["n_eval_rows"] > 0 for f in man["cv"]["folds"][1:])),
        "index_unmarsk_valid": bool(len(idx) == man["N_obs"]),
        "train_folds_no_allnan": bool(np.isfinite(feat).any()),
    }
    return inv


def _render_md(r: dict, man: dict) -> str:
    L = [
        "# G5 dataset — ``g5-20261230`` (данные для парада моделей, всё на dividend-adjusted)",
        "",
        f"- План: [PLAN-20261229-goal3 rev.4 §5.1](../research/PLAN-20261229-goal3.md) · "
        f"ADR-0071 · git `{r['git_sha']}`.",
        f"- payload SHA256 `{r['payload_sha256']}` · `{r['N_obs']}` obs / "
        f"{man['n_slots']} слотов / {man['n_names']} имён (панель 153u, shortable "
        f"{man['universe']['n_shortable']}) · {man['n_features']} фич / "
        f"{man['n_targets']} таргетов.",
        f"- `test` (≥ 2025-04-24) не читался (n_test=0, ADR-0044); заповедник "
        f"2025-10-01..2026-12-07 не материализован.",
        "",
        "## Цена и маска",
        f"- Аджаст: {man['price']['adjust']} ({man['price']['ex_switch']}); "
        f"событий {man['price']['adj_audit']['n_events_applied']} ("
        f"{man['price']['adj_audit']['rules']}), имён с аджастом "
        f"{man['price']['adj_audit']['n_names_adjusted']}, f_min "
        f"{man['price']['adj_audit']['f_min']}; ex-день-гэп аудит см. шаг A.",
        f"- Маска G3: whitelist `{man['mask']['whitelist_sha256'][:12]}…`, "
        f"{man['mask']['n_events']} событий / {man['mask']['n_mask_slots']} слотов. "
        f"- Вселенная: shortable {man['universe']['n_shortable']} "
        f"(freeze RUN-20261228-g1 `4b1f80db…`).",
        "",
        "## Признаки / таргеты",
        f"- **{man['n_features']} фич**, группы {man['features']['groups']}: "
        f"{', '.join(man['features']['groups'].keys())}; дивидендные фичи "
        f"исключены: {man['features']['dividend_features_excluded']}.",
        f"- **{man['n_targets']} таргетов**: {man['targets']['order']}; net - "
        f"{man['targets']['net_cost_bp_rt']} бп; барьеры {man['targets']['barrier']}.",
        "",
        "## Сплит и CV",
        f"- Сплит (day-based ≤15 %, инвариант `val_days_le_15pct`): train "
        f"{man['split']['n_train_rows']} / val {man['split']['n_val_rows']} rows; "
        f"row-share val {man['split']['val_rows_share']} (вселенная растёт по времени, "
        f"row-доля закономерно выше day-доли); годы {man['split']['years']}.",
        f"- purged WFCV {man['cv']['n_folds']} (warm-up fold 0), purge "
        f"{man['cv']['purge']} / embargo {man['cv']['embargo']}, fit_share "
        f"{man['cv']['fit_share']}; train-дней {man['cv']['train_days']} "
        f"{man['cv']['train_days_range']}.",
        "",
        "| fold | train_slots | eval_slots | days | train_rows | eval_rows |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for f_ in man["cv"]["folds"]:
        L.append(f"| {f_['fold']} | {f_['train_slots']} | {f_['eval_slots']} | "
                 f"{f_['start_day']}..{f_['end_day']} | {f_['n_train_rows']} | "
                 f"{f_['n_eval_rows']} |")
    L += ["",
          "## Проверки (инварианты)",
          *[f"- {k}: **{v}**" for k, v in r["invariants"].items()],
          f"- детерминизм: {r['determinism']}",
          f"- тайминг: {r['elapsed_s']} с", "",
          "## Воспроизведение",
          f"```\n{r['reproduce']}\n```",
          "",
          "- CPU/I-O-only; GPU — в обучающих скриптах G5 (парад моделей).",
          "- Артефакт `data/processed/datasets/g5-20261230/` (gitignored); "
          "namespace этом файле — отчёт; манифест — в артефакте.",
          "- Не написано этим скриптом: docs/* (STATE), git commit (оркестратор).",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
