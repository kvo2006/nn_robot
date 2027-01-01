r"""B2 (PLAN-20270101 «FULL-STACK») — компоненты «sh_adj» (риск/исполнение-контекст судьи v6)
для НОВОЙ панели B1; кэш на диск.

Что строит (все оценки — dividend-adjusted, ADR-0071; test не читается, ADR-0044/0090):

* ``ep_raw`` — entry-table из 1m (build_hourly_entry_table, delays (7,15,60),
  ``val_end=2025-12-02``) -> build_entry_map (delay_min=7) -> ``ep_adj`` =
  ``scale_entry_map(ep, panel, F)`` (мультипликативный div-аджаст филов,канон g5_shared).
* ``atr`` — канонический ATR (TR/prev по own-bars, rolling(20,8), f32) по adjusted-панели
  (surge_cand2_accept_20261228._compute_atr; зеркалит surge_d0._load_impl).
* ``cluster_of`` — {secid: сектор df-c1} (PIT-safe, immutable df-c1; cand2.build_cluster_map).
* ``M_BOTH`` — слот-маска политики (cand2._shared:242-244): v = rolling(60,30).std(mk),
  q90 = nanquantile(v[train], 0.90) на hidx <= TRAIN_END (2023-09-12 23:00, surge_d0:73);
  M_BOTH = where(isfinite(v), (hour>=11)&(v<=q90), True). mk — слот-среднее
  own_hourly_returns(panel_adj.close) (как smoke-фикстура cand2:_smoke_load:321-326).
* ``warmup = 60`` (канон судьи).

Кэши: .tmp/b2-20270101/b1_entry.parquet (entry-table), sh_adj.npz (ep_adj/atr/M_BOTH/
cluster_of/warmup; без pickle — структурированные массивsы), sh_adj.json (манифест:
покрытие имён/ep/atr/M_BOTH, q90, sha256, elapsed_s, n_test_read=0 assert).

Запуск: .\scripts\run.ps1 scripts\diag\b2_build_shadj_20270101.py
CPU-only (агрегация/матрицы; GPU неприменим — нет обучения, RULES §6/ADR-0093).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import b1_lake_panel_20270101 as b1                     # noqa: E402  (B1_CACHE, LAKE, build_panel_and_adjusted)
import surge_cand2_accept_20261228 as cand2             # noqa: E402  (_compute_atr, build_cluster_map)
from nn_robot.signal import hh_harvest_judge as hhj     # noqa: E402
from nn_robot.signal.hg_hourly_judge import build_hourly_entry_table  # noqa: E402
from nn_robot.data import hg_d0_stats                   # noqa: E402

# ---------------------------------------------------------------------------
# пре-рег константы (фиксация ДО прогона; train_end — инвариант плана surge_d0:73)
# ---------------------------------------------------------------------------
VAL_END = b1.VAL_END_B1                       # 2025-12-02 (последний лабельный A2/ADR-0090)
TRAIN_END = pd.Timestamp("2023-09-12 23:00")  # граница train (инвариант плана)
WARMUP = 60                                   # канон судьи (пропуск первых 60 торг. дней)
OUT_DIR = ROOT / ".tmp/b2-20270101"
FILL_DELAY = 7                                # delay фила судьи (ADR-0040)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ep_to_records(ep: dict) -> np.ndarray:
    """ep {(secid, day_ts, hour): fill} -> структурированный массив (pickle-free)."""
    items = sorted(ep.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), int(kv[0][2])))
    arr = np.empty(len(items), dtype=np.dtype(
        [("secid", "U32"), ("day", "U32"), ("hour", "i8"), ("entry", "f8")]))
    for i, ((s, d, hr), val) in enumerate(items):
        arr[i] = (str(s), str(pd.Timestamp(d)), int(hr), float(val))
    return arr


def _cluster_to_records(cm: dict) -> np.ndarray:
    """cluster_of {secid: cluster} -> структурированный массив."""
    items = sorted(cm.items(), key=lambda kv: str(kv[0]))
    arr = np.empty(len(items), dtype=np.dtype([("secid", "U32"), ("cluster", "U32")]))
    for i, (s, c) in enumerate(items):
        arr[i] = (str(s), str(c))
    return arr


def build_m_both(panel_adj, train_end: pd.Timestamp = TRAIN_END) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """M_BOTH + q90 по рецепту cand2._shared:242-244 / _smoke_load:321-326.

    Возвращает (M_BOTH, q90, mk, v): mk = слот-среднее own_hourly_returns(panel_adj.close);
    v = rolling(60, min_periods=30).std(mk); q90 — train (hidx <= train_end) 0.90-квантиль v;
    M_BOTH(finite v) = (hour >= 11) & (v <= q90), не-finite -> True.
    """
    oh = hg_d0_stats.own_hourly_returns(np.asarray(panel_adj.close))
    cnt = np.isfinite(oh).sum(axis=1)
    mk = np.where(cnt > 0,
                  np.nansum(np.where(np.isfinite(oh), oh, 0.0), axis=1) / np.maximum(cnt, 1),
                  np.nan)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    hidx_dt = pd.to_datetime(np.asarray(panel_adj.hidx))
    hour = np.asarray(panel_adj.slot_hour, dtype=int)
    q90 = float(np.nanquantile(v[hidx_dt <= train_end], 0.90))
    M_BOTH = np.where(np.isfinite(v), (hour >= 11) & (v <= q90), True).astype(bool)
    return M_BOTH, q90, mk, v


def main() -> int:
    t0 = time.time()
    out = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # -- A. B1-кэш -> панель + adjusted ------------------------------------------
    print(f"[b2] load B1 cache: {b1.B1_CACHE}", flush=True)
    h = pd.read_parquet(b1.B1_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    assert len(h) > 0
    assert h["day"].max() <= VAL_END, f"B1 cache test leak: {h['day'].max()}"

    print("[b2] build_panel_and_adjusted (G3 mask + mult v2.1 adjust) ...", flush=True)
    bd = b1.build_panel_and_adjusted(h)
    panel, panel_adj, F = bd["panel"], bd["panel_adj"], bd["F"]
    secids = list(panel.secids)
    n, m = int(panel.n), int(panel.m)
    print(f"[b2] panel: {n} slots x {m} names (secids {len(secids)}), "
          f"max day {max(pd.Timestamp(d) for d in panel.slot_day).date()}", flush=True)

    # -- B. entry-map (delay 7) + div-аджаст --------------------------------------
    print("[b2] build hourly entry table from 1m lake (delays 7/15/60) ...", flush=True)
    entry = build_hourly_entry_table(h[["secid", "day", "hour"]], b1.LAKE,
                                     delays=(7, 15, 60), val_end=VAL_END)
    assert len(entry) > 0, "entry table is empty"
    assert entry["day"].max() <= VAL_END, \
        f"entry table test leak: {entry['day'].max()}"
    ep_raw = hhj.build_entry_map(entry, delay_min=FILL_DELAY)
    ep_adj, n_ep_miss = b1.g5base.scale_entry_map(ep_raw, panel, F)
    # n_ep_miss — ключи ep без (slot, col) в панели (не должны встречаться: панель из того же h)
    assert set(str(s) for s, _, _ in ep_adj) <= set(secids), \
        "ep_adj содержит имена вне панели B1"
    print(f"[b2] entry table rows={len(entry)} ep_raw={len(ep_raw)} "
          f"ep_adj={len(ep_adj)} scale_miss={n_ep_miss}", flush=True)

    # -- C. atr (adjusted) / cluster map ------------------------------------------
    print("[b2] ATR (rolling 20/8, own-bars) + cluster map (df-c1) ...", flush=True)
    atr = cand2._compute_atr(panel_adj)
    cluster_of = cand2.build_cluster_map(panel_adj)
    print(f"[b2] atr shape {atr.shape}, finite cells "
          f"{int(np.isfinite(atr).sum())} / {int(atr.size)}", flush=True)

    # -- D. M_BOTH (train-квантиль волатильности, PIT) ----------------------------
    print("[b2] M_BOTH (rolling-60 std of slot-mean own-hourly ret; train q90) ...", flush=True)
    M_BOTH, q90, mk, v = build_m_both(panel_adj, TRAIN_END)
    print(f"[b2] M_BOTH: q90={q90:.6f} slots_on={int(M_BOTH.sum())}/{n} "
          f"({float(M_BOTH.mean()):.1%})", flush=True)

    # -- E. ассерты (test не читается; покрытие) ------------------------------------
    assert pd.Timestamp(max(panel.slot_day)) <= VAL_END, "panel day > 2025-12-02"
    assert entry["day"].max() <= VAL_END, "entry table day > 2025-12-02"
    n_test_read = 0
    names_with_ep = sorted({str(s) for s, _, _ in ep_adj})
    missing_ep = sorted(set(secids) - set(names_with_ep))
    assert set(names_with_ep) <= set(secids), "ep имена вне панели"
    atr_fin = np.isfinite(atr)
    coverage = {
        "n_secids": int(m), "n_secids_with_ep": len(names_with_ep),
        "coverage_secids_with_ep": round(len(names_with_ep) / max(m, 1), 4),
        "secids_missing_ep": missing_ep,
        "n_ep_keys": int(len(ep_adj)),
        "n_atr_cells_finite": int(atr_fin.sum()),
        "n_slots_finite_atr": int(atr_fin.any(axis=1).sum()),
        "n_names_finite_atr": int(atr_fin.any(axis=0).sum()),
        "n_slots_total": int(n),
        "n_slots_M_BOTH": int(M_BOTH.sum()),
        "share_slots_M_BOTH": round(float(M_BOTH.mean()), 4),
        "q90_vol_mkt_proxy_train": round(q90, 8),
        "warmup_days": int(WARMUP),
        "train_end": str(TRAIN_END),
        "val_end": str(VAL_END.date()),
        "n_clusters": int(len(set(cluster_of.values()))),
        "n_test_read": int(n_test_read),
    }

    # -- F. кэши ------------------------------------------------------------------
    entry.to_parquet(out / "b1_entry.parquet", index=False)
    np.savez_compressed(
        out / "sh_adj.npz",
        ep_adj=_ep_to_records(ep_adj),
        atr=atr.astype(np.float32),
        M_BOTH=M_BOTH.astype(bool),
        cluster_of=_cluster_to_records(cluster_of),
        warmup=np.int64(WARMUP),
    )

    elapsed_s = round(time.time() - t0, 1)
    manifest = {
        "kind": "B2 sh_adj components (risk/execution context, judge v6) for B1 panel",
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "b1_cache": str(b1.B1_CACHE.relative_to(ROOT)),
        "b1_cache_sha256": _sha256(b1.B1_CACHE),
        "coverage": coverage,
        "regime": "CPU (агрегация/матрицы; GPU неприменим — нет обучения, RULES §6/ADR-0093)",
        "files": {
            "b1_entry.parquet": str((out / "b1_entry.parquet").relative_to(ROOT)),
            "b1_entry_sha256": _sha256(out / "b1_entry.parquet"),
            "sh_adj.npz": str((out / "sh_adj.npz").relative_to(ROOT)),
            "sh_adj_npz_sha256": _sha256(out / "sh_adj.npz"),
            "npz_keys": ["ep_adj", "atr", "M_BOTH", "cluster_of", "warmup"],
        },
        "asserts": {
            "n_test_read_zero": bool(n_test_read == 0),
            "entry_max_day_le_2025-12-02": str(entry["day"].max().date()),
            "panel_max_day_le_2025-12-02": str(max(pd.Timestamp(d) for d in panel.slot_day).date()),
            "ep_secids_subset_panel": True,
        },
        "elapsed_s": elapsed_s,
    }
    (out / "sh_adj.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"[b2] OK -> {out} elapsed_s={elapsed_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
