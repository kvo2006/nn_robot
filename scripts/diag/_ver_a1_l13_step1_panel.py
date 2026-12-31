"""A1 (VER-20261231-L13) step 1: панель/сплит + провенанс скоров + независимый rv_60.

Проверки:
  P1: max(day) <= 2025-04-23, split 'test' отсутствует (n_test=0) по index.parquet.
  P2: провенанс всех 5 .S.npz (canon + C/A/B/D): ticket/T-arm/shape/n_finite.
  P3: независимый пересчёт rv_60 = own rolling std ret_1h (окно 60, minp 20, вкл. текущий
      бар, по own-последовательности имени) из frozen features.raw; сверка на случайных
      10000 строках (допуск exact — сравнение как float64 против float32-колонки).

CPU-only (GPU не нужен — только data-memmap + numpy/pandas).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/diag"))
sys.path.insert(0, str(ROOT / "src"))

import g5_dataset_20261230 as G5D  # noqa: E402  (быстрый импорт: только чистые константы)

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
CVEXT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"
L13_SCORES = ROOT / "reports/_ver_a1_l13-scores"
G5T_SCORES = ROOT / "reports/_ver_a1_g5t-scores"
CANON = G5T_SCORES / "trend_ret_8_xgb_md6_lr03_n800.S.npz"

# --- P3 независимый пересчёт rv_60 (без использования каких-либо функций L13) ---
def build_ret1h_matrix(idx: pd.DataFrame, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RET1H (20087,153) float64 из колонки ret_1h (idx 0) по index + rv_60 (idx 5)."""
    n_slots, n_names = 20087, 153
    r1 = np.full((n_slots, n_names), np.nan, dtype=np.float64)
    rv = np.full((n_slots, n_names), np.nan, dtype=np.float64)
    sr = idx["slot_row"].to_numpy(np.int64)
    nc = idx["name_col"].to_numpy(np.int64)
    r1[sr, nc] = np.asarray(X[:, 0], dtype=np.float64)
    rv[sr, nc] = np.asarray(X[:, 5], dtype=np.float64)
    return r1, rv


def own_rolling_std_recomputed(RET1H: np.ndarray, window: int = 60, minp: int = 20) -> np.ndarray:
    """Независимая реконструкция _own_rolling_std: rolling.std ddof=1 по own-подину."""
    n, m = RET1H.shape
    out = np.full((n, m), np.nan, dtype=np.float64)
    for j in range(m):
        col = RET1H[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        sub = pd.Series(col[own])
        out[own, j] = sub.rolling(window, minp).std().to_numpy()
    return out


def main() -> int:
    man = json.loads((DATASET_DIR / "manifest.json").read_text("utf-8"))
    mn2 = json.loads((CVEXT_DIR / "manifest.json").read_text("utf-8"))
    print(f"g5 payload      : {man['payload_sha256']}")
    print(f"cvext payload   : {mn2['payload_sha256']}")

    idx = pd.read_parquet(DATASET_DIR / "index.parquet")
    n_obs = int(man["N_obs"])
    X = np.memmap(DATASET_DIR / "features.raw", dtype=np.float32, mode="r",
                  shape=(n_obs, int(man["n_features"])))

    # P1 панель / сплит
    day = pd.to_datetime(idx["day"])
    panel_max = str(pd.Timestamp(day.max()).date())
    n_test = int((idx["split"] == "test").sum())
    print(f"[P1] n_obs={n_obs}  max(day)={panel_max}  n_test={n_test}  "
          f"split_vals={sorted(idx['split'].unique().astype(str))}")
    ok1 = (pd.Timestamp(panel_max) <= pd.Timestamp("2025-04-23")) and (n_test == 0)

    # P2 провенанс скоров
    print("\n[P2] провенанс .S.npz:")
    paths = {"canon": CANON,
             "C": L13_SCORES / "C_ctrl_raw.S.npz",
             "A": L13_SCORES / "A_target_rn.S.npz",
             "B": L13_SCORES / "B_feats_rn.S.npz",
             "D": L13_SCORES / "D_target_feats_rn.S.npz"}
    provs = {}
    for k, p in paths.items():
        z = np.load(p, allow_pickle=True)
        keys = list(z.files)
        G = z["G"]
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        prov = json.loads(z["provenance"].item())
        provs[k] = prov
        print(f"  {k:5s} {p.name:32s} keys={keys} G={G.shape} n_finite={int(np.isfinite(G).sum())} "
              f"sha128={sha}")
        print(f"         ticket={prov.get('ticket')} arm={prov.get('arm')} target={prov.get('target')} "
              f"feats={prov.get('feats')} rv_floor={prov.get('rv_floor')} "
              f"ratios={prov.get('derived_ratios')}")
    def oof_sha(p):
        return hashlib.sha256(np.load(p, allow_pickle=True)["oof"].astype(np.float64)
                              .tobytes()).hexdigest()[:16]
    zc_c = np.load(paths["C"], allow_pickle=True)
    zca = np.load(paths["canon"], allow_pickle=True)
    print(f"   oof_sha128 C   = {oof_sha(paths['C'])}")
    print(f"   oof_sha128 canon={oof_sha(paths['canon'])}")
    print(f"   oof C == canon (parity, та же модель/таргет/фичи): {oof_sha(paths['C']) == oof_sha(paths['canon'])}")

    # P3 независимый rv_60
    print("\n[P3] независимый пересчёт rv_60 (own rolling std ret_1h, окно60/minp20):")
    r1, rv_col = build_ret1h_matrix(idx, X)
    rv_rec = own_rolling_std_recomputed(r1)
    rng = np.random.default_rng(20261231)
    sample = rng.choice(n_obs, size=10000, replace=False)
    sr = idx["slot_row"].to_numpy(np.int64)
    nc = idx["name_col"].to_numpy(np.int64)
    got = rv_rec[sr[sample], nc[sample]]
    exp = np.asarray(X[sample, 5], dtype=np.float64)
    fin = np.isfinite(got) & np.isfinite(exp)
    n_fin = int(fin.sum())
    diff = np.abs(got[fin] - exp[fin])
    rel = diff / np.maximum(np.abs(exp[fin]), 1e-12)
    print(f"   конечных из 10000: {n_fin}")
    print(f"   max|del|={float(diff.max()):.3e}  max|del/exp|={float(rel.max()):.3e}  "
          f"n_exact={int((diff == 0).sum())} / {n_fin}")
    # допуск: float32-колонка → сходимость до ~1e-7 (relative)
    ok3 = bool(n_fin > 5000 and float(rel.max()) < 1e-5)

    # сводка
    out = dict(panel_max=panel_max, n_test=n_test, ok_panel=bool(ok1),
               scores=provs, ok_rv60=bool(ok3),
               rv60_check=dict(n_fin=n_fin, max_abs_delta=float(diff.max()),
                               max_rel_delta=float(rel.max()), n_exact=int((diff == 0).sum())))
    out_path = ROOT / "reports/_ver_a1_l13_step1_panel.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out_path}")
    print(f"IТОГ P1(панель)={'PASS' if ok1 else 'FAIL'}  P3(rv60)={'PASS' if ok3 else 'FAIL'}")
    return 0 if (ok1 and ok3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
