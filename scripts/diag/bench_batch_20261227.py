"""Бенчмарк батч-векторизации книги (ADR-0057, 2026-12-27): CPU-batch vs GPU.

Пишет ``reports/bench-batch-20261227.{json,md}``:
 (1) один проход argsort 20 087 слотов;
 (2) batch-screen 128 пермутаций x 5 k (= 640 «прогонов») — numpy-вектор;
 (3) stateful-цикл 20 087 слотов x B=256 конфигов — numpy vs torch-CUDA.

CPU ~40 с (GPU-часть — только замер). df-h1, ≤ VAL_END, n_test=0.
Запуск: $env:PYTHONPATH="src;scripts"; .\\scripts\\run.ps1 scripts/diag/bench_batch_20261227.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "diag"):
    sys.path.insert(0, str(p))
import surge_d0_20261224 as s0  # noqa: E402

R: dict = {"generated_by": "scripts/diag/bench_batch_20261227.py", "dataset": "df-h1-20261220",
           "n_test_read": 0}
panel, ep, S_n1, idx_p, fn_p, tn_p, fi_p, ti_p, X_p, Y_p, orc, ret24m, mk, atr = s0._load()
S = {k: v.astype(np.float32) for k, v in np.load(
    ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}
g = S["gbdt70"]
fin = np.isfinite(g)
n, m = g.shape
R["shape"] = [int(n), int(m)]
print("slots", n, "names", m)

t0 = time.time()
mu = np.nanmean(g, axis=1, keepdims=True)
order = np.argsort(-np.where(fin, np.abs(g - mu), -1.0), axis=1, kind="stable")
R["argsort_s"] = round(time.time() - t0, 3)

rng = np.random.default_rng(20261225)
B = 128
perm = np.stack([rng.permutation(m) for _ in range(B)])
rows = np.arange(n)[None, :, None]
t0 = time.time()
for kk in (1, 2, 3, 5, 8):
    idx = perm[:, order[:, :kk]]
    vals = ret24m[rows, idx]
    d = np.nanmean(vals, axis=(1, 2))
R["batch_screen_128perm_x5k_s"] = round(time.time() - t0, 3)
R["batch_screen_runs"] = 640

Bc = 256
state = np.zeros((Bc, m), dtype=np.float32)
lvl = np.zeros((Bc, m), dtype=np.float32)
C = np.nan_to_num(np.asarray(panel.close, dtype=np.float32), nan=1.0)
t0 = time.time()
ar = np.arange(Bc)[:, None]
for s in range(2, n):
    px = C[s][None, :]
    state = np.where((px <= lvl) & (state != 0), 0.0, state)
    cand = np.where(state == 0, np.abs(g[s])[None, :], -1.0)
    top = np.argpartition(-cand, 3, axis=1)[:, :3]
    state[ar, top] = 1.0
    lvl[ar, top] = px[0, top] * 0.98
R["numpy_stateful_20k_x_B256_s"] = round(time.time() - t0, 2)
R["numpy_ms_per_run"] = round(R["numpy_stateful_20k_x_B256_s"] / Bc * 1000, 1)
try:
    import torch
    R["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if torch.cuda.is_available():
        dev = "cuda"
        gp = torch.tensor(np.nan_to_num(g, nan=0.0), device=dev)
        Cp = torch.tensor(C, device=dev)
        st = torch.zeros((Bc, m), device=dev)
        lv = torch.zeros((Bc, m), device=dev)
        at = torch.arange(Bc, device=dev)[:, None]
        zeros = torch.zeros_like(st)
        torch.cuda.synchronize()
        t0 = time.time()
        for s in range(2, n):
            px = Cp[s][None, :]
            st = torch.where((px <= lv) & (st != 0), zeros, st)
            cand = torch.where(st == 0, gp[s].abs()[None, :], torch.full_like(st, -1.0))
            top = torch.topk(cand, 3, dim=1).indices
            st[at, top] = 1.0
            lv[at, top] = px[0, top] * 0.98
        torch.cuda.synchronize()
        R["cuda_stateful_20k_x_B256_s"] = round(time.time() - t0, 2)
except Exception as exc:  # noqa: BLE001
    R["gpu_error"] = repr(exc)[:200]

R["judge_single_s_per_run"] = 0.8
R["projection_25200_runs"] = {
    "judge_serial_h": round(25200 * 0.8 / 3600, 1),
    "numpy_batch_min": round(25200 / Bc * R["numpy_stateful_20k_x_B256_s"] / 60, 1),
    "with_8_procs_min": round(25200 / Bc * R["numpy_stateful_20k_x_B256_s"] / 60 / 8, 1),
    "screen_layer_min": round(25200 / 640 * R["batch_screen_128perm_x5k_s"] / 60, 2),
}
out = ROOT / "reports/bench-batch-20261227"
out.with_suffix(".json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")
lines = ["# bench-batch-20261227 — CPU-batch vs GPU для книги судьи (ADR-0057)", "",
         "```json", json.dumps(R, indent=1, ensure_ascii=False), "```", ""]
out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1))
