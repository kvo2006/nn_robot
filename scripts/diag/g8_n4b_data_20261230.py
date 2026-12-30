r"""N4b (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N4, Ч.2) — препроцессор
сырых часовых own-последовательностей для set transformer.

Для каждого слота s (строки панельной сетки g5-20261230, union-слоты 20087) и
каждого имени (153) строит окно **T=96 последних баров панельной сетки до слота
включительно** (строки [s−95, s]; PIT: информация as-of close слота; NaN-маска
где у имени нет бара — ``valid`` канал). Каналы (сырые, fold-нормализация в
харнессе по fit-статистикам — строгий PIT):

    0 ret_1h     = ln(C_s) − ln(C_{s−1})   (собственный бар; NaN если нет пред.)
    1 log_level  = ln(C_s)                 (adjusted close, див-коррекция внутри)
    2 range_f    = (H_s − L_s) / C_s       (внутрибарный размах)
    3 hour       = slot_hour / 24          (час торгового дня, одинаков для всех)
    4 vol_log    = ln(1 + V_s)             (часовой объём)
    5 valid      = 1 если бар конечен, иначе 0 (маска)

Источники — frozen-атрибуты g5-панели (``g5_shared_20261230.load_g5()``:
adjusted close/high/low + ``vol``), не читается test/буфер (assert
day.max ≤ 2025-04-23). Вывод — float16 memmap ``.tmp/n4b_seq/X.dat``
(n=20087, m=153, T=96, C=6) + мета-файл. CPU-only, детерминировано.

Запуск (Windows PowerShell):
    .\\scripts\\run.ps1 scripts\\diag\\g8_n4b_data_20261230.py
"""
from __future__ import annotations

import argparse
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

import g5_shared_20261230 as g5s  # noqa: E402

OUT_DIR = ROOT / ".tmp/n4b_seq"
N_T = 96                     # окно (строк панельной сетки)
N_C = 6                       # каналов
DT = np.float16
CHANNELS = ["ret_1h", "log_level", "range_f", "hour", "vol_log", "valid"]


def build() -> dict:
    t0 = time.time()
    d = g5s.load_g5()
    p = d["panel"]                       # adjusted HourlyPanel
    n, m = int(p.n), int(p.m)
    assert n == 20087 and m == 153, (n, m)
    vol = np.asarray(d["vol"], dtype=np.float64)
    C = np.asarray(p.close, dtype=np.float64)
    H = np.asarray(p.high, dtype=np.float64)
    L = np.asarray(p.low, dtype=np.float64)
    hour = np.asarray(p.slot_hour, dtype=np.float64) / 24.0

    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.log(C)
    ret = np.full_like(logc, np.nan)
    ret[1:, :] = logc[1:, :] - logc[:-1, :]
    logc = np.where(np.isfinite(logc), logc, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rng = (H - L) / C
        vol_l = np.log1p(vol)
    valid = np.isfinite(C).astype(np.float32)

    # (n, m, C) каналы
    chan = np.stack([np.where(np.isfinite(ret), ret, 0.0),
                     logc, np.where(np.isfinite(rng), rng, 0.0),
                     np.broadcast_to(hour[:, None], (n, m)).copy(),
                     np.where(np.isfinite(vol_l), vol_l, 0.0),
                     valid], axis=-1)             # (n, m, 6)
    # NaN-маркер: канал valid=0 отмечает невалидные бары
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dat = OUT_DIR / "X.dat"
    shape = (n, m, N_T, N_C)
    X = np.memmap(dat, dtype=DT, mode="w+", shape=shape)
    pad = np.zeros((N_T - 1, m, N_C), dtype=np.float32)
    pad[:, :, 5] = 0.0                              # валид=0 для пэддинга
    buf = np.concatenate([pad, chan.astype(np.float32)], axis=0)   # (n+T-1, m, C)
    for s in range(n):
        X[s] = np.transpose(buf[s:s + N_T], (1, 0, 2)).astype(DT)
    X.flush()
    del X, buf, chan

    # NA/маска статистика
    Xr = np.memmap(dat, dtype=DT, mode="r", shape=shape)
    small = np.asarray(Xr[::400, :, :, :], dtype=np.float32)   # контроль-выборка
    del Xr
    meta = {
        "script": "g8_n4b_data_20261230",
        "plan": "PLAN-20261230 N4b (T-20261230-N4, spec research/N4-targets-and-models-spec-20261230.md)",
        "n_slots": int(n), "n_names": int(m), "T": N_T, "C": N_C,
        "channels": CHANNELS,
        "window": "панельная сетка rows [s−95, s] включ. (PIT as-of close слота); "
                  "NaN→0 + valid=0 mask",
        "val_end_assert": "day.max ≤ 2025-04-23 (n_test=0)",
        "dtype": str(np.dtype(DT)),
        "file_sha256": __import__("hashlib").sha256(
            Path(dat).read_bytes()).hexdigest(),
        "size_mb": round(Path(dat).stat().st_size / 1e6, 1),
        "chan_small_sample": {
            "mean": {CHANNELS[j]: round(float(np.nanmean(small[:, :, :, j])), 5)
                     for j in range(N_C)},
            "valid_share": round(float(np.mean(small[:, :, :, 5] > 0.5)), 5),
        },
        "elapsed_s": round(time.time() - t0, 1),
        "git_sha": None,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    import subprocess
    try:
        meta["git_sha"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    meta = build()
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
