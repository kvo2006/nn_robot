"""T-20261228-110 — сбор score-файла кандидата-4 `G = mlp70` (frozen, направленный вход).

Источник — read-only frozen `reports/surge-p2-20261225-real-b.S.npz` (key `mlp70`, float64,
shape (20087, 153), CS-центрирован по построению). Кандидат-4: направление = sign(G),
конвикшен/сайзинг = |G| (judge signed=True). NO модуль p_tp-цепочки, NO sign S7, NO новое
обучение (mlp70 обучен в P2/EXP-20261225-002, frozen). Same стуктура coverage, что gbdt70
(finite 1 117 419) -> батарея apples-to-apples к кандидату-3.

Артефакт: `reports/surge-cand4-mlp70.S.npz` (key `G` + провенанс). Reproducible byte-в-байт.

Запуск:
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand4_mlp70_score_20261228.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]

FROZEN_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
OUT_NPZ = ROOT / "reports/surge-cand4-mlp70.S.npz"
KEY = "mlp70"
SHAPE = (20087, 153)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_NPZ))
    ap.add_argument("--frozen", default=str(FROZEN_NPZ))
    a = ap.parse_args(argv)

    frozen = np.load(pathlib.Path(a.frozen))
    if KEY not in frozen.keys():
        raise KeyError(f"{a.frozen} не содержит key '{KEY}': {list(frozen.keys())}")
    G = np.asarray(frozen[KEY], dtype=np.float64)
    if G.shape != SHAPE:
        raise ValueError(f"{KEY} shape {G.shape} != {SHAPE}")
    if not np.isfinite(G).any():
        raise RuntimeError(f"{KEY} не содержит конечных значений")

    prov = {
        "ticket": "T-20261228-110",
        "score": "G = frozen mlp70 (reports/surge-p2-20261225-real-b.S.npz, read-only)",
        "direction": "sign(G) (judge signed=True); conviction/sizing = |G|",
        "no_chain": "без модуля p_tp-цепочки, без sign S7, без нового обучения",
        "frozen_source": str(pathlib.Path(a.frozen)),
        "shape": list(G.shape),
        "n_finite": int(np.isfinite(G).sum()),
        "mean": round(float(np.nanmean(G)), 6),
        "share_gt0": round(float((G[np.isfinite(G)] > 0).mean()), 6),
        "source_mlp70_sha256": sha256_bytes(np.asarray(frozen[KEY]).tobytes()),
    }
    payload_sha = sha256_bytes(
        json.dumps(prov, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    prov["payload_sha256"] = payload_sha

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, G=G, provenance=json.dumps(prov, ensure_ascii=False, indent=1))
    print(json.dumps({"out": str(out), "payload_sha256": payload_sha,
                      "n_finite": int(np.isfinite(G).sum()),
                      "mean": prov["mean"], "share_gt0": prov["share_gt0"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
