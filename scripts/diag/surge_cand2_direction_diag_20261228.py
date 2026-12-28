"""T-20261228-106 (AMEND-2) — диагностика направленности p_tp/входов на OOF/val (SURGE-3; НЕ кандидат, не test).

Мера — де-центрированная (канонический смысл sign(s-mu)*ret): D@8 = mean(ret|top-8 per slot) - mean(ret|all per slot);
raw mean(top-8) — справочно (несёт бета-рынка; val-сегмент падающий: mean(all) = -26.65 бп vs train +1.06 бп).
CI — bootstrap B=2000 по per-slot де-центрированным топ-8 слайсам (seed 20261228).
test не читается (val_end 2025-04-23), frozen не меняется.

Запуск:
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand2_direction_diag_20261228.py \\
      --score reports\\surge-cand2-chain-20261228.S.npz --out reports\\surge-cand2-direction-diag-20261228
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0              # noqa: E402
import surge_cand2_accept_20261228 as b     # noqa: E402

DS = ROOT / "data/processed/datasets/df-c1-20261225"
SCORES = ("p_tp", "p_tp_1minus", "gbdt70", "G_cand2", "conviction", "c_full",
          "p_inplay*p_tp", "p_mag*p_tp", "qv_pred", "rv_next")
KS = (4, 5, 8)
K_CI = 8
B_BOOT = 2000
SEED = 20261228
VAL_END = s0.VAL_END


def load_targets_h8() -> np.ndarray:
    """(n, m) ret_net_h8 (net of cost) from targets.raw + index.parquet."""
    idx = pd.read_parquet(DS / "index.parquet")
    tg = np.fromfile(DS / "targets.raw", dtype=np.float32).reshape(-1, 12)
    ret = np.full((int(idx.slot_row.max()) + 1, int(idx.name_col.max()) + 1), np.nan)
    ret[idx["slot_row"].to_numpy(), idx["name_col"].to_numpy()] = tg[:, 2]
    return ret


def per_slot_stat(s: np.ndarray, ret: np.ndarray, mask: np.ndarray,
                  k: int, which: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-slot дельты: для каждого слота (top/bottom-k mean − all mean), raw mean sel.
    Канонический D@8 `mean(sign(s−μ)·ret по top-8)` — равный вес слота (per-slot), НЕ pooled."""
    dels, raws = [], []
    for j in range(s.shape[1]):
        ok = mask[:, j] & np.isfinite(s[:, j]) & np.isfinite(ret[:, j])
        if ok.sum() < k:
            continue
        idx = np.argsort(s[ok, j])
        pick = idx[-k:] if which == "top" else idx[:k]
        sel = ret[ok, j][pick]
        allv = ret[ok, j]
        dels.append(float(np.nanmean(sel)) - float(np.nanmean(allv)))
        raws.append(float(np.nanmean(sel)))
    return (np.asarray(dels) if dels else np.array([])), \
           (np.asarray(raws) if raws else np.array([]))


def das8(s, ret, mask, k, which):
    dels, raws = per_slot_stat(s, ret, mask, k, which)
    if not dels.size:
        return None, None, 0
    return round(float(np.nanmean(dels)) * 1e4, 1), \
           round(float(np.nanmean(raws)) * 1e4, 1), len(dels)


def boot_ci_cent(s, ret, mask, k, seed):
    """95% CI де-центрированного mean(top-k)-mean(all) по слотам."""
    rng = np.random.default_rng(seed)
    deltas = []
    for j in range(s.shape[1]):
        ok = mask[:, j] & np.isfinite(s[:, j]) & np.isfinite(ret[:, j])
        if ok.sum() < k:
            continue
        idx = np.argsort(s[ok, j])
        deltas.append(float(np.nanmean(ret[ok, j][idx[-k:]])) - float(np.nanmean(ret[ok, j])))
    if not deltas:
        return None, None
    deltas = np.asarray(deltas)
    diffs = np.empty(B_BOOT)
    for i in range(B_BOOT):
        diffs[i] = float(deltas[rng.integers(0, len(deltas), len(deltas))].mean())
    return round(float(np.quantile(diffs, 0.025)) * 1e4, 1), \
           round(float(np.quantile(diffs, 0.975)) * 1e4, 1)


def payload_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", default=str(ROOT / "reports/surge-cand2-chain-20261228.S.npz"))
    ap.add_argument("--out", default=str(ROOT / "reports/surge-cand2-direction-diag-20261228"))
    a = ap.parse_args(argv)

    b._SCORE_PATH = str(pathlib.Path(a.score))
    b._FIXTURE = None
    t0 = time.time()
    sh = b._shared()
    G = np.asarray(sh["G"], dtype=np.float64)
    hidx_dt = sh["hidx_dt"]
    _npz = np.load(pathlib.Path(a.score))
    _g = {k: np.asarray(_npz[k], dtype=np.float64)
          for k in ("p_tp", "gbdt70", "conviction", "c_full", "p_inplay",
                    "p_mag", "qv_pred", "rv_next")}
    ret = load_targets_h8()

    cov = np.isfinite(G)
    M_BOTH = sh["M_BOTH"]
    row_val = np.greater(hidx_dt, np.datetime64(sh["train_end"]))[:, None]
    msk = cov & M_BOTH[:, None]
    val_mask = msk & row_val
    train_mask = msk & ~row_val

    rows = []
    for name in SCORES:
        if name == "G_cand2":
            s = G
        elif name == "p_tp_1minus":
            s = 1.0 - _g["p_tp"]
        elif name == "p_inplay*p_tp":
            s = _g["p_inplay"] * _g["p_tp"]
        elif name == "p_mag*p_tp":
            s = _g["p_mag"] * _g["p_tp"]
        else:
            s = _g[name]
        for k in KS:
            dt, raw, nt = das8(s, ret, val_mask, k, "top")
            db, raw_b, nb = das8(s, ret, val_mask, k, "bot")
            ci = boot_ci_cent(s, ret, val_mask, K_CI, SEED) if k == K_CI else (None, None)
            rows.append(dict(score=name, k=int(k),
                             d8_cent=dt, d8_raw=raw, n_top=int(nt),
                             d8bot_cent=db, d8bot_raw=raw_b, n_bot=int(nb),
                             ci_lo=ci[0], ci_hi=ci[1]))

    # B/C-справка: gbdt70 на train (де-центрированно)
    g_s = _g["gbdt70"]
    gtop, _, gt_n = das8(g_s, ret, train_mask, 8, "top")
    rows.append(dict(score="gbdt70 (train, справка)", k=8, d8_cent=gtop, d8_raw=None,
                     n_top=int(gt_n), d8bot_cent=None, d8bot_raw=None, n_bot=0,
                     ci_lo=None, ci_hi=None))

    report = {
        "kind": "T-20261228-106 (AMEND-2) p_tp direction diagnostic (NOT candidate, NOT test)",
        "score_npz": str(pathlib.Path(a.score)),
        "val_seg": f"[{sh['first_val_day']}, {VAL_END}]",
        "mask": "coverage & M_BOTH", "seed": SEED, "B_boot": B_BOOT,
        "measure": "de-centered D@8 (mean(top-8)-mean(all|slot)); raw=справка (бета рынка)",
        "val_all_mean_bp": round(float(np.nanmean(ret[val_mask])) * 1e4, 2),
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    report["payload_sha256"] = payload_sha({k: v for k, v in report.items()
                                            if k not in ("elapsed_s", "payload_sha256")})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    md = [f"# T-20261228-106 (AMEND-2) — направленность p_tp/входов (val-сегмент), де-центрированная мера",
          f"payload_sha `{report['payload_sha256'][:8]}…` | val [{report['val_seg']}] | mask {report['mask']} "
          f"| val mean(all) {report['val_all_mean_bp']} бп | seed {SEED} | B {B_BOOT}",
          "",
          "| score | k | D@8 cent (бп) | D@8 raw (бп) | D@8bot cent | CI(top−all) (бп) | n |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['score']} | {r['k']} | {r['d8_cent']} | {r['d8_raw']} | {r['d8bot_cent']} | "
                  f"{r['ci_lo']}…{r['ci_hi']} | {r['n_top']} |")
    md.append("")
    md.append("Критерии (пре-рег): A(p_tp направленный) — D@8 cent>0, CI∌0, D@8bot≤0; "
              "B(p_tp только conviction) — cent≈0 или bot>0; C(gbdt70 val≈0 при train>0). "
              "Мера де-центрированная; raw — справочно.")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"payload_sha256": report["payload_sha256"], "rows_n": len(rows),
                      "elapsed_s": report["elapsed_s"], "val_all_mean_bp": report["val_all_mean_bp"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
