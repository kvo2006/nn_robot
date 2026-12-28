"""Пере-замер книг после исправления единиц риск-капа (ADR-0067, 2026-12-29).

Что делает (CPU, read-only по данным, пишет только отчёт):
1. Для 4 замороженных скоров (оракул Y_book, gbdt70, mlp70, cand2-цепочка) прогоняет
   frozen-батарею judge v5 в двух режимах: ``risk_cap_nav=False`` (унаследованный, = канон)
   и ``risk_cap_nav=True`` (исправленный: кап/пол от текущего NAV).
2. Считает книгу, веса (доля NAV на входе), сегменты train/val и «арифметику»
   ``mean ≈ T × r_net`` где T — месячный оборот в NAV.
3. Пишет ``reports/sizer-fix-20261229.{json,md}``.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_sizer_fix_20261229.py --out reports\\sizer-fix-20261229
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
TRAIN_END = pd.Timestamp("2023-09-12")
VAL_END = pd.Timestamp("2025-04-23")

SCORES = [
    ("oracle_Ybook", "reports/surge-b0-book-target-20261228-oracle.S.npz"),
    ("gbdt70", "reports/surge-cand3-gbdt70.S.npz"),
    ("mlp70", "reports/surge-cand4-mlp70.S.npz"),
    ("cand2_chain", "reports/surge-cand2-chain-20261228.S.npz"),
]
CFG = dict(k=4, q=0.85, dec=0.65, floor=-0.02, mask="both", k_sl=2.0)


def _battery():
    spec = importlib.util.spec_from_file_location("cand2_battery", str(BATTERY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cand2_battery"] = mod
    spec.loader.exec_module(mod)
    return mod


def _judge(b, sh, cfg, G, risk_cap_nav: bool):
    from nn_robot.signal.surge_judge_v5 import judge_hh_v5

    kw = dict(signed=True, k=int(cfg["k"]), liq=True, guards=True,
              warmup_days=int(sh["warmup"]), sl=b.s0.SL_ATR, tp_mult=4.0,
              H=b.s0.H_CANON, wall_cap=b.s0.WALL_CANON, atr=sh["atr"],
              k_sl=float(cfg["k_sl"]), sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh["M_BOTH"], sizing_dec=cfg["dec"],
              floor_mtd=cfg["floor"], cluster=sh["cluster_of"], risk_cap_nav=bool(risk_cap_nav))
    res = judge_hh_v5(sh["panel"], np.array(G, dtype=np.float64, copy=True),
                      entry_map=sh["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    return res


def _book_stats(res, sh) -> dict:
    m = res.metrics
    eq = np.asarray(res.eq, dtype=float)
    hidx = sh["hidx_dt"]
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / eq[s0], np.nan)
    dt = pd.Series([hidx[i] for i in s0])
    is_val = (dt > TRAIN_END).to_numpy()
    n_m = max(int(m["months"]), 1)
    T = float(np.nansum(frac) / n_m)
    r_net = float(np.nanmean(r)) if len(r) else 0.0
    out = dict(
        mean_pct=m["monthly_mean_pct"], p5=m["monthly_p5_pct"], worst=m["monthly_worst_pct"],
        std=m["monthly_std_pct"], maxDD=m["max_drawdown_pct"], n=m["trades_total"],
        tpm=m["trades_per_month"], ev_bp=m["ev_per_trade_bp"], cost=m["cost_drag_pct_per_month"],
        final_eq=m["final_equity"],
        avg_frac_Nav=round(float(np.nanmean(frac)), 4) if len(frac) else None,
        med_frac_Nav=round(float(np.nanmedian(frac)), 4) if len(frac) else None,
        turnover_T_Nav_per_month=round(T, 3), r_net_pct=round(r_net * 100, 3),
        mean_from_T_r=round(T * r_net * 100, 3), exit_mix=m["exit_mix"],
    )
    for lab, mask in (("train", ~is_val), ("val", is_val)):
        if mask.any():
            out[f"{lab}_n"] = int(mask.sum())
            out[f"{lab}_ev_bp"] = round(float(np.nanmean(r[mask]) * 1e4), 1)
            out[f"{lab}_frac"] = round(float(np.nanmean(frac[mask])), 4)
            out[f"{lab}_wr_bp"] = round(float(np.nanmean(frac[mask] * r[mask]) * 1e4), 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/sizer-fix-20261229")
    args = ap.parse_args()
    t0 = time.time()
    b = _battery()
    results: dict = {}
    prov: dict = {}
    for name, rel in SCORES:
        path = ROOT / rel
        if not path.exists():
            print(f"SKIP {name}: нет {rel}")
            continue
        b._SCORE_PATH = str(path)
        b._shared.cache_clear()          # lru_cache(maxsize=1) читает _SCORE_PATH (EXP-008)
        sh = b._shared()
        G = np.load(path)["G"]
        thr = b.gate_threshold(sh, G, CFG["q"])
        Gdep = b.mask_gate(G, thr)
        belu_col = sh["panel"].secids.index("BELU") if "BELU" in sh["panel"].secids else None
        for drop_belu in (False, True):
            Gd = Gdep.copy()
            if drop_belu and belu_col is not None:
                Gd[:, belu_col] = np.nan      # BELU 2024-08-22: не скорректировано дробление
            for flag in (False, True):
                res = _judge(b, sh, CFG, Gd, flag)
                key = f"{name}|risk_cap_nav={flag}|noBELU={int(drop_belu)}"
                results[key] = _book_stats(res, sh)
                prov[key] = {"score_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "thr_q85": round(float(thr), 6)}
                print(key, json.dumps(results[key], ensure_ascii=False))
    out = dict(kind="ADR-0067 re-measure (risk cap units fix)", cfg=CFG,
               train_end=str(TRAIN_END.date()), val_end=str(VAL_END.date()),
               n_test_read=0, results=results, provenance=prov,
               elapsed_s=round(time.time() - t0, 1))
    payload = json.dumps(out, sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Sizer fix re-measure (ADR-0067) — judge v5, k=4/dec=0.65/floor −2 %/q=0.85",
          f"payload `{out['payload_sha256']}` · n_test=0 · CPU {out['elapsed_s']} s", "",
          "| скор | режим | noBELU | mean %/мес | p5 | worst | maxDD | n | tpm | EV бп | доля NAV | T NAV/мес | final eq |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in results.items():
        nm, flag, nb = k.split("|")
        md.append(f"| {nm} | {'fix' if 'True' in flag else 'legacy'} | {nb.split('=')[1]} | {v['mean_pct']} | "
                  f"{v['p5']} | {v['worst']} | {v['maxDD']} | {v['n']} | {v['tpm']} | {v['ev_bp']} | "
                  f"{v['avg_frac_Nav']} | {v['turnover_T_Nav_per_month']} | {v['final_eq']} |")
    md += ["", "## Сегменты (доля NAV / EV на сделку / w·r на сделку), бп", "",
           "| скор | режим | noBELU | train | val |", "|---|---|---|---|---|"]
    for k, v in results.items():
        nm, flag, nb = k.split("|")
        f = lambda p: (f"{v.get(p+'_frac')} / {v.get(p+'_ev_bp')} / {v.get(p+'_wr_bp')}"
                       if v.get(p + "_frac") is not None else "—")
        md.append(f"| {nm} | {'fix' if 'True' in flag else 'legacy'} | {nb.split('=')[1]} | "
                  f"{f('train')} | {f('val')} |")
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
