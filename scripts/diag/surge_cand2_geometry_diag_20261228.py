"""T-20261228-105 — диагностика геометрии/выхода книги на фиксированном входе G
кандидата-2 (SURGE-3; НЕ кандидат, не test). Вопрос: существует ли (k_sl, tp_rule)
с mean >= 3.0 && val-mean >= 3.0 && worst >= -2.5 && n >= 100 на том же G.

Сетка (пре-рег, до прогона): k_sl x tp_rule x k = {1.5,2,2.5,3} x {4sl,2sl,8pct} x {4,5}
= 24 клетки, allow=M_BOTH, остальное как в батарее (dec 0.65, floor -0.02, cluster).
test не читается (VAL_END_TS 2025-04-23, n_test=0 assert в каждом судье).

Запуск:
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand2_geometry_diag_20261228.py \\
      --score reports\\surge-cand2-chain-20261228.S.npz --out reports\\surge-cand2-geometry-diag-20261228
"""
from __future__ import annotations

import argparse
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
import surge_cand2_accept_20261228 as b     # noqa: E402  (переиспользуем _shared/gate/mask/_run_judge)

KP_SL = (1.5, 2.0, 2.5, 3.0)
TP_RULES = ("4sl", "2sl", "8pct")
KS = (4, 5)
VAL_END = s0.VAL_END
FIRST_VAL_DAY = s0.FIRST_VAL_DAY


def grid() -> list[dict]:
    cells = []
    for k_sl in KP_SL:
        for tr in TP_RULES:
            tp_mult = {"4sl": 4.0, "2sl": 2.0, "8pct": 8.0}[tr]
            for k in KS:
                cells.append(dict(k_sl=k_sl, tp_rule=tr, tp_mult=tp_mult, k=k))
    return cells


def run_one(sh, cell, Gg):
    """Прогон судьи v5 с кастомной геометрией (остальное — как в батарее)."""
    kw = dict(signed=True, k=int(cell["k"]), liq=True, guards=True,
              warmup_days=int(sh["warmup"]), sl=s0.SL_ATR,
              tp_mult=float(cell["tp_mult"]), H=s0.H_CANON, wall_cap=s0.WALL_CANON,
              atr=sh["atr"], k_sl=float(cell["k_sl"]), sl_floor=s0.SL_ATR,
              tp_rule=str(cell["tp_rule"]), risk_sum_cap=0.05, allow=sh["M_BOTH"],
              sizing_dec=0.65, floor_mtd=-0.020, cluster=sh["cluster_of"])
    res = b.judge_hh_v5(sh["panel"], np.array(Gg, dtype=np.float64, copy=True),
                        entry_map=sh["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0
    return res


def cell_report(sh, cell, res) -> dict:
    mo = b.monthly_series(np.asarray(res.eq, float), sh["hidx_dt"],
                          sh["hidx_dt"].min(), VAL_END)
    val_mo = mo[(mo.index >= pd.Timestamp(FIRST_VAL_DAY)) & (mo.index <= pd.Timestamp(VAL_END))]
    bm = b.book_metrics(res, int(cell["k"]))
    em = dict(res.metrics.get("exit_mix", {})) if res.metrics else {}
    tp_share = em.get("tp", 0) / max(len(res.trade_geo), 1)
    return {
        "k_sl": cell["k_sl"], "tp_rule": cell["tp_rule"], "tp_mult": cell["tp_mult"],
        "k": cell["k"],
        "n": int(len(res.trade_geo)),
        "n_attempts": int(res.n_attempts), "n_missed": int(res.n_missed_fill),
        "mean": bm.get("mean_pct"),
        "p5": bm.get("p5_pct"), "worst": bm.get("worst_pct"), "maxdd": bm.get("max_drawdown_pct"),
        "cost_drag": bm.get("cost_drag_pct"),
        "val_mean": float(val_mo.mean()) if len(val_mo) else None,
        "val_n_months": int(len(val_mo)),
        "tp_share": round(tp_share, 4),
        "exit_mix": em,
        "pass_geom": bool(bm.get("mean_pct") is not None and bm["mean_pct"] >= 3.0
                          and (val_mo is not None and len(val_mo)
                               and float(val_mo.mean()) >= 3.0)
                          and bm.get("worst_pct") is not None and bm["worst_pct"] >= -2.5
                          and len(res.trade_geo) >= 100),
    }


def payload_sha(obj: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", default=str(b._DEF_NPZ))
    ap.add_argument("--out", default=str(ROOT / "reports/surge-cand2-geometry-diag-20261228"))
    a = ap.parse_args(argv)

    b._SCORE_PATH = str(pathlib.Path(a.score))
    b._FIXTURE = None
    t0 = time.time()
    sh = b._shared()
    G = np.asarray(sh["G"], dtype=np.float64)
    thr = b.gate_threshold(sh, G, b.DEPLOY_Q)
    Gg = b.mask_gate(G, thr)

    cells = grid()
    assert len(cells) == 24, len(cells)
    rows = []
    for cell in cells:
        res = run_one(sh, cell, Gg)
        rows.append(cell_report(sh, cell, res))

    report = {
        "kind": "T-20261228-105 geometry/exit diagnostic (NOT candidate, NOT test)",
        "score_npz": str(pathlib.Path(a.score)),
        "gate_q": b.DEPLOY_Q, "gate_thr": round(float(thr), 6),
        "n_cells": len(cells),
        "rows": rows,
        "verdict_A": any(r["pass_geom"] for r in rows),
        "max_mean": max((r["mean"] for r in rows if r["mean"] is not None), default=None),
        "max_val_mean": max((r["val_mean"] for r in rows if r["val_mean"] is not None), default=None),
        "n_pass_geom": sum(1 for r in rows if r["pass_geom"]),
        "n_positive": sum(1 for r in rows if (r["mean"] or 0) > 0),
        "n_val_positive": sum(1 for r in rows if (r["val_mean"] or 0) > 0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report["payload_sha256"] = payload_sha({k: v for k, v in report.items()
                                            if k not in ("elapsed_s", "payload_sha256")})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    # markdown
    md = [f"# T-20261228-105 — диагностика геометрии/выхода книги (фикс. вход G кандидата-2)",
          f"payload_sha `{report['payload_sha256'][:8]}…` | gate_q {report['gate_q']} "
          f"(thr {report['gate_thr']}) | n_cells {len(cells)} | elapsed {report['elapsed_s']} s",
          f"verdict_A(∃ pass_geom) **{report['verdict_A']}** | max_mean {report['max_mean']} | "
          f"max_val_mean {report['max_val_mean']} | n_pass_geom {report['n_pass_geom']} | "
          f"n_positive {report['n_positive']} | n_val_positive {report['n_val_positive']}",
          "",
          "| k_sl | tp_rule | k | n | mean | p5 | worst | maxDD | cost | val-mean | TP% | pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['k_sl']} | {r['tp_rule']} | {r['k']} | {r['n']} | {r['mean']} | "
                  f"{r['p5']} | {r['worst']} | {r['maxdd']} | {r['cost_drag']} | "
                  f"{r['val_mean']} | {round(r['tp_share']*100,1)}% | {'YES' if r['pass_geom'] else ''} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("payload_sha256", "verdict_A", "max_mean", "max_val_mean",
                       "n_pass_geom", "n_positive", "n_val_positive", "elapsed_s")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
