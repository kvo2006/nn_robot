"""S2a CLI: rank-buffer + EWMA — удешевление торговли базы `lowturn` (PLAN-20261208e S2a).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261208-12 (зафиксирована ДО прогона).
Промпт §S2a: «Ранговый буфер (держать, пока ранг в 0.25–0.75), EWMA-сглаживание 3–5 дней,
hold 10–15. Сдача: оборот ≤ 0.10/день **и** net-Sharpe ≥ 0.25 в **обоих** сегментах.
Не вышло — записать потолок, идти в S2b.»

Сетка (N_trials=6, зафиксирована до прогона):
    base = `lowturn` (канонический z20); EWMA span ∈ {3,4,5} (past-only, adjust=False,
    ignore_na=True) → ранк внутри дня по el → буфер: long enter rank>0.8 / hold⩾0.25 /
    exit<0.25; short enter rank≤0.2 / hold≤0.75 / exit>0.75; ноги 0.5/0.5 до active-маски;
    транши rolling(hold,min_periods=1) по активным дням; cost 7 бп/сторона.

Правило выбора среди прошедших: min `turn_day_max`, затем max `net_sharpe_mo_min`.
Потолок при FAIL: ячейка с минимальным `turn_day_max` (плюс ячейка с максимальным
`net_sharpe_mo_min`) — записывается в отчёт и леджер волны.

Детерминизм: без RNG/сети; два прогона с одинаковым входом дают байт-идентичный JSON
modulo run_id/git_sha/generated_utc (как S0).  test не читается (hard-mask в
``evaluate_signal``); audit-бит ``n_test_days_read_but_never_used``.

Usage:
    .\\scripts\\run.ps1 scripts\\xsec_s2a.py --report reports/xsec-s2a-<run>.json
    (или напрямую: $env:PYTHONPATH='src'; .\\.venv\\Scripts\\python.exe scripts\\xsec_s2a.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_eval import (XsecJudgeConfig, build_judge_frames,
                                     evaluate_signal, lowrange_signal,
                                     lowturn_signal)
from nn_robot.data.xsec_eval import (BUFFER_EXIT_HIGH, BUFFER_EXIT_LOW,
                                     BUFFER_HOLDS, EWMA_SPANS,
                                     S2A_NETSH_MO_MIN, S2A_TURN_DAY_MAX,
                                     ewma_smooth, rank_buffer_book)

TRIAL = "T-20261208-12"
SIDE_FRAC = 0.20           # entry trigger: long rank>0.8 / short rank<=0.2 (как S0)


def _frame_sha(df: pd.DataFrame) -> str:
    arr = np.ascontiguousarray(df.to_numpy(dtype=float))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _cell_ok(train: dict, val: dict) -> tuple[bool, bool, bool]:
    """Returns (turn_ok, netsh_ok, pass) for one (ewma_span, hold) cell."""
    turn = max(train["turnover_day"], val["turnover_day"])
    nsh = [train.get("net_sharpe_mo"), val.get("net_sharpe_mo")]
    nsh_min = min(x for x in nsh if x is not None)
    turn_ok = turn <= S2A_TURN_DAY_MAX
    netsh_ok = (len(nsh) == 2
                and all(x is not None for x in nsh)
                and nsh_min >= S2A_NETSH_MO_MIN)
    return bool(turn_ok), bool(netsh_ok), bool(turn_ok and netsh_ok)


def main() -> None:
    ap = argparse.ArgumentParser(description="S2a rank-buffer + EWMA (PLAN-20261208e)")
    ap.add_argument("--config", default="configs/xsec_eval.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--cost", type=float, default=None, help="override one-way cost")
    ap.add_argument("--report", default=None, help="output JSON report")
    args = ap.parse_args()

    cfg = XsecJudgeConfig.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.cost is not None:
        cfg.cost_one_way = args.cost

    frames = build_judge_frames(cfg.panel, cfg)
    r_next = frames["r_next"]
    el = frames["el"]
    active = frames["active"]
    seg = frames["seg"]
    months = frames["months"]
    mkt = frames["mkt"]

    base = lowturn_signal(frames["value"], cfg.value_window, cfg.value_min_periods)

    cells = []
    for span in EWMA_SPANS:
        sig = ewma_smooth(base, span)
        for hold in BUFFER_HOLDS:
            book = rank_buffer_book(sig, el, active, hold=hold,
                                    side=SIDE_FRAC,
                                    exit_low=BUFFER_EXIT_LOW,
                                    exit_high=BUFFER_EXIT_HIGH)
            res = evaluate_signal(sig, r_next, el, active, seg, months, mkt,
                                  cost=cfg.cost_one_way, hold=hold,
                                  min_names_for_stat=cfg.min_names_for_stat,
                                  book=book)
            train, val = res["train"], res["val"]
            turn_ok, netsh_ok, ok = _cell_ok(train, val)
            turn = max(train["turnover_day"], val["turnover_day"])
            nsh_present = [x for x in (train.get("net_sharpe_mo"),
                                       val.get("net_sharpe_mo"))
                           if x is not None]
            cells.append({
                "ewma_span": int(span),
                "hold": int(hold),
                "sig_sha256": _frame_sha(sig),
                "book_sha256": _frame_sha(book),
                "train": train,
                "val": val,
                "turn_day_max": round(float(turn), 4),
                "net_sharpe_mo_min": (round(float(min(nsh_present)), 3)
                                      if nsh_present else None),
                "turn_ok": turn_ok,
                "netsh_ok": netsh_ok,
                "pass": ok,
            })

    passed = [c for c in cells if c["pass"]]
    if passed:
        best = min(passed, key=lambda c: (c["turn_day_max"],
                                          -(c["net_sharpe_mo_min"] or -1.0)))
        verdict = "PASS"
    else:
        best = min(cells, key=lambda c: c["turn_day_max"])
        max_sh = max(cells, key=lambda c: c["net_sharpe_mo_min"] or -1.0)
        verdict = "FAIL"

    run_id = make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "trial": TRIAL,
        "panel": cfg.panel,
        "cost_one_way": cfg.cost_one_way,
        "train_end": cfg.train_end,
        "n_test_days_read_but_never_used": int(frames["n_test_days"]),
        "grid": {"base_signal": "lowturn", "ewma_spans": list(EWMA_SPANS),
                 "holds": list(BUFFER_HOLDS),
                 "exit_band": [BUFFER_EXIT_LOW, BUFFER_EXIT_HIGH],
                 "side_frac": SIDE_FRAC, "n_cells": len(cells)},
        "gate": {"turn_day_max": S2A_TURN_DAY_MAX,
                 "net_sharpe_mo_min": S2A_NETSH_MO_MIN},
        "cells": cells,
        "best_cell": {"ewma_span": best["ewma_span"], "hold": best["hold"],
                      "turn_day_max": best["turn_day_max"],
                      "net_sharpe_mo_min": best["net_sharpe_mo_min"]},
    }
    if not passed:
        payload["ceiling"] = {
            "min_turn_day_max": round(min(c["turn_day_max"] for c in cells), 4),
            "max_net_sharpe_mo_min": round(
                max(c["net_sharpe_mo_min"] for c in cells
                    if c["net_sharpe_mo_min"] is not None), 3),
            "min_turn_cell": {"ewma_span": best["ewma_span"],
                              "hold": best["hold"],
                              "train": best["train"], "val": best["val"]},
            "max_sh_cell": {"ewma_span": max_sh["ewma_span"],
                            "hold": max_sh["hold"],
                            "net_sharpe_mo_min": max_sh["net_sharpe_mo_min"]},
        }
    payload["verdict"] = verdict

    report = Path(args.report
                  if args.report else f"reports/xsec-s2a-{run_id}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    _write_md(report.with_suffix(".md"), payload, passed)
    _print_table(payload)
    print(f"report -> {report}  (verdict={verdict})")


def _print_table(payload: dict) -> None:
    print(f"panel={payload['panel']}  cost_one_way={payload['cost_one_way']}  "
          f"train_end={payload['train_end']}  "
          f"test_read_never_used_days={payload['n_test_days_read_but_never_used']}")
    print(f"gate: turn<={payload['gate']['turn_day_max']}/день AND "
          f"netSh>={payload['gate']['net_sharpe_mo_min']} (train AND val)")
    hdr = ("span", "hold", "seg", "rankIC", "mono", "gross bps/d", "turn/d",
           "net Sh")
    print("%-5s %-5s %-6s %8s %7s %12s %7s %8s" % hdr)
    for c in payload["cells"]:
        for segment in ("train", "val"):
            st = c[segment]
            print("%-5d %-5d %-6s %+8.4f %+7.3f %+12.2f %7.4f %+8.3f%s" % (
                c["ewma_span"], c["hold"], segment, st["rank_ic"],
                st["monotonicity"], st["gross_bps_day"], st["turnover_day"],
                st["net_sharpe_mo"], "  <-PASS" if c["pass"] and segment == "val" else ""))
    print("verdict:", payload["verdict"])
    if "ceiling" in payload:
        print("ceiling(FAIL): min_turn_day_max=%.4f max_net_sharpe_mo_min=%.3f"
              % (payload["ceiling"]["min_turn_day_max"],
                 payload["ceiling"]["max_net_sharpe_mo_min"]))


def _write_md(path: Path, payload: dict, passed: list) -> None:
    lines = [f"# xsec-s2a {payload['run_id']}", "",
             f"- **verdict**: `{payload['verdict']}` (trial {payload['trial']})",
             f"- **panel**: `{payload['panel']}`",
             f"- **cost_one_way**={payload['cost_one_way']} **train_end**={payload['train_end']}",
             f"- **git_sha** {payload['git_sha']} / generated {payload['generated_utc']}",
             f"- **test read but never used days**: {payload['n_test_days_read_but_never_used']}",
             f"- **gate done_when**: оборот ≤ {payload['gate']['turn_day_max']}/день "
             f"∧ net-Sharpe ≥ {payload['gate']['net_sharpe_mo_min']} в ОБОИХ сегментах (cost 7 бп).",
             f"- grid: {payload['grid']['n_cells']} cells "
             f"(EWMA spans {payload['grid']['ewma_spans']} × holds {payload['grid']['holds']}), "
             f"exit band {payload['grid']['exit_band']}, side {payload['grid']['side_frac']}.",
             ""]
    lines.append("| span | hold | seg | rankIC | t | mono | gross bps/d | turn/d | "
                 "net Sh | net %/mo | down/up bps | pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in payload["cells"]:
        for segment in ("train", "val"):
            st = c[segment]
            lines.append("| %d | %d | %s | %+.4f | %+.2f | %+.3f | %+.2f | %.4f | "
                         "%+.3f | %+.3f | %+.1f/%+.1f | %s |" % (
                             c["ewma_span"], c["hold"], segment, st["rank_ic"],
                             st["rank_ic_t"], st["monotonicity"],
                             st["gross_bps_day"], st["turnover_day"],
                             st["net_sharpe_mo"], st["net_mean_pct_mo"],
                             st["pnl_bps_down"], st["pnl_bps_up"],
                             "PASS" if c["pass"] else ""))
    lines.append("")
    lines += ["## best / вердикт",
              f"- **best_cell**: span={payload['best_cell']['ewma_span']} "
              f"hold={payload['best_cell']['hold']} "
              f"turn_day_max={payload['best_cell']['turn_day_max']} "
              f"net_sharpe_mo_min={payload['best_cell']['net_sharpe_mo_min']}",
              f"- n passed: {len(passed)} / {payload['grid']['n_cells']}"]
    if "ceiling" in payload:
        ce = payload["ceiling"]
        lines += ["", "## ceiling (FAIL — измеренный потолок, переход в S2b)",
                  f"- min_turn_day_max = {ce['min_turn_day_max']} (тр#≤{payload['gate']['turn_day_max']})",
                  f"- max_net_sharpe_mo_min = {ce['max_net_sharpe_mo_min']} (тр#≥{payload['gate']['net_sharpe_mo_min']})",
                  f"- min-turn cell: span={ce['min_turn_cell']['ewma_span']} "
                  f"hold={ce['min_turn_cell']['hold']}",
                  f"- max-sh cell: span={ce['max_sh_cell']['ewma_span']} "
                  f"hold={ce['max_sh_cell']['hold']} "
                  f"net_sharpe_mo_min={ce['max_sh_cell']['net_sharpe_mo_min']}"]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
