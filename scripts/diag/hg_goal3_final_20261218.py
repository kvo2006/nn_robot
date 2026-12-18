"""G4/терминал «план исчерпан» — GOAL-3 (PLAN-20261218p §4 D10, pre-reg T-20261218-59).

Compiles the **terminal record** from the frozen canonical G0/G1/G2 reports
(:mod:`nn_robot.signal.hg_goal3_final`): ``IC_req``/``MDE_80``/``IC_bar``,
best achieved OOF IC, best book, base/daily anchors, wave statuses and the §4
branch reading (D6 -> X5 закрыт -> G4 -> D10).  Checks the ADR-0022 forward
catalog (`data/raw/forward/*/manifest.json status == complete`): 0 sessions
(< 60) -> G4 FAIL by trigger -> «план исчерпан».  No model is recomputed —
numbers come from frozen canons (payload hashes verified, fail-fast on drift).

Determinism: same frozen inputs -> canon == RERUN byte-identical (payload
excludes ``generated_utc`` and ``results.timing_s``).  CPU-only.

Branching per PLAN-20261218p §4: G1 FAIL -> D4 -> G2; G2 FAIL -> D6 -> X5
закрыт (``test`` не сжигать) -> G4; G4 FAIL -> D10 -> «план исчерпан»
(терминальное состояние — конец сессии).

Output: ``reports/hg-goal3-final-20261218.{json,md}``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_goal3_final as hf       # noqa: E402

OUT_J = ROOT / "reports" / "hg-goal3-final-20261218.json"
OUT_MD = ROOT / "reports" / "hg-goal3-final-20261218.md"


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="plumbing only -> .tmp/ (same compile, no git sha variance)")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-goal3-final-20261218-smoke.json" if smoke
                       else "hg-goal3-final-20261218.json")
    out_md = out_dir / ("hg-goal3-final-20261218-smoke.md" if smoke
                        else "hg-goal3-final-20261218.md")

    t0 = time.time()
    results = hf.compile_terminal(ROOT)
    t1 = time.time()

    out = {
        "wave": "G4-FINAL",
        "pre_reg": "T-20261218-59",
        "git_sha": git_sha() if not smoke else "smoke",
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "source": "frozen canons hg-g{0,1,2}-20261218 (payloads verified)",
            "forward_trigger": hf.FORWARD_TRIGGER_SESSIONS,
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    _hashme["results"] = {kk: vv for kk, vv in out["results"].items()
                          if kk != "timing_s"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    results["timing_s"] = {"compile": round(t1 - t0, 1),
                           "total": round(time.time() - t0, 1)}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "wave": "G4-FINAL", "smoke": smoke,
        "terminal": results["terminal"]["state"],
        "branch": results["terminal"]["branch_reading"],
        "ic_bar": results["ic"]["ic_bar"],
        "best_oof_ic": results["ic"]["best_oof_ic"].get("mean_ic"),
        "best_book": (results["best_book"].get("mean"),
                      results["best_book"].get("maxdd"),
                      results["best_book"].get("source")),
        "comp_base": (results["base"]["comp"]["mean"],
                      results["base"]["comp"]["maxdd"]),
        "daily_anchor": results["base"]["daily_anchor"],
        "forward_sessions": results["forward"]["complete_sessions"],
        "g4_pass": results["forward"]["pass_by_trigger"],
        "payload_sha256": out["payload_sha256"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _mm(x):
    return "-" if x is None else f"{x:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# GOAL-3 ревизия 2 — терминальное «план исчерпан» (часовая частота), "
         "pre-reg T-20261218-59 (G4)\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256'][:12]}…` "
             f"(compiled from frozen G0/G1/G2 canons; canon == RERUN)")
    L.append(f"- **Состояние: {r['terminal']['state']}** — "
             f"развилка §4: **{r['terminal']['branch_reading']}**")
    L.append("")
    L.append("## Волны G0–G5 (статусы)")
    L.append("")
    L.append("| волна | pre-reg | статус | итог | ветвление |")
    L.append("|---|---|---|---|---|")
    for k in ("G0", "G1", "G2", "G3", "G4", "G5"):
        w = r["waves"][k]
        L.append(f"| {k} | {w['pre_reg']} | {w['status']} | {w['detail']} | "
                 f"{w['branch_out'] or '—'} |")
    L.append("")
    L.append("## Ключевые числа (frozen каноны)")
    ic = r["ic"]
    bk = r["best_book"]
    L.append("")
    L.append(f"- **IC_req(3.0) = {ic['ic_req_3pct']}** (extrap), "
             f"IC_req(base+0.5) = {ic['ic_req_base_plus_0p5']} (extrap), "
             f"MDE₈₀(IC) = {ic['mde80_ic']} ⇒ **IC_bar = {ic['ic_bar']}** "
             f"= max(MDE₈₀, IC_req/3).")
    L.append(f"- **Лучший достигнутый OOF IC = +{ic['best_oof_ic']['mean_ic']:.4f}** "
             f"({ic['best_oof_ic']['source']}, meets_ic_bar="
             f"{ic['best_oof_ic']['meets_ic_bar']}); разрыв к IC_bar "
             f"= {ic['gap_to_bar']:.4f}.")
    L.append(f"- **Лучшая книга = {_mm(bk['mean'])}/maxDD {bk['maxdd']}** "
             f"({bk['source']}){'; ' + bk['rejected_reason'] if bk.get('rejected_reason') else ''}")
    L.append(f"- База comp **{_mm(r['base']['comp']['mean'])}/"
             f"{r['base']['comp']['maxdd']}** (cost {r['base']['comp']['cost']}, "
             f"пусто {r['base']['comp']['empty']} %, {r['base']['comp']['trades_pm']} сд/мес); "
             f"реверс {_mm(r['base']['reversal']['mean'])}/{r['base']['reversal']['maxdd']}; "
             f"анкор дневной **{_mm(r['base']['daily_anchor']['mean'])}/"
             f"{r['base']['daily_anchor']['maxdd']}** (anchor_ok={r['base']['daily_anchor']['anchor_ok']}).")
    L.append("")
    L.append("## G4 — проверка ADR-0022 (forward-каталог)")
    fw = r["forward"]
    L.append(f"- `{fw['path']}`: exists={fw['exists']}, complete-сессий "
             f"**{fw['complete_sessions']}** (триггер ≥{fw['trigger_sessions']}, "
             f"обучение ≥{fw['training_sessions']}) ⇒ "
             f"**G4 FAIL по триггеру** — {fw['note']}")
    L.append("")
    L.append("## G2 — событийный трек (последний информационный канал)")
    L.append(f"- n_events train/val {r['g2']['n_events_trainval']}, usable "
             f"{r['g2']['n_usable']} ({r['g2']['by_family']}); "
             f"any_scenario_pass={r['g2']['any_scenario_pass']}, "
             f"FDR {r['g2']['fdr_n_tests']} тестов (0 значимых), OOF IC не определён (спарс).")
    L.append("")
    L.append("| сценарий | mean | p5 | maxDD | cost | сд/мес | IC | H3 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in sorted(r["g2"]["scenarios"].items()):
        b = v["book"]
        L.append(f"| {k} | {_mm(b['mean'])} | {_mm(b['p5'])} | {b['maxdd']} | "
                 f"{b['cost']} | {b['trades_pm']} | {v['sparse_ic']} | "
                 f"{'✅' if v['h3_pass'] else '—'} |")
    L.append("")
    L.append(f"## Инварианты и дисциплина\n")
    g = r["gates_evaluated"]
    L.append(f"- n_test_in_aggregates=0: {g['n_test_in_aggregates_zero']}; "
             f"lookahead_ok: {g['lookahead_ok']}; **`test` сожжён: "
             f"{g['test_burned']}** (не читался ни разу).")
    L.append(f"- Живая торговля запрещена: {g['live_trading']}. "
             f"Проверка: {r['verification']}.")
    L.append(f"- {r['terminal']['gate_note']}.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
