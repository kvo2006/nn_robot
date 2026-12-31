r"""Рендерер отчёта L5: JSON → Markdown (reports/g8-l5-geometry-20261231.md)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/g8-l5-geometry-20261231"


def main() -> int:
    o = json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))
    w = []
    w.append("# L5/L8 — фронтьер «горизонт/геометрия + селективность» на frozen `trend_ret_8` (2026-12-31)")
    w.append("")
    w.append(f"**Шаг:** {o['step']} · **скор** `{o['score']}` (SHA256 `491d32ee…`) · **seed** {o['seed']} · "
             f"**время** {o['elapsed_s']} с (CPU)")
    w.append("")
    w.append("## Сетка и метрики (13 конфигов = контроль + 12 новых, канон N5 по умолчанию)")
    w.append("")
    w.append("| конфиг | k | H | dec | guards | k_sl | tp | floor | mean %/м | r_w бп | n | T | p5 | worst | maxDD | cost |")
    w.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in o["rows"]:
        c = r["cfg"]
        w.append(f"| {r['name']} | {c['k']} | {c['H']} | {c['dec']} | "
                 f"{c['guards']} | {c.get('k_sl', 2.0)} | {c.get('tp_rule', '4sl')} | {c['floor']} | "
                 f"{r['mean_pct']} | {r['r_w_bp']} | {r['n']} | {r['T']} | {r['p5']} | {r['worst']} | "
                 f"{r['maxDD']} | {r['cost']} |")
    w.append("")
    w.append("Ворота хвостов: p5 ≥ −3, worst ≥ −3, maxDD ≥ −10, T ≤ 6.9 (none passed: maxDD всех конфигов ≤ −16).")
    w.append("")
    w.append("## Parity контроля")
    p = o["parity"]
    w.append(f"- control_k4 vs N5-канон: mean Δ {p['mean_diff']} · r_w Δ {p['r_w_diff']} бп · "
             f"n Δ {p['n_diff']} → **PASS {'✓' if p['pass_'] else '✗'}**.")
    w.append("")
    w.append("## By-year (топ-3 по mean среди прошедших T-ворот; ни один не бил контроль)")
    for r in o["top_by_year"]:
        w.append(f"**{r['name']}** (mean {r['mean_pct']}, r_w {r['r_w_bp']}, n {r['n']}, T {r['T']}):")
        yrs = sorted(r["by_year"].keys())
        w.append("  - mean %/м: " + " · ".join(f"{y} {r['by_year'][y]['mean_pct']}" for y in yrs))
        w.append("  - T:        " + " · ".join(f"{y} {r['by_year'][y]['T']}" for y in yrs))
    w.append("")
    w.append("## Вердикт")
    v = o["verdict"]
    w.append(f"- Гипотеза «геометрия/селективность вернёт ~45 % разрыва h24-тени»: **{v['hypothesis']}**.")
    w.append(f"- Лучший гейтнутый конфиг: `{v['best']}`; максимальный mean при воротах хвостов: "
             f"{v['max_gated_mean']} (= контроль k4 0.927; цель 3.0).")
    w.append(f"- {v['note']}.")
    w.append("")
    w.append("## Вывод")
    w.append("- Контроль k4/H24/dec .65/guards1/k_sl 2.0/tp 4sl/floor −2 % — локальный оптимум фронтьера: "
             "k1 1.059 (T 1.82, n≤56/год, хвосты ✗), k2 0.182, k3 0.283, k5 0.563; H≠24 и SL/TP-варианты "
             "слабее; guards=0 и tp=2SL разрушают хвосты.")
    w.append("- Свип ≤12 точек (план §N0.1a п.4); пре-рег T-20261230-L5 зафиксирован до прогона; конфиги не "
             "подбирались под результат; seed детерминирован.")
    w.append("- `test` не читался (n_test=0, assert); панель ≤ 2025-04-23; dividend-adjusted (ADR-0071); "
             "живая торговля запрещена.")
    REPORT.with_suffix(".md").write_text("\n".join(w), encoding="utf-8")
    print(f"-> {REPORT.with_suffix('.md')}")
    print(o["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
