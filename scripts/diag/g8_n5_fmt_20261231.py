r"""Рендер markdown-отчёта N5 из reports/g8-n5-book-20261231.json.

Запуск (после книги):
    .\scripts\run.ps1 scripts\diag\g8_n5_fmt_20261231.py
Пишет: reports/g8-n5-book-20261231.md (рядом с json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports/g8-n5-book-20261231"


def _num(v, nd=3) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if abs(v) < 1e5 else f"{v:.{nd}e}"
    return str(v)


def stats_row(s: dict) -> str:
    return (f"| mean | {_num(s.get('mean_pct'),3)} %/мес |\n"
            f"| p5 | {_num(s.get('p5'),2)} % |\n"
            f"| worst | {_num(s.get('worst'),2)} % |\n"
            f"| std | {_num(s.get('std'),3)} % |\n"
            f"| maxDD | {_num(s.get('maxDD'),2)} % |\n"
            f"| сделок | {s.get('n')} (T/мес {_num(s.get('T'),3)}, {_num(s.get('tpm'),2)}/мес) |\n"
            f"| cost | {_num(s.get('cost'),3)} %/мес (c {_num(s.get('c_bp'),2)} бп/сд.) |\n"
            f"| r_w | {_num(s.get('r_w_bp'),2)} бп/сделку |\n"
            f"| ev_bp | {_num(s.get('ev_bp'),2)} бп |\n"
            f"| occupancy / flat | {_num(s.get('occupancy'),2)} / {_num(s.get('flat_share'),3)} |\n"
            f"| n_missed / n_test | {s.get('n_missed')} / {s.get('n_test')} |")


def by_year_table(by: dict) -> str:
    rows = ["| год | сделок | mean %/мес | T | r_w бп |",
            "|---|---:|---:|---:|---:|"]
    for y in range(2019, 2026):
        v = by.get(str(y))
        if not v:
            continue
        rows.append(f"| {y} | {v['n']} | {_num(v['mean_pct'],3)} | "
                    f"{_num(v['T'],3)} | {_num(v['r_w_bp'],2)} |")
    return "\n".join(rows)


def verdict_lines(v: dict) -> list[str]:
    labels = {
        "mean_ge_3": "mean ≥ 3.0 %/мес",
        "p5_ge_neg3": "p5 ≥ −3",
        "worst_ge_neg3": "worst ≥ −3",
        "maxDD_ge_neg10": "maxDD ≥ −10",
        "ci_lb_gt_0": "CI LB > 0",
        "T_le_6_9": "T ≤ 6.9 (cost ≤ 1.0)",
        "cost_le_1_0": "cost ≤ 1.0 %/мес",
        "oof_5yrs_ge100_each": "OOF ≥100 сд./год в ≥5 лет",
    }
    return [f"- {'✓' if v[k] else '✗'} {lab}" for k, lab in labels.items()]


def render(o: dict) -> list[str]:
    L: list[str] = []
    A = L.append
    A("# N5 — книга и объект (PLAN-20261230 рев.3, T-20261230-N5)")
    A("")
    A(f"**Скор (зафиксирован до книги):** `{o['score']}` (sha256 `{o['score_sha256']}`) — "
      f"GBDT-эталон после «NN снят числом» (ADR-0076). **Политика:** {o['policy']}.")
    A(f"**Автор/окружение:** git `{o.get('git')}` · seed {o.get('seed')} · smoke {o.get('smoke')} · "
      f"n_test=0 (assert) · dividend-adjusted (ADR-0071) · панель ≤2025-04-23.")
    A("")
    A("## 1. Книга судьи v6 на `trend_ret_8`")
    A("")
    b = o["books"]["k4"]
    A(f"**k=4 (основная).**")
    A("")
    A(stats_row(b["stats"]))
    A("")
    A("**CI месячного mean (bootstrap):**")
    A("")
    A(f"- n_months {b['ci_lb']['n_months']} · mean {b['ci_lb']['mean']} · std {b['ci_lb']['std']}")
    A(f"- LB95 boot {b['ci_lb']['lb95_boot']} · LB95 t {b['ci_lb']['lb95_t']} · pass LB>0: "
      f"{'✓' if b['ci_lb']['pass_lb_gt0'] else '✗'}")
    A("")
    A("**By-year (OOF cvext 2019–2025):**")
    A("")
    A(by_year_table(b["by_year"]))
    A("")
    A(f"**OOF годы с ≥100 сделок:** {b['oof_years_ge100']['n_years']}/7 ("
      f"{', '.join(str(y) for y in b['oof_years_ge100']['years'])})")
    A("")
    A("**Эпохи (книги k=4):**")
    A("")
    ep = o["books"]["k4_epoch"]
    for kk in ("early_2019_2023", "late_2024_2025"):
        e = ep.get(kk)
        if e:
            A(f"- {e['years']}: n {e['n_trades']} · mean {_num(e['mean_pct'],3)} %/мес · "
              f"T {_num(e['T'],3)} · r_w {_num(e['r_w_bp'],2)} бп · IC h24 {_num(e['ic_h24_mean'],4)}")
    if ep.get("t_mean_diff"):
        t = ep["t_mean_diff"]
        A(f"- t(mean 19–23 vs 24–25): {t['t']} (p {t['p']}, n {t['n1']}/{t['n2']})")
    A("")
    t1 = o["books"]["k1_top1"]
    A(f"**k=1 (top-1, потолок ранга):** mean {_num(t1['stats']['mean_pct'],3)} %/мес · "
      f"r_w {_num(t1['stats']['r_w_bp'],2)} бп · n {t1['stats']['n']} · rw24 {_num(t1['rw_2024'],2)} · "
      f"rw25 {_num(t1['rw_2025'],2)}")
    k5 = o["books"].get("k5_sprav")
    if k5:
        A(f"**k=5 (справка плана):** mean {_num(k5['stats']['mean_pct'],3)} %/мес · "
          f"r_w {_num(k5['stats']['r_w_bp'],2)} бп · n {k5['stats']['n']} · "
          f"maxDD {_num(k5['stats']['maxDD'],2)} %")
    A("")
    st = o["books"]["k4_stress"]
    A(f"**Стресс-слиппедж +20 бп RT (cost_bp {st['cost_bp_side']}/сторону, k=4):** "
      f"mean {_num(st['stats']['mean_pct'],3)} %/мес · r_w {_num(st['stats']['r_w_bp'],2)} бп · "
      f"n {st['stats']['n']} · T {_num(st['stats']['T'],3)}")
    A("")
    A("## 2. Контроль N1 (тот же скор)")
    A("")
    cc = o["control_check"]
    A(f"ожидалось {cc['expected']} · получено {cc['got']} · r_w24–25 {_num(cc['rw2425'],2)} "
      f"(ожид. 33.73) · **контроль {'PASS' if cc['pass_'] else 'FAIL'}**")
    A("")
    A(f"**Парity book_raw ≡ mod.book (EvalContext):** {'✓' if o['parity_bookraw_vs_ev']['pass_'] else '✗'}")
    A("")
    A("## 3. Фон и множественные сравнения")
    A("")
    pl = o.get("placebo")
    if pl:
        A(f"**Placebo (n={pl['n_perm']}, per-slot перестановка):** null mean "
          f"{pl['null_mean_mean']}±{pl['null_mean_sd']} %/мес, null r_w {_num(pl['null_rw_mean'],2)}±"
          f"{_num(pl['null_rw_sd'],2)} бп · obs mean {pl['obs_mean']} (z {pl['z_mean']}) · "
          f"obs r_w {pl['obs_rw']} (z {_num(pl['z_rw'],2)}) · z>4: "
          f"{'✓' if pl.get('pass_z_gt4') else '✗'}")
    ds = o.get("dsr")
    if ds:
        A(f"**DSR (deflated Sharpe):** sharpe_monthly {ds['sharpe_monthly']} · n_obs {ds['n_obs']} · "
          f"n_trials(семейство) {ds['n_trials']} · SR* {ds['sr_star']} · PSR {ds['psr']} · "
          f"PSR95 {ds['psr_95_gate']} · pass(PSR>0.5): {'✓' if ds['pass_dsr'] else '✗'}")
    fa = o.get("family_audit", {})
    if "pbo" in fa:
        pb = fa["pbo"]
        if pb.get("skip"):
            A(f"**PBO (CSCV):** skip — {pb.get('reason')}")
        else:
            A(f"**PBO (CSCV):** n_family {pb['n_family']} × {pb['n_years']} лет · "
              f"PBO≤0.5 {pb['PBO_le_0_5']} · PBO<0.5 {pb['PBO_lt_0_5']} · "
              f"pass(PBO<0.5): {'✓' if pb.get('pass_pbo') else '✗'}")
    if "fdr" in fa:
        fd = fa["fdr"]
        if fd.get("skip"):
            A(f"**FDR (BH):** skip — {fd.get('reason')}")
        else:
            A(f"**FDR (BH, α={fd.get('alpha')}):** n_scores {fd['n_scores']} · "
              f"значимо {fd['n_significant']}")
    if "error" in fa:
        A(f"**family audit error:** {fa['error']}")
    A("")
    A("## 4. Вердикт приёмки")
    A("")
    A("\n".join(verdict_lines(o["verdict"])))
    A("")
    A(f"**CANDIDATE = {'ДА' if o['candidate'] else 'НЕТ'}** · {o['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); живая торговля запрещена; при FAIL — следующий рычаг меню L1–L12.")
    return L


def main() -> int:
    o = json.loads(Path(str(REP) + ".json").read_text("utf-8"))
    Path(str(REP) + ".md").write_text("\n".join(render(o)) + "\n", encoding="utf-8")
    print(f"-> {REP}.md (candidate={o['candidate']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
