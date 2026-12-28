"""T-20261228-110 — A1-батарея кандидата-4 `G = mlp70` (направленный вход).

Тонкая обёртка над ЗАМОРОЖЕННОЙ батареей (`surge_cand2_accept_20261228`), ИДЕНТИЧНА
обёртке кандидата-3 (`surge_cand3_gbdt70_accept_20261228`): переиспользуется ВСЯ логика
(сетка, gate/inner/NEXT, placebo/FDR/PBO/nested-k/conc/SL-worst/cost-stress/margin),
меняются только: score-файл (`--score`), метаданные отчёта (эксперимент, пре-рег
T-20261228-110) и имя out-файлов. Формулы, вороны, судья, сплит — идентичны T-104/T-107.
Нового обучения нет (mlp70 frozen из P2).

Запуск (канон и RERUN дают payload_sha256 ==):
  .\\scripts\\run.ps1 scripts\\diag\\surge_cand4_mlp70_accept_20261228.py \\
      --score reports\\surge-cand4-mlp70.S.npz --out reports\\surge-cand4-mlp70-accept-20261228
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import pandas as pd                                    # noqa: E402
import surge_a1_accept_20261227 as a1                  # noqa: E402
import surge_cand2_accept_20261228 as b                # noqa: E402

DEF_NPZ = ROOT / "reports/surge-cand4-mlp70.S.npz"
EXP = "surge-cand4-mlp70-accept-20261228"
TKT = "T-20261228-110"


def _md(report, payload) -> str:
    z = a1._py(report)
    L = [
        f"# {EXP} — приёмка кандидата-4 `G=mlp70` ({TKT})",
        "",
        f"- payload_sha256: `{payload}` · elapsed_s: {z['elapsed_s']} · score_path: {z['score_path']} · "
        f"n_test_read: {z['splits']['n_test_read']}",
        "",
        "## Вердикт",
        f"- {z['verdict']}",
        f"- маргин: `{json.dumps(z['margin'], ensure_ascii=False)}`",
        f"- gate_pass={z['margin_verdict']['gate_pass']} · inner_pass={z['margin_verdict']['inner_pass']} · "
        f"next_pass={z['margin_verdict']['next_pass']} · failures=`{z['margin_verdict']['failing']}`",
        "",
        "## Deployment",
        f"- `{json.dumps(z['deployment'], ensure_ascii=False)}` · гейты train-q: `{json.dumps(z['gate_thresholds'], ensure_ascii=False)}`",
        "",
        "## Кандидат (канон, deployment)",
        f"- книга: `{json.dumps(z['canon']['book'], ensure_ascii=False)}`",
        f"- сегменты: train `{json.dumps(z['canon']['segments']['train'], ensure_ascii=False)}` · "
        f"val `{json.dumps(z['canon']['segments']['val'], ensure_ascii=False)}`",
        f"- by-year: `{json.dumps({k: v['mean'] for k, v in z['canon']['by_year'].items()}, ensure_ascii=False)}` "
        f"(+)= {z['canon']['by_year_n_positive']}/{sum(1 for v in z['canon']['by_year'].values() if v['mean'] is not None)}",
        f"- месяц<−3%: {z['canon']['months_lt_3pct']} · скрины: `{json.dumps(z['screens'], ensure_ascii=False)}`",
        f"- CI LB (B={z['canon']['ci']['B']}): {z['canon']['ci']['lb']} · missed {z['canon']['n_missed']}/{z['canon']['n_attempts']}",
        "",
        "## Placebo + FDR + PBO",
        f"- placebo p(deployment)={z['placebo']['p_deployment']} (n={z['placebo']['n_perm']}) · per_config=`{json.dumps(z['placebo']['per_config'], ensure_ascii=False)}`",
        f"- FDR: significant={z['fdr']['significant']} · q_bh_min={z['fdr']['q_bh_min']}",
        f"- PBO (CSCV): `{json.dumps(z['pbo'], ensure_ascii=False)}`",
        "",
        "## Nested-k (4 train-фолда, q=0.85)",
        f"- k_f_list=`{z['nested_k']['k_f_list']}` · mode={z['nested_k']['k_mode']} · stable_in_45={z['nested_k']['stable_in_45']}",
        "",
        "## NEXT-блоки",
        f"- cluster: `{json.dumps(z['next']['cluster'], ensure_ascii=False)}`",
        f"- concentration: `{json.dumps(z['next']['concentration'], ensure_ascii=False)}`",
        f"- SL worst-fill: `{json.dumps(z['next']['sl_worst'], ensure_ascii=False)}`",
        f"- month-block placebo: `{json.dumps(z['next']['month_block_placebo'], ensure_ascii=False)}`",
        "",
        "## Cost-стресс (RT бп)",
        f"- `{json.dumps({k: v for k, v in z['stress'].items() if v.get('mean') is not None}, ensure_ascii=False)}`"
        f" · gate(20 бп RT): mean≥2.7 ∧ n≥100",
        "",
        "## Аудит",
        f"- `{json.dumps(z['audit'], ensure_ascii=False)}`",
        "",
        f"> ПРИМЕЧАНИЕ: кандидат-4 — ЧИСТЫЙ направленный вход `G=mlp70` (frozen P2), канонический "
        "протокол батареи T-104 (только score-файл и метаданные; обёртка идентична T-107). "
        "test не читается (n_test=0, ADR-0044).",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", default=str(DEF_NPZ))
    ap.add_argument("--out", default=str(ROOT / "reports" / EXP))
    ap.add_argument("--placebo-n", type=int, default=b.PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--sl-fill", choices=("worst", "marker"), default="worst")
    a = ap.parse_args(argv)

    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает гейт 'placebo >= 100'")
    if not pathlib.Path(a.score).exists():
        raise FileNotFoundError(f"--score не найден: {a.score} (сначала сборка скор-файла)")

    report = b.run_experiment(score_path=a.score, n_workers=a.n_workers,
                              use_pool=True, placebo_n=a.placebo_n, sl_fill=a.sl_fill)
    report["experiment"] = EXP
    report["pre_reg_ticket"] = TKT
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    payload = a1._payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    out = pathlib.Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(a1._py(report), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(a1._py(_ph), sort_keys=True, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".md").write_text(_md(report, payload), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "deployment": a1._py(report["deployment"]),
        "canon_book": a1._py(report["canon"]["book"]),
        "segments": a1._py(report["canon"]["segments"]),
        "by_year": a1._py({k: v["mean"] for k, v in report["canon"]["by_year"].items()}),
        "ci_lb": report["canon"]["ci"]["lb"],
        "placebo_p": report["placebo"]["p_deployment"],
        "fdr_q_min": report["fdr"]["q_bh_min"],
        "pbo": a1._py(report["pbo"]),
        "nested_k": a1._py({"k_f": report["nested_k"]["k_f_list"],
                            "mode": report["nested_k"]["k_mode"]}),
        "stress20": report["stress"].get("rt20.0"),
        "margin": a1._py(report["margin"]),
        "margin_pass": report["margin_verdict"]["pass"],
        "audit": a1._py(report["audit"]),
        "verdict": report["verdict"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"), out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
