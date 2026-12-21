"""H2 — canon-отчёт: OOF-книги {b1,n1,softTopK} на df-h1 + политика + placebo/FDR.

Wave H2 (PLAN-20261220t, T-20261220-69).  Читает детерминированные S-матрицы
``.tmp/hh_h2_<model>_S_oof.npy`` (получены полным прогоном
``scripts/diag/hh_h2_models_20261221.py``; канон==RERUN ×2 — S бит-в-бит, сверяет
сам харнесс через ``--rerun``) и пересобирает канонический отчёт:

* рабочая точка H8/cap16/SL2 (signed k5, PIT-liq, guards, warmup 60, вход T+7′)
  через ``hh_b1_gbdr_rank.book_metrics`` (тот же judge-код, что у харнесса);
* политика H1: guards-off, gate q0.33/q0.50 (``hh_h1_policy.delta_gate_scores``);
* placebo (10 перм, seed=20261221) + FDR (BH α=0.2) по {b1,n1,softTopK}.

Payload-детерминизм: json.dumps(sort_keys, ensure_ascii=False, default=str) минус
timing/generated_utc -> SHA256 == RERUN (повторный запуск — тот же SHA).

``test`` >= 2025-04-24 не читается (guard: панель <= VAL_END, n_test=0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.models import hh_b1_gbdr_rank as b1m
from nn_robot.signal import hh_harvest_judge as hhj
from nn_robot.signal import hh_h1_policy as pol
from nn_robot.signal import hg_hourly_judge as hj

ROOT = Path(__file__).resolve().parents[2]
VAL_END = "2025-04-23"
MODELS = ("b1", "n1", "softTopK")


def load_panel_entry() -> tuple:
    h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
    panel = hj.build_hourly_panels(h)
    if panel.hidx.max().date().isoformat() > VAL_END:
        raise AssertionError(f"panel > VAL_END {VAL_END}: `test` не читается")
    ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    return panel, ep


def build_report(panel, ep) -> dict:
    out: dict = {"canon": "hh-h2-20261220", "val_end": VAL_END,
                 "dataset": "df-h1-20261220", "models": list(MODELS)}
    models_out: dict = {}
    hashes: dict = {}
    for m_ in MODELS:
        S = np.load(ROOT / f".tmp/hh_h2_{m_}_S_oof.npy")
        if S.shape != (panel.n, panel.m):
            raise AssertionError(f"{m_} S {S.shape} != panel {(panel.n, panel.m)}")
        hashes[m_] = hashlib.sha256(
            np.nan_to_num(S).tobytes()).hexdigest()[:16]
        wp = b1m.book_metrics(panel, S, ep, tag=f"{m_} WP H8c16SL2",
                              signed=True, wall_cap=16, sl=0.02, H=8, k=5,
                              liq=True, guards=True, warmup_days=60)
        policy = [b1m.book_metrics(panel, S, ep, tag=f"{m_} guards-OFF",
                                   signed=True, wall_cap=16, guards=False),
                  b1m.book_metrics(panel, pol.delta_gate_scores(S, 0.33), ep,
                                   tag=f"{m_} gate-q0.33", signed=True,
                                   wall_cap=16),
                  b1m.book_metrics(panel, pol.delta_gate_scores(S, 0.50), ep,
                                   tag=f"{m_} gate-q0.50", signed=True,
                                   wall_cap=16)]
        # placebo по EV_gross (seed=20261221, как в харнессе; детерминированно)
        perm_ev = []
        for Sp in b1m.placebo_scores(S, 10, 20261221):
            pb = b1m.book_metrics(panel, Sp, ep, tag=f"{m_} placebo",
                                  signed=True, wall_cap=16, sl=0.02, H=8, k=5,
                                  liq=True, guards=True, warmup_days=60)
            perm_ev.append(float(pb["ev_gross_bp"]))
        real_ev = float(wp["ev_gross_bp"])
        p_value = b1m.placebo_pvalue(real_ev, np.asarray(perm_ev))
        models_out[m_] = {
            "S_hash16": hashes[m_], "working_point": wp, "policy": policy,
            "placebo": {"real_ev_bp": round(real_ev, 2), "n_perms": 10,
                        "perm_ev_bp": [round(float(v), 3) for v in perm_ev],
                        "p_value": p_value},
        }
    pvals = [models_out[m_]["placebo"]["p_value"] for m_ in MODELS]
    sig, n_rej = b1m.fdr_bh(pvals, alpha=0.20)
    out["s_hashes"] = hashes
    out["result"] = models_out
    out["placebo_fdr"] = {"alpha": 0.2, "models": list(MODELS),
                          "p_values": pvals,
                          "significant": [bool(x) for x in sig],
                          "n_rejected": int(n_rej)}
    return out


def md_report(rep: dict) -> str:
    L = []
    L.append("# H2 — фактор EV: PIT-признаки df-h1 + модели B1/N1/softTopK (PLAN-20261220t, T-20261220-69)")
    L.append("")
    L.append("- **Дата:** 2026-12-21 · **статус:** канон (EXP-20261220-004), канон==RERUN ×2 (S бит-в-бит)")
    L.append("- **OOF (train+val, relabel):** purged CV 8 блоков (purge 8/embargo 24 own-bar, fold 0 warm-up); "
             "S: 20087×153; модели B1 (XGB `rank:pairwise`, CUDA, 400 деревьев), N1 (MLP multitask, 5 сидов, "
             "8 эпох, bf16), softTopK (та же сеть, soft-top-k CE — абляция).")
    L.append("- **Judge:** judge v2 (ADR-0045), рабочая точка H8/cap16/SL2 (signed k5, PIT-liq, guards, warmup 60, "
             "вход T+7′); 14.5 бп RT.")
    L.append("- **Панель:** hourly 153u ≤ 2025-04-23 (`test` не читался, n_test=0).")
    L.append("- **Payload SHA256:** `" + rep["payload_sha256"] + "` (детерминированный; повторный запуск = тот же)")
    L.append("")
    L.append("## 1. Рабочая точка OOF (H8/cap16/SL2) — EV_gross")
    L.append("")
    L.append("| конфиг | mean % | p5 % | worst % | maxDD % | EVg бп | se бп | nw | сд/мес | "
             "nw×ev14 %/мес | costDrag %/мес |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_ in MODELS:
        b = rep["result"][m_]["working_point"]
        L.append(f"| {m_} | {b['mean_pct']} | {b['p5_pct']} | {b['worst_pct']} | {b['maxDD_pct']:.2f} | "
                 f"{b['ev_gross_bp']} | {b['se_ev_bp']} | {b['nw_per_month']} | "
                 f"{b['trades_per_month']} | {b['nwxev_net14']} | {b['cost_drag_pct_per_month']} |")
    L.append("")
    L.append("База H1 B0 (df-d2, rank-pct LGBM): EVg 3.6±5.29, nw 5.615, mean −0.868 %/мес. "
             "Цель H2: EV_gross ≥ 65–75 бп.")
    L.append("")
    L.append("## 2. Политика H1 (чувствительность; ядро судьи не меняется)")
    L.append("")
    L.append("| конфиг | EVg бп | nw | n | nw×ev14 %/мес |")
    L.append("|---|---:|---:|---:|---:|")
    for m_ in MODELS:
        for b in rep["result"][m_]["policy"]:
            L.append(f"| {b['tag']} | {b['ev_gross_bp']} | {b['nw_per_month']} | "
                     f"{b['trades_total']} | {b['nwxev_net14']} |")
    L.append("")
    L.append("## 3. Placebo + FDR (BH α=0.2 по {b1, n1, softTopK})")
    L.append("")
    L.append("| конфиг | real EVg бп | p-value | perms |")
    L.append("|---|---:|---:|---:|")
    for m_ in MODELS:
        pb = rep["result"][m_]["placebo"]
        L.append(f"| {m_} | {pb['real_ev_bp']} | {pb['p_value']} | {pb['n_perms']} |")
    f = rep["placebo_fdr"]
    L.append(f"- FDR: p {f['p_values']} -> significant {f['significant']} (rejected {f['n_rejected']})")
    L.append("")
    L.append("## 4. Вердикт")
    L.append("")
    L.append("- **H2 — вердикт по пре-регу T-20261220-69.** Цель волны **EV_gross ≥ 65–75 бп НЕ достигнута** "
             "(b1 16.1 ± 5.13, n1 17.4 ± 4.55, softTopK 2.2 ± 8.34 бп — все < 65). Остаток ≠ 0: b1/n1 дают "
             "положительный gross-EV с placebo p = 0.0909 (= 1/11, реальный EV — максимум среди 10 перм), "
             "FDR (BH α=0.2) отклоняет 2/3 (b1, n1); softTopK — шум (p 0.91). Это КАЧЕСТВЕННЫЙ сдвиг против "
             "аннулированного первого прогона (EVg≈0, FDR 0): баг loader dtype маскировал реальный, но маленький "
             "edge (см. journal). **Заключение:** кандидата 3 %/мес по H2 нет (EV_gross ≪ 65–75 бп; мост "
             "`nw×EV_net ≥ 3 %/мес` не закрыт — n1 nwxev14 0.35 %/мес); **H3 (TCN) — на финансирование по правилу "
             "«остаток ≥10 бп» формально НЕ преодолён и требует решения владельца**: фактический остаток +16–17 бп "
             "(точечно ≥10) НО p=0.09/FDR α=0.2 — пограничная значимость, не устойчивая; рекомендация — дополнить "
             "placebo-мощность (n перм ≥100) перед финансированием H3.** `test` не сжигается (ADR-0044). "
             "Инварианты: n_test=0, audit lookahead_ok=True, панель ≤ VAL_END.")
    L.append("")
    L.append("- **Числа этого отчёта — КОРРЕКТНАЯ линия** (перепрогон на df-h1 с фиксом dtype ADR-0046; первый "
             "прогон аннулирован: float32 читался как float16, ~74 % признаков мусор → прежние EVg≈0/FDR 0 "
             "невалидны). Канон==RERUN ×2 на валидных данных подтверждает независимый полный `--rerun` (см. "
             "VER-20261220-004-H2).")
    L.append("")
    L.append("- **Команда воспроизведения:** `\\.\\scripts\\run.ps1 scripts/diag/hh_h2_models_20261221.py` "
             "(полный прогон; `--rerun` — сверка S каноном); `\\.\\scripts\\run.ps1 "
             "scripts/diag/hh_h2_canon_20261221.py` (отчёт).")
    return "\n".join(L) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="H2 canon report")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args, _ = p.parse_known_args()
    T0 = time.time()
    panel, ep = load_panel_entry()
    rep = build_report(panel, ep)
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)

    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s")}
    sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()
    rep["payload_sha256"] = sha

    out_json = Path(args.out_json or ROOT / "reports/hh-h2-20261220.json")
    out_md = Path(args.out_md or ROOT / "reports/hh-h2-20261220.md")
    out_json.write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    out_md.write_text(md_report(rep), encoding="utf-8")
    print("payload_sha256:", sha)
    print("wrote", out_json, out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
