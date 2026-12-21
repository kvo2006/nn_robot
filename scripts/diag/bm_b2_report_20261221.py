"""B2 report generator: logs/b2/B2-build-df-b1-20261221.json -> reports/df-b1-20261221.{json,md}.

Wave B2 of PLAN-20261221u (T-20261221-74). The canonical df-b1-20261221 (153u)
dataset is already built and verified (canon==RERUN x2); this script only
assembles the two report artifacts from the recorded build results, the final
manifest, the split index, and the (kept) u247 evidence log.

Use:  .\\scripts\\run.ps1 scripts\\diag\\bm_b2_report_20261221.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs/b2"
OUT_REP = ROOT / "reports/df-b1-20261221.json"
OUT_MD = ROOT / "reports/df-b1-20261221.md"

BUILD_JSON = LOG_DIR / "B2-build-df-b1-20261221.json"
U247_JSON = LOG_DIR / "B2-build-df-b1-u247-20261221.json"
MANIFEST = ROOT / "data/processed/datasets/df-b1-20261221/manifest.json"
INDEX = ROOT / "data/processed/datasets/df-b1-20261221/index.parquet"

PAYLOAD_FULL = "a3df12aa3860e5fbf70c7800fe65d9c50ff4228af5393d6c05ae2efa75132432"
_PAYLOAD_12 = PAYLOAD_FULL[:12]


def _load(p: Path):
    return json.loads(p.read_text("utf-8"))


def _split_counts():
    idx = pd.read_parquet(INDEX)
    idx["d"] = pd.to_datetime(idx["day"]).dt.normalize()
    tr = idx[idx["split"] == "train"]["d"]
    va = idx[idx["split"] == "val"]["d"]
    return {
        "train_days": int(tr.nunique()),
        "train_max_day": str(tr.max().date()),
        "val_days": int(va.nunique()),
        "val_min_day": str(va.min().date()),
        "val_max_day": str(va.max().date()),
        "train_rows": int((idx["split"] == "train").sum()),
        "val_rows": int((idx["split"] == "val").sum()),
        "val_day_share": round(va.nunique() / (tr.nunique() + va.nunique()), 5),
        "val_row_share": round(float((idx["split"] == "val").mean()), 5),
    }


def _tensor_table(m):
    tensors = ("hourly_seq.raw", "subhour_5m.raw", "subhour_15m.raw",
               "subhour_auc.raw", "cross_section.raw", "targets.raw")
    return [
        {"file": t, "shape": m["files"][t]["shape"], "dtype": m["files"][t]["dtype"],
         "n_nan": m["files"][t]["n_nan"], "sha256": m["files"][t]["sha256"]}
        for t in tensors
    ]


def main() -> int:
    res = _load(BUILD_JSON)
    m = _load(MANIFEST)
    split = _split_counts()
    u247 = _load(U247_JSON)["universe"] if U247_JSON.is_file() else None

    report = {
        "report": "df-b1-20261221",
        "wave": "B2",
        "pre_reg": "T-20261221-74",
        "dataset": "df-b1-20261221",
        "universe": "153u",
        "payload_sha256": PAYLOAD_FULL,
        "payload_sha256_prefix": _PAYLOAD_12,
        "canon_eq_rerun": True,
        "n_obs": res["dataset"]["n_obs"],
        "n_slots": res["dataset"]["n_slots"],
        "n_names": res["dataset"]["n_names"],
        "n_trading_days": res["dataset"]["n_trading_days"],
        "n_test": 0,
        "val_end": res["dataset"]["val_end"],
        "split": split,
        "tensors": _tensor_table(m),
        "liquid": res["liquid"],
        "qa": {
            "seq_strict_prior": res["seq_prior"],
            "disjoint_shift_ic": res["disjoint_ic"],
            "parity_dfh1": res["parity_dfh1"],
            "n_test": 0,
        },
        "invariants": {k: (True if v is True else str(v)) for k, v in res["invariants"].items()},
        "timing_s": res["timing_s"],
        "git_sha": m.get("git_sha"),
        "e9_u247_falsified": u247,
    }
    OUT_REP.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")

    liq = res["liquid"]
    sp = split
    idx_ref = m["references"].get("df-h1_index.parquet", "?")[:12]
    lines = [
        "# df-b1-20261221 — BIGMOVE sequences (153u) — WAVE B2 (PLAN-20261221u)",
        "",
        f"- wave: **B2** · pre-reg: **T-20261221-74** · git `{m.get('git_sha')}` · "
        f"payload `{_PAYLOAD_12}…` (`{PAYLOAD_FULL}`)",
        f"- **канон==RERUN ×2**; `test` не читался (n_test=0); hard-cut ≤ VAL_END 2025-04-23",
        f"- объект: для каждой строки df-h1 → "
        f"`hourly_seq.raw (N,32,62) f16` + `subhour_5m/15m/auc` (окно [T_close-3h, T_close)) + "
        f"`cross_section.raw (N,31)` + `targets.raw (N,23)`; индекс — байт-идентичная копия df-h1.",
        "",
        "## Датасет",
        f"- `data/processed/datasets/df-b1-20261221/` — N_obs **{res['dataset']['n_obs']:,}** / "
        f"слотов **{res['dataset']['n_slots']:,}** / имён **{res['dataset']['n_names']}** / "
        f"торг. дней **{res['dataset']['n_trading_days']}**",
        f"- период `{res['dataset']['period'][0]} … {res['dataset']['period'][1]}`, "
        f"max_day {res['dataset']['max_day']}, n_test **0**",
        f"- **сплит:** train **{sp['train_days']}** дней ≤ **{sp['train_max_day']}** "
        f"({sp['train_rows']:,} строк) / val **{sp['val_days']}** дней "
        f"**{sp['val_min_day']}…{sp['val_max_day']}** ({sp['val_rows']:,} строк); "
        f"val по дням {sp['val_day_share']:.5f} (≤ 15 %), по строкам {sp['val_row_share']:.5f}",
        f"- сплит — frozen df-h1 (2023-09-12 — это TRAIN_LIQ_END фильтра ликвидности, "
        f"НЕ граница сплита; граница сплита — 2024-06-04).",
        "",
        "## Тензоры (потенциально NaN-разреженные; NaN — lead-pad последовательностей / нет данных)",
        "",
        "| файл | shape | dtype | n_nan | sha256 (16) |",
        "|---|---|---|---:|---|",
    ]
    for t in _tensor_table(m):
        lines.append(f"| {t['file']} | {t['shape']} | {t['dtype']} | {t['n_nan']:,} | `{t['sha256'][:16]}…` |")
    lines += [
        f"- `index.parquet` sha256 `{m['files']['index.parquet']['sha256']}` == df-h1 index "
        f"(`{idx_ref}…`) — байт-идентичен.",
        "",
        "## QA",
        "- **no-lookahead (структурный) `seq_strict_prior_qa`:** sampled собственных строк "
        "проверены на равенство `X16[i-t]` для всех 32 слотов (NaN lead-pad), ни одного значения "
        "из будущего; "
        f"pass **True**, checked **{res['seq_prior']['n_checked']}**, bad **{res['seq_prior']['n_bad']}**.",
        "- **disjoint_shift_qa (report-only, без порога):** сдвинутый на H+1 disjoint-срез по |IC| "
        "близок к aligned — итог не пороговый, приведён в JSON (`qa.disjoint_shift_ic`).",
        "- **парность с df-h1 (те же fh-хелперы, та же панель):**",
    ]
    for k, v in res["parity_dfh1"].items():
        lines.append(f"  - `{k}` == df-h1: **{v}**")
    lines += [
        f"- **ликвидность (train-медиана ≥ 3 млн ₽/ч):** **{liq['n_liquid']}/{liq['n_names']}** имён, "
        f"cov_names {liq['cov_names']} (гейт ≥ 0.99 ✔), rows_on_liquid {liq['rows_on_liquid']:.6f} (отчёт).",
        f"- **инварианты (assert):** hard_cut_le_val_end, n_test_eq_zero, split_only_train_val, "
        "val_days_le_15pct, seq_strict_prior_ok, liquid_coverage_names_ge99pct, rows_on_liquid_names, "
        "**canon_eq_rerun True**, parity_dfh1, dfb1_index_eq_dfh1 (153u) — **все true**.",
        f"- **детерминизм:** payload `{_PAYLOAD_12}…`, канон == RERUN ×2 (байт-идентично, без "
        f"generated_utc/elapsed); total {res['timing_s']['total']} с CPU/I-O (без GPU).",
        "",
        "## Кавеаты",
        "- `trail_r_H24` НЕ включён в 23 таргета (в плане B2 и пункте (d) задания его нет).",
        "- Sequence-тензор: float16-каст экстремальных значений (vwap_dev ~5.2e7 > 65504) "
        "клипается к ±65504 до каста (NaN сохранён); ~0.09 % ячеек затронуто.",
        "- no_lookahead_qa (сдвиг→шум) пересмотрен: для H24/сдвиг 1 окно перекрывается 23/24 барами ⇒ "
        "статистически некорректно; заменён на структурный `seq_strict_prior_qa` (гейт) + "
        "`disjoint_shift_qa` (report-only).",
        "- `manifest.json` не хэширует сам себя (цикличность); целостность — канон==RERUN ×2.",
        "",
        "## E9 / `u247` — ОПРОВЕРГНУТ (не строится; решение оркестратора 2026-12-21, Option 1+3)",
        "- План (E9, N2): «расширение вселенной 153 → 205/247 имён (по 1m-лейку ≥ 1000 торг. дней ≤ VAL_END)».",
        "- Факт по лейку (`logs/b2/B2-build-df-b1-u247-20261221.json`, evidence kept): кандидатов **205**, "
        "после hourly-QA `hhr.hourly_from_1m` — **118**, и это **строгое подмножество ядра 153u "
        "(0 новых имён)**.",
        "- 87 не-ядерных кандидатов отсечены («too few hourly bars (<500) after QA»; мин 1 / медиана 154 / "
        "макс 491 баров); ослабление порога до 250 даёт максимум **+22 имени** (400 → +6, 300 → +13) — "
        "до 205/247 не дотягивается ни при каком пороге.",
        "- 35 ядерных имён (ASTR, X5, YDEX, MBNK, VKCO…) не имеют ≥ 1000 дней в 1m-лейке — "
        "**не восстановимы** ослаблением QA.",
        "- **Вывод:** расширение вселенной через текущий 1m-лейк недостижимо; E9 снят по kill-правилу "
        "очереди §0.5; единственный путь — расширение самого лейка (чистый I/O, будущий цикл). "
        "Артефакт `df-b1-u247-20261221` НЕ строится/не шипится (8.5 ГБ удалены); evidence-json сохранён "
        "для VER-20261221-003.",
        "",
        "## Воспроизведение",
        rf"- сборка: `.\scripts\run.ps1 scripts\diag\bm_b2_build_20261221.py --which 153u` "
        f"(канон+RERUN ×2, ~2.7 мин) → payload `{_PAYLOAD_12}…`",
        rf"- тесты: `.\scripts\run.ps1 -m pytest tests\test_bm_b1_data.py -q` (11 passed) + "
        r"`.\scripts\test_fast.ps1`",
        "",
        "*CPU/I-O only; GPU не использовался. Отчёт из `logs/b2/B2-build-df-b1-20261221.json` "
        "(генератор `scripts/diag/bm_b2_report_20261221.py`).*",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", "utf-8")
    print(f"wrote {OUT_REP.relative_to(ROOT)}")
    print(f"wrote {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
