# VER-20261206-001 — W2 динамический side-selector (PLAN-20261206 §2, T-20261206-02)

- **Артефакт:** код/модель/вывод: `src/nn_robot/models/side_selector.py`,
  `scripts/train_side_selector.py`, отчёты `reports/w2-side-W2SIDE3.{json,md}` +
  `reports/eval-w2side-W2SIDE3-val.*`, predictions `side_predictions/v1/W2SIDE3`.
- **Git SHA:** ветка `wip/lift-program`, коммит волны W2 (см. git log после фиксов).
- **Автор (не проверяет):** opencode (исполнитель волны).
- **Оркестратор:** opencode (владелец: kvo2006).
- **Критерии приёмки:** [PLAN-20261206 §2](research/PLAN-20261206-lift-program.md) (гейт T-20261206-02:
  accuracy ≥ 0.62, 95 % day-CI LB ≥ 0.56 (⇔ L_side ≥ 1.20×), WFCV ≥ 4/5 (>0.55), within-day null p ≤ 0.05 (999),
  ≥5/7 лет > 0.55, судья EV_net > 0 @ rate ≥ 7.5/мес, stress ×1.5 > 0; partial 0.56–0.62 → фича в стек);
  [AGENTS.md](AGENTS.md) §2 (2 субагента на волну в этом цикле), [RULES.md](RULES.md) §1.
- **Пакет контекста:**
  - модуль `src/nn_robot/models/side_selector.py`; CLI `scripts/train_side_selector.py`;
  - входы: `data/processed/side/v1/side.parquet` (10 883, sha `1130b021…`),
    `data/processed/side_drift/v1/drift.parquet` (18 фич, sha `7aaad14a…`),
    long `data/processed/labels_v2/RUN-20261203-W02lab-1/long` + short `RUN-20261203-W03lab-short/short`;
  - вывод: `reports/w2-side-W2SIDE3.json` (GATE FAIL partial=False), `reports/eval-w2side-W2SIDE3-val.json`;
  - артефакты: `data/processed/side_predictions/v1/W2SIDE3/predictions.parquet` (sha `39c20f83…`),
    репро `W2SIDE3R` (байт-идентичен), абляция `W2SIDE3A` (`--with-asset`).
  - **test (day > 2025-09-26) не читается; цель/риск/сплит не меняются; frozen labels/F2–F5/oracle не трогать.**
  - Команды: `.\scripts\run.ps1 scripts\train_side_selector.py --run-id W2SIDE3R` (репро),
    `.\scripts\run.ps1 -m pytest tests\test_side_selector.py tests\test_side_labels.py tests\test_features_drift.py -q`.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | Свежий GPU-прогон `W2SIDE3A1` → `predictions.parquet` SHA256 **`39C20F83EFF3AA60C2BA816A72B714A76AF432A3D1E695B4FDC4F4E86DE73EDF`** — байт-в-байт совпадает с каноном W2SIDE3; `w2-side-*` и `eval-*` JSON IDENTICAL (кроме run_id); acc 0.5042 / CI [0.468, 0.542] / L_side 1.0083 / WFCV 1/6 / null p 1.0 / max-cell 0.005 (GD) / by-year 1/7 / judge EV −0.24291 (CI [−0.4656,+0.0188]) / rate 9.9137 / prec 0.2903 / random 0.3355±0.0307 / always_long 0.3402 / gradient roc_auc 0.5194 / spearman +0.0337 — все совпали. Инвариант `day=datetime64[ns]` ✓ (прочитан явно); `max(day)=2025-09-26`, 0 test-строк ✓; fail-fast `assert day ≤ VAL_END` (`train_side_selector.py:240-242`, VAL_END:73) ✓; p_raw ∈ [0.500014, 0.99198] (вырожденность «всегда long» подтверждена) ✓; независимый day-block bootstrap LB 0.46805 ✓; pytest 46 passed exit 0 ✓. **Замечание (не влияет на вердикт):** фактический stress ×2 = −0.0249 (не −0.3243 из чернового брифа; и канон, и репро дают −0.024889; оба < 0, FAIL не меняется) — устранено как doc-fix в EXP/MDL/STATE. |
| A2 | Ревью кода/логики против спецификации (гейт T-20261206-02) | **PASS** | Слепое ревью `side_selector.py` + `train_side_selector.py` + `features_drift.py`/`side_labels.py`: (1) утечки/PIT 0 — признаки строго `< D` (`features_drift.py:390,128-148,289,311,323,442-444`), WFCV purge 30/embargo 5 (`side_selector.py:453-459`), OOF только train, Platt только на OOF (`train_side_selector.py:296-298`), t1_day=max(t1_long,t1_short) консервативен (`:157-160`), судья ns-day/ns-t1_ts, stress масштабирует только c_R/c_R_cash (`:368-369`), assert `day ≤ 2025-09-26` (`:240-242`) — test не читается; (2) математика — day-block bootstrap, within-day/max-cell null (консервативный `(n_ge+1)/(n_perm+1)`), year-таблица OOF/holdout — честно; (3) спецификация — все условия гейта (`:402-435`), порог 0.5 зафиксирован, судья threshold/cap 10/мес/c_R≤0.10/t1_ts/p_raw/cluster=family; (4) только **3 LOW** (гейт не колеблют): LOW-1 `side_selector.py:397-398` `cuda_available_xgb` fallback всегда True (мёртвая ветка fail-fast) → **исправлен на fail-closed (False) + 2 теста** (48 passed); LOW-2 граничный год 2024 в year-таблице (диагностика) — принят документально; LOW-3 train-year acc фитится Platt на те же OOF (диагностика, решение при 0.5 инвариантно) — принят документально. pytest 46→48 passed. |

## Итог

- Все 6 PASS (2/2 в этом цикле): **да** (волны 2–6 не требуются для FAIL-артефакта в цикле «2 субагента на волну»; RULES §1.1 — материальный вывод «W2 — честный FAIL» подтверждён парой A1+A2)
- Блокирующие замечания: нет
- Что исправлено и какие волны перезапущены:
  - doc-fix (по A1): stress ×2 канона = **−0.0249** (не −0.3243 — это ×1.5 абляции `W2SIDE3A`); оба < 0, вердикт FAIL не меняется; правки EXP/MDL/STATE.
  - код-fix (по A2 LOW-1): `cuda_available_xgb` fallback → fail-closed `False` + 2 регрессионных теста (смена не влияет на числа/байт-идентичность канона — на нашем хосте ветка `device_count`>0). Повтор-прогон затронутых тестов: 48 passed. Полный pytest — 1152 passed.
- Решение оркестратора: **принять FAIL как честный отрицательный результат волны W2**; коммит+push+тег `lift-W2-done`.
- Подпись/дата: opencode оркестратор, 2026-12-06.

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.

---
**Решение владельца (2026-12-06, kvo2006) — ратификация scope verification:** reduced-scope verification
**2/2 (A1+A2)** для research/FAIL-артефактов до первого кандидата (в т.ч. W1/W2/W3 и последующие
research-волны); полная 3×2 — только при кандидате и перед merge в `main`. Вердикты W2 остаются в силе без
добивания волн 2–6. Записи: TRIALS «Решение владельца», STATE §6, journal 2026-12-06.
