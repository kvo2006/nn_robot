# EXP-20261227-003 — A1: приёмка кандидата `k=3/q0.85` (T-20261227-102, FAIL — НЕ готов к test)

- **Статус:** **FAIL** — кандидат НЕ готов к `test`; характеристика скорректирована red-team'ом:
  **«train-dominated val-FAIL»** (не «OOF-PASS»). `test` не читался (n_test=0, ADR-0044). Канон == RERUN ×2
  байт-идентично (payload `0aa84b30…`), VER полный 3×2: волны 1–2 PASS, **A5 FAIL**, A6 PASS.
- **Автор/оркестратор:** билдер (`scripts/diag/surge_a1_accept_20261227.py` + `tests/` + канон×2);
  верификация 3×2 — `docs/verification/VER-20261227-003-A1-candidate.md`; оркестратор — постановка/пре-рег,
  интеграция, WEV, commit+push+tag (`sg3-A1-done`).
- **Дата:** 2026-12-27…28. **Git SHA:** волновой коммит A1 (см. §8).
- **Задача:** T-20261227-102 (PLAN-20261227x «SURGE-3» рев.1; пре-рег — `docs/experiments/TRIALS.md`
  §T-20261227-102; ADR-0044/0054/0055/0059/0060/0064/0065).

## 1. Гипотеза и дизайн (пре-рег ДО кода)

Гипотеза: кандидат `k=3/q0.85` (найден сканом 9 конфигов по OOF, probe) — лучший часовой отбор крупных движений;
полная батарея A1 должна подтвердить устойчивость с **запасом**: внутренний маргин (worst ≥ −2.5 ∧ cost ≤ 0.27 ∧
val-mean ≥ 3.0 ∧ by-year ≥ 5/7 ∧ 6 проверок PASS) ⇒ тогда `test` читается один раз (ADR-0044). Ожидания эталона
(probe, допуск ±0.001): mean 3.048 · p5 −1.29 · worst −2.01 · maxDD −5.28 · cost 0.249 · EVg 147.9 · n 933 ·
CI LB 2.17 · train 3.598 / val 1.693 · by-year 7/7.

## 2. Метод — батарея A1 (8 пунктов, один скрипт, детерминированно, CPU)

1. Канон == RERUN ×2, payload-байт-идентичен; перепрогон probe-строки.
2. Книга кандидата (mean/p5/worst/maxDD/cost/EVg/tpm/n, by-year ≥5/7, сегменты, CI LB B=2000 seed 20261227,
   месяц<−3 %, экран D@8/IC_raw — справочно).
3. Placebo ≥100: перестановка `p_hat` по слотам (seed 20261227), p = P(mean_pl ≥ mean_fact) ≤ 0.05.
4. FDR (BH) q ≤ 0.10 по 9 конфигам {k3,4,5}×{q0.85,0.88,0.90}, общие ≥100 перемешиваний/seed.
5. PBO/CPCV (CSCV, Bailey): матрица 9×T, IS-правило «max mean s.t. worst ≥ −2.5» (fallback max-mean),
   гейт PBO ≤ 0.2 ∧ cp_cv ≤ 0.2.
6. Вложенный отбор k по 4 train-фолдам: гейт M2 PIT-обучен ДО eval, книга eval-окна для k{3,4,5} при q=0.85;
   k_f = argmax mean s.t. worst ≥ −2.5; стабильность (мода == 3).
7. Стресс 10 бп RT (cost_bp=5/сторона): mean/p5/worst/dd; missed ≤ 1 %, n ≥ 100.
8. Аудит: `n_test_in_aggregates == 0` в каждом прогоне; пороги только train; политика не перевыбирается по OOF.

Политика: `k=3/q0.85/dec0.65/floor−2%/mask both (h≥11 & vol≤q90 q90-train)/gate M2 logit (7 фич)`, скор gbdt70,
судья `judge_hh_v5` (SL 2 %/ATR·2.0, TP=4·SL, H24, вход ≥T+7′).

## 3. Результаты (канон == RERUN ×2, payload `0aa84b30…`; источник — `reports/surge-a1-20261227-a.md`)

| Метрика | Значение | Ворота | Вердикт |
|---|---|---|---|
| mean %/мес (OOF) | **3.048** | формальный гейт PASS | ✓ |
| p5 / worst / maxDD | −1.29 / −2.01 / −5.28 | T-20261217-54 | ✓ |
| cost drag %/мес | 0.249 | ≤ 0.27 | ✓ |
| EVg бп / n / tpm | 147.9 / 933 / 12.96 | n ≥ 100 | ✓ |
| **train mean (52 мес)** | **3.598** | — | — |
| **val mean (19 мес)** | **1.693** | **маргин ≥ 3.0** | **✗ FAIL** |
| by-year / месяц<−3 % | 7/7 / 0.0 | ≥5/7 | ✓ |
| CI LB (B=2000, seed 20261227, 5 %) | 2.255 | > 0 | ✓ |
| placebo (n=128) | p=0.000 (max_pl 2.948) | ≤ 0.05 | ✓ |
| FDR (BH, 9 кфг) | 9/9 sig, q_bh_min 0.0 | ≤ 0.10 | ✓ |
| **PBO (CSCV)** | **0.3857** | **≤ 0.2** | **✗ FAIL** |
| cp_cv | 0.0582 | ≤ 0.2 | ✓ |
| nested-k | k_f=[None,4,5,3], мода 3, mode не уникальна | «k=3 стабилен» | **✗ «НЕ стабилен»** |
| stress10 (10 бп RT) | mean 3.091 / worst −1.88 / missed 0.0 / n 933 | missed ≤1 %, n≥100 | ✓ (не стресс — A5) |
| аудит n_test | 0 во всех прогонах | == 0 | ✓ |

**Вердикт батареи (a.md:5-8):** «кандидат не готов по внутреннему маргину: val-mean 1.693 < 3.0 (ADR-0044:
test НЕ читается; кандидат — OOF-PASS с val-риском)». Формальный гейт T-20261217-54 (OOF-книга) — PASS.

## 4. Независимая проверка (VER полный 3×2; детали — VER-20261227-003)

- **A1 (PASS, слепой, `a1-repro-verdict.md`):** книга бит-в-бит (все дельты 0.000); скрипт `D6594340…`;
  CI LB 2.079 (2.5 %-квантиль, note); pytest 18 passed / 4 skipped.
- **A2 (PASS, `a2-review-verdict.md`):** MED 2 / LOW 2; канон параметров байт-в-байт, PIT корректен;
  MED-01 PBO/FDR вне `inner_margin_pass`, MED-02 флаг stability при ничьей мод.
- **A3 (PASS, `a3-leaks-pit-roll-verdict.md`):** MED 1 (gbdt70 post-hoc, смягчено PBO/FDR/placebo) / LOW 3;
  PIT-чиста, max слот 2025-04-23 == VAL_END.
- **A4 (PASS, `a4-cv-cib-verdict.md`):** MED 1 / LOW 4; CI 2.079 vs 2.255 объяснён (2.5 % vs 5 % квантиль,
  5 % LB = 2.255 корректен); PBO 0.3857 воспроизведён независимо.
- **A5 (FAIL, `a5-red-team-verdict.md`):** HIGH 3 / MED 3 / LOW 2 (таблица в VER).
- **A6 (PASS, `a6-acceptance-runbook-verdict.md`):** MED 5 / LOW 3; PBO FAIL не выведен явно; pending:
  MDL/EXP/STATE/journal/тег.

**Итог волны: FAIL** — кандидат НЕ готов к `test`; характеристика — «train-dominated val-FAIL».

## 5. Отклонения и замечания

1. **CI LB 2.079 (A1) vs 2.255 (payload):** различие — уровень квантиля (2.5 % probe-конвенция vs 5 % батареи),
   не баг; A4 подтвердил: 5 %-квантиль = 2.255 спецификация payload, корректна; LB ∈ [2.08, 2.26] ≫ 0 робастно.
2. **nested-k нестабилен:** `k_f=[None,4,5,3]`, мода 3 не уникальна (1-1-1) ⇒ «k=3 НЕ стабилен»; JSON
   `stability=True` противоречит прозе (MED-02 A2) — читать `mode_unique`.
3. **«Стресс 10 бп RT» — удешевление (A5 HIGH-3):** канон судьи 7.25 бп/сторона (14.5 RT), стресс 5.0 (10 RT) —
   ниже канона; real RT 15–25 бп ⇒ cost_drag 0.34–0.43 > 0.30, mean ≈ 2.88 < 3.0; план §2 называет каноном 10 RT —
   расхождение формулировок.
4. **Концентрация (A5 HIGH-1):** топ-1 48.25 % NAV (W_RANK[0]=0.4825), avg w 0.573, p90 0.75; филл по 1m-open на
   тонких именах (3–5 млн ₽/час) → слиппедж десятки бп; «≤1 на кластер» в каноне книги не реализован (cluster=None).
5. **Хвост сделки (A5 HIGH-2):** LSNG −26.13 %@0.152 → −3.97 % NAV; MOEX −5.45 %@0.664 → −3.62 %; worst −2.01
   маскирует −4 %-дни (34 точки close-DD ≤ −3 %).
6. **gbdt70 — post-hoc (A3 MED, P2):** в P2 primary = stack70 FAIL, gbdt70 0.1368 «not a gate»; выбор компоненты
   мог быть подогнан под OOF — смягчено PBO/placebo/FDR, но остаётся сноопинг-риск.

## 6. Вердикт и действия для следующей приёмки

**FAIL.** Кандидат **не идёт в `test`** (val-mean 1.693 < 3.0, PBO 0.386 > 0.2, A5 HIGH). Дальше — лестница
S0–S8 (ADR-0064), `test` не читается, пока нет кандидата с внутренним маргином и запасом. Обязательные фиксы
замера до NEXT-приёмки (из A5/A6, 6 действий — в VER §«Требуемые действия»): (1) cluster-map в канон книги;
(2) восходящий cost-стресс 15–25 бп RT + cap концентрации по обороту; (3) приёмка по val-сегменту/by-year OOS +
month-block placebo; (4) SL-филл по less-favorable цене; (5) явный PBO/FDR в маргине/вердикте + раздел
«Воспроизводимость»; (6) артефакты волны (MDL/EXP/STATE/journal/тег).

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\diag\surge_a1_accept_20261227.py    # канон (CPU ~5 мин, Pool[8]); второй запуск == RERUN
# канон == RERUN — .payload.json байт-идентичны, payload_sha256 0aa84b30… (timing вне SHA)
.\scripts\test_fast.ps1                                        # быстрый гейт (379 passed)
$env:NNR_HEAVY=1; pytest tests\test_surge_a1_accept_20261227.py  # в полный pytest (18 light + heavy skip, ADR-0043)
```

Артефакты: `scripts/diag/surge_a1_accept_20261227.py`, `reports/surge-a1-20261227-{a,b}.{json,payload.json,md}`,
`reports/probe-gate-k3-20261227.{json,md}` (эталон probe); верификация — `docs/verification/VER-20261227-003-…`
(6 вердиктов в `docs/verification/VER-20261227-003-A1-candidate/`); скретчи проверяющих — `.tmp/` (gitignored).

## 8. Документы и git

- Пре-рег + ИТОГ: `docs/experiments/TRIALS.md` (§T-20261227-102); VER-20261227-003; MDL-20261227-001;
  journal/2026-12-27; STATE.md (оркестратор).
- Волновой коммит `wip/lp-net` (скрипт + тесты + отчёты + пре-рег/ИТОГ + EXP + VER + MDL + journal + STATE),
  тег `sg3-A1-done`; push origin. `test` не читался; frozen judge v4/v5, gbdt70, df-h1 не тронуты.
