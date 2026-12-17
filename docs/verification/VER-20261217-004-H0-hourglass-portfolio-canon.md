# VER-20261217-004 — H0: канон-судья HOURGLASS-PORTFOLIO (план, тайминг ADR-0040, MDE₈₀, oracle)

- **Артефакт:** канон волны H0 — `src/nn_robot/signal/hg_portfolio_metrics.py` (канон-судья: `simulate_anchor`,
  `simulate_constraints`, `quality_and_ic`, `fwd_quality_ranks`, `oracle_ceiling`/`oracle_ceiling_hold`,
  `judge_rollout` ADR-0040, `stop_review`, `monthly_se_bootstrap`, `placebo_score`), `src/nn_robot/data/hg_hourly.py`
  (часовые свечи/1m-сверка/entry-таблица), `scripts/diag/hg_h0_20261217.py` (раннер/отчёт), тесты
  `tests/test_hg_h0.py` (21) + `tests/test_hg_hourly.py` (8) = 29, канон-репорты `reports/hg-h0-20261217.{json,md}`,
  EXP-20261217-004 — **материальный** (числа, гейты волны, oracle-развилка).
- **Git SHA:** HEAD `4438d19cfab8` (ветка `wip/lp-net`; артефакты H0 — в рабочем дереве, финальный HEAD —
  коммит волны + тег `hg-H0-done`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261217-50 (пре-рег ДО прогона, включая оба oracle-варианта
  и примечание про drift-фикс), `docs/research/PLAN-20261217n-portfolio-hourglass.md`, ADR-0038/0039/0040.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Что обязано повториться (пре-рег T-20261217-50)

1. **Anchor-канон** (допуск: абс. ≤0.005 на %/мес, ≤0.05 на maxDD/%, ≤1 на счёте): EW40 +0.515/−51.04 (75 мес);
   composite k5 trail8/tp20 +1.693/−7.035/−15.653/−26.48/4.19 tpm/0.123 cost/237:65 (72 мес); +risk-off
   +1.367/−4.432/−16.46/empty 22.0; оба +0.882/−13.33/27.8; sharpe20+оба +1.102/−13.16/29.8; random+фильтры
   +0.439/−10.1; качество 23.43/12.26 %; IC sharpe20 0.069/mom20 0.067/composite 0.056; allow vol/ma/both
   0.651/0.67/0.553; constraints: base +0.882/−13.33, state +1.046/−13.49, calendar +0.988/−13.73, rank15
   +0.771/−22.78, gap +1.035/−18.05.
2. **Тайминг ADR-0040:** снимок T+5, вход T+7 (базо) / +15 / +60; дрейф > max(2×спред, 0.30 %) → пропуск;
   SL-first; **гэп-филл** (день открылся за барьером → SL-выход по open дня, TP-выход по open дня); trailing только вверх при инварианте `TP − px ≥ 2×(px − SL)`; f≤1.5 %, Σrisk≤5 %, ≤5 позиций,
   ≤1 на кластер; дневной стоп 2 %/−3 % кэш; чекпоинт −3 % → defensive (state-based release); пустой портфель
   штатен; latency p50/p95/p99 (data_wait 300 с, infer 10 с), missed ≤1 %, стресс +15′ знак mean сохраняется,
   +60′ отчёт; `lookahead_ok=true`, `n_test_in_aggregates=0`.
3. **MDE₈₀:** месяц-блок бутстрап **with-replacement** (B=2000, seed 20261214), SE mean > 0; MDE mean ~0.69 %/мес,
   maxDD ~12.7 пп; null placebo mean ~0.25 %/мес.
4. **Oracle-потолок:** геометрия-оракул `oracle_ceiling` (trail8/TP20) отрицателен (~−0.30 %/мес) — потолок
   ≥3 %/мес False; hold-оракул `oracle_ceiling_hold` (20 торговых дней без стопов) ~+6.8 %/мес без фильтра /
   ~+4.57 %/мес с обоими фильтрами — потолок ≥3 %/мес True ⇒ «информация есть, геометрия гасит» → H1.
5. **Детерминизм:** канон == RERUN (payload_sha256 байт-идентичен, кроме generated_utc).
6. **Данные:** `.tmp/probe_hourly40.parquet` 1589 дн/40 имён (2019-01-03…2025-04-23 «…VAL_END»); entry-таблица
   `.tmp/hg_entry_prices_40.parquet` 177 867 строк, has 0.9981, day ≤ VAL_END; `test` не читался.
7. **Инварианты:** test не сжигался; цель 3 %/мес, риск 0.4 %, сплит 70/15/15, геометрия не менялись; CPU-only
   (GPU не использован); живая торговля запрещена (G7/G8). Найденный в пути фикс `DRIFT_REJECT_BP` 3000→30 бп
   и переход бутстрапа на with-replacement — **зарегистрированы в пре-реге/журнале до финального канона**.

## Факты канона (2026-12-17; канон + RERUN автором; финальный канон — с гэп-филлом ADR-0040 §4)

- payload `e18a97dbb74a48171a12625cb03948d7db9d702df503a5b4ebf0714ead17396e`; RERUN байт-идентичен
  (проверено: `sha match: True e18a97db…`).
- Тайминг-стенд plan+guards 7′: +0.584/−1.804/−4.152/−6.36/0.89 tpm/0.021 cost/30.0 % пусто/64 entered/5 missed/
  11215 drift-rej; pure 7′ +0.724/−3.67/−15.62/1.53/110 entered/1 missed; null placebo 7′ +0.251/−15.76.
- MDE mean 0.69 %/мес (SE 0.2777), maxDD 12.69 пп (SE 5.1059). Oracle: geom −0.302; hold +6.8 / +4.567.
- `tests/test_hg_h0.py` (21) + `tests/test_hg_hourly.py` (8) — 29 passed; полный pytest **2070 passed, 1 skipped, exit 0**.
- `reports/hg-h0-20261217.{json,md}` (git `4438d19cfab8`, payload `e18a97db…`); живой транспорт ISS 59.1/88.6 мс —
  `reports/hg-h0-latency-live-*.json` (не в каноне).
- **Гэп-филл (закрытие MEDIUM первой проверки A2):** `gap_fill_exit(reason, fill, open, level, tp)` + open-массив
  в `judge_rollout` + 5 юнит-тестов (см. EXP-20261217-004 §3); anchor/constraints/quality/oracle не изменены.
- **`missed_share` (non-material re-canon, закрытие MEDIUM-1 A1):** поле было захардкожено 0.0; теперь
  `latency["missed_share"] = n_missed/max(n_attempts,1)` в `judge_rollout` (plan+guards 7′ 5/22853 = 0.022 % ≤ 1 %).
  Отчётный дифф a2e645f5 → e18a97db: отличаются только `generated_utc`, `payload_sha256` и 7 значений
  `timing_stand.<stand>.latency.missed_share`; все торговые числа байт-идентичны → **non-material**.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства (заполняет субагент) |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | `.tmp/a1-hg-h0-final.md`: payload `e18a97db…` канон==RERUN (×2), pytest 29/29; независимый модульный x-чек pure/plan/null/MDE₈₀; gap-fill-семантика; инварианты (lookahead_ok, n_test=0, missed 0.022 %, infer p95 10 с, n_pos≤5, стресс-знак). 1 MEDIUM (missed_share) — закрыт фиксом + подтверждающий UPDATE (non-material re-canon); MLOW live-опрос офлайн (трекер) |
| A2 | Ревью кода/логики против спецификации | **PASS** | `.tmp/a2-hg-h0-final.md`: gap-fill-фикс `:563-577`/`:602`/`:676` — после SL-first, до fee, без lookahead; anchor/constraints/quality/oracle не тронуты (git diff); 5 юнит-тестов `:121-141`; мёртвая строка удалена; pytest 29/29. 0 BLOCKER / 0 MEDIUM (прежний закрыт) / LOW parity-якоря без гэпа |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope; входы frozen (1m-лейк raw); lookahead/`n_test=0`/entry-`has`/drift-reject — контролировано A1/A2 |
| A4 | CV, калибровка, CI, множественные сравнения | — | MDE₈₀ month-block B=2000 (with-replacement) — контролировано A1/A2 |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; latency-стресс +15/+60 в каноне (знак), missed ≤1 % |
| A6 | Приёмка, документация, готовность | — | docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER) |

## Итог

- Проверка: reduced-scope **2/2 (A1+A2) — PASS, 0 BLOCKER** (решение владельца 2026-12-06; полная 3×2 — только
  при кандидате/merge в `main`). Финальный канон payload `e18a97db…`, детерминизм ×2.
- Блокирующие замечания: **нет.**
- Что исправлено и какие волны перезапущены: (1) `DRIFT_REJECT_BP` 3000→30 бп; (2) MDE-бутстрап → with-replacement;
  (3) цикл `judge_rollout` → один проход; (4) **гэп-филл выхода ADR-0040 §4** (`gap_fill_exit`, MEDIUM A2) —
  тайминг-стенд переснят a2e645f5; (5) **`latency.missed_share`** нехардкожен (MEDIUM-1 A1) — non-material re-canon
  e18a97db (дифф: только generated_utc/payload/8×missed_share). Волна 1 (A1/A2) повторена после (4) и подтверждена
  для (5) non-material-реканоном.
- Решение оркестратора: **H0 = PASS**; oracle-развилка → план НЕ останавливаем; H1 открывается с обязательной
  абляцией геометрии выходов; `test` не читался (n_test=0, cutoff 2025-04-23).
- Трекеры (не блокируют): живой замер публикации часовой свечи (опрос 15 с) — на следующую торговую сессию; 
  short-зеркало выхода не реализовано (шортов в H0 нет); parity-якоря anchor/constraints сохраняют без-гэп SL-филл
  (осознанная verbatim-конвенция, документировать в H1); кластерный лимит — identity-кластеризация (runner не
  передаёт карту).
- Подпись/дата: opencode, 2026-12-17/18.
