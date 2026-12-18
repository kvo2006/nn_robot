# VER-20261218-001 — H1: скрины качества/реструктуризации + абляция геометрии выходов (rev3)

- **Артефакт:** код + бэктест-отчёт H1 (T-20261217-51)
  — `src/nn_robot/signal/hg_screen.py`, `scripts/diag/hg_h1_20261217.py`,
  `src/nn_robot/signal/hg_portfolio_metrics.py` (`exit_mode='hold'`, default `'stop'` byte-identical),
  `tests/test_hg_h1.py` (11→12), `reports/hg-h1-20261217.{json,md}` (payload `877634bb…`, re-canon)
- **Git SHA:** ветка `wip/lp-net`; HEAD канона `9d853af`; тег `hg-H1-done`
- **Автор (не проверяет):** opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261217-51 (пре-рег + разъяснение знака 2026-12-18),
  `docs/research/PLAN-20261217n-portfolio-hourglass.md` (H1-гейт); ADR-0040 (тайминг); ADR-0038/0039 (параметры)
- **Пакет контекста:** файлы выше + данные `.tmp/probe_hourly40.parquet`, `.tmp/hg_entry_prices_40.parquet`,
  H0-канон `reports/hg-h0-20261217.{json,md}` (база +0.584/−6.36; oracle-потолки geom −0.302 / hold +6.8/+4.567);
  команды: `.\scripts\run.ps1 -m pytest tests\test_hg_h1.py -q`, `.\scripts\run.ps1 scripts\diag\hg_h1_20261217.py`

## Волна 1 — воспроизведение и корректность (reduced-scope 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | FULL ×2: canon payload == RERUN (байт-идентичны, diff только `generated_utc`; см. §3 — после non-material-правки `p_maxdd` канон переснят); base comp +0.584/−6.36 (anchor_ok True, Δ=0.000/0.00); книги gbdt_rank +0.706/−8.23 (Δmean +0.122, LB −0.256), ridge_rank +0.208/−21.66, gbdt_raw +0.496/−9.62, ridge_raw +0.483/−7.10; `any_screen_pass=False`; FDR q=0.10 — значимых 0; prec@5 0.2505/0.3042/0.2817/0.2832, IC fwd20 0.0153/0.0432/0.024/0.0295; абляция hold20 +0.284/−14.54, narrow trail4/TP8 +0.854/−9.43; стресс +15′ +0.608 (знак сохранён), +60′ +0.328/−8.60; placebo +0.314<+0.706 (worse True); cost 0.018≤0.30; missed≤1 %; `n_test_in_aggregates=0`, `lookahead_ok=true`; pytest `test_hg_h1.py` 11 passed exit 0; smoke exit 0; default-путь `'stop'` в судье байт-идентичен. Полный вердикт: `.tmp/verification/h1/A1_verdict.md` |
| A2 | Ревью кода/логики против спецификации | **PASS** | all 9 требований: labels = `fwd_quality_ranks`-математика (parity на frozen-кеше), PIT-без-утечки (right последнего дня не меняет прошлые строки), OOF-эмбарго `day_pos+20<b0` + класс-гварды, знак ΔmaxDD по конвенции TRIALS:2684-2687, BH-FDR сходится с отчётом, `exit_mode='hold'` (default `'stop'` byte-identical, `exp_day` только у hold, guards общие), все поля/гейты отчёта считаются живьём (cost ≤0.30, missed=n_missed/n_attempts ≤1 %, n_test=0, lookahead=true, payload sha), детерминизм ×2 эмпирически (2 smoke → одинаковый payload), тесты/аудиты: полный pytest H1+H0+hourly 40 passed exit 0, test-строк 0, без вне-проектных записей, CPU-only, секретов нет. **2 non-blocking:** (1) файлы H1 untracked → оркестратор коммитит/пушит/тегает; (2) `p_maxdd` был в обратном хвосте (P(Δ≥0)) — **исправлен** (non-material, `dds<=0`; на гейтинг/отбор не влияет — гейтинг по `d_*_ci_lb`), канон переснят (см. §3). Полный вердикт: `.tmp/verification/h1/A2_verdict.md` |

## Волны 2/3 — не выполнялись

- reduced-scope 2/2 по решению владельца (2026-12-06, RULES §10.5) для research/FAIL-артефактов до первого
  кандидата; полная 3×2 — только при кандидате и перед merge в `main`.

## §3. Re-canon после non-material-фикса `p_maxdd` (A2 non-blocking-2)

- Правка: `src/nn_robot/signal/hg_screen.py` `paired_bootstrap` — `p_maxdd` считал обратный хвост
  `P(ΔmaxDD>=0)`; исправлено на `P(ΔmaxDD<=0)` (согласовано с `p_mean` = «доля ресамплов против гипотезы
  улучшения», где улучшение просадки = ΔmaxDD>0 при отрицательной конвенции). Регресс-гард:
  `tests/test_hg_h1.py::test_paired_bootstrap_maxdd_tail_direction` (12 проходят).
- Влияние на результат: **нулевое** для всех гейтов/отбора/отчётных чисел (гейтинг по `d_mean_ci_lb`
  и `d_maxdd_ci_lb`, FDR по `p_mean`; `p_maxdd` — только отчётное поле).
- Канон переснят: canon==RERUN байт-идентичны (re-canon payload см. `reports/hg-h1-20261217.json`
  `payload_sha256`); substantive-числа (base/books/FDR/ablation/stress/placebo/distance) не изменились.
- Тесты после фикса: `tests/test_hg_h1.py` 12 passed; полный pytest — перегнан.

## Итог

- Все 6 PASS: **нет (реж. 2/2); A1 PASS + A2 PASS — волна 1, нулевой BLOCKER**
- Блокирующие замечания: нет
- Non-material: `p_maxdd` (поле, не использ. в гейтинге/отборе) был в обратном хвосте → исправлен
  (`dds<=0`, как `p_mean`); канон переснят (re-canon), все substantive-числа не изменились.
- Что исправлено и какие волны перезапущены: single non-material фикс `p_maxdd` — волна 1 подтверждена
  заново по байт-идентичности canon==RERUN re-canon (см. §3); repeat волн 2–3 не требуется (reduced 2/2,
  фикс не меняет гейтинг/логику).
- Решение оркестратора: волна H1 закрыта тегом `hg-H1-done`; результат — FAIL по гейту улучшения
  (kill-ворота пре-рега); H2 как есть не финансируется — решение владельца по следующему шагу.
- Подпись/дата: opencode, 2026-12-18

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
