# EXP-20261214-006 — S5: приёмка книги продукта по умолчанию (SIGNAL-FORGE, T-20261214-41)

- **Статус:** **ВЫПОЛНЕНО — REDUCE** (канон + RERUN байт-идентичны, детерминизм ×2; VER-20261214-006
  reduced-scope 2/2 PASS; гипотеза и критерии — ДО прогонов, RULES §7.1/§9.1)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-14
- **Git SHA:** ветка `wip/lp-net` (HEAD `7faf0d1`, тег `sf-S4-done`); пре-рег — незакоммиченная правка
  `docs/experiments/TRIALS.md` (T-20261214-41)
- **Метка:** безусловная волна S5 SIGNAL-FORGE (rule-based, NO GPU, NO NN, CPU-only)

## 1. Гипотеза и критерии (ДО test; test не читался)

- **Контекст:** S4 KILL (VER-20261214-005) → NN-ранкер не деплоится; **продукт по умолчанию** =
  правило `dyield` + издержки (futures-нога `cost_frac 0.00021`, `cost_R` per-event) + широта
  (M1a short ex-date + M1b long объявления/5д). S5 — НЕ обучение, а **приёмка книги продукта** против
  §7 Book-гейта (rule-based).
- **Вход:** frozen `data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet` (1636 =
  train 1196/val 440; test-строк в файле **0**; `cost_frac=0.00021` у всех; `cost_R` null 0).
  `base_transform` verbatim S4 (`day=d_ex`, `month=d_ex.to_period("M")`, `net_R = R − cost_R`);
  входной фильтр verbatim AMEND A1 `0.003 < dyield < 0.20` → **1560 = train 1143 / val 417**.
- **Продукт (фиксирован пре-рег):** per-семейные книги топ-10/месяц × `RISK 0.004 × 100 %` по
  месячному `z(dyield)` **внутри семейства**, направление уже в `R` (M1a — шорт, M1b — лонг);
  `book_from_score` verbatim S4 (mode `event` = per-event `cost_R`, гейт; `flat_0.069` = report-only).
  **Combined = сумма пер-семейных книг** (union месяцев, отсутствующий месяц → 0.0).
- **Гейт (3 primary, combined, scope `train` primary):** 1) `mean_ge_2_914` (mean ≥ 2.914 %/мес);
  2) `p5_ge_minus_3` (raw месячный p5 ≥ −3 %, **не после стопа**); 3) `worst_ge_minus_3_with_stop`
  (месячный ряд со стопом floor −3.0 → `stopped.min()` ≥ −3). **Поддерживающие (не блокируют PASS):**
  `corr_families_le_0_3` (≤ 0.30), `both_families_positive`, `ci_lb_gt_0` (month-block bootstrap
  B=2000 seed 20261214, LB > 0), placebo (perm `dyield` within (family,month) seed 20261213, B=200,
  real ≥ q99). **Verdict:** PASS ⇔ 3/3 primary иначе **REDUCE** (снижение риска/широты, не подгонка);
  `trainval` scope — report-only.
- **test** никогда не агрегируется: `test_events_in_aggregates=0` ∧ `pit_flagged_rows=0` ∧
  `lookahead_ok=true` (в файле 0 test-строк; audit-счётчик `n_test_events_read_but_never_used=0`).

## 2. Метод

- **CLI:** `scripts/diag/sf_s5_20261214.py` — verbatim-копии `base_transform`/`z_by_month`/`spearman`/
  `book_from_score`/`delta_bootstrap`/`permute_within_month`/`sha256_file`/`git_sha`/`render_md` из
  `sf_s4_20261214.py` (measurement-протокол S4), БЕЗ импорта `sf_net` (NN не участвует) + семейные
  книги (`family_book`), `combined_series` (union → NaN→0), `apply_monthly_stop` (floor −3.0),
  `corr_books`, `mean_ci_lb` (B=2000 seed 20261214), `breadth_placebo` (B=200 seed 20261213),
  `scope_report`, `gate_bits`, `render_md`.
- **Запуск:** канон `--scope train` (оба scope в одном прогоне: `train` — гейт, `trainval` — report)
  + RERUN — payload байт-идентичен (детерминизм ×2); smoke → `.tmp/` (gitignored). CPU-only, короткий
  расчёт.
- **Тесты:** `tests/test_sf_s5.py` (in-memory CPU; parity vs sf_s4, family/combined, стоп, corr, CI,
  placebo, gate-bits, scope plumbing).

## 3. Ключевые числа (канон `reports/sf-s5-20261214.{json,md}`; payload `37b04082b6de040d8d957847c499fdad13fbabada174b2a54cc62a2283b6e7e2`, git `7faf0d1`)

- **Scope `train` (гейт, event_cost, combined %/мес):** mean **4.064** ≥ 2.914 (bit True); p5 **−4.408**
  ≥ −3.0 (bit **False**); worst raw **−13.529** (4 мес ниже floor) / со стопом **−3.0** (bit True);
  corr(семей) **0.326** ≤ 0.3 (bit False); both mean>0 (True); month-block CI **[2.253, 5.996]** LB>0
  (True, B=2000 seed 20261214); placebo real 4.064 ≥ q99 3.8529 (True, B=200 seed 20261213).
  **n_primary_true 2/3 → verdict REDUCE.**
- **Книги (event_cost, %/мес):** train M1a 574/48 мес mean 1.28 / p5 −2.872 / raw_worst −5.611;
  M1b 569/48 mean 2.784 / p5 −5.607 / raw_worst −9.125; **combined** 1143/48 mean **4.064** /
  p5 −4.408 / worst −13.529 (стоп −3.0). train flat_0.069 (report): combined 3.764 / p5 −4.855.
  Совместных месяцев 48 / union 48.
- **Scope `trainval` (report-only, 1560):** combined mean **2.611** (< 2.914), p5 −6.901, worst raw
  −14.663 (11 мес < floor) / стоп −3.0; corr 0.195; CI [0.977, 4.3] LB>0; placebo real 2.6105 ≥
  q99 2.5297; M1a 784/64 mean 1.243 / p5 −2.539; M1b 776/64 mean 1.368 / p5 −7.604; flat 2.306 / −7.284.
- **Аудит:** band `[0.003, 0.2]` → n_drop_le 63 / n_drop_ge 13 / n_kept **1560** = train 1143 / val 417;
  M1a train 574, M1b train 569; n_secid 138; n_month_train 48; **test-строк в файле 0 / в агрегатах 0**;
  pit_flagged_rows 0; lookahead_ok true; продукт зафиксирован
  (`dyield rule + costs (futures 2.1bp) + breadth (M1a short + M1b long)`), `nn_deployed=false`.

## 4. Вердикт

- **REDUCE** — по пре-регу T-20261214-41 (n_primary_true 2/3): книга продукта по умолчанию в текущем
  составе даёт mean **выше цели** (4.064 ≥ 2.914 ✓) и стоп работает (worst со стопом −3.0 ✓), но **raw
  месячный хвост глубже лимита** (p5 −4.408 < −3 ✗); кроме того corr(семей) 0.326 > 0.3 (поддерживающий
  fail) — широта M1a+M1b слабо диверсифицирует в train. **REDUCE → снижение риска/широты (не подгонка),
  задачи S6 allocator/DD учитывают хвост/размер семей.** test не читался/не сжигался; frozen-входы
  (sf_ds1) не тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).

## 5. Команда воспроизведения (исполнено: канон + RERUN байт-идентичен; полный pytest 1943 passed exit 0)

```powershell
.\scripts\run.ps1 scripts\diag\sf_s5_20261214.py --scope train   # канон CPU (гейт train + report trainval)
# RERUN: повтор той же команды при том же git SHA -> payload_sha256 байт-идентичен
# (детерминизм ×2; --smoke -> .tmp/, не коммитится)
.\scripts\run.ps1 -m pytest tests\test_sf_s5.py -q               # unit (16 passed)
.\scripts\run.ps1 -m pytest -q                                   # полный pytest (1943 passed exit 0)
```

## 6. Проверки (выполнено — reduced-scope 2/2 PASS)

- **VER-20261214-006 ЗАКРЫТ 2/2 PASS** при фиксированном HEAD канона `7faf0d1` ДО коммита:
  **A1** байт-репро (свежий прогон → детерминизм ×2/×3, payload `37b04082…` 1-в-1, diff только
  `generated_utc`; независимый пересчёт mean/p5/worst/corr/n_kept/trainval/flat макс.Δ=0.000;
  16 passed) + **A2** слепое ревью 8/8 пунктов пре-рега T-20261214-41 (**0 BLOCKER / 0 MEDIUM /
  3 LOW non-material**: LOW-1 замороженная `month`-колонка в sf_ds1 (~1 мес лаг у M1b,
  перезаписывается скриптом s5:76, числа не влияют) → трекер данных; LOW-2 commit+push после
  верификации; LOW-3 «OOF mean» → scope `train` зафиксирован пре-регом). Полный pytest 1943 passed
  exit 0. Тег `sf-S5-done` после 2/2 PASS; полная 3×2 — только при кандидате/merge в `main`.

## 7. Ограничения/риски (честные оговорки)

- **Хвост глубже лимита в обоих scope** (train p5 −4.408, trainval −6.901): при 2×топ-10 (48–64 мес,
  10 сделок/семья/мес) месячный ряд волатилен; стоп floor −3.0 срезает худшие месяцы, но raw p5 —
  предмет REDUCE (снижение риска/размера семей, not подгонка).
- **corr(train) 0.326 > 0.3**: семейные книги в train слабоотрицательно/положительно коррелируют;
  в trainval 0.195 — принимаем как supporting-пометку (не блокер PASS).
- **trainval mean 2.611 < 2.914** — report-only: на расширенной истории широта даёт меньше mean; часть
  чистого «прибавления» M1b в train живёт за счёт периода M1b (2018–2025 vs M1a 2019–2025).
- **Ограничение мощности:** 1560 событий, месячная кластеризация учтена блочным bootstrap B=2000 и
  placebo B=200; VER-006 A3/A4-пункты покрываются reduced-scope (A2 file:line + аудит-счётчики канона).
- **Слепой фильтр band** verbatim AMEND A1 (0.003–0.20) применён к обеим семьям (M1b-split-аномалии
  закрыты); sf_ds1 не пересоздавался (S3 frozen).
