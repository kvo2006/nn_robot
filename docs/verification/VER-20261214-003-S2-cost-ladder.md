# VER-20261214-003 — S2: cost ladder (SIGNAL-FORGE) — FUTURES-ONLY (тег `sf-S2-done`)

- **Артефакт:** код (CLI `scripts/diag/sf_s2_20261214.py` — каналы исполнения cont/_0959/_1845/_auc/_fut,
  квантили cost_R, ladder-hits, stress, гейт/вердикт, render_md) + вывод (канон `reports/sf-s2-20261214.{json,md}`,
  payload `5fa0e2364b50430295a4152006729ec449cd899e69ed91588afe20f278eb6a81`) + метрики (медианы/p90 по каналам,
  ladder, stress ×1.5) + документ с числами (`docs/experiments/EXP-20261214-003`, строка STATE update-34,
  TRIALS T-20261214-38) — материальный.
- **Git SHA:** HEAD канона `ae9556c` (незакоммиченный harness до коммита волны — A1 payload 1-в-1);
  финальный HEAD волны = коммит `sf-S2-done` (docs+reports+scripts в одном коммите, push `wip/lp-net --tags`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; исполнение — оркестратор,
  субагенты — только проверка).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261214-38 (пре-рег до прогона) и
  `docs/research/PLAN-20261213j-signal-forge.md` строка 482 (гейт волны: на **Q5∧capacity∧cost-valid**
  подвыборке канала `median cost_R ≤ 0.069σ` **и** `p90 ≤ 0.10σ` → канал проходит; **kill:**
  `median > 0.10σ` → «только фьючерсная нога»; вердикт `futures-only`, если все акционерные каналы
  не прошли, а `_fut` прошёл). Каналы: `cont`=`2C+2h` (E1 verbatim, audit сверка рекомпута с колонкой
  E2DS2 `cost_R` → max|Δ| должен быть 0), `_0959`/`_1845`=`2C+1h` (аукцион 09:59 / 18:45),
  `_auc`=`2C` (оба принта, capacity F1-verbatim `min(value_599,value_1125) ≥ 4.56·E ∧ entry_ok ∧ exit_ok`),
  `_fut`=`0.00021/σ`. C=0.0005/сторона, h = PIT Roll half-spread, capacity `value_20 ≥ 4.56·E`,
  notional 0.228·E. IC и Δ книги — не гейт (S0b/S1). Audit-бит: test-строк в E2DS2 0 →
  `n_test_events_read_but_never_used=0`, `test_events_in_aggregates=0`.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (2026-12-14)

- **Канон:** `reports/sf-s2-20261214.{json,md}`, payload `5fa0e236…`; **RERUN байт-идентичен** (payload
  1-в-1, JSON masked-equal modulo `generated_utc`, MD байт-идентичен `B0EA0AD9…` — детерминизм ×2,
  без RNG); события train 574/val 210, co-clearing дублей `(secid,d_ex)` 17 сохранены (parity с blind/S1),
  secid 138, месяцы train 48 / val 17, 1m прочитано имён 138 / missing 0.
- **Гейт (T-20261214-38): `futures-only`.** `_fut` n156 med **0.01241** / p90 **0.02384** → **PASS**;
  `_auc` n26 med **0.07295** / p90 0.12621 → **PARTIAL** (медиана на 0.004σ выше 0.069, p90 > 0.10,
  rate 2.17/мес, `n_skipped_capacity` 93 — capacity/feasibility-бутылочное горло);
  `_0959` n135 med 0.10829 / p90 0.22853 → **KILL**; `_1845` n124 med 0.10677 / p90 0.20562 → **KILL**;
  `cont` n156 med 0.16911 / p90 0.50323 → **KILL**. Вердикт волны `futures_only` = true.
- **Ladder-hits** (какой бюджет накрывает канал): cont — 0.2133; _0959/_1845/_auc — до 0.1118 (auc краем);
  `_fut` — до 0.069 и 0.0106. Стресс ×1.5: cont 0.2537/0.7549; _0959 0.1624/0.3428; _1845 0.1602/0.3084;
  _auc 0.1094/0.1893; _fut 0.0186/0.0358.
- **Feasibility/skip:** `_0959` n135 (−21 entry_ok), `_1845` n124 (−32 exit_ok), `_auc` n26 (−93 capacity);
  audit `cont_recompute_vs_cost_R_max_abs_diff=0.0` (E1-сверка на costed 780), `n_q5=156`,
  `n_costed_trainval=780`; месяцы train 48/val 17.
- **Audit:** `n_test_events_read_but_never_used=0` (в E2DS2 0 строк `seg=='test'` — test не читался);
  `test_events_in_aggregates=0`; co-clearing 17 оставлены (действуют одинаково на все каналы — число в audit).
- **Тесты:** полный pytest **1906 passed exit 0** (лог `logs/console/20261214_141538_-m.log`).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | перегенерация через `.\scripts\run.ps1 scripts\diag\sf_s2_20261214.py` exit 0 при HEAD `ae9556c`; payload `5fa0e236…` == эталону `.tmp/sf-s2-canon-20261214/` 1-в-1; JSON masked-equal modulo `generated_utc` = True; MD побайтово идентичен (`B0EA0AD9…`); спот-сверка всех leg-квантилей/rate/stress/wave_gate 1-в-1; audit (n_test_events_read_but_never_used=0, test_events_in_aggregates=0, cont_recompute_vs_cost_R_max_abs_diff=0.0, n_q5=156, n_costed_trainval=780, months 48/17, secid 138, dups 17) 1-в-1; `git status` после перегенерации — отчётные файлы остались `??` (те же байты); pytest `1906 passed exit 0` (лог `logs/console/20261214_141538_-m.log`) |
| A2 | Ревью кода/логики против спецификации | **PASS** | 0 BLOCKER, **2 LOW + 2 INFO** (все приняты документально, на вердикт не влияют): LOW-1 `attach_prints` (sf_s2_20261214.py:121,143) перезаписывает колонку E2DS2 `entry_ok` чужой семантикой (функционально безопасно, инициализация False → пересчёт тем же F1-reader); LOW-2 (320) `test_events_in_aggregates` захардкожен 0 (структурно корректен — в файле 0 test-строк, `n_test_events_read_but_never_used` вычисляется из файла, 318–319); INFO-1 (172) `n_skipped_capacity` для `_auc` лишь части бакета (бакеты non-disjoint, признано в коде); INFO-2 (217) `cost_frac_bp_median` для `_fut` тривиально реконструирует 2.1 бп. Проверено по пунктам: формулы ног (57–98, 254–277) = спека; Q5 `q==max(q)` → 156 (независимая сверка parquet); capacity value_20≥1.14e6 (156/156 проходят) и `_auc` F1-verbatim; feasibility entry/exit; принты entry_m=599/exit_m=1125, single-print high==low∧value>0, тот же reader `auction_cost` (57), только день d_ex (PIT); гейт med≤0.069∧p90≤0.10 pass / med>0.10 kill / futures_only = ¬stock_passed ∧ _fut∈passed; IC/Δ не участвуют; recompute конт-сверки max|Δ|=0.0 (780); детерминизм без RNG, payload исключает только generated_utc, пороги зафиксированы |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope по решению владельца (полная 3×2 только перед merge в `main`); PIT чтения 1m-принтов проверен A2 |
| A4 | CV, калибровка, CI, множественные сравнения | — | там же (гейт — квантили фиксированных каналов × 1 канон, N_trials=5 каналов, best-of-N нет → PBO не требуется) |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; стресс ×1.5 уже в каноне (все каналы сохраняют порядок); вердикт KILL/futures-only не зависит |
| A6 | Приёмка, документация, готовность | — | там же; docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER) |

## Итог

- Все 6 PASS: **нет (reduced-scope 2/2 — A1+A2 оба PASS)**; полная 3×2 — только при кандидате/merge в `main`.
- Блокирующие замечания: нет (0 BLOCKER у A2; **2 LOW + 2 INFO** приняты документально — перезапись
  `entry_ok` низкорисковая (все тот же F1-reader), `test_events_in_aggregates` структурно 0, бакеты
  non-disjoint по `_auc` — признано, `_fut`-bp-реконструкция безвредна; ни одно не трогает формулы/гейт).
- Что исправлено и какие волны перезапущены: неперезапускаются (все направления закрыты A1+A2 в
  заявленном reduced-scope; LOW/INFO приняты документально, код не менялся после канона — только docs).
- Решение оркестратора: **VER закрыт 2/2 PASS**; S2 `futures-only` подтверждён — только фьючерсная нога
  (med 0.0124σ/p90 0.0238σ) проходит бюджет 0.069σ на Q5; акционные каналы KILL/PARTIAL;
  S3/SF-DS1 и S4/SF-Net строятся на фьючерсной cost-ноге.
- Подпись/дата: opencode, 2026-12-14.
