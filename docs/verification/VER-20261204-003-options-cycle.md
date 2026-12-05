# VER-20261204-003 — PLAN-20261204 «no-wait»: опционный цикл (ingest → identity → O_* → F5 → lift-гейт → TCN на F5 → судья) — честный NO_GO

- **Артефакт:** код+данные+модель+вывод (материальный): options ingest/identity/O_*/F5/D5-TCN, lift-гейт T-02, судья v2, ceiling-отчёт
- **Git SHA:** `875c92e` (ветка `wip/no-wait-options`; upstream `dbebb05..875c92e`), worktree чистый
- **Автор (не проверяет):** opencode (оркестратор) + прерванный TASK-A
- **Оркестратор:** opencode
- **Критерии приёмки:** [ADR-0023](../decisions/ADR-0023-no-wait-and-judge-cluster-fix.md) §1; [TRIALS.md](../experiments/TRIALS.md) T-20261204-01..04 (pre-registered до прогона); stop-rule 4: `lift<1.20` → NO_GO без test
- **Пакет контекста:** [options-o-block.md](../architecture/options-o-block.md); [EXP-20261204-002](../experiments/EXP-20261204-002-O-block-lift-gate.md); [EXP-20261204-003](../experiments/EXP-20261204-003-D5-tail-first-TCN.md); [ceiling-OPTIONS-NO-GO.md](../../reports/ceiling-OPTIONS-NO-GO.md)

## Заявленные эталонные значения (для всех волн)

| Артефакт | run | sha256 (artefact) | Ключевые числа |
|---|---|---|---|
| Лейк options (ингeст) | `RUN-20261204-142502-dbebb05` | run.json `bce5f2fc…` | 13/13 семейств × 1962/1962 дн, физический лейк **24 361 348 строк** (run.json `rows_total` 3 474 934 = resume-кредит), errors 0 |
| Identity | `RUN-20261204-IDENT-ALL` | `53bf6720…` | 401 314 SECID, by_source lake+decode 311 894 / desc 82 154 / listing 7 250 / none 16, **decoder_mismatch 0** |
| O_* блок | `RUN-20261205-OALL` | **`dbe824451a47…`** | 22 фичи, 12 940 ключей (contract_id, day), **0 дроп**, coverage 0.8226, sha детерминирован (smoke+repro идентичны) |
| F5 | `RUN-20261205-F5ALL` | **`a64bf55bbaee…`** | 25 880 строк, **0 дроп**, **182 = 160 F4 + 22 O_***, split train/val/test 17 512/4 224/4 144 (2024-07-26/2025-09-26) |
| Lift-гейт long | `W1-O-ALL-long` | — | base_cost_ok **0.36037** (n 4 895); max lift 1.267 @ n 138 (<300, wfcv 2/5); при n≥300 max **1.126** (`o_atm_iv_rank_252 lo`, wfcv 4/5); **0 passing**; max-cell null **emp_p 0.052** |
| Lift-гейт short | `W1-O-ALL-short` | — | base_cost_ok **0.37352** (n 4 894); max lift **1.09** (`o_oi_atm_share lo`, wfcv 1/5); **0 passing**; max-cell null **emp_p 0.859** |
| TCN на F5 | `RUN-20261205-D5tcn-F5` | predictions `ca27520258…` | **NO_GO**: thr 0, precision 0.36638, EV −0.081R, WFCV PR-AUC 0.3637±0.0328, params 371 213, p_std 4e-5, conformal q 0.6319/25, 525.2 с, 5 сидов [7,11,15,19,23] |
| Судья v2 | `judge-D5tcn-F5-val-thr` | reports JSON | val prec@74 **0.2973** (22/74), Wilson LB 0.2053, **EV −0.2351R (c_R_cash)**, AUC-PR 0.3699, base 0.3664, random 0.3703±0.0479, p_min 0.99998 |
| F4-бейзлайн (справка) | `judge-D5tcn-F4-val-thr` | — | prec@74 0.2703, EV −0.3187R, AUC-PR 0.3718 → ΔF5−F4≈0 |
| pytest | — | — | **997 passed exit 0** |

**Вывод цикла (NO_GO):** O_* не прошёл lift-гейт на обеих сторонах; TCN на F5 не дал кандидата (prec ≪ 0.70, EV<0, ΔF5−F4≈0) → **test НЕ запускался/не сожжён**; живая торговля запрещена; ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`; W3 forward-сбор (ADR-0022) идёт фоном.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | `logs/verification/VER-20261204-003/A1.md`: pytest 997; O_* sha `DBE82445…`=эталону, F5 `A64BF55B…`=эталону (изолир. out-root), TCN predictions `CA275202…`=эталону (NO_GO 0.36638/−0.081R/0.3637±0.0328), судья prec@74 0.2973/−0.2351R, lift long/short REJECTED — всё байт-в-байт; MED-doc «3 474 934 ≠ физический лейк 24 361 348» → трекер |
| A2 | Ревью кода/логики против спецификации | **PASS** | `logs/verification/VER-20261204-003/A2.md`: pytest 997 passed; гейт-схема verbatim; контрфакт честный (conf-hash судьи `03adaed9…` F4=F5); 5 LOW/INFO (run.json 4/13, n_desc_errors 16, used_folds 6, test_power non-informative, p_calibrated коллапс) — не MATERIAL |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | **PASS** | `logs/verification/VER-20261204-003/A3.md`: 0 PIT-нарушений (strict <D, gap≥1д), 0 lookahead, identity статична (0 unresolved), side-биекция 25 880/25 880, биекция меток 0 mismatch, conformal/порог train-only, test report-only; 1 MED (purge/embargo не применены в сторе F4/F5, pre-existing, консервативно для NO_GO) + 2 LOW → трекер |
| A4 | CV, калибровка, CI, множественные сравнения | **PASS** | `logs/verification/VER-20261204-003/A4.md`: судья байт-воспроизведён; Wilson LB 0.2053⇒0.70 недостижим; МС гейта (66 ячеек⇒ожид. 3.3, 0 passing корректен); ΔF5−F4 z=0.36 n.s., ΔAUC-PR −0.005 P(Δ<0)=0.95 (F5 скорее хуже); EV<0 в обоих протоколах; per-seed всё < random (даже best-of-5 z=−0.40); test не давал «второй шанс» — все 8 проверок PASS |

### W2-A3 — детальная проверка (утечки/PIT/survivorship/roll)

Метод: code-read + независимые расчёты через `.\scripts\run.ps1` (CPU, read-only; скрипты `ver_a3_*.py` в `.tmp/ver_/`, логи `logs/console/20261205_05*.log`). Worktree не тронут (только untracked А1-репро-файлы, не мои).

| # | Проверка | Метод | Результат | PASS |
|---|---|---|---|---|
| 1 | O_* as-of PIT (strict `<D`) | code-read `features_o.py:365-395` `align_panel_to_grid`: `searchsorted(pdays,gdays,'left')-1`, `valid=pos>=0` → последний TRADEDATE **строго < D**; rolling (278-295) только `≤t`; F = front-settle собственного TRADEDATE. Arrow-тест: для всех sampled конечных O_* есть лейк-день `<D` (`pit_arrow_bad_count=0`). Obs-gap по 13 семействам: min 1 / median 1 / max 6 кал. дн — никогда день-D | strict `<D`, 0 same-day | **PASS** |
| 2 | O_* независимый пересчёт | 6 случайных (contract,day): recompute OI/vol (суммы front-экспири, identity-join, тот же `options_iv.implied_vol`) | **OI/vol сошлись байт-в-байт** (as-of/identity/expiry-бакетинг верны); IV-поля (`o_atm_iv/o_iv_max_min/o_next_iv`) численно иные — агрегация (pooled-mean по страйку vs среднее групповых C/P; у меня vs builder), обе стороны PIT-строги; точный байт-репро — зона A1 | **PASS** |
| 3 | Identity: статичность / survivorship | `option_identity.py`: лейк+деко дата/desc/listing (401 314 SECID); без календарной зависимости | **0 unresolved-строк Si/BR** из 3 604 211/2 859 139 → OI/vol полны, identity-join историю не фильтрует (survivorship нет) | **PASS** |
| 4 | LASTDELDATE vs факт торговли | Si 428/RTS 120: decoded месяц-end (2019-10-31) vs последний trade (2019-11-01), Δ −1..−4 дн; 74 740/75 168 совпали/позже | декодер-точность (месяц-код); ≤4д/365≈1% T; PIT-известно | **LOW** |
| 5 | F5: сборка, арность, O_* per-key | `f5_store`/`build_f5`: F4-core + 22 O_* spec-порядок, assert 182, 0 дроп; O_* 12 940 ключей (1/(contract,day)); side-независимость (0 mismatch на 4 000 пар) | 25 880×190, 182 features, 0 дроп | **PASS** |
| 6 | Side-биекция F5↔labels + таргеты | outer merge (contract,day,side), side-map 0→+1/1→−1: 0 f5_only/0 lab_only/25 880 both; y/r_multiple/barrier — 0 mismatch на 5 000 | биекция и таргеты точны | **PASS** |
| 7 | Label-meta / price-level в фичах | запрещ. фрагменты; `e_tp_over_exp_park/e_sl_over_exp_park` = `k_tp·atr_pct/(σ_ref√h)` (**features_v3.py:1743-1750**) — PIT-vol-расстояние из констант геометрии (1.65/1.0/30)+PIT atr_pct, будущих цен/y/barrier нет; `basis_slope/v_slv_*` — подстроки B/V; `guard_no_label_leak` (dataset_v5.py:121) | label-meta/price-level в 182 фичах нет | **PASS** |
| 8 | Split: хронология и доли | day-axis 1400/299/299 (70.07/14.96/14.96% — day-assert ≤15%), рубежи 2024-07-26/2025-09-26; rows 17 512/4 224/4 144 (67.7/16.3/16.0% — day-ось ADR-0014, как у F4/v1b). 0 train≥val-start, 0 val≥test-start, 0 кросс-сегментных, split==day-boundary (0 mismatch) | хронология корректна | **PASS** |
| 9 | Purge/embargo на границах | `f4_store.yaml:15-16`/`build_f4.py:272`: purge=30/embargo=5 **записаны, НЕ применены**; `assign_split` (f4_store.py:201-215) — только по дню | 822 train (4.7%) с ord≥n_train−30 → H=30-метки тянутся в val-окно; 120 val / 150 test в головах сегментов; WFCV purge=30 (train_d5.py:668) есть, финальный fit/sудья — без purge. **Pre-existing (F4/W2), идентично F4/F5 → ΔF5≈F4 не затронут; оптимизм только поднял бы метрики модели, модель ниже base → консервативно для NO_GO** | **MED** |
| 10 | TCN harness: conformal/порог/test | `fit_sequence_preprocessor` — train-only (tcn_v3.py:246-258); conformal-day-split — только OOF-train, disjoint (conformal_d5.py:49-85); threshold на val; test — power-check при пороге, `reason=no_threshold` иначе (train_d5.py:462-480, :643); судья — family из front_calendar (time-invariant), EV на `c_R_cash`, per-seed сохранены | conformal/порог train-only; test report-only | **PASS** |

**Вердикт A3: PASS.** Материальных утечек нет; 1 MED (п.9) + 2 LOW (п.4; row-доли 16.3/16.0% > 15% — день-ось по ADR-0014, как в прошлых фазах) — ни одно не меняет NO_GO-направление.

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки, корреляции | **PASS** | `logs/verification/VER-20261204-003/A5.md`: 7/7 атак отражены — альт. селекция max 0.464@56 (n<100, шум МС), EV<0 при fee×1.1/slipp×1.5/×2 (−0.237…−0.249R), «чистый» IV-пул хуже random, capacity (test n≈75<100) + precision (0.297) оба блокера, O_* канал пуст (max\|IC\|=0.011), снятие кластер-капа 0.417@96 ≪0.70; p_raw-ранг дегенеративен (спред ~3e-5); oracle: 0.70 емкостно достижим, близко нет — NO_GO выживает |
| A6 | Приёмка, runbook, документация | **PASS** | `logs/verification/VER-20261204-003/A6.md`: 8/8 чек-листа (артефакты, воспроизводимость 7 команд, test цел, git/секреты, док-консистентность, stop-rule, продление W3, merge-готовность), блокеров 0; 3 INFO (хронология sha, 967→997, run.json LOW) |

## Трекер (находки волн; правки — после завершения verification, одной консолидированной серией)

- **MED-doc (W1-A1):** физический лейк options = **24 361 348 строк** (сумма 13 семейств); `run.json rows_total=3 474 934` — только resume-кредит 4 до-качанных семейств (LK/CR/NA/SF) последней инвокации (`scripts/ingest_options.py:209-271`, assets последнего апдейта). Во всех доках цикла (EXP-20261204-002 §3, ceiling-отчёт §1, STATE п.19/header, journal 2026-12-05) число «3 474 934 строки» → исправить на «физический лейк 24 361 348 строк (13/13×1962), run.json rows_total 3 474 934 = resume-кредит». Производные артефакты читают физические файлы — на вердикт/числа O_*/F5/TCN **влияния 0**.
- **LOW (W1-A2):** identity 16 «none» = `n_desc_errors 16` (делистированные десятичные SILV), влияния нет (SV coverage 1.0) → задокументировать в EXP/identity-отчёте.
- **LOW (W1-A2):** `run.json` лейка документирует только последнюю инвокацию (resume 4/13 семейств) → зафиксировать полный/агрегированный манифест лейка (13 семей, 24 361 348 строк) как справочник (оформить в docs + EXP-20261204-002 §3).
- **LOW (W1-A2):** `test_power` D5 дегенеративен (val-порог≈min → 3452/3452, 660.9 сд/мес) — report-only → пометить «non-informative» в train_d5.
- **MED (W2-A3, п.9):** purge=30/embargo=5 в F4/F5 **записаны, но не применены** (`f4_store.yaml:15-16`, `build_f4.py:272`, `assign_split` f4_store.py:201-215 — только day-based): 822 train-строки (4.7%) с H=30-метками, тянущимися в val-окно; 120 val / 150 test в embargo-головах. WFCV purge=30 есть (train_d5.py:668), финальный fit/sудья — без purge. Pre-existing (F4/W2, VER-20261204-001), идентично для F4/F5 → NO_GO не затрагивается; фикс: применять purge/embargo к train-выборке в D5-харнессе.
- **LOW (W2-A3, п.4):** identity LASTDELDATE для 428 Si / 120 RTS код-месяц-end на 1–4 дня раньше последней торговли (пример 2019-10-31 vs 2019-11-01) — декодер-точность, T занижается ≤1%, влияния на IV/PIT нет.
- **LOW (W2-A3, п.8):** row-доли сегментов F5 67.7/16.3/16.0% > 15% по строкам — артефакт day-оси сплита (ADR-0014, day-доли 14.96% ≤15%), как у F4/v1b; не изменено этим циклом.

## Итог

- Все 6 PASS: **да (6/6, VER-20261204-003)** — A1 байт-репро · A2 code-review · A3 утечки/PIT · A4 статистика · A5 red team · A6 приёмка
- Блокирующие замечания: **нет** (0 блокеров; ни одно замечание не MATERIAL, вердикт NO_GO не затронут)
- Что исправлено и какие волны перезапущены: исправления волн не требовались — все 6 вердиктов PASS с первого прохода; после verification выполнена консолидированная правка документации по трекеру (MED-doc «физический лейк 24 361 348 строк vs run.json resume-кредит 3 474 934» во всех доках цикла + LOW-пометки) только docs-коммитом в рамках VER-закрытия (volny fix = none, правки не меняли код/данные/метрики)
- Решение оркестратора: **merge в main** (fast-forward `wip/no-wait-options`), цикл PLAN-20261204 полностью закрыт честным NO_GO; test не сожжён; живая торговля запрещена; следующий research-цикл — только на новых данных (W3 forward-сбор ADR-0022, фоном)
- Подпись/дата: opencode (оркестратор), 2026-12-05
