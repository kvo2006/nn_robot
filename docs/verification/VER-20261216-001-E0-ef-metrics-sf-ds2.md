# VER-20261216-001 — E0: канон-судья `ef_metrics` + immutable стор SF-DS2 (EVENT-FOUNDRY, тег `ef-E0-done`)

- **Артефакт:** канон-судья `src/nn_robot/signal/ef_metrics.py` (`zfam`/`book`/`partial_rank_ic`/`sk_stats`/
  `bk_stats`/`power_tables`/`sk_gate_power`/`oracle_and_caps`/`skill_money_curve`, CPU-only, без torch) +
  builder `scripts/diag/sf_ds2_20261215.py` (immutable train-only, M1a verbatim E2DS2 + M1b из дивидендов
  2014+) + канон `scripts/diag/ef_s0_20261215.py` + тесты `tests/test_ef_metrics.py` (20) +
  канон-репорты `reports/ef-s0-20261215.{json,md}`, `reports/sf-ds2-20261215.{json,md}` +
  артефакт-данные `data/processed/sf_ds2/RUN-20261216-182959-sfds2/sf_ds2.parquet` +
  документы с числами (TRIALS T-20261215-43, EXP-20261216-001, STATE update-40, NEXT) — **материальный**.
- **Git SHA:** HEAD канона `05a15b6` (E0-код/отчёты untracked до коммита волны — A1/A2 работают на этом
  HEAD, payload 1-в-1); финальный HEAD волны = коммит + тег `ef-E0-done` (docs+reports+scripts+tests одним
  коммитом, push `wip/lp-net --tags`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261215-43 (пре-рег ДО прогона), `docs/research/
  PLAN-20261215k-event-foundry.md`, `ADR-0034` (гейт SK primary point≥0.10∧CI LB>0∧placebo≥q99; BK secondary
  Δ≥+0.30∧CI LB>0; `test` отложен до E5).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Что один-в-один обязано повториться (пре-рег T-20261215-43)

1. **anchor_all_ok True**: X5 train mean **3.035** / p5 **−2.574** / worst **−16.007**; V0 train
   **4.064 / −4.408**; trainval X5 **1.913 / −6.484** (месяц = `d_ex.to_period('M')`, капы M1a 8 / M1b 5,
   RISK 0.004, event cost; frozen sf_ds1).
2. **Мощность** (null, perm `dyield` в (family,month)): перв. B=600 seed 20261213 → Δ-book SD 0.290 →
   **MDE₈₀ 0.720** (q99 1.363); partial IC SD 0.040 → **MDE₈₀ 0.099** (q99 внутриклеточный 0.092,
   recheck4-глобальный 0.105 — обе в репорте); контроль B=300 seed 20261215 → 0.289/0.718 и 0.044/0.11;
   MDE-фактор 2.485.
3. **SK-гейт мощность**: 0.5 / 0.8944 / 0.9938 при IC 0.10/0.15/0.20 (SE 0.040).
4. **Позитив-контроль**: SK 0.703 (CI [0.673,0.736]), BK Δ **+1.2715** (CI [0.798,1.792]) — «λ=0.7→+1.27».
5. **Оракул/капы**: 7.694 train / 7.087 trainval (gap +4.66/+5.17); cap-связывание M1a 49.3 % / M1b 34.3 %.
6. **Кривая навык→деньги** (60 повт., seed 20261215): pred IC 0.02→+0.219…0.277→+0.611 train (trainval до
   +0.963); точный остаток λ=0.70 → +1.272/+1.279, λ=1.50 → +2.142/+2.156.
7. **SF-DS2**: train **1524** = M1a 574 + M1b **950 / 85 мес** (2016-04-01…2023-09-04); **val/test строк 0/0**
   (fail-closed — если бы построилась тест-строка → exit 1); train_only_ok true; pit_flagged_rows 0;
   lookahead_ok true; drops M1b: n_i_lt_21 225, n_dup_secid_day 24; факт-чек vs «~78 мес / ~1850».
8. **Детерминизм**: канон == RERUN, payload_sha256 байт-идентичен (кроме `generated_utc`);
   `reports/ef-s0-20261215.json` == `67dc9d86a360be30e31b86d673d9a98c462e2398f68d421a63a4d3f35dcf8d99`;
   `reports/sf-ds2-20261215.json` == `ff07905b3e23a100fee64986223990bcd31d4ff51eafd22745f5b6a5210747fa`;
   parquet `606d00c4836853812e9fa3e726731f7b1096aeb83e1e465f66d58827c72e29ba`.
9. **Тесты**: `tests/test_ef_metrics.py` 20 passed; полный pytest **1994 passed exit 0**.
10. **Инварианты**: test-файлы не читались/не трогались; границы val/test не двигались; цель 2.914 %/мес,
    риск 0.4 %, сплит 70/15/15, геометрия — frozen; живая торговля запрещена (G7/G8).

## Факты канона (2026-12-16 — канон + RERUN канона + RERUN sf_ds2 выполнены)

- `reports/ef-s0-20261215.json` payload **`67dc9d86…`** — канон и RERUN байт-идентичны (diff только
  `generated_utc`); `reports/sf-ds2-20261215.json` payload **`ff07905b…`** — канон и RERUN байт-идентичны.
- anchor_all_ok **True**, числа п.1–8 подтверждены каноном (см. `reports/ef-s0-20261215.md`).
- Полный pytest **1994 passed exit 0** (лог `logs/console/20261216_182250_-m.log`); `test_ef_metrics.py`
  20 passed; `test_docs_budget.py` 7 passed; `check_docs_budget.py` exit 0.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства (заполняет субагент) |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | байт-репро на HEAD `05a15b6`: канон `ef_s0_20261215.py` payload **`67dc9d86…`** 1-в-1 (diff только `generated_utc`); anchor 3.035/−2.574/−16.007, V0 4.064/−4.408, trainval 1.913/−6.484 (anchor_all_ok true); мощность B=600: 0.29→MDE₈₀ 0.72 (q99 1.363), IC 0.04→0.099 (q99 0.092/0.105); контроль B=300: 0.289/0.718, 0.044/0.11, фактор 2.485; SK-гейт 0.5/0.8944/0.9938; blind 0/0; поз.-контроль SK 0.703069…/BK +1.2715; оракул 7.694/7.087 (gap 4.659/5.174), капы 0.493/0.343; кривая все 10 строк (0.02→+0.219…0.277→+0.611, trainval +0.963; λ0.70→1.272/1.279, λ1.50→2.142/2.156). Builder `sf_ds2` новый RUN-*: payload **`ff07905b…`** и parquet **`606d00c4…`** байт-идентичны канону; факт-чек 1524=574+950/85 мес, val/test 0/0, pit 0, lookahead ok. `test_ef_metrics.py` **20 passed exit 0**. Инвариант: `grep 'test'` в ef_metrics/ef_s0 = 0, в sf_ds1.parquet сегмента test нет физически. 0 BLOCKER / 0 MEDIUM / 2 LOW non-material |
| A2 | Ревью кода/логики против спецификации | **PASS** | слепое ревью 11/11 пунктов пре-рега vs код с `file:line` (см. таблицу отчёта): anchor `ef_metrics.py:106-124/94-103`+`ef_s0:100-122`; power `ef_metrics.py:297-345`; SK-гейт `:162-215`; BK `:240-271`; oracle/caps `:367-403`; sf_ds2 `sf_ds2:98/104/107-114/124-129`; детерминизм `ef_metrics:59-69`+`:190-193`; тесты 20 passed. Leak/lookahead/PIT проверены: test-сегмент не читается (grep 0), PIT `declared≤day`+`FEATURE_MAX_IDX<REQUIRED`, целевые остатки — намеренный контроль судьи, не утечка. Инварианты не тронуты. **0 BLOCKER / 0 MEDIUM / 5 LOW non-material** (L1 subset-of-months CI sk_stats vs BK; L2 raise только на test, не val; L3 нет единого pass_all в sk_stats; L4 MDE80_Z 2.485 vs 2.4865; L5 global vs within-cell rank конвенция — задокументирована) |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope; входы frozen (sf_ds1 VER-20261214-004 PASS; панель `data/reference/xsec_panel/` E2DS2); sf_ds2 — train-only, `declared_date ≤ train_end`, pit 0, lookahead_ok — контролировано A2 с `file:line` и аудит-счётчиками канона |
| A4 | CV, калибровка, CI, множественные сравнения | — | месяц-блок bootstrap B=2000 seed 20261214 (CI), placebo B=200 seed 20261213 (внутриклеточный), power B=600/300; N_trials пре-закреплён, без подбора |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; книга — event cost (futures-нога 2.1 бп, S2-PASS), RISK 0.004, worst-стоп в якоре −16.007; капы/абстенция — в E4 |
| A6 | Приёмка, документация, готовность | — | там же; docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER); инварианты (test не читался, цель/риск/сплит/геометрия frozen) |

## Итог

- 6 PASS: reduced-scope **2/2 (A1+A2) — ЗАКРЫТ 2026-12-16** (A1 байт-репро с нуля payload 1-в-1 +
  независимый пересчёт всех чисел; A2 слепое ревью 11/11 пунктов, 0 BLOCKER / 0 MEDIUM /
  **5 LOW non-material** [L1 subset-of-months CI в sk_stats vs BK-кратности; L2 raise только test не val;
  L3 sk_stats без единого pass_all; L4 MDE80_Z 2.485 vs 2.4865; L5 global/within-cell rank q99];
  полный pytest 1994 passed exit 0 — лог `logs/console/20261216_182250_-m.log`).
- Блокирующие замечания: —
- Решение оркестратора: **E0 = PASS** (T-20261215-43). test не читался/не сжигался; frozen-входы не тронуты;
  цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8); медаль — коммит +
  тег `ef-E0-done` + push `wip/lp-net --tags`; далее E1 ∥ E2 (субагенты ≤2, пре-рег в TRIALS до прогонов).
- Подпись/дата: opencode, 2026-12-16.
