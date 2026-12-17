# VER-20261217-003 — E3: FoundryNet Stage B/C на GBDT/TabM (EVENT-FOUNDRY, тег `ef-E3-done`)

- **Артефакт:** канон волны E3 — `src/nn_robot/models/ef_net.py` (TabMMini K=16 interleaved + gating pooling
  + FiLM-адаптеры; objectives MSE/ListNet/SPO+ soft-top-k; хелперы `z_group`/`build_cells`/`month_sample_weight`;
  `MODEL_FEATURES` = PIT − `dividend_net`, CUDA fail-fast), канон-скрипт `scripts/diag/ef_e3_20261217.py`
  (CPCV-6 expanding OOF, purge 21, ns-тайминг, двухстадийный остаток E1-verbatim, комбинированный скор
  `zfam(dyield) + z_group(res_pred)`, 6 конфигов, судьи SK/BK, BH FDR, детерминизм ×2),
  тесты `tests/test_ef_e3.py` (17), канон `reports/ef-e3-20261217.{json,md}` + `-rerun`, пре-рег
  `T-20261215-46` + **AMEND E3-1** (TRIALS) — **материальный** (числа, verdict weak).
- **Git SHA:** HEAD канона `7c3e1ea` (ветка `wip/lp-net`; финальный HEAD волны — коммит + тег `ef-E3-done`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261215-46 + AMEND E3-1 (пре-рег ДО прогона),
  `docs/research/PLAN-20261215k-event-foundry.md` §2.3/2.6 (§4/§5), ADR-0034.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Что обязано повториться (пре-рег T-20261215-46 + AMEND E3-1)

1. **SK-гейт PASS** ⇔ point ≥ 0.10 ∧ CI LB > 0 ∧ placebo ≥ q99 ∧ знак ≥ 2/3 фолдов (5 сидов × CPCV-6,
   ensemble mean по сидам, судья `ef_metrics.sk_stats`: month-block bootstrap B=2000 seed 20261214, placebo
   B=200 seed 20261213). **Verdict**: PASS/kill/weak по правилу; ожидание — weak/kill (SK ≈ 0 после E1/E2).
2. **X-схема (AMEND E3-1):** `MODEL_FEATURES` = 10 PIT-фич **без `dividend_net`** (прокси dyield-якоря
   исключён при rank-IC гейте); forward/диагностика исключены; `dyield` никогда в X.
3. **Таргет/скор E1-verbatim:** двухстадийный остаток `res = z(net_R) − b1·z(dyield)`; судимый
   `zfam(dyield) + W·z_group(res_pred)` (W=1.0).
4. **CV/OOF без утечки времени:** ns-сравнение `d_ex_ns < (start − 21д).value`; fit < len(d) (фолды 1–5 —
   только прошлое); блок 0 skip; OOF 1292 (из 1442).
5. Детерминизм: канон == RERUN (payload_sha256 байт-идентичен, кроме generated_utc; witness identical True).
6. CUDA fail-fast; GPU-бюджет ≤ 4 ч.
7. Инварианты: test-сегмент не читался; sf_ds2 (sha `606d00c4…`) не изменён; цель/риск 0.4 %/сплит
   70/15/15/геометрия frozen; живая торговля запрещена (G7/G8).

## Факты канона (2026-12-17; канон выполнен автором, RERUN — см. детерминизм)

- **Verdict: weak** — max SK **0.0738** (`tabm_mse_no_adapt`, CI [0.002, 0.141], LB>0 True, но placebo real
  0.0738 < q99 0.0843, p 0.040, folds 4/5, q_bh 0.239 > 0.10) ∈ [0.05, 0.10) — не PASS, не kill.
- per-config SK: gbdt_mse **0.0000** (CI [0,0]) · gbdt_listwise 0.0323 · tabm_mse 0.0064 · tabm_listwise
  0.0188 · **tabm_spop (primary) 0.0193** · tabm_mse_no_adapt 0.0738. **FDR rejected = []** (6 конфигов).
- BK Δ: gbdt_mse 0.000 · gbdt_listwise −0.190 · tabm_mse −0.513 · tabm_listwise +0.140 · **tabm_spop +0.225**
  · no_adapt +0.213 (MDE₈₀ 0.720 — ни один значим). Калибровка primary: predicted +0.13 vs realized +0.225,
  diff +0.095 (ok ≤ ±0.25).
- Данные: 1442 band-fi (M1a 574 + M1b 868), 124 secid, 74 мес, OOF **1292**; GPU RTX 5060 Ti, torch peak
  100 MB, elapsed канон 1158 s; payload канона `f68b2070…`, witness ens sha `77bdbfcc…`.
- `tests/test_ef_e3.py` 20 passed; полный pytest **2041 passed, 1 skipped, exit 0**.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства (заполняет субагент) |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** (см. отчёт ниже) | 2 независимых полных GPU-прогона (canon+rerun): payload == `f68b2070…` == авторский rerun (детерминизм ×2 через независимые сессии); сверить SK/BK/FDR/клетки/мес/OOF (1292) до знака по `reports/ef-e3-20261217.json` (6 конфигов × ~10 метрик); `test_ef_e3.py` 17 passed (до патча тестов; теперь 20); инварианты (sf_ds2 sha не изменён, test не читается, ns-без-утечки: fit < len(d)); CUDA fail-fast. A1: все 6 SK/BK/fold совпали до полной float-точности; payload `f68b2070…` во всех 4 файлах (A1 canon/rerun + автор canon/rerun); инварианты 5/5 PASS |
| A2 | Ревью кода/логики против спецификации | **1-й проход FAIL (scoped)** → исправлено (M1/M2 — тесты, M3/M4 — документированы в TRIALS E3-2) → 2-й проход FAIL (scoped, тест ns отвязан от раннера) → **рефакторинг хелперов `to_ns_int64`/`purge_fit_mask` + wiring → финальный PASS** (см. ниже) | слепое ревью с `file:line`: X-схема `ef_net.py` (MODEL_FEATURES без dividend_net, FORWARD/BLIND исключены; **PASS**), двухстадийный остаток + комбинированный скор (E1-verbatim; **PASS**), ns-тайминг purge (хелперы + тест на том же пути; **PASS**, мутационно подтверждён), SK-гейт/placebo/FDR (ef_metrics B=2000/B=200, seeds; **PASS**), ensemble = mean по сидам (**PASS**), det-флаги (**PASS**), CUDA fail-fast (**PASS**), OOF блок 0 skip / min fit 40 (**PASS**), тесты (20 passed; M1/M2 закрыты, M3/M4 — L, документированы) |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope; PIT satisfied by construction (sf_ds2, нет кросс-источников); ns-fix исключает горизонта фильтра; блок 0 skip; test не читался |
| A4 | CV, калибровка, CI, множественные сравнения | — | 5 сидов, ensemble mean (не best-of-N); month-block bootstrap B=2000 (CI) + placebo B=200; BH FDR по 6 конфигам; predicted-vs-realized ±0.25 |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; книга — event cost (futures-нога 2.1 бп), RISK 0.004; weak — информационный, не издержечный |
| A6 | Приёмка, документация, готовность | — | docs-as-code в коммите волны (TRIALS/AMEND/EXP/journal/STATE/NEXT/VER); инварианты (test не читался, цель/риск/сплит/геометрия frozen); честный weak зафиксирован, решение владельцу |

## Итог

- reduced-scope **2/2 (A1+A2) ЗАКРЫТ 2026-12-17**: **A1 PASS** (независимая GPU-репро ×2, детерминизм ×2,
  метрики до полной float-точности, инварианты 5/5), **A2 PASS** (после 2 циклов исправлений: M1/M2 — тесты
  закрыты мутационно, M3/M4 — задокументированы post-hoc в TRIALS E3-2; рефакторинг ns-хелперов
  поведенчески-эквивалентен — канон+RERUN из закоммиченного кода снова payload `f68b2070…`). BLOCKER-ов 0.
- Медиум-трекеры (при наличии): front-loaded fold-1 сигнал `tabm_mse_no_adapt` (+0.240 → −0.014) —
  regime-специфичный, не устойчивый; GBDT-регрессия даёт константу (нет rank-вариации) — интерпретация,
  не баг.
- Решение оркестратора: **E3 = weak — решение владельцу** (по пре-регу: max SK 0.074 ∈ [0.05, 0.10);
  гейты E4 недостижимы: SK ≥ 0.25 / BK ≥ +0.30). Рекомендация — закрыть ветку EVENT-FOUNDRY, продукт = X5;
  final — после решения владельца. test не читался/не сжигался; frozen-входы не тронуты; цель/риск 0.4 %/
  сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8); медаль — коммит + тег `ef-E3-done` +
  push `wip/lp-net --tags`.
- Подпись/дата: opencode, 2026-12-17.

## Отчёты субагентов

### A1 — независимое воспроизведение (GPU) — **PASS**
- 2 независимых полных GPU-прогона (canon+rerun, RTX 5060 Ti, torch 2.14.0+cu132, bf16): Run 1 `elapsed 1165.8 s`,
  Run 2 `1166.0 s`, GPU peak 100.3 MB; оба verdict `weak`.
- **Детерминизм ×2 через независимую сессию:** `payload_sha256 = f68b20706cd0fe26505057…867` во **всех 4 файлах**
  (A1 canon, A1 rerun, автор canon, автор rerun); witness `identical=True` между A1-парами; единственное
  пост-хэш различие — запись `witness` (вне payload, по дизайну).
- **Метрики 6/6 совпали до полной float-точности JSON** (не только 6 знаков): gbdt_mse 0.0000 (BK 0), gbdt_listwise
  0.032271… (BK −0.19), tabm_mse 0.0064286… (BK −0.513), tabm_listwise 0.018815… (BK +0.1396), tabm_spop
  0.0193373963… (primary, CI [−0.04071127249583539, 0.07513925596836929], BK +0.2249), tabm_mse_no_adapt
  0.0737743101… (BK +0.2127); fold_sk идентичны; max_sk 0.0738; rejected_fdr []; calibration_diff +0.095;
  данные: 1442 (M1a 574/M1b 868), 124 secid, 74 мес, OOF 1292, month_range 2016-04-18…2023-09-05; ens_sha
  primary `77bdbfcc…` — совпал.
- **Инварианты 5/5 PASS:** (1) sf_ds2.parquet sha `606D00C483685381…` не изменён, seg ⊆ {train} (`ef_e3.py:148`),
  test не тронут; (2) purge без будущего: `d_ex_ns` ns-конверсия `ef_e3.py:264`, сравнение `:273`, блок 0 skip
  `:271`, OOF 1292 < 1442; (3) CUDA fail-fast `ef_e3.py:485-486` + `ef_net.py:246-248`; (4) X-схема:
  `DYIELD_PROXY=("dividend_net",)` исключён `ef_net.py:56-59`, `dyield` не в X, скор =
  `zfam(dyield)+z_group(res_pred)` (`ef_e3.py:316-330`), остаток `res=y−b1·z(dyield)` (`:281-286`);
  (5) детерминизм — все 4 payload равны.
- Тесты: `test_ef_e3.py` 17 passed (на момент прогона A1; после патча M1/M2 — 20 passed). Вердикт A1: **PASS**,
  воспроизводит verdict weak, primary tabm_spop 0.0193, max SK 0.0738, FDR [].

### A2 — слепое ревью кода/логики — **1-й проход FAIL (scoped) → исправлено → re-review [результат]**
- **1-й проход (2026-12-17):** код реализует спецификацию корректно (14 пунктов; **BLOCKER-ов 0**), но **FAIL**
  по item 13: M1 — тавтология `test_ef_e3.py:103` `assert set(A)<=set(A)` (всегда true) + runner-ных `fit_cells`
  и singleton-fallback не покрыты; M2 — нет теста на ns-purge-фикс (если `ef_e3:264` вернётся к
  `datetime64[us]`, все 17 тестов проходят, утечка вернётся незамеченной). M3 (gbdt_mse без family-категории,
  `run_config` regression-ветка, контраст «GBDT без listwise» не идеально чистый) и M4 (SPO+ reward = `res` —
  когерентно AMEND E3-1) — L-уровень, на числа не влияют. **Вывод A2: вычисленные числа E3 не затронуты.**
- **Исправления оркестратора:** (M1) `test_build_cells_and_single` → `test_fit_cells_singleton_fallback`
  (n≥2, disjoint, full cover, single disjoint, сверка с `en.build_cells`) + `test_fit_cells_singleton_month`
  (n=1 → single, n=2 → cell) + `test_tabm_objective_singleton_mse_term` (MSE-терм для single_row_idx);
  (M2) `test_ns_purge_nanosecond_cutoff` (ns-конверсия: фикс-строки не уходят в пре-эмбарго fit, us-вариант
  ложно уходит — тест ловит регрессию); (M3/M4) задокументированы в TRIALS «E3-2 — факт. исполнение vs
  пре-рег» как post-hoc, без перезапуска канона (цена ~2 ч GPU непропорциональна дегенеративному gbdt_mse
  0.0000; best-config не затронут). **Тесты патча не трогают код артефакта** → payload `f68b2070…` не меняется.
- **Re-review (2-й проход, 2026-12-17): FAIL (scoped)** — M1 закрыт (мутационно подтверждён), но **M2
  резидуален**: `test_ns_purge_nanosecond_cutoff` отвязан от раннера (пересчитывает `d_ex_ns` локально,
  ссылается только на `e3.PURGE_DAYS`) → revert `run_config`/`ef_e3:264` к `datetime64[us]` не ловится
  (все 20 тестов проходят, утечка возвращается незамеченной). LOW: docstring `ef_net.fit_cells`.
- **Исправления оркестратора (2-й раунд):** выделены хелперы `e3.to_ns_int64(day_oof)` (ns-конверсия) и
  `e3.purge_fit_mask(d_ex_ns, start, purge_days)` (`ef_e3_20261217.py:157-174`); `run_config` вызывает их
  (`:284/:293`) — тот же объектный путь, что тест (test:190/193). Тест переписан на хелперы: `assert not
  np.any(fit_mask)` + us-вариант (`datetime64[us]`) отличается и ниже ns-кут-оффа. Docstring поправлен
  (`e3.fit_cells`). CPU-probe на реальных sf_ds2: фиты расширяются прошлым-только [150,290,562,813,1205],
  OOF 1292 (совпал с каноном), us-revert меняет fit блока 1: 150→1442 (ловится).
- **Финальный A2 (3-й проход): PASS** — A) M2 закрыт: мутация `to_ns_int64` → `datetime64[us]` даёт FAIL
  теста на `:195` (pytest exit 1), базовая серия 20/20; B) рефакторинг поведенчески-эквивалентен
  (арифметика байт-идентична, `.copy()` на свежем bool-массиве — no-op, downstream read-only); C) все
  прежние пункты чисты; новых BLOCKER/MEDIUM/LOW нет (LOW docstring декларативен, поправлен).
