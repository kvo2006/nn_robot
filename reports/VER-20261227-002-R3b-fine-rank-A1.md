# VER-20261227-002 — R3b (fine-rank маргин, T-20261226-101) — слепая проверка A1

- **Проверяющий:** A1 (независимое слепое воспроизведение), VER reduced-волна R3b.
- **Артефакт:** `scripts/diag/surge_r3b_20261227.py` (AMEND R3b-1 инкорпорирован), `tests/test_surge_r3b_20261227.py`,
  `reports/surge-r3b-20261227.{json,payload.json,md}`.
- **Метод:** только собственные запуски + чтение кода; эталон взял для сравнения **после** собственного прогона
  (`reports/surge-r3b-20261227.md` и `…json`). Вердикты других проверяющих не смотрел.
- **Дата:** 2026-12-27. Окружение: venv `D:/Projects/nn_robot/.venv` (Python 3.14.7), Windows, CPU (GPU не задействован).

## 1. Команды (мои)

```powershell
# КАНОН (отдельный процесс) -> .tmp/r3b_a1/canon.*
.\scripts\run.ps1 scripts/diag/surge_r3b_20261227.py --out .tmp/r3b_a1/canon
# RERUN (отдельный процесс) -> .tmp/r3b_a1_rerun/rerun.*
.\scripts\run.ps1 scripts/diag/surge_r3b_20261227.py --out .tmp/r3b_a1_rerun/rerun
# независимый пересчёт SHA канона по коду _payload_sha
.\scripts\run.ps1 -m pytest tests/test_surge_r3b_20261227.py -q  # (NNR_HEAVY=1; в фоне)
```

- Примечание об операции: первый запуск канона завершил ВСЮ вычислительную часть (`L1/L2` совпали) и упал только на
  `write_text`, т.к. `.tmp/r3b_a1/` не существовало (pathlib не создаёт родителей) — ошибка моего вызова, не кода
  (штатный путь `reports/` существует). Создал каталог и перезапустил; результаты ниже — от чистых канона и RERUN.

## 2. Детерминированность (побайтово)

| Прогон | payload-SHA256 |
|---|---|
| канон (A1) `.tmp/r3b_a1/canon.json` | `e8df93331c480ffe71b46e8f4911ad36101970df9c6f22c57d588c4baf98fd1c` |
| RERUN (A1) `.tmp/r3b_a1_rerun/rerun.json` | `e8df93331c480ffe71b46e8f4911ad36101970df9c6f22c57d588c4baf98fd1c` |
| **эталон** `reports/surge-r3b-20261227.json` | `e8df93331c480ffe71b46e8f4911ad36101970df9c6f22c57d588c4baf98fd1c` |

- SHA пересчитан независимо функцией кода `surge_r3b_20261227._payload_sha` (исключены `generated_utc/elapsed_s/
  payload_sha256/timing` + вложенные `timing_s` легов и `elapsed_s` батарей — `surge_r3b_20261227.py:1213-1228`):
  канон и RERUN совпадают между собой и с эталоном. **канон == RERUN == эталон**.
- Полный научный payload канона структурно равен эталону (сравнение dict-в-dict по всем ключам кроме wall-clock —
  скрипт `.tmp/r3b_a1/compare_key.py`: `payload (scientific) equal: True`).

## 3. Ключевые числа (сравнение с эталоном, допуск 1e-9)

Все числа совпали с эталоном (file:line — отчёт канона `.tmp/r3b_a1/canon.json`):

| Пункт | Эталон | Мой канон | Вердикт |
|---|---|---|---|
| base: pool mean / p5 / worst / dd / cost / n | 5.326 / −3.15 / −5.15 / −7.76 / 0.615 / 645 | идентично | **PASS** |
| base: EVg_pool | 101.96 | 101.96 | **PASS** |
| base: frozen EVg / n | 129.43 / 763 | идентично | **PASS** |
| base: deployment_ref (logit/q0.88/k5/dec0.55/floorNone; mean/dd/n/evg) | 3.31 / −4.47 / 1445 / 122.5 | идентично | **PASS** |
| L1: evg_leg / ΔEVg / LB / UB95 / p / std | 142.11 / 40.16 / −14.29 / 94.24 / 0.1105 / 33.12 | идентично | **PASS** |
| L2: evg_leg / ΔEVg / LB / UB95 / p | 121.92 / 19.96 / −29.30 / 71.5 / 0.246 | идентично | **PASS** |
| Holm k=2: p_adj / sig / adopted / FAIL-критерий | [0.221, 0.246] / [F,F] / [] / True | идентично | **PASS** |
| frozen-политика: L1 −14.05 (LB −60.63); L2 −16.41 (LB −63.1) | да | идентично | **PASS** |
| parity v5: n/evg/mean/p5/worst/dd | 3115 / 64.4 / 2.376 / −3.69 / −4.19 / −11.21 | идентично (`ok: True`) | **PASS** |
| model_determinism {logit_w, gbdt_w, knn} | true / true / true | идентично | **PASS** |

L1 per-fold select: `gbdt/q.85/…`, `logit/q.92/k4/…`, `logit/q.92/k5/…`, `gbdt/q.88/k5/dec.65/…`,
`logit/q.92/k5/floor-.02` (значения mean/worst/cost/fold_fail=True) — совпали. L2 per-fold (knn): `q.88/k5/floor-.02`,
`q.85/k5`, `q.92/k4`, `q.9/k5`, `q.92/k3` — совпали. `fold_fail=True` во всех 10 строках (эталон: строки 22–31
`reports/surge-r3b-20261227.md`).

## 4. Инварианты и процедурные требования

| Инвариант | Проверка | Вердикт |
|---|---|---|
| `n_test_read = 0` (ADR-0044, test не читался) | оба отчёта `n_test_read: 0`; assert `n_test_in_aggregates == 0` в `_run_judge`/parity (код `:897`, `:1166`) | **PASS** |
| frozen `judge v4/v5`, скор-фикс gbdt70, df-h1 не изменены | `git status --porcelain`: `surge_judge_v4.py/v5.py` tracked и **без изменений**; S.npz SHA256 `E9EC75C5…`, df-h1 parquet SHA256 `5A7EC733…`; parity-контроль бит-в-бит воспроизведён ⇒ данные идентичны | **PASS** |
| multiprocessing ≤ 8 | `mp.Pool(processes=8)` (default `--n-workers 8`), console `Pool[8]`; spawn-совместимо (`_init_worker`/per-process `_shared()`) | **PASS** |
| книга ≤ 1 с/прогон | ~750 вызовов судьи за ~153–163 с на 8 воркерах ⇒ per-book << 1 с | **PASS** |
| GPU не использовался | script: sklearn KDTree / XGB-hist `n_jobs=1` — CPU, GPU-импортов нет | **PASS** |
| fast gate | `test_fast.ps1`: **379 passed** | **PASS** |
| heavy suite | `NNR_HEAVY=1; pytest tests/test_surge_r3b_20261227.py -q`: **28 passed** (вкл. `test_canon_payload_matches` — in-process канон == сохранённый эталонный payload) | **PASS** |

## 5. Участие A-M2 (24ч select-зазор L2 kNN)

- Логика исключения соседей — `_knn_mean_ev_gap` (`surge_r3b_20261227.py:308-334`), чистая функция, покрыта юнит-тестом
  `test_knn_mean_ev_gap_pit_excludes_future`; select-зазор применяется только для `leg=="L2"` в select-фазе
  (`_book_nested_task`, `exclude24h=(leg=="L2")` `:536-537`; `_ev_hat_sel_24h` `:337-352`).
- Поведение на df-h1 (deviations `a_m2_struct`, `:140-146`): fold 3 (зазор fit-select 72 ч) — gap==no-gap полностью;
  folds 4–7 (24 ч) — меняются лишь 1–10 select-слотов; NaN в gap-EV̂ не возникает. Проверено heavy-тестом
  `test_knn_select_24h_gap_boundary` (PASS, фолд 3 n_diff==0, folds 4–7 ≤5 %). Описание в отчёте корректно.

## 6. Абсолютная интерпретация результата (моя, как A1)

Мой прогон воспроизвёл эталон: **оба исполнившихся лега FAIL** — L1 ΔEVg +40.16 бп, но CI LB −14.29 (p 0.1105);
L2 ΔEVg +19.96 бп, CI LB −29.30 (p 0.246); Holm adj [0.221, 0.246] не значимо; adopted = [], FAIL-критерий = True,
L3 = NOT-RUN. Батарея не запускалась (gate EVg FAIL в обоих легах, `battery.L1/L2.run == false` — соответствует
коду `:1096-1099`). Вердикт артефакта соответствует FAIL-критерию пре-рега — расхождений не обнаружено.

## 7. Проблемы

- **BLOCKER:** нет.
- **HIGH:** нет.
- **MED:** нет.
- **LOW:** ничего в артефакте; только моё операционное примечание — `--out` в несуществующий каталог падает с
  `FileNotFoundError` (не создаёт родителей), штатный `reports/` не затрагивается.

## Итоговый вердикт

**REPRODUCED.** Канон == RERUN == эталон (`e8df93…`), все ключевые числа и инварианты совпали (10/10 PASS),
fast 379 и heavy 28 зелёные, frozen-файлы не изменены, n_test=0, GPU не использовался.
