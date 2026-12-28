# VER-20261228-014-CAND3 — A2 (SURGE-3, кандидат-3, T-20261228-107): ревью скор-сборки + обёртки против пре-рега

- **Агент:** A2 (ревью кода против спецификации; слепой; CPU-только, GPU не использовался)
- **Проверяемое:** скор-сборка `surge_cand3_gbdt70_score_20261228.py` + обёртка A1-батареи `surge_cand3_gbdt70_accept_20261228.py` против пре-рега T-20261228-107 (TRIALS.md:4886-4902)
- **Объекты:** `scripts/diag/surge_cand3_gbdt70_score_20261228.py` · `scripts/diag/surge_cand3_gbdt70_accept_20261228.py` · frozen: `scripts/diag/surge_cand2_accept_20261228.py` · `src/nn_robot/signal/surge_judge_v5.py` · `reports/surge-p2-20261225-real-b.S.npz` · `reports/surge-cand3-gbdt70.S.npz` · `src/nn_robot/signal/surge_judge_v5.py`
- **Не читалось (blinding):** `docs/experiments/EXP-20261228-005*`, `docs/verification/VER-20261228-014*(*a1*)`, `reports/surge-cand3-gbdt70-accept-20261228*.{json,md,payload.json}`, тестовый сегмент
- **Дата:** 2026-12-28

## Вердикт: **PASS** (обёртка/скор соответствуют пре-регу T-20261228-107; 0 BLOCKER, 0 HIGH, 0 MED, 2 LOW)

---

## Таблица проверок

| # | Проверка | file:line | Результат |
|---|---|---|---|
| C1 | Скор `G` = frozen gbdt70 без трансформаций (только чтение npz + astype float64 + assert shape 20087×153); НЕ модуль p_tp-цепочки, НЕ знак S7 | `surge_cand3_gbdt70_score_20261228.py:38-45` (load, требование key `gbdt70`, `asarray(..., float64)`, assert shape/finite); импорты только `argparse/hashlib/json/pathlib/sys/numpy` (`:14-20`) | **PASS.** CPU: `np.array_equal(G, gbdt70, equal_nan=True) = True`; NaN-маски идентичны; max\|Δ\| на общей конечной = **0.0**; n_finite = **1 117 419** (оба). Цепочку/S7 не импортирует, не вызывает (докстринг `:4-5` фиксирует sign(G)/\|G\|) |
| C2 | Обёртка вызывает ровно `run_experiment` из frozen `surge_cand2_accept_20261228.py` (не копия, не переопределение); меняет только score-path/метаданные/out | `surge_cand3_gbdt70_accept_20261228.py:25` (import as b), `:97-98` (`b.run_experiment(score_path=…, n_workers=…, use_pool=True, placebo_n=…, sl_fill=…)`), `:100-104`/`:107-114` (метаданные/out) | **PASS.** Probe: `b.run_experiment.__module__ == 'surge_cand2_accept_20261228'`; модуль резолвится в реальный `scripts/diag/surge_cand2_accept_20261228.py`; в обёртке **нет** `run_experiment`/`_run_judge`/`evaluate_margin` (нет переопределений). Изменения отчёта — только `experiment`, `pre_reg_ticket`, `generated_utc` (искл.), `payload_sha256`; судья/вороны/сплит не трогаются |
| C3 | Гейт-пороги ворот/маргина — из замороженных констант батареи (импорт, не переопределение); никаких новых магических порогов | обёртка `:87` (`b.PLACEBO_N`), `:92-93` (guard placebo≥100 — зеркалит frozen `surge_cand2_accept_20261228.py:1140-1141`); сканирование исходника обёртки на float-литералы | **PASS.** Единственные численные значения в обёртке — строка-докстринг «q=0.85», md-подпись «mean≥2.7 ∧ n≥100» и ключ `rt20.0` (строка) — не пороги. Все ворота/маргины — в frozen батарее: `evaluate_margin` `:712-757`, константы `:89-126` (gate mean≥3/p5≥−3/worst≥−3/maxDD≥−10/CI LB>0/placebo p≤0.05/n≥100; inner worst≥−2.5/cost≤0.27/val-mean≥3.0/by-year≥5/7; NEXT PBO≤0.2/k_f∈{4,5}/FDR q≤0.10/placebo≥100/month-block p≤0.05/cluster✓/conc✓/stress20 mean≥2.7∧n≥100/n_test=0) |
| C4 | Deployment-правило = как в frozen: nested-k → deploy_k = k_f если ∈{4,5}, иначе 4; k=3 исключён из торговли | frozen `surge_cand2_accept_20261228.py:834` (`deploy_k = int(k_f) if (k_f in K_TRADED) else 4`), `K_TRADED=(4,5)` `:90`; обёртка не переопределяет | **PASS.** Правило пре-рега T-107 (`k∈{4,5}`, k=3 исключён, fallback 4) реализовано в frozen батарее без изменений; обёртка передаёт только score/меганид-зависимые аргументы |
| C5 | Аудит n_test=0 присутствует (assert за пределами VAL_END 2025-04-23; `next n_test_0`); `test` не читается | frozen `:368` (`assert res.audit["n_test_in_aggregates"] == 0` в каждом прогоне судьи), `:962-963` (margin n_test/n_test_days), `:765-768` (`_n_test_days` по слотовым дням > val_end), `s0.VAL_END=2025-04-23` (`surge_d0_20261224.py:74`); обёртка `:36` печатает `n_test_read` | **PASS.** Панель оканчивается на VAL_END (D2-иммутабл); `test` не читается ни скором (читает только npz), ни батареей (load_score/`_load` ≤ VAL_END). Аудит — неотключаемая часть frozen батареи |
| C6 | `payload_sha256` вычисляется через `a1._payload_sha` — тот же канон, что у кандидата-2 | обёртка `:103` (`payload = a1._payload_sha(report)`); frozen `surge_cand2_accept_20261228.py:1156` — идентично; `surge_a1_accept_20261227.py:806-811` (исключение тех же трёх ключей) | **PASS.** Тот же хэш-канон и тот же payload-слепок (sort_keys/json) ⇒ сравнение канон==RERUN и между кандидатами корректно |
| C7 | NPZ-скор содержит только провенанс+G; никаких утечек/секретов | `surge_cand3_gbdt70_score_20261228.py:65` (`np.savez_compressed(out, G=G, provenance=…)`); probe | **PASS** (с оговоркой → LOW-1). Probe: keys = `['G', 'provenance']`; провенанс — 11 полей (ticket/score/direction/no_chain/frozen_source/shape/n_finite/mean/share_gt0/source_gbdt70_sha256/payload_sha256), секретов/токенов нет. Нюанс: `frozen_source` содержит абсолютный путь (см. LOW-1) |
| C8 | CPU-сверка: `surge-cand3-gbdt70.S.npz['G']` == frozen `gbdt70`; share>0 ≈ 0.4197, mean ≈ −0.0068 | probe `.tmp/a2_probe_cand3.py` | **PASS.** `np.array_equal(..., equal_nan=True)=True` (макс. различие 0.0 на всех 1 117 419 конечных); **share_gt0 = 0.419682** (≈0.4197); **mean = −0.006841** (−0.0068); shape (20087,153) float64 |

---

## Вывод по соответствию

**Скор-сборка и обёртка кандидата-3 ЧИСТО соответствуют пре-регу T-20261228-107 и замороженной базе:**

- `G` = байт-в-байт frozen `gbdt70` (без центрирования/трансформаций/модуля цепочки/знака S7) — C1, C8;
- скор репродуцируется байт-в-байт: повторный запуск сборщика даёт `payload_sha256 = ed4b12e79d9b76b7910a542973b4996f217d0169cf08bcdec90952664969eaeb` — **тот же, что в канон-артефакте** и в пре-реге (§ИТОГ «скор ed4b12e7…»), n_finite 1 117 419, share_gt0 0.419682;
- обёртка — тонкая: только `--score`/`--out`/метаданные отчёта; вся логика (сетка 9/6, gate/inner/NEXT, placebo/FDR/PBO/nested-k/conc/SL-worst/cost-stress/margin, судья v5, деплой-правило, n_test-аудит) — из frozen `surge_cand2_accept_20261228` как есть — C2, C3, C4, C5, C6;
- frozen-файлы не изменены (git clean по `surge_cand2_accept_20261228.py`, `surge_judge_v5.py`, s0/r1; frozen NPZ `surge-p2-20261225-real-b.S.npz` — LastWriteTime 25.12.2026, сегодня не трогался);
- GPU не использовался (скор/обёртка — CPU: numpy + Pool[8], что согласуется с пре-регом «CPU ~125 с, GPU 0»).

---

## Находки

**BLOCKER: 0**

**HIGH: 0** — нарушений пре-рега/замороженной базы в обёртке/скоре нет; подмен формул/порогов/ворот не обнаружено.

**MED: 0**

**LOW: 2**
- **LOW-1 (путь в провенансе).** `surge_cand3_gbdt70_score_20261228.py:52` пишет `frozen_source: str(pathlib.Path(a.frozen))` — провенанс в NPZ-скоре содержит **абсолютный путь** `D:\Projects\nn_robot\reports\surge-p2-20261225-real-b.S.npz`. Секретом не является; на расчёт не влияет (батарея читает только key `G`); пограничный случай для RULES §5 (запрет на абсолютные пути — про код/конфиги, здесь метаданные данных). Рекомендация на будущее: относительный путь (`str(pathlib.Path(a.frozen).relative_to(ROOT))`).
- **LOW-2 (текст пре-рега «H8, wall 2H» vs фактическая frozen батарея).** Пре-рег T-107 (§«Вороны», TRIALS.md:4893) и T-105 (TRIALS.md:4849) пишут «H 8, wall_cap 2H», а frozen батарея передаёт судье `H=s0.H_CANON` (**24**), `wall_cap=s0.WALL_CANON` (**48**) (`surge_cand2_accept_20261228.py:360`, `surge_d0_20261224.py:79`). Это **общее свойство замороженной батареи** (одинаково для кандидата-2 и кандидата-3; VER-013 уже прогнала кандидата-2 на ней), ОБЁРТКА кандидата-3 параметры судьи не трогает ⇒ не отклонение кандидата-3 и не повод для FAIL. Рекомендуется зафиксировать это текстовое расхождение в journal/EXP (актуальный H=24 — канон часа-холда батареи), чтобы пре-рег и имплементация не расходились в будущих триалах.

---

## Доказательства

- CPU-сценарии (A2, сохранены в `.tmp`, чтение канон-скора и frozen без запуска батареи):
  - `.tmp/a2_probe_cand3.py` — C1/C8: сравнение `G` с frozen `gbdt70`;
  - `.tmp/a2_probe_prov.py` — C7: keys провенанса, отсутствие секретов;
  - `.tmp/a2_wrapper_probe.py` — C2/C3/C6: резолв модулей, отсутствие переопределений, float-литералы;
  - `.tmp/a2_probe.S.npz` — воспроизведение скора (`run.ps1 scripts/diag/surge_cand3_gbdt70_score_20261228.py --out .tmp/a2_probe.S.npz`).
- Ключевые числа:
  - frozen keys: `['gbdt70','mlp70','gbdt62','m0b70','stack70','n1']`; `gbdt70` shape (20087,153), float64;
  - `G(cand3) == gbdt70(frozen)`: `equal_nan=True → True`, конечные маски идентичны, max\|Δ\| = **0.0**, n_finite = **1 117 419**;
  - share_gt0 = **0.419682** · mean = **−0.006841**;
  - провенанс: `source_gbdt70_sha256 = e0d7e7ed…f56962`, `payload_sha256 = ed4b12e7…9eaeb` (совпадает с пре-регом «скор ed4b12e7…»);
  - повторная сборка: payload `ed4b12e79d9b76b7910a542973b4996f217d0169cf08bcdec90952664969eaeb`, n_finite 1 117 419, mean −0.006841 — **идентично** канон-артефакту;
  - обёртка: `b.run_experiment.__module__ == 'surge_cand2_accept_20261228'`; собственных `run_experiment/_run_judge/evaluate_margin` — нет; float-литералов-порогов в обёртке — 0;
  - frozen чистота: `git status` не показывает изменений `surge_cand2_accept_20261228.py`/`surge_judge_v5.py`/s0/r1; frozen NPZ `surge-p2-20261225-real-b.S.npz` — LastWriteTime 25.12.2026 (P2-эра), сегодня не переписан.

`test` не читался (блиндаж соблюдён; скор/обёртка и так не читают test-сегмент — доказ. C5).

## Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\diag\surge_cand3_gbdt70_score_20261228.py --out .tmp\a2_probe.S.npz
.\scripts\run.ps1 .tmp\a2_probe_cand3.py
.\scripts\run.ps1 .tmp\a2_probe_prov.py
.\scripts\run.ps1 .tmp\a2_wrapper_probe.py
```
