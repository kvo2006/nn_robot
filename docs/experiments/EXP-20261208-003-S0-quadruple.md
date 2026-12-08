# EXP-20261208-003 — S0: судья-квадруплет и каноническая мера базы `lowturn`

**Дата:** 2026-12-09 · **Ветка:** `wip/ic-first` · **Цикл:** [PLAN-20261208e-ic-first](../research/PLAN-20261208e-ic-first.md)
· **Промпт:** [PROMPT-20261208e](../research/PROMPT-20261208e-ic-first.md) (§S0)

## 1. Гипотеза и критерии (до прогона; pre-reg T-20261208-06)

Судья-квадруплет (5 чисел на сегмент train/val) байт-детерминирован на торгуемых днях (≥40 имён)
и воспроизводит канон `scripts/xsec_eval_baseline.py` → `reports/xsec-s0-baseline.json` в допусках:

- rankIC lowturn train **0.0241** (t 3.86, 789 дн) / val **0.0341** (t 4.23, 396 дн); знак IC в каждом году > 0;
- монотонность (день-в-день, 10 децилей) **0.333 / 0.527**;
- gross **3.25 / 3.38** bps/день; оборот **0.3159 / 0.3055**/день;
- net-Sharpe **0.110 / 0.144**, net %/мес **0.183 / 0.245** (cost 7 бп/сторона);
- down/up (анти-«ставка на рынок»): **+8.13/−1.37 / +3.83/+2.79** bps.

Допуски жёсткие: |ΔIC|≤0.0005, |ΔSh|≤0.005, |Δturn|≤0.002; месячные серии
`net_pct_mo_plain`/`month_labels` — 1-в-1. Анти-контроль `lowrange` (ставка на падение рынка)
обязан показать train mono ≈ **−0.782** и flip down/up **+14.28/−27.9** — иначе прибор сломан.

Запреты: test не читается (hard-mask + audit-бит), цензуры `|r|>25%` нет, цель/риск/сплит не меняются,
frozen-панель не пишется, отбор компонент — только по net.

## 2. Данные

- Панель (frozen, read-only): `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  (583 260 строк / 494 secid / 2 749 дней; split day-fractions 0.7003/0.1499/0.1499;
  train_day_max 2023-09-11; `a04866cd…` — sha манифеста W0).
- Канон: `reports/xsec-s0-baseline.json` (закоммичен вместе с рецептом в `2b20b5b`).

## 3. Метод (рецепт = канон, 12 конвенций)

Пустой рефактор канона в production: `src/nn_robot/data/xsec_eval.py` + CLI `scripts/xsec_eval.py`
+ конфиг `configs/xsec_eval.yaml` + тесты `tests/test_xsec_eval.py`. Суперсет над каноном:
`rank_ic_by_year` (знак по годам, t, дней), `diff_vs_baseline` (допуски), `anti_test` (verdict),
audit-бит `n_test_days_read_but_never_used`; месячные серии — для локализации расхождений.
Полная спецификация — [docs/architecture/xsec-eval.md](../architecture/xsec-eval.md).

Ключевые конвенции (1-в-1 с каноном): r_next = `close.pct_change(fill_method=None).shift(-1)`
(никогда не `fwd_ret_*`); el = liquid20 & ~excluded; активный день = el.sum≥40; ранг(pct) внутри дня;
long rank>0.8 / short rank≤0.2; ноги 0.5/0.5 до active-маски; транши `rolling(5,min_periods=1)`
по активным дням → reindex fillna 0; оборот = Σ|Δw|; месячная сумма → Sharpe mean/std(ddof=1);
mkt — медиана r_next по el (down/up); цикл только по ("train","val").

Детерминизм: чисто, без RNG/сети. Два прогона = байт-одинаковый JSON modulo
run-id/git_sha/generated_utc.

## 4. Сплит

0.70/0.15/0.15 по дням (frozen W0), purge 11 / embargo 5, `chronology_ok=true`.
train ≤ 2023-09-11; val = non-test после train; test — не читается (hard-mask, до S5).

## 5. Метрики

Полный набор — в табл. «Результат» ниже. По сегментам: rank_ic/t/days, rank_ic_by_year
(ic/t/days на год), monotonicity (+ pooled для сравнения), decile_profile_bps, gross_bps_day,
turnover_day, cost_drag_pct_mo, net_mean_pct_mo, net_sharpe_mo, net_pct_mo_plain, month_labels,
pnl_bps_down, pnl_bps_up.

## 6. Результат (train+val; test — только audit-бит, числа не читались)

Канонический прогон `reports/xsec-eval-RUN-20261208-221547-2b20b5b.{json,md}`, verdict **PASS**
(`baseline_ok` ∧ `anti_test`). Диффы к канону на всех трёх жёстких метриках = **0.0** (train+val);
месячные серии `net_pct_mo_plain`/`month_labels` — 1-в-1 (45/20 мес); детерминизм байт-в-байт.
Audit-бит `n_test_days_read_but_never_used=412` (test-дни не участвовали ни в одной статистике).

| метрика | train | val |
|---|---|---|
| rank_ic (t, дней) | +0.0241 (3.86, 789) | +0.0341 (4.23, 396) |
| rank_ic_by_year (знак) | все годы >0 (2019 +0.095…2023 +0.054) | все годы >0 (2023 +0.033…2025 +0.030) |
| монотонность (день-в-день) | +0.333 | +0.527 |
| gross bps/день | +3.25 | +3.38 |
| оборот/день | 0.3159 | 0.3055 |
| net-Sharpe (cost 7 бп/сторона) | +0.110 | +0.144 |
| net %/мес | +0.183 | +0.245 |
| down/up bps | +8.13/−1.37 | +3.83/+2.79 |

Анти-контроль `lowrange` (ставка на падение рынка): train mono **−0.782**, down/up **+14.28/−27.9** (flip),
val mono +0.903, +34.52/−33.21 → прибор исправен, **anti_test PASS**.

## 7. Проверки (2 критика, blinded)

- **CRITIC-A PASS** — независимое воспроизведение канона: `.tmp/critic-canon.json` == `reports/xsec-s0-baseline.json`
  (byte-identical, 0 различий); production-судья совпал в допусках (diff 0.0, monthly equal, verdict PASS, нет
  ключей `test`, audit-бит на месте); code-review на PIT/no-lookahead — 0 нарушений (`fwd_ret`/`bad_event`/
  цензуры в коде отсутствуют, сигналы — окна назад ≤D, r_next — только D→D+1); 12 конвенций канона — все
  корректны; `rank_ic_by_year` группирует дневные IC (t = mean/(std/√n)); инстанс IC==scipy spearmanr 1e-12;
  юнит-тесты 10 passed.
- **CRITIC-B PASS** — red-team/leakage: 2-D numpy-маски во всех местах (footgun `df&series` — all-False,
  защищён тестом 2); excluded-окна реально в книге → дроп веса в обороте (тест 4 PASS); оборот усредняется
  по активным дням (`turn[active].mean()`, не по всем дням сегмента) — занижения нет; net=gross−cost·turn
  без двойного учёта (ноги disjoint), cost_drag=100·cost·turn·21 верен; down/up при NaN mkt — безопасно
  (NaN-день только в test); вырождения <20 имён → NaN IC/дециль (nanmean пропускает), 1-месячный сегмент —
  молча частичный dict (задокументировано, real-сегменты 45/20 мес); test-не-читается на границах траншей и
  месяц. groupby — чисто (последний активный val-день 2025-04-08, val-месяцы до 2025-04).
- **2 LOW исправлены** (не меняют числа): audit-бит переименован `n_test_rows…` → `n_test_days…` (412 дней,
  не 125 931 строка); `train_end` уточнён на 2023-09-12 информативно (сегменты срезаются по `segment`).
  После фиксов: повтор канона 1-в-1 + 10 тестов зелёные.

## 8. Решение

**PASS.** База `lowturn` зафиксирована как эталон прибора (канон `reports/xsec-s0-baseline.json`,
production-судья — для S1/S2-паспортов компонент). Следующий шаг **S2a**: ранговый буфер 0.25–0.75,
EWMA 3–5d, hold 10–15; done_when оборот ≤0.10/день ∧ netSh ≥0.25 в обоих сегментах; иначе ceiling-отчёт → S2b.

## 9. Команда воспроизведения

```powershell
.\scripts\run.ps1 .\.venv\Scripts\python.exe -m pytest tests\test_xsec_eval.py -q
.\scripts\run.ps1 scripts\xsec_eval.py --report reports\xsec-eval-S0-<run>.json
```
