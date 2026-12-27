# VER-20261227-003-A1-candidate — независимое воспроизведение книги кандидата k=3/q0.85

**Роль:** A1 — независимое воспроизведение с нуля (RULES §2, волна 1).
**Артефакт:** `scripts/diag/surge_a1_accept_20261227.py` (TRIALS T-20261227-102, PLAN-20261227x «SURGE-3»).
**Дата:** 2026-12-28.
**Слепой режим:** вердикты других проверяющих не читались; `reports/surge-a1-20261227-*.{json,md}` не читались.
Скрипт артефакта и его отчёты не запускались/не читались — числа ниже получены **только** независимым перепрогоном.
Транспарентность: репозиторный grep по id триала для поиска пре-рега в `TRIALS.md` зацепил пути `reports/surge-a1-20261227-a/b.md`
и вывел 2 preview-строки (заголовок + метаданные аудита о train-only порогах). Это не использовалось: все метрики книги
получены собственным прогоном ниже, ни одно число книги из этих файлов не считано.

---

## 1. Методология (вывод с нуля)

Каноническую конструкцию изучил по `scripts/diag/probe_gate_k3_20261227.py` и
`scripts/diag/verify_gate_k3_20261227.py` (это пре-рег/прошивка, а НЕ воспроизводимый артефакт), затем
написал **собственный** скрипт с нуля: `.tmp/ver_a1_repro_ek1.py` (имя уникальное; SHA256 ниже).
Заимствованы только канонические хелперы данных (`s0._load`, `s0._book`, `s0._month_metrics_in` из
`surge_d0_20261224.py`) и frozen `judge_hh_v5` — код гейта/маски/p_hat/q/allow написан заново.

Ключевые шаги (первопринципно):
1. Скор — `gbdt70` из `reports/surge-p2-20261225-real-b.S.npz`, каст в `float64`.
2. Волатильность слота `v = rolling(60, min_periods=30).std(mk_рынок)`; `q90v = nanquantile(v[hidx<=TRAIN_END], .90)`
   — квантиль ТОЛЬКО по train (PIT); `M_BOTH = where(isfinite(v), (hour>=11)&(v<=q90v), True)`.
3. 7 слот-фич на слот: `conv=dev.max()/(std+1e-12)`, `sd_g=std`, `v`, `n_names=число конечных`,
   `hour`, `mk` (nan→0), `h11=hour>=11`; `ev1=sign(row[j]-mu)*ret24m[i,j]` по argmax-отклонению;
   филлера — медиана train; `Z=(feat-train.mean)/ (train.std+1e-12)`; `y=(ev1>0)`.
4. Логит: собственная реализация GD `fit_logit(Z[train], y[train], lam=1.0, iters=600, lr=0.2)`;
   `p_hat=[1,Z]@w`; **`thr = nanquantile(p_hat[train], 0.85)` = 0.764606** (совпадает с пре-рег
   «gate_q ver: 0.764606»); `allow = M_BOTH & (p_hat>=thr)`.
5. Judge: `judge_hh_v5(panel, g64, entry_map=ep, signed=True, k=3, liq=True, guards=True,
   warmup_days=60, sl=0.02, tp_mult=4.0, H=24, wall_cap=48, atr=atr, k_sl=2.0, sl_floor=0.02,
   tp_rule="4sl", risk_sum_cap=0.05, allow=allow, sizing_dec=0.65, floor_mtd=-0.02)`.
6. Книга — `s0._book(r, 3)` + `_month_metrics_in` (train=hidx.min()..TRAIN_END; val=FIRST_VAL_DAY..VAL_END);
   by-year — среднемесячные доходности по годам; CI LB — month-block bootstrap B=2000, seed **20261227**;
   доля месяцев < −3 %; аудит `n_test_in_aggregates`.

Детерминированность: без RNG в judge (kind="stable"), единый seed только в bootstrap. CPU-only (GPU не нужен).

## 2. Команды

```
.\scripts\run.ps1 .tmp\ver_a1_repro_ek1.py
.\scripts\run.ps1 -m pytest tests/test_surge_a1_accept_20261227.py -q -k "not heavy"
Get-FileHash .tmp\ver_a1_repro_ek1.py -Algorithm SHA256
```

## 3. Сверка метрик книги (полный OOF, df-h1 ≤ VAL_END 2025-04-23)

| Метрика | Заявлено | Воспроизведено | Δ | PASS |
|---|---|---|---|---|
| mean %/мес | 3.048 | 3.048 | 0.000 | ✓ |
| p5 %/мес | −1.29 | −1.29 | 0.00 | ✓ |
| worst %/мес | −2.01 | −2.01 | 0.00 | ✓ |
| maxDD % | −5.28 | −5.28 | 0.00 | ✓ |
| cost drag %/мес | 0.249 | 0.249 | 0.000 | ✓ |
| EVg бп | 147.9 | 147.9 | 0.0 | ✓ |
| n сделок | 933 | 933 | 0 | ✓ |
| tpm | ~13.0 | 12.96 | +0.04 | ✓ |
| train mean/worst (мес) | 3.598 / −1.23 (52) | 3.598 / −1.23 (52) | 0 | ✓ |
| val mean/worst (мес) | 1.693 / −2.01 (19) | 1.693 / −2.01 (19) | 0 | ✓ |
| by-year >0 | 7/7 | 7/7 (2019–2025) | 0 | ✓ |
| by-year means | 1.13/5.12/5.31/2.8/1.89/1.93/1.88 | 1.129/5.116/5.308/2.799/1.893/1.933/1.880 | ≤0.01 | ✓ |
| месяцев < −3 % | 0.0 | 0.0 | 0 | ✓ |
| n_test_in_aggregates | 0 | 0 | 0 | ✓ |

Полный прогон: mean 3.048 · p5 −1.29 · worst −2.01 · maxDD −5.28 · cost 0.249 · EVg 147.9 · n 933 ·
tpm 12.96 · n_allow 2836 · thr 0.764606 · by_year_count 7.

## 4. CI LB

Мой расчёт по ТЗ (B=2000, seed 20261227): **CI LB = 2.079**. В пре-рег/прошивке фигурирует `CI LB 2.17`,
это bootstrap-оценка probe с B=1000/seed 20261225 — **разный seed и число перестановок**, а не расхождение
книги. Оба значения > 0 ⇒ гейт `CI LB > 0` выполнен. Помечаю как note (не anchor-метрика книги),
сама книга — бит-в-бит.

## 5. Аудит (n_test)

`r.audit["n_test_in_aggregates"] == 0`, `lookahead_ok=True`, `val_end="2025-04-23"`, `n_slots=20087`,
`warmup_slots=540`. Запрет чтения `test` соблюдён: панель построена `build_hourly_panels(h, val_end=VAL_END)`
с assert `max_day > VAL_END → AssertionError`; `test`-сегмент не открывался.

## 6. pytest — лёгкие тесты артефакта

`pytest tests/test_surge_a1_accept_20261227.py -q -k "not heavy"` → **18 passed, 4 skipped** (3.62s, exit 0).
Тяжёлые (канон==RERUN, placebo, FDR, PBO, nested k) — волна 1/оркестратора, не дублировались.

## 7. Хеши

- Скрипт перепрогона `.tmp/ver_a1_repro_ek1.py` SHA256: `D6594340FD987EDBC2F471891575ECBE64A1F5AE4B549D067CD025643467B834`
- Вход: `reports/surge-p2-20261225-real-b.S.npz` (gbdt70), frozen `surge_judge_v5`, канон `surge_d0_20261224`
  (хелперы), кэши `.tmp/hg_hourly_300.parquet`, `.tmp/hg_hourly_entry_300.parquet`, `.tmp/hh_h2_n1_S_oof.npy`.

## 8. Вердикт

**PASS.** Все метрики книги кандидата `k=3/q0.85/dec0.65/floor−2 %` воспроизведены с нуля в пределах
допуска (±0.001 pct-метрики/cost, ±0.1 EVg, ±1 n, ±0.01 by-year): mean 3.048, p5 −1.29, worst −2.01,
maxDD −5.28, cost 0.249, EVg 147.9, n 933, tpm 12.96, train 3.598/52, val 1.693/19, by-year 7/7,
месяцев < −3 % = 0.0, `n_test_in_aggregates=0`. CI LB (B=2000, seed 20261227) = 2.079 > 0.
Легкие тесты артефакта: 18 passed / 4 skipped. Отклонений от anchors нет (единственный note —
CI LB значение зависит от seed/B bootstrap, см. §4).
