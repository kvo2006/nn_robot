# Судья S0 — измерительный прибор квадруплета (xsec-eval)

Статус: active (2026-12-09). Цикл: [PLAN-20261208e-ic-first](../research/PLAN-20261208e-ic-first.md),
промпт [PROMPT-20261208e](../research/PROMPT-20261208e-ic-first.md) §S0.

## 1. Назначение

`xsec-eval` превращает frozen-панель кросс-секционных данных по акциям MOEX в **квадруплет** чисел
(5 метрик), которыми паспортируются компоненты цикла S1/S2 (фабрика альфы). Один и тот же прибор
используется для базы `lowturn`, для анти-контроля `lowrange` и для каждой будущей компоненты.
Грубость измерения честно показывается (знак/CI), а не прячется.

Судья считает для **train и val** (test — hard-mask, не читается до S5):

1. **rank-IC** — по каждому активному дню Spearman(ранг сигнала, ранг доходности D→D+1),
   n_имён ≥ 20; итог — среднее по дням + t-статистика + **знак IC по каждому году** (t и дни).
2. **Монотонность** — профиль из 10 децилей: внутри дня дециль k = средняя fwd-доходность имён
   с дневным рангом в (k/10, (k+1)/10]; день пропускается при < 20 имён; профиль усредняется
   **по дням** (равный вес дня, nanmean); монотонность = Spearman(профиль, индекс дециля).
3. **gross на торгуемых днях** (bps/день) **и оборот/день** (Σ|Δw| по книге).
4. **P&L на down/up днях** (день рынка = знак медианной r_next по el) — анти-«ставка на рынок»:
   нейтральный сигнал не должен зависеть от направления рынка.
5. **net-Sharpe и net %/мес** при измеренном обороте, cost = 7 бп за сторону
   (комиссия «Трейдер» ~5 бп + слиппедж 1–3 бп, Roll из 1m).

## 2. Источник истины (канон)

Единственный воспроизводимый рецепт — **`scripts/xsec_eval_baseline.py`** (docstring:
«ЭТОТ СКРИПТ И ЕСТЬ РЕЦЕПТ», 12 конвенций) → **`reports/xsec-s0-baseline.json`**.
Этот дефект истории: у старой S0-таблицы не было рецепта (владелец признал — miss); теперь канон
закоммичен. `src/nn_robot/data/xsec_eval.py` — пустой рефактор канона (production-модуль) + суперсет:
`rank_ic_by_year`, `diff_vs_baseline`, `anti_test`, audit-бит `n_test_days_read_but_never_used`.

**Старые числа базы в STATE/NEXT/TRIALS (net Sh 0.116/0.133, turn 0.312, rankIC .0263/.0342,
mono +.24/+.54) — STALE и SUCCEEDED каноном.** Канонические: rankIC **0.0241/0.0341**,
mono **0.333/0.527**, turn **0.3159/0.3055**, net Sh **0.110/0.144**, net%/мес **0.183/0.245**.

## 3. Конвенции (1-в-1 с каноном)

| # | Конвенция | Реализация (`xsec_eval.py`) |
|---|---|---|
| 1 | панель → wide `[day × secid]` | `wide(df, col)` — pivot, sort index+columns, float |
| 2 | r_next | `close.pct_change(fill_method=None).shift(-1)` — никогда не `fwd_ret_*` |
| 3 | universe | `el = liquid20 & ~excluded` |
| 4 | активный день | `active = el.sum(axis=1) >= 40` |
| 5 | ранг в день | `signal.where(el).rank(axis=1, pct=True, na_option='keep')` |
| 6 | книга | long `rank > 0.8`, short `rank <= 0.2` |
| 7 | ноги 0.5/0.5 | веса нормированы на 0.5 (каждая нога) ДО active-маски |
| 8 | транши | `w[active].rolling(hold, min_periods=1).mean().reindex(full).fillna(0.0)` |
| 9 | оборот | `Σ_col |w_t − w_{t−1}|` (все дни сегмента) |
| 10 | месячная net | `groupby(period).sum()`; Sharpe = mean/std(ддол=1) |
| 11 | монотонность | профиль по дням (равный вес дня), Spearman(профиль, индекс дециля) |
| 12 | down/up | mkt = медиана r_next по el за день; down = `m & (mkt < 0)` |

Все окна сигналов (lowturn z20, lowrange Parkinson 21) — без lookahead: rolling назад по дням,
используют данные ≤ дня D; r_next — только D→D+1; колонки `fwd_ret_*` не читаются.
`bad_event` остаётся флагом: цензуры `|r| > 25% → NaN` **нет** (RULES §9 / PROMPT §S0).

## 4. Анти-контроль прибора (`lowrange`)

`lowrange = −√(mean(ln(high/low)², 21) / (4·ln2))` — «low-range»-ставка, это **бета-риск**,
а не нейтральная альфа. Судья обязан на нём показывать «ставку на падение рынка»:
train mono ≈ **−0.78**, P&L down/up **+14.28/−27.9 bps** (flip), иначе прибор неисправен.
Если lowrange не даёт flip — прибор сломан (не «сигнал плохой»).

## 5. Допуски к канону (жёстко, рецепт identical)

| Метрика | Допуск |
|---|---|
| rank_ic | ±0.0005 |
| net_sharpe_mo | ±0.005 |
| turnover_day | ±0.002 |
| месячные серии `net_pct_mo_plain` / `month_labels` | 1-в-1 |
| остальные (mono, gross, net%/мес, pnl down/up, t) | informational (±0.01; не gate) |

Локализация расхождения — по месячным сериям в JSON (какой месяц/сегмент съехал).

## 6. Обязательные юнит-тесты судьи (`tests/test_xsec_eval.py`)

1. IC == `scipy.stats.spearmanr` (по дням, 1e-12);
2. дневная маска через numpy `el & active[:,None]`, НЕ `df & series` (проверено: футганет даёт
   all-False маску);
3. монотонность по дням ≠ по всем наблюдениям (разные агрегации — разные статистики);
4. `excluded`-окна попадают в книгу → учитываются в обороте (weight drop даёт turnover);
5. P&L только от `close.pct_change().shift(-1)`, никогда от `fwd_ret_*` (интеграция: зануление
   всех `fwd_ret_*` не меняет ни одной метрики).

## 7. Запреты / правила принятия

- **test не читается**: `evaluate_signal` выдаёт только ключи `train`/`val`; в отчёте audit-бит
  `n_test_days_read_but_never_used`; защита от лишнего чтения доп. в CLI (`segment != 'test'`).
- Цель/риск/сплит не меняются; frozen-панель `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  — только чтение (никогда не пишется судьёй).
- Отбор/регистрация компонент — только по **net после комиссии** (нет выбора по gross).
- Критерии S0 (в TRIALS T-20261208-06): числа канона воспроизведены в допусках + анти-тест PASS +
  знак IC в каждом году > 0 (для базы).
- Любое изменение судьи после прохождения — повторный прогон против канона в тех же допусках.

## 8. Запуск

```powershell
# юнит-тесты судьи
.\scripts\run.ps1 .\.venv\Scripts\python.exe -m pytest tests\test_xsec_eval.py -q
# канонический прогон (train+val по configs/xsec_eval.yaml, дифф vs канон, анти-тест)
.\scripts\run.ps1 scripts\xsec_eval.py --report reports\xsec-eval-S0-<run>.json
# переопределения
.\scripts\run.ps1 scripts\xsec_eval.py --signal lowturn --hold 5 --cost 0.0007
```

Детерминизм: чистые вычисления, без RNG/сети; два прогона с одинаковым входом дают байт-одинаковый
JSON modulo run-id/git_sha/generated_utc. Воспроизведение с нуля: `.\.venv\Scripts\python.exe
scripts\xsec_eval.py --report .tmp\repro.json` + pytest-набор.
