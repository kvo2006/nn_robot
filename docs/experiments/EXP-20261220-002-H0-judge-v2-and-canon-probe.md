# EXP-20261220-002 — H0: judge v2 (horizon-exit) + канон probe + дивиденды PIT (HARVESTER-1H, PLAN-20261220t, T-20261220-67)

- **Статус:** **ВЫПОЛНЕНО — judge v2 `hh_harvest_judge.judge_hh` построен по верифицированной сим-реализации V;
  мост-инвариант к таблице V `reports/hh-p0-20261220.md` совпадает до цифры по всем 10 строкам; канон probe
  `reports/hh-h0-20261220.{json,md}` — канон == RERUN ×2 (payload SHA256 `40d99288…` идентичен в обоих прогонах);
  тесты `tests/test_hh_judge.py` 12/12 PASS (в быстром гейте, 237 PASS); статус дивидендов PIT зафиксирован
  (`PIT_DIVIDENDS_STATUS.md`, «исключить» в H0); VER reduced 2/2 — вердикты см. VER-20261220-002;** переход H0 → H1.
- **Гипотеза/критерии — ДО прогонов:** пре-рег T-20261220-67 в `docs/experiments/TRIALS.md` (строки 3314–3333),
  параметры judge v2 заморожены (ADR-0045, решение владельца 2026-12-20 после верификации V):
  `k=5`, `sides {0,+1,−1}` (long/short, gross ≤100 %), SL 2 %, TP=2×SL (инвариант TP≥2SL всегда, шорт зеркально),
  `H∈{4,8,24}` собственных баров (рабочая точка H8), выход — первый тач SL/TP **SL-first** при обоих в одном баре,
  время — свои бары `H` **или** потолок `wall_cap ≤ 2×H` (рабочая точка cap16); gap-fill (бар открылся за уровнем →
  исполнение по open); вход T+7 мин (ADR-0040); издержки 7.25 бп/сторона; вес `nav/k`; guards по **close NAV**
  (дневной стоп −2 % запрет входов / −3 % кэш, чекпоинт −3 % → defensive со state-based release); пропуск кандидата
  без фила (без break); PIT-фильтр ликвидности по train (медиана часового оборота ≥ 3 млн ₽); warmup 60 торг. дней.
  **Выход:** `src/nn_robot/signal/hh_harvest_judge.py`, `tests/test_hh_judge.py` (≤12), `scripts/diag/hh_h0_20261220.py`
  → `reports/hh-h0-20261220.{json,md}` (канон==RERUN ×2), EXP-20261220-002, VER reduced 2/2. Инварианты: n_test=0,
  lookahead_ok, TP≥2×SL в каждой сделке, missed ≤1 %, cost drag ≤0.30 %/мес **(отчёт)**, панель ≤ VAL_END; `test`
  не читается (ADR-0044).
- **Метод:** точный порт `sim()` из верификации V (`scripts/diag/hh_p0_verify.py`) в продакшн-судью
  `hh_harvest_judge.py` (judge v2, ADR-0045); синтетические тесты юнитов (12, ≤ волнового лимита); канон probe —
  детерминированный payload JSON (сортировка ключей, без generated_utc/timing) → одинаковый SHA256 payload при
  повторном запуске; мост-инвариант — 10 конфигов таблицы V через `judge_hh`; рабочая точка H0/H1: S_nodiv cap16,
  SL 2 %, H8, signed, PIT-liq, guards, warmup 60, вход T+7′.
- **Данные:** `.tmp/hg_hourly_300.parquet` (панель 153u, 20087 слотов ≤ 2025-04-23, `build_hourly_panels` уверен
  в VAL_END — n_test_in_aggregates=0), `.tmp/hg_hourly_entry_300.parquet` (вход T+7′), `.tmp/hh_p0_S_all.npy` /
  `.tmp/hh_p0_S_nodiv.npy` (OOF-скоры LGBM rank-pct, 37/34 фичи), fwd8-оракул `forward_own_returns`, random
  `default_rng(7)`. `test` ≥ 2025-04-24 не читался.
- **Результаты (канон `reports/hh-h0-20261220.json`, payload SHA256 `40d99288c26339de686eef8f847009d99f5305c194d5469becd72e24a0614316`):**

**Мост-инвариант (совпадение с таблицей V до цифры, все 10 строк):**

| конфиг | mean %/мес | p5 % | worst % | maxDD % | EV бп | n | Σw·r % | final eq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle sl1.5 H8 real | 10.936 | −3.56 | −6.24 | −15.71 | 116.1 | 3467 | 106943.40 | 940.1945 |
| oracle sl2 H8 real | 18.393 | −3.74 | −7.10 | −11.95 | 188.3 | 3290 | 6849230.66 | 62794.2971 |
| oracle sl2 H8 real + allow | 11.766 | −0.55 | −4.47 | −12.15 | 208.5 | 1948 | 162807.48 | 1499.6329 |
| oracle sl2 H8 real cap16 | 18.628 | −3.73 | −8.28 | −13.13 | 178.1 | 3495 | 6932963.30 | 63558.5326 |
| random sl1.5 H8 real | −1.779 | −4.41 | −5.75 | −74.17 | −3.3 | 3631 | −7.90 | 0.2658 |
| S_all val sl2 real | 2.774 | −5.64 | −5.99 | −12.65 | 46.1 | 440 | 44.53 | 1.2980 |
| S_all val sl2 real cap16 | 3.999 | −2.20 | −2.33 | −9.32 | 52.8 | 596 | 77.62 | 1.5573 |
| S_nodiv val sl2 real | 1.607 | −4.32 | −6.37 | −11.89 | 49.5 | 376 | 41.22 | 1.2881 |
| S_nodiv val sl2 real cap16 | 2.730 | −4.32 | −5.00 | −9.59 | 58.5 | 414 | 57.07 | 1.4209 |
| S_nodiv val sl1.5 real | 0.818 | −6.07 | −7.13 | −13.63 | 24.9 | 475 | 22.47 | 1.0749 |

**Рабочая точка H0/H1 (S_nodiv cap16, SL 2 %, H8, signed):** mean **+2.730 %/мес**, p5 −4.32 %, worst −5.00 %,
maxDD −9.59 %, EV **58.5 бп/сделку**, сделок 414 (41.4/мес брутто, hold avg 24.2 / p90 55.7 слотов),
**nw 10.332 вес.-сделок/мес** (тождество §0.2: R_мес ≈ nw×(EV_gross−cost), сверка со STATE nw 10.33),
входов 414, missed-fill 0, издержки 0.149784 (cost drag 1.198 %/мес — отчёт pre-policy при 41 сд/мес; guardrail
≤0.30 %/мес привязан к конечной книге H4 ≤30 сд/мес после политики H1), defensive-часов 1586, exit mix
{sl 170, tp 124, time 116, dstop 4}. Аудит: n_test_in_aggregates 0, lookahead_ok True, tp_ge_2sl_always True,
sl_first True, gap_fill True, val_end 2025-04-23, warmup_slots 16627.
**Параметры прогона (payload):** H 8, cost_bp_side 7.25, guards True, k 5, liq True, liq_min_value 3 000 000,
liq_train_end 2023-09-12, signed True, sl 0.02, tp_mult 2.0, wall_cap 16, warmup_days 60.

- **Дивиденды PIT (кавеат A2 df-d2):** в H0 div-признаки (`days_to_div`/`div_pre_window`/`div_ex_day`) **исключены**
  из базы H1 (`S_nodiv`, 34 фичи); статус зафиксирован аддитивно в
  `data/processed/datasets/df-d2-20261219/PIT_DIVIDENDS_STATUS.md` (тензоры df-d2 immutable, SHA256 не меняются);
  полная пересборка по `declared_date ≤ t` — волна H2 (`df-h1`). В `data/raw/dividends/RUN-20261215-075954-4f86c04`
  `declared_date` есть на всех 1752 событиях.
- **Вердикт:** **PASS (канон == RERUN ×2, payload SHA256 `40d99288…` идентичен; мост к таблице V до цифры по всем
  10 строкам; инварианты n_test=0 / lookahead_ok / tp_ge_2sl_always True; missed 0 %; тесты 12/12; fast gate
  237 PASS).** Кандидата на цель 3 %/мес в H0 нет и не ожидается — H0 строит судью и базу; хвост p5 −4.32/worst
  −5.00 остаётся блокером до H3. Переход к H1 (факторы nw/cost, OOF B0, рабочая точка H8/cap16/SL2).
- **Команда воспроизведения (CPU, ~10 с; venv проекта):** `.\\scripts\\run.ps1 scripts/diag/hh_h0_20261220.py`
- **Проверка:** reduced 2/2 (A1 независимое воспроизведение, A2 ревью кода/логики против спецификации) —
  `docs/verification/VER-20261220-002-H0.md`, вердикты со доказательствами.
