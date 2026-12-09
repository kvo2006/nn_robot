# EXP-20261208-004 — S2a: ранговый буфер + EWMA — удешевление торговли базы `lowturn`

**Дата:** 2026-12-09 · **Ветка:** `wip/ic-first` · **Цикл:** [PLAN-20261208e-ic-first](../research/PLAN-20261208e-ic-first.md)
· **Промпт:** [PROMPT-20261208e](../research/PROMPT-20261208e-ic-first.md) (§S2a)

## 1. Гипотеза и критерии (до прогона; pre-reg T-20261208-12)

**done_when (жёстко, PLAN §4 S2a):** оборот **≤ 0.10/день ∧ net-Sharpe ≥ 0.25** — **в обоих** сегментах
(train и val, cost 7 бп/сторона). База `lowturn` (канон z20): оборот 0.3159/0.3055, net-Sharpe 0.110/0.144 —
база далеко за гейтом по обороту; цель волны — гистерезис режет оборот, не убивая net-Sharpe.

Конструкция (зафиксирована в TRIALS до прогона, N_trials = 6 ячеек):

- базовый сигнал `lowturn` → **EWMA span ∈ {3,4,5}** (past-only, `adjust=False`, `ignore_na=True`,
  `min_periods=2`) → ранг внутри дня по `el`;
- **ранговый буфер** (per-secid state machine): long enter rank>0.8 / hold ⩾ 0.25 / exit < 0.25;
  short enter rank≤0.2 / hold ≤ 0.75 / exit > 0.75;
- ноги 0.5/0.5 нормализованы **до** active-маски; транши `rolling(hold, min_periods=1)` по активным дням;
- **hold ∈ {10,15}**; сетка 3×2 = 6 ячеек;
- паспорт каждой ячейки — **только** судья-квадруплет `evaluate_signal` с переданной буферной книгой
  (IC/монотонность — по EWMA-сигналу; P&L/оборот — по книге).

Правило выбора среди прошедших: min `turn_day_max`, затем max `net_sharpe_mo_min`.
**При FAIL отчёт фиксирует измеренный потолок (min-оборот ячейка + max-Sh ячейка) → переход в S2b.**

Запреты: test не читается (hard-mask + audit-бит `n_test_days_read_but_never_used=412`), frozen-панель не
пишется, цель/риск/сплит не меняются, отбор — только по net (не gross), анти-контроль `lowrange` обязателен.

## 2. Данные

- Панель (frozen, read-only): `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  (583 260 строк / 494 secid / 2 749 дней; train_day_max 2023-09-11).
- Канон базы: `reports/xsec-s0-baseline.json` (commit `2b20b5b`).
- Входы судьи — те же `build_judge_frames` (r_next из wide-close, el, active, seg, months, mkt).

## 3. Метод

Расширение production-модуля `src/nn_robot/data/xsec_eval.py` (суперсет S0, обратно совместимо):

- `ewma_smooth(signal, span, min_periods=2)` — per-secid EWMA, past-only;
- `_buffer_indicators(r, m, side, exit_low, exit_high)` — гистерезис-машина состояний (чистый, numpy);
- `rank_buffer_book(signal, el, active, hold, side, exit_low, exit_high)` — публичная буферная книга:
  конвенции 5–7 канона сохранены (ранк в день по el, ноги 0.5/0.5 до маски, транши по активным дням);
- `evaluate_signal(..., book=None)` — опциональная переданная книга; **default None → канонический путь
  `build_book` (байт-идентичен S0, регрессия `test_evaluate_signal_default_book_unchanged`)**.

Изменения только аддитивны; существующие вызывающие (S0 CLI, baseline) не затронуты.

CLI `scripts/xsec_s2a.py` (6 ячеек, без RNG/сети, байт-детерминизм modulo run-id/git_sha/generated_utc)
→ `reports/xsec-s2a-<run>.{json,md}` с gate-битами, выбором, потолком при FAIL, audit-битом.

## 4. Сплит

0.70/0.15/0.15 по дням (frozen W0), purge 11 / embargo 5. train ≤ 2023-09-12; val — non-test после train;
test не читается (до S5).

## 5. Метрики

Per cell: rank_ic/t/days, monotonicity, gross_bps_day, turnover_day, net_sharpe_mo, net_mean_pct_mo,
net_pct_mo_plain, pnl_bps_down/up (квадруплет). Gate-биты: `turn_ok` (max оборота по двум сегментам ≤ 0.10),
`netsh_ok` (min net-Sharpe по двум сегментам ≥ 0.25), `pass` = оба.

## 6. Результат (train+val; test — только audit-бит, числа не читались)

Канонический прогон `reports/xsec-s2a-RUN-20261209-065052-4920277.{json,md}`, verdict **FAIL**
(детерминизм: повтор байт-идентичен modulo run-id, все 6 cell sha совпали).

| span | hold | seg | rankIC | mono | gross bps/d | turn/d | net Sh | net %/мес |
|---|---|---|---|---|---|---|---|---|
| 3 | 10 | train | +0.0270 | +0.285 | +0.43 | 0.1282 | −0.070 | −0.082 |
| 3 | 10 | val | +0.0304 | +0.600 | +2.15 | 0.1148 | +0.289 | +0.266 |
| 3 | 15 | train | +0.0270 | +0.285 | +0.75 | 0.0979 | +0.012 | +0.011 |
| 3 | 15 | val | +0.0304 | +0.600 | +1.23 | 0.0889 | +0.169 | +0.121 |
| 4 | 10 | train | +0.0255 | +0.345 | +0.45 | 0.1263 | −0.067 | −0.077 |
| 4 | 10 | val | +0.0286 | +0.539 | +2.07 | 0.1119 | +0.294 | +0.256 |
| 4 | 15 | train | +0.0255 | +0.345 | +0.47 | 0.0980 | −0.041 | −0.037 |
| 4 | 15 | val | +0.0286 | +0.539 | +1.10 | 0.0885 | +0.145 | +0.095 |
| 5 | 10 | train | +0.0243 | +0.345 | +0.29 | 0.1240 | −0.086 | −0.101 |
| 5 | 10 | val | +0.0261 | +0.648 | +2.13 | 0.1089 | +0.325 | +0.271 |
| 5 | 15 | train | +0.0243 | +0.345 | +0.19 | 0.0977 | −0.090 | −0.086 |
| 5 | 15 | val | +0.0261 | +0.648 | +1.01 | 0.0874 | +0.124 | +0.079 |

**Гейт (все ячейки FAIL по `netsh_ok`):**

- **оборот** — 4 hold-15 ячейки проходят `turn≤0.10` в ОБОИХ сегментах (0.0977–0.0980 train /
  0.0874–0.0889 val); hold-10 не проходят ни в train, ни в val (0.1148–0.1282);
- **net-Sharpe** — НИ ОДНА ячейка: train net-Sharpe **отрицателен во всех 6 (0.012 … −0.090)**; val
  положителен 0.124–0.325 (5/10 0.325 > 0.25), но требование «в обоих сегментах» не выполнено.

**Механизм (измерено, не предположено):** буфер режет оборот 0.316 → 0.088–0.128, но **сильнее режет
gross** 3.25/3.38 → 0.19–0.75 train / 1.01–2.15 val bps/день. Причина — ноги 0.5/0.5 нормализуются только
к когда хотя бы одному имени есть состояние; в train на многих днях exposure буфера ≈ 0 (имена в мёртвой
зоне 0.25–0.75 без состояния), поэтому дневной gross усредняется вниз. При cost 7 бп × оборот ~0.10 =
0.7 бп/день train gross 0.19–0.75 бп/день уходит в минус → train net-Sharpe < 0.

**Потолок (FAIL, записан в отчёт):** min_turn_day_max = **0.0977** (span 5/hold 15) —
гейт `≤0.10` по обороту достижим; max_net_sharpe_mo_min = **0.012** (span 3/hold 15) — гейт `≥0.25` по
net-Sharpe в обоих сегментах **недостижим** (запас +0.238). В val одинокая ячейка 5/10 даёт Sh 0.325 >
0.25, но требование «в обоих» и «≥0.25 в train» структурно не достигается.

Анти-контроль `lowrange` (через `evaluate_signal`, default book) не изменился — прибор исправен
(см. EXP-20261208-003 §6).

## 7. Проверки (2 критика, blinded)

- **CRITIC-A PASS** — независимое воспроизведение отчёта: повторный прогон `scripts/xsec_s2a.py` →
  payload байт-идентичен modulo run_id/git_sha/generated_utc (6/6 cell sig/book sha совпали, все числа
  1-в-1, verdict/ceiling идентичны); полный pytest **1589 passed exit 0**.
- **CRITIC-B PASS** — слепое ревью кода/логики: EWMA past-only (`adjust=False, ignore_na=True`,
  `min_periods=2` — только прошлые строки); гистерезис-машина каузальна (тест «мутировать будущий ранг →
  прошлые веса не меняются», т.е. public-тест с обоими направлениями возмущения + indicator-тест);
  конвенции 5–7 канона сохранены; default `book=None` — байт-идентичен S0; тесt не читается
  (audit-бит 412); отбор — только по net; потолок записан честно; гет-математика
  (`turn_ok`/`netsh_ok`/`pass`) соответствует pre-reg.

## 8. Решение

**FAIL (честный, по pre-reg).** Буфер достижимо режет оборот до 0.088–0.098/день (гейт 0.10), но
net-Sharpe в train во всех ячейках ≤ 0.012 — из-за коллапса gross от мало-именной экспозиции 0.5/0.5.
**done_when не достигнут ни одной ячейкой ⇒ переход в S2b** (семейный вентилятор дивиденды/базис/IV-skew/
поток/ставка/календарь; PLAN §5). Волновой scroll — ниже.

Зафиксированное в леджер: база `lowturn` как эталон; S2a — FAIL (ceiling turn 0.0977 / netSh 0.012).

## 9. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\xsec_s2a.py --report reports\xsec-s2a-<run>.json
.\scripts\run.ps1 .\.venv\Scripts\python.exe -m pytest tests\test_xsec_s2a.py tests\test_xsec_eval.py -q
```

---

## Волновой отчёт (scroll, PROMPT §11)

```
ВОЛНА: S2a
СДЕЛАНО: src/nn_robot/data/xsec_eval.py (ewma_smooth/_buffer_indicators/rank_buffer_book/
         book=None на evaluate_signal); scripts/xsec_s2a.py; tests/test_xsec_s2a.py (15);
         TRIALS T-20261208-12 (пре-рег до прогона); EXP-20261208-004; STATE/NEXT/journal.
ЭТАЛОН: rankIC +0.0270/+0.0304 (span3) против базы +0.0241/+0.0341 (Δ +0.003/−0.004, внутри шума);
         mono +0.285/+0.600 (база 0.333/0.527 — val лучше, train хуже); turn 0.316→0.088–0.128;
         net Sh train ≤+0.012 у всех / val 0.124–0.325.
ТЕСТЫ: 1589 passed, exit 0 (1574 + 15 новых S2a).
ВЕРДИКТ: FAIL по T-20261208-12 (net-Sharpe ≥0.25 в ОБОИХ сегментах не достигнут ни одной ячейкой;
         потолок: min_turn_day_max 0.0977 ✓ гейт 0.10 / max_net_sharpe_mo_min 0.012 ✗ гейт 0.25).
СЛЕДУЮЩИЙ ШАГ: S2b — семейный вентилятор (div-yield/value, basis, IV-skew, 1m-flow, rate-rotation,
         календарь), каждая компонента паспортизуется судьёй-квадруплетом; done_when ≥6 компонент
         с net-Sharpe ≥0.25, |corr|≤0.3, ΣIR²≥0.676.
COMMIT: <см. git log: 4920277 (A: пре-рег+код+тесты) + коммит B (отчёт+доки)>
```
