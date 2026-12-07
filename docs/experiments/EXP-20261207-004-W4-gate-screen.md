# EXP-20261207-004 — W4-GATE-скрин «hazard-trend» (PLAN-20261206b, T-20261206-13, аменда 7a77138)

- **Статус:** **FAIL** (гейт T-13; скрин честный, pre-reg до прогона; reduced-scope 2/2 (A1+A2)
  запускается оркестратором ПОСЛЕ commit+tag — паттерн VER-20261207-001/002/003)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-07
- **Git SHA:** ветка `wip/decomposition` (прогон `HTS-1`; git `7a77138`)

## 1. Гипотеза и критерии (ДО test; тест не читался)

- **Вопрос скрина (НЕ полная W4-hazard модель):** даёт ли дешёвый hazard-trend score (из ≤3
  существующих PIT-фич) селекцию движения (`T = either` на frozen-контроле 1.0/1.65/H30) лучше
  saw-канала W0.5 (`T'@13% = 0.8421`)? Положительный ответ **не** финансирует W4 автоматически —
  только уточняет потолок.
- **Критерии гейта (аменда, зафиксированы в TRIALS ДО измерения val):** PASS ⇔ PRIMARY
  `T'@13% ≥ 0.87` (≥1.18× к 0.7398) ∧ day-block LB ≥ 0.80 ∧ WFCV ≥ 4/5 (per-fold уровень ≥ 0.84,
  pre-run) ∧ within-day perm-null p ≤ 0.05; иначе **FAIL → стоп: ceiling-decomposition + развилка
  владельцу (W4 НЕ запускается)**. **MATERIAL:** даже PASS — только ceiling-обновление (~4.1 %/кв
  @29), не путь к цели и не обоснование финансирования W4.
- **INTEGRITY (аменда):** ban-assert любых outcome-колонок `race_times`
  (`t_up/t_down/dt/up_first/resolved/censored/observed/t_exit`) и F4 `hazard` (label target);
  assert `day ≤ 2025-09-26` (test никогда не читается; в парах 0 test-строк).

## 2. Данные/входы

| Вход | Путь / sha | Провенанс |
|---|---|---|
| Пул пар (train+val, test исключён внутри `pair_frame`) | `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (sha `c27a2f9e…`) | touch-grid |
| F4 PIT-фичи (G/C/K/X/E/S/M) | `data/processed/features_v4/F4/v1/f4.parquet` (sha `6046ecd4…`) | F4/стор |
| M/grid (ALT-2 `time_to_first_1pct_move_ma21`) | `data/processed/features_v4/M/grid/mgrid.parquet` (sha `26ab5ef4…`) | F4/M |
| Якоря (fail-fast) | n_train_adm 8769 / n_val_adm 2114; T_train 0.7406 / T_val 0.7365; saw 0.8421/190 | пре-reg T-13 |
| Контрольная геометрия | k_sl 1.0 / k_tp 1.65 / H 30 (ADR-0020); тест day>2025-09-26 исключён | frozen |

## 3. Метод

`scripts/hazard_trend_screen.py` — протокол измерения `T'@13%` **1-в-1 с W0.5**
(`kill_chop_channel.py`): score = mean(перцентиль-рангов к **train**), отбор LOW (порог = 13 %-квантиль
train-score, PIT), `T'@13%` на val, day-block bootstrap B=2000 seed 20261206 (LB 2.5 %), within-day
perm-null 999, WFCV chronological purged expanding (purge 30/embargo 5, эталон ранга и 13 %-порог
ре-фитятся только на train-днях строго до блока; per-fold порог 0.84, гейт ≥4/5).

- **PRIMARY «hazard-trend» (3 фичи, все low):** `ret_vol_corr_21`, `x_vol_percentile_252`,
  `htz = −|ret_21|/(atr_pct·√21)` (знак-агностичная устойчивость направления).
- **CONTROL saw (fail-fast):** mean(ранг `ret_vol_corr_21`, ранг `x_vol_percentile_252`) → должен
  воспроизвести 0.8421/190.
- **REPORT-ONLY:** ALT-1 `e_tp_over_exp_park` LOW (hazard-дистанция E-блока); ALT-2
  `time_to_first_1pct_move_ma21` LOW (внутридневная скорость M/grid).
- **Экономический потолок — ОТДЕЛЬНО от вердикта (сторона монетка U'=0.50):**
  `L = T'/0.7398`; `F = fairness(0.3699, 1.569) = 0.950273`; `EV = L·F − 1`; `p = T'·0.50`;
  `N_min = 7.5/EV`; `%/кв = 0.4%·3·N·EV`; `path_to_goal ⇔ EV·29 ≥ 7.5`.
- Детерминизм: run-id вне payload, JSON байт-идентичен.

## 4. Результаты (val; test не читался)

| Score | T'@13% | n | day-LB | diff_CI | null_p | by-year T' |
|---|---|---|---|---|---|---|
| **PRIMARY hazard-trend** | **0.8122** | 213 | **0.7521** | [−0.060,+0.053] | **0.183** | 2024:0.734 (n64) / 2025:0.846 (n149) |
| CONTROL saw (якорь) | 0.8421 | 190 | 0.7853 | [−0.057,+0.051] | 0.008 | 2024:0.764 (n55) / 2025:0.874 (n135) |
| ALT-1 e_tp_over_exp_park | 0.7000 | 230 | 0.6289 | — | 0.725 | — |
| ALT-2 time_to_first_1pct_move_ma21 | NaN | 0 | NaN | — | NaN | вырожденное покрытие (0 отобранных) |

**Гейт T-13 (все 4 бита FAIL):** `T'@13%` 0.8122 < 0.87; LB 0.7521 < 0.80; WFCV **0/5** (per-fold
0.7778/0.7222/0.7231/0.7284/0.7151, все < 0.84); within-day null p 0.183 > 0.05.

**Экономический потолок (отдельно от вердикта):** `L = 1.098`, `p = 0.4061`, `EV = +0.0433R`,
`N_min = 173/мес ≫ N_max(8 слотов) 29`, `%/кв @29 = +1.51` (@20 = +1.04), **path_to_goal = false**.

**Чтение:** добавление `htz` к saw-ядру **ухудшает** селекцию (0.8122 < saw 0.8421) — hazard-тренд
компонента не несёт ранжирующей информации поверх спокойного режима/чистоты тренда; ALT-1
(расстояние до TP-барьера) анти-ранжирует (0.7000 ≪ единый base); ALT-2 — дегенеративное покрытие
(776/23 362 не-NaN, 76 в val), не интерпретируемо. Контроль saw воспроизведён точно → протокол честен.

## 5. Проверки

- Reduced-scope 2/2 (решение владельца 2026-12-06): A1 (независимый репро с нуля) + A2 (слепое
  code-review) — **запускаются оркестратором после commit+tag** (паттерн VER-20261207-001/002/003).
- Встроенный fail-fast уже подтверждён в самой волне: якоря 8769/2114 + T 0.7406/0.7365 + control
  saw 0.8421/190 (иначе скрипт упал бы до вердикта); детерминизм ×3 прогона байт-идентичен
  (`HTS-1`/`HTS-2`/`HTS-3`, JSON sha `3F0B8895AB2F199D…`).

## 6. Вердикт и решение

- **FAIL (T-20261206-13)** — дешёвый hazard-trend скрин НЕ бьёт saw-канал и НЕ дотягивает до гейта:
  T'@13% 0.8122, LB 0.7521, WFCV 0/5, null p 0.183 — **W4-исследование/модель НЕ финансируется
  (по аменде: даже PASS его бы не финансировал)**. Стоп-ветка: **ceiling-decomposition + развилка
  владельцу** (пере-таргет / другой класс сделки / orderbook+I2 в paper — W3-сбор ADR-0022 фоном,
  не гейт).
- Потолок обновлён: при монетке-стороне (U'=0.50) селекция движения даёт максимум `EV +0.0433R`
  @ ~9/мес отобранных → +1.51 %/кв — далеко от 9 %/кв; цель на существующей информации недостижима.
- Леджедр-строка: `W4-gate-screen` **FAIL** (L 1.0979, EV +0.0433R, f 0.9503).
- test не читался/не сжигался (0 test-строк; assert day ≤ 2025-09-26 прошёл); цель/риск/сплит/
  геометрия не менялись; frozen (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена
  (G7/G8).

## 7. Команда воспроизведения

```powershell
.\scripts\run.ps1 -m pytest tests\test_hazard_trend_screen.py -q   # 19 passed
.\scripts\run.ps1 scripts\hazard_trend_screen.py --run-id HTS-1
.\scripts\run.ps1 scripts\hazard_trend_screen.py --run-id HTS-2    # JSON sha 3F0B8895… (байт-идентичен)
```

## 8. Артефакты

- `scripts/hazard_trend_screen.py`, `tests/test_hazard_trend_screen.py` (**19 тестов**; полный
  pytest **1430 passed exit 0**)
- `reports/hazard-trend-screen-HTS-1.{json,md}` (JSON sha `3F0B8895AB2F199D2AF98BC82A5601744A297840AD31454F71761D9C0A0563F9`)
- `reports/lift-ledger.{json,md}` (строка `W4-gate-screen` **FAIL**; пере-рендер `lift-ladder-W4gate-render`)
- `docs/experiments/TRIALS.md` (T-20261206-13 → выполнено (FAIL)), журнал 2026-12-07, STATE §5а/§6
