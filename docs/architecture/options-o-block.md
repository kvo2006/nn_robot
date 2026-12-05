# Опционный блок `O_*` — контракт (PLAN-20261204, ADR-0023, TRIALS T-20261204-01/02)

Документ фиксирует контракт между шагом 2 (данные/фичи) и шагом 3 (модель F5).
Структуру менять можно только через ADR; после публикации изменений — новый триал.

## 1. Семейства и PASSCAP

- Опционы существуют для **13 из 16** F4-семейств (PT/PD/MMI = 0). Маппинг
  F4 asset → ASSETCODE ISS (проверен live 2026-12-04, probe 12):

| F4 asset | ASSETCODE | Опционы с |
|---|---|---|
| Si | `Si` | 2019 |
| RI | `RTS` | 2019 |
| BR | `BR` | 2019 |
| GD | `GOLD` | 2019 |
| SV | `SILV` | 2019 |
| SR | `SBRF` | 2019 |
| GZ | `GAZR` | 2019 |
| EU | `EU` | 2019 |
| AF | `AFLT` | 2019 |
| LK | `LKOH` | 2019 |
| CR | `CNY` | ≈2023 (ранее 0) |
| NA | `NASD` | ≈2023 (ранее 0) |
| SF | `SPYF` | ≈2021 (ранее 0) |

- Семейства без опционов (MMI/PT/PD) → **все O_* = NaN** (строки НЕ дропаются,
  контракт w1-хэрнеса: coverage = наличие данных, не дроп).
- Опционный лейк: `data/raw/options_history/<run_id>/<ASSETCODE>/<YYYY>.parquet`
  (сырые ISS-колонки как отдаёт `?date=`, байт-сохранённые) + `run.json`/manifest
  + однократно `option_identity.parquet` (SECID → strike/type/expiry/asset).

## 2. Личность опциона: SECID → (strike, type, expiry)

- История НЕ содержит STRIKE/OPTIONTYPE/expiry; листинг — только текущие
  (delisted недоступны). Решение — **декодер SECID**:
  `SECID = <asset letters><strike digits><L1><L2><Y>`; `L1 L2` — инвариантный
  во времени код (тип, месяц экспирации) — таблица строится один раз из живого
  листинга (~39k строк, page-by-page); `Y` = последняя цифра года экспирации;
  `strike = int(digits)`, scale = 1.0 для всех F4-активов (проверено).
- Год: наименьший год `G ∈ {2010+,'20, 2020+Y, 2030+Y}` с `G % 10 == Y`, такой что
  `G >= max(2019, первый день появления SECID в истории)` и `G` не даёт
  экспирацию позже, чем торговый день наблюдения + 24 мес. (2026 не путать с 2016.)
- Валидация декодера: на живом листинге (ground truth) ≥ 500 SECID → 0 расхождений
  по strike/type/month; на delisted SECID — выборочно через `boards.history_till`
  (процедура в test_tool).
- `r` для Black-76: константа из конфига (default 0.10) — документируется как
  приближение; чувствительность IV к r при H≤30 мала (примечание в отчёте).

## 3. Дневная сборка лейка

- Для каждого F4-решения дня `D` нужна опционная поверхность **строго до** `D`
  (PIT): данные `TRADEDATE < D`, последний завершённый торговый день семейства
  (as-of, side='left'). Используется SETTLEPRICE опциона и front-SETTLEPRICE
  базового фьючерса (из v3-лейка через front_calendar) как `F` (underlying).
- Каждое (asset, TRADEDATE) качается один раз: `?date=<D>&assetcode=<AC>`,
  пагинация `start` до исчерпания `history.cursor.TOTAL`, `limit=100`.
- T (time to expiry) = (LASTTRADEDATE - D) / 365.25 (календарный).

## 4. Блок `O_*` (22 фичи, имена и формулы)

Контракт: одна строка на `(contract_id, day)` F4-грида, **0 дроп**,
отсутствие данных → NaN. PIT: только опционы `TRADEDATE < D`.

Порядок колонок фиксирован (байт-детерминизм). `F = front settle`, `sigma_rv = 21d
realized vol (размах Уайлдера/close-to-close, как в F4), `T_front` = dte фронт.

1. `o_atm_iv` — ATM IV фронт-экспирации (закрепление по ближайшему к F страйку,
   интерполяция call/put не обязательна — берём ближайший страйк ×2 типа, mean).
2. `o_atm_iv_rank_252` — 252d перцентиль `o_atm_iv`.
3. `o_iv_rv_ratio` — `o_atm_iv / sigma_rv_21` (множитель, log2 в отчёте).
4. `o_iv_rv_ratio_z` — 252d z-score `o_iv_rv_ratio`.
5. `o_iv_mom_5` — 5d Δ `o_atm_iv`.
6. `o_iv_mom_21` — 21d Δ `o_atm_iv`.
7. `o_put_iv_25d` — IV 25Δ put (страйк по moneyness `K=F*exp(-0.25*iv*sqrt(T))`,
   интерполяция двумя ближайшими страйками).
8. `o_call_iv_25d` — IV 25Δ call (то же, +0.25).
9. `o_rr_25d` — `o_put_iv_25d - o_call_iv_25d` (risk reversal).
10. `o_smile_25d` — `(o_put_iv_25d + o_call_iv_25d)/2 - o_atm_iv` (бабочка).
11. `o_term_spread_12` — `o_atm_iv(front) - o_atm_iv(следующая экспирация)`.
12. `o_term_spread_13` — `o_atm_iv(front) - o_atm_iv(3-я экспирация)`.
13. `o_next_iv` — ATM IV следующей экспирации.
14. `o_oi_total_log` — `log(1 + OI  фронт-экспирации суммарно)`.
15. `o_oi_total_z` — 252d z-score `log(1+OI)`.
16. `o_oi_put_call_ratio` — `OI puts / max(1, OI calls)` (фронт).
17. `o_oi_atm_share` — доля OI в полосе ATM ±1 страйк от F.
18. `o_vol_total_log` — `log(1 + VOLUME фронт)`.
19. `o_vol_oi_ratio` — `VOLUME / max(1, OI)` (активность).
20. `o_vol_put_call_ratio` — `VOLUME puts / max(1, VOLUME calls)`.
21. `o_straddle_ratio` — ATM-колл+пут цена (Black-76 при ATM IV) / F.
22. `o_iv_max_min` — `max(IV) - min(IV)` по всем страйкам фронт-экспирации.

Порядок = ровно этот список. NaN-семантика по §1.

## 5. Lift-гейт (TRIALS T-20261204-02, до запуска)

Блок ПРИНЯТ ⇔ ∃ фиче-ячейка (терциль O_* фичи) `lift ≥ 1.20` @ `n_cost_ok ≥ 300`,
per-cell perm p ≤ 0.05 (shared-relabel 999), WFCV ≥ 4/5, block max-cell null p < 0.05.
Порог/оценка только на train (поисковая половина) + confirm (2-я половина train + val);
**test не читается** (RULES §3). Механика — `scripts/w1_lift_harness.py` (генерик).

## 6. Потребитель (шаг 3)

- **F5 = F4 + O_***: конкатенация колонок `[F4-модельные, o_*]` по `(contract_id,
  day, side)`, 0 дроп; MMI/PT/PD и pre-listing-периоды → O_* NaN.
- TCN (5 сидов) с \NA-маскировкой O_*-каналов; судья v2 `--protocol threshold`;
  conformal-abstention; стоп: `lift < 1.20` на val → NO_GO без test + ceiling-отчёт.

## 7. Ссылки

- TRIALS.md (T-20261204-01..04); ADR-0023; EXP W2/W0 (EXP-20261203-005/009);
  `features_v4.py`/`w1_bv.py`/`w1_lift_harness.py` (паттерны); `ingest_v2.py`
  (паттерн ингеста); `training` — `train_w2.py`/`tcn_v3.py`/`dataset_v4.py`.
