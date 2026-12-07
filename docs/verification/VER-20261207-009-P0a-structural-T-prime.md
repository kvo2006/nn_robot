# VER-20261207-009 — P0-a: структурная first-passage `T'` kill-test (T-20261207-01, reduced-scope 2/2) — статус: PENDING (A1+A2)

- **Артефакт:** `src/nn_robot/data/vol_forecast.py` (cleaning CLOSE→SETTLEPRICE→`normalize_daily`,
  RV/BV/jump/VR/vol-of-vol/xcorr, HAR-OLS `lstsq`, σ̂_H), `src/nn_robot/models/trend_state.py`
  (+`build_family_dummies`, 21-param конформная модель аменды 1), `scripts/train_trend_state.py`,
  `configs/train_trend_state.yaml` (`family_dummies: true`, `tau_fixed: 1.0`),
  `tests/test_vol_forecast.py` + `tests/test_trend_state.py` + `tests/test_train_trend_state.py`
  (**40 тестов**); канон **`TREND-P0a`** + репро **`TREND-P0a-repro`** — **байт-идентичны modulo run_id**
  (json sha canon `8EEE46836FD85EA33CEA2815FB321468F4C04B94373DEC5249CB13F5904325F9` / repro
  `7C845B20D1F9E6DA9DF0ED13F0C474BAA51501DDACF4A820B6FB50108C4CCD45`); третье независимое подтверждение
  `TREND-P0a-verify1` — байт-идентично modulo run_id; отчёты
  `reports/trend-state-TREND-P0a.{json,md}` + `...-repro.{json,md}`; EXP-20261207-008, MDL-20261207-002;
  TRIALS T-20261207-01 → **выполнено → FAIL (все 5 гейт-бит)**; леджер-строка `P0a-trend` FAIL
  (L 0.9897 = T'/T_val) + re-render (`P0a-render`); полный pytest **1502 passed exit 0** (1462 + 40).
- **Git SHA:** пре-reg `61eb33e` (T-20261207-01 + SpecAudit-аменда, ДО val-измерений, запушен);
  интеграционный коммит волны (см. «Итог»), тег `goal-P0a-done` (2026-12-07).
- **Критерии приёмки (pre-registered, TRIALS.md T-20261207-01 + аменда):**
  - оценщик: sklearn `LogisticRegression` (LBFGS, `random_state=0`, `n_jobs=1`, `C=1000.0`) — единственный;
    семейственное пулирование = **dummy-2way (16−1) + фиксированная τ (НЕ оценивается)**, HAR-OLS —
    `np.linalg.lstsq`; направление монотонности `β_width ≥ 0` пре-reg, знак из train записывается, на val
    никогда не переопределяется;
  - источник: ТОЛЬКО `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily/<SECID>.parquet` (assert 522/522);
    очистка `daily_common.normalize_daily`; CLOSE NaN/0 → SETTLEPRICE → NaN; join contract_id == filename;
  - селекция: ровно top-13% val-строк по рангу p̂(T) (тай-брейк `(contract_id, day)`), тот же оператор
    внутри WFCV-фолдов и within-day null (модельные скоры фиксированы, пермутируется ТОЛЬКО метка T);
  - WFCV: 5 хроно val day-фолдов, фиксированная модель; фолд PASS ⇔ `k_i=floor(0.13·n_i) ≥ 13 ∧
    n_i ≥ 100 ∧ mean(T|sel_i) ≥ 0.80`; бит ≥ 4/5; тот же guard `k ≥ 13` в within-day null;
  - вердикт: PASS ⇔ T'@13% ≥ 0.87 ∧ LB ≥ 0.80 ∧ WFCV ≥ 4/5 ∧ null p ≤ 0.05 ∧ skill > 0; PARTIAL ⇔
    0.84 ≤ T' < 0.87 ∧ LB ≥ 0.80; FAIL ⇔ T' < 0.84 ∨ LB < 0.80 → коммит FAIL (ADR-0024), возврат
    T' = 0.8421;
  - Brier/skill на ВСЕХ val adm попарно-конечных (не на 13%); ATR-only := `logit(p)=a+b·atr_pct`, fit
    на train adm;
  - ban-assert: `tp_*/sl_*/adm_*/t1_control/barrier_control/y_control/entry` не в фичах (только `n_cross`
    report-only); PIT-assert: бар признака ≤ D−1; test (`day > 2025-09-26`) исключён до измерения.
- **Ключевые числа (канон `TREND-P0a`, val; репро байт-идентичен):**
  - якоря fail-fast: n_train_adm **8769** / n_val_adm **2114**, T_train **0.7406**, T_val **0.7365**,
    n_val_T **1557**, n_val_days **197** — PASS;
  - модель: **21 параметр** (5 continuous + 15 family dummies `fam_BR`…`fam_Si`, reference AF дропнут,
    sorted + intercept), `tau_fixed 1.0`; β_log_width **−0.3793** (пре-reg ≥ 0, знак НЕ подтверждён —
    записан честно); HAR-OLS на 8687 train-строках (β0 −3.533, β_d +0.011, β_w +0.246, β_m +0.494);
  - Brier: n 2102, main 0.19616 / atr 0.19437 → **skill −0.0092** (FAIL, < 0);
  - селекция: n_pop 2102 (coverage 0.9943), k=273, n_sel 273, rate **29.10/мес**;
  - **T'@13% 0.7289** (FAIL, < 0.87); **day-block LB 0.6727** (B=2000 seed 20261206, diff_CI
    [−0.0562,+0.0520]) (FAIL, < 0.80); **WFCV 0/5** (пер-фолд 0.710/0.784/0.632/0.700/0.783;
    k 62/51/38/60/60, n 479/395/295/466/467) (FAIL, < 4/5); **within-day null p 0.6336**
    (random 0.7359±0.0250) (FAIL, > 0.05);
  - report-only: by_year 2024 n106 T' 0.7547 / 2025 n167 T' 0.7126 (0/2 ≥ 0.80, 5/7 failed);
    max-cell permutation-null p 0.01 (`xcorr_21_lo`, obs 0.8145); random ≈ always-T 0.7365 ≈ T' 0.7289
    → **анти-отбор**;
  - **Вердикт: FAIL** — все 5 бит; `verdict_reason: T'@13% 0.7289 < 0.84 -> revert static saw T'=0.8421`.
  - **Не-canonical (честно):** первый 6-param прогон (без dummies) — T' 0.7216/LB 0.6640/WFCV 2/5 —
    отклонён (аменда 1 требует dummy-2way); числа НЕ канонические; конформная 21-param модель даёт тот же
    FAIL, вердикт не изменился. Только конформный прогон — предмет этой проверки.
- **Особенности воспроизведения для A1:**
  - входы: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (пары `adm_30` на
    contract_id/day) + daily-лейк `moex_iss_v3/RUN-20261202-114407-209a008/daily` (assert: для каждого
    contract_id файл существует, 522/522); 1m/опционы/F4 НЕ читаются; test исключён до измерения
    (assert: строки day ≤ 2025-09-26);
  - WFCV = 5 хронологических day-фолдов по val, ФИКСИРОВАННАЯ модель (без per-fold refit);
    фолд k_i=floor(0.13·n_i), guard k≥13 ∧ n≥100; bit ≥4/5;
  - within-day null: отобранные строки фиксированы, пермутируется только метка T внутри дня, 999 перм,
    seed 20261206, guard k≥13;
  - Brier/skill: на ВСЕХ val adm попарно-конечных (n=2102); ATR-only logit fit на train adm;
  - `--run-id TREND-P0a` / `--run-id TREND-P0a-repro` / `--run-id TREND-P0a-verify1` → payload
    байт-идентичен modulo run_id (3 прогона).
- **Команда:**
  ```
  .\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a
  .\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a-repro   # детерминизм (байт-идентичен modulo run_id)
  .\scripts\run.ps1 -m pytest tests\test_vol_forecast.py tests\test_trend_state.py tests\test_train_trend_state.py -q   # 40 passed
  .\scripts\run.ps1 scripts\lift_ladder.py --run-id P0a-render   # пере-рендер леджера (строка P0a-trend)
  ```
- **Доказательства A1/A2** — заполняются субагентами ниже (слепо, параллельно; вердикты друг друга не видят).

## Волна 1 — A1 (Reproducer): **PENDING**

(заполняется субагентом после интеграционного коммита/тега)

## Волна 1 — A2 (Code-review): **PENDING**

(заполняется субагентом после интеграционного коммита/тега)

## Итог (заполнен оркестратором после вердиктов)

- Вердикт эксперимента P0-a — честный FAIL (все 5 гейт-бит) на конформной 21-параметрической модели
  (family dummies 16−1 + фиксированная τ). Возвращаемое значение для композитов — статический якорь
  T' = 0.8421. test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen
  (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена (G7/G8).
- Тикет зарегистрирован: коммит+тег `goal-P0a-done` + подтверждение 2/2 (A1+A2).
