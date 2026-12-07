# EXP-20261207-008 — P0-a: структурная first-passage модель `T'` (PLAN-20261207 P0-a, TRIALS T-20261207-01) — FAIL

- **Статус:** **FAIL** (все 5 гейт-бит). Структурная логистическая модель вероятности того, что актив
  дошёл до барьера первым (first-passage, `T'`) по дневным волатильностно-структурным признакам
  (RV/BV/jump/width/VR/vol-of-vol/xcorr, PIT ≤ D−1, daily-лейк `moex_iss_v3`) на val T-парах
  frozen-контроля (1.0/1.65/H30) **не даёт лифта над безусловным T = 0.7365**: T'@13% **0.7289**
  (модель анти-отбирает на волосок ≪ случайного), LB 0.6727, WFCV 0/5, within-day null p 0.6336,
  Brier skill −0.0092. Verification reduced-scope 2/2 — VER-20261207-009.
- **Модель — конформинг аменды 1:** sklearn `LogisticRegression` **21 параметр** = 5 непрерывных +
  15 family-dummies (16−1, reference drop) + intercept; фиксированная константа τ = 1.0 **НЕ
  оценивается**. (6-param вариант без dummies отклонён как non-conforming — аменда 1 делает
  dummy-2-way заменой hierarchical pooling, а не опцией.)
- **Автор/оркестратор:** opencode (владелец: kvo2006); **дата прогона:** 2026-12-07 (MSK)
- **Git SHA:** `61eb33e` (пре-reg + SpecAudit-аменда) → интеграционный коммит волны (см. VER-20261207-009)
- **Данные (манифест):**
  - `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily/<SECID>.parquet` (1404 файла; источник
    дневного лейка зафиксирован амендой — другой RUN `…125101` НЕ используется; assert: файл для
    каждого contract_id из популяции существует, 522/522); очистка — `daily_common.normalize_daily`,
    CLOSE NaN/0 → SETTLEPRICE → NaN;
  - `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (пары `adm_30`, контрольные
    `tp_*`/`sl_*`/`t1_*`/`atr_pct`; сегменты train 37 304 / val 9 420 / test 9 328);
  - 1m-лейк, опционы, F4 **НЕ читаются** (только daily + pool; Ban-assert в CLI);
  - test (`day > 2025-09-26`) исключён до измерения (assert в CLI; 0 test-строк).
- **Сплит:** не менялся (70/15/15, purge=30/embargo=5 frozen). **GPU:** не требуется (CPU ~15 с).
- **Связанные ADR:** ADR-0020 (геометрия 1.0/1.65/H30 — точка контроля), ADR-0024 (no-idle, FAIL коммитится).
- **Pre-registration:** TRIALS.md T-20261207-01 + SpecAudit-аменда (до прогонов).

## 1. Гипотеза и критерии (зафиксированы ДО прогона — TRIALS T-20261207-01 + аменда)

P0-a проверяет, можно ли предсказать **факт** того, что актив дошёл до одного из барьеров (а не его
направление — сторона мертва: W2-race 0.4978, P0-b гео-артефакт, статическая сторона 1.008×/0.998×).
Слабое «ядро ранжирования» известно (W0.5 saw-канал T' = 0.8421 @13%), здесь — структурная
альтернатива: волатильностно-структурные признаки предсказывают first-passage-вероятность.

- Признаки (PIT ≤ D−1, daily-лейк, на окнах до дня D): `RV_21`, `BV_21`, `jump_share = (RV−BV)/RV`,
  `HAR-RV σ̂_H` (H=30, `np.linalg.lstsq` по log-RV на train-пуле), `width = atr_pct/σ̂_H`,
  `VR(5,21)` (variance ratio), `vol_of_vol` (std RV_21/mean RV_21 на 63 дн), `xcorr_21` (корреляция
  приращений close с open−close). На вход модели ровно 5 непрерывных + **15 family dummies** (16−1,
  reference drop, sorted) + intercept = **21 параметр** (`family_dummies: true`).
- **Модель:** sklearn `LogisticRegression(penalty="l2", C=1000.0, solver="lbfgs", max_iter=5000,
  random_state=0, n_jobs=1)` — единственный разрешённый оценщик аменды; семейственное пулирование
  реализовано как **фикс-τ dummy-2-way** (τ = 1.0 фиксирован, **не оценивается**; L2-ridge C=1000 —
  единственная регуляризация).
  **Направление монотонности `β_width ≥ 0` зафиксировано пре-reg ДО прогона** (ширина в σ-единицах ↑ ⇒
  пробой вероятнее ⇒ T выше); знак из train записывается в отчёт, **на val никогда не переопределяется**.
- **Селекция:** ровно top-13% val-строк по рангу `p̂(T)` (тай-брейк `(contract_id, day)`); тот же
  оператор внутри WFCV/within-day null (скоры фиксированы, пермутируется только метка T).
- **Нуль (within-day):** фиксируем отобранные строки (k = floor(0.13·n) ≥ 13), пермутируем метку T
  внутри дня, 999 пермутаций, seed 20261206; H0 — выбранное подмножество не лучше случайного.
- **Гейт (val, 5 бит):** T'@13% ≥ 0.87; day-block 95% LB ≥ 0.80 (B=2000, seed 20261206); WFCV ≥ 4/5
  (5 хроно day-фолдов, `k_i = floor(0.13·n_i) ≥ 13 ∧ n_i ≥ 100 ∧ mean(T|sel_i) ≥ 0.80`); within-day
  null p ≤ 0.05; Brier skill > 0 (`logit(p)=a+b·atr_pct`, на ВСЕХ val adm попарно-конечных строках).
  **Вердикт:** PASS (все 5) / PARTIAL (0.84 ≤ T' < 0.87 ∧ LB ≥ 0.80) / **FAIL (T' < 0.84 ИЛИ LB < 0.80
  ⇒ коммит FAIL (ADR-0024) и возврат статического якоря T' = 0.8421)**, edge T' ≥ 0.87 с проваленным
  не-LB битом — консервативный FAIL.
- **Non-conforming-вариант исключён:** первый канонический прогон (6 параметров, без family dummies)
  дал T' 0.7216/LB 0.6640 — НО модель не соответствовала аменде 1 (dummies обязательны), поэтому
  число НЕ каноническое; пере-прогон на конформной 21-параметрической модели — в §3.

## 2. Метод и код

- `src/nn_robot/data/vol_forecast.py` — `load_clean_daily` (CLOSE→SETTLEPRICE→`normalize_daily`),
  `build_vol_features` (RV/BV/jump/VR/vol-of-vol/xcorr, PIT ≤ D−1), `fit_har_log_ols` (log-RV OLS
  `lstsq`, train-пул), `sigma_h_from_har` (σ̂_H).
- `src/nn_robot/models/trend_state.py` — `FEATURES`, `build_family_dummies` (16−1 one-hot, reference
  drop, `tau_fixed` константа), `fit_main_logistic`/`fit_atr_only`, `model_params` (все 21 имени),
  `select_top_k` (rank-селекция, тай-брейк), `wfcv_stability`, `within_day_null`, `brier_skill`,
  `max_cell_null` (report-only), `by_year_prime`, `verdict`.
- `scripts/train_trend_state.py` — CLI: pool → pair_frame (train+val, test assert), cell_mask
  (1.0/1.65/H30), якоря fail-fast (8769/2114, T_train 0.7406, T_val 0.7365, val T 1557), сборка
  признаков по sorted-contract + dummies (детерминизм), Ban-assert, канон + `--run-id` + репро
  (байт-детерминизм), json/md отчёты `reports/trend-state-<id>.{json,md}`.
- `configs/train_trend_state.yaml` — route / k_sl 1.0 / k_tp 1.65 / h 30 / frac 0.13 / n_boot 2000 /
  seed 20261206 / wfcv 5/≥4 / val_end / C 1000 / max_iter 5000 / **family_dummies: true** / **tau_fixed: 1.0**.
- `tests/test_vol_forecast.py`, `tests/test_trend_state.py`, `tests/test_train_trend_state.py`
  (**40 тестов**): PIT, восстановление знаков/классов, NaN-дроп, top-k/тай-брейк, WFCV guard, null,
  Brier, by_year, max_cell-null, **`build_family_dummies` (reference-drop/детерминизм)**, CLI-интеграция.

## 3. Результаты (val; test не читался)

Канон **`TREND-P0a`** (детерминизм: репро `TREND-P0a-repro` байт-идентичен modulo run_id; json sha
canon `8EEE4683…` / repro `7C845B20…`).

| метрика | значение | бит |
|---|---:|---|
| population val adm (попарно-конечные) | 2102 (coverage 0.9943) | — |
| k / n_sel / rate | 273 / 273 / **29.10/мес** | — |
| **T'@13%** | **0.7289** | **FAIL** (< 0.87) |
| day-block LB 95% (diff_CI) | **0.6727** ([−0.0562, +0.0520]) | **FAIL** (< 0.80) |
| WFCV (per-fold T'@13%) | **0/5** (0.710/0.784/0.632/0.700/0.783; k 62/51/38/60/60, n 479/395/295/466/467) | FAIL (< 4/5) |
| within-day null p | **0.6336** (random 0.7359±0.0250) | FAIL (> 0.05) |
| Brier skill (main 0.19616 vs atr 0.19437, n 2102) | **−0.0092** | FAIL (< 0) |
| **verdict** | **FAIL** | → возврат T' = 0.8421 |

**Report-only:**
- Модель (train, 21 пар.): β_log_width **−0.3793** (**знак пре-reg ≥ 0 НЕ подтверждён** — записан
  честно, на val не переопределялся), jump_share −0.036, vr_5_21 +0.007, vol_of_vol −0.281,
  xcorr_21 −0.088, intercept +0.850; 15 family dummies (`fam_BR`…`fam_Si`; max fam_PD +0.531 /
  fam_LK +0.439, min fam_GD −0.136; reference AF дропнут, колонка 0). τ = 1.0 фиксирован.
  HAR-OLS на 8687 train-строках (β0 −3.533, β_d +0.011, β_w +0.246, β_m +0.494).
- by_year: 2024 n=106 T' **0.7547**; 2025 n=167 T' **0.7126** (0/2 лет ≥ 0.80; правило 5/7 failed).
- random@13% (20 сидов) 0.7359±0.0250 ≈ always-T 0.7365 ≈ T' 0.7289 → модель по рангу **анти-отбирает**.
- max-cell permutation-null p 0.01 (клетка `xcorr_21_lo`, obs 0.8145) — маргинальный след одной ячейки,
  не лифт, не гейт.
- Полный pytest: **1502 passed exit 0** (1462 + 40). Будущие sklearn FutureWarnings (`penalty`/`n_jobs`
  в 1.9.1) — мандат аменды, не фейл, не влияют на детерминизм (байт-репро подтверждён).

## 4. Вердикт и чтение

- **FAIL** — структурная T'-модель по дневным волатильностно-структурным признакам **не предсказывает
  first-passage-факт лучше безусловного T = 0.7365**: T'@13% 0.7289 (анти-отбор на волосок),
  LB 0.6727, WFCV 0/5, null p 0.63, skill < 0 — все 5 бит провалены и на конформной 21-параметрической
  модели (family dummies + фиксированный τ ничего не меняют: T' 0.729 vs 0.722 в 6-param non-conforming).
- Кумулятивно: W0.5 saw-канал (T' 0.8421, частный PIT-признак `ret_vol_corr_21`+`x_vol_percentile_252`)
  остаётся **лучшим известным «T'-инструментом»**, но он структурно ниже требуемых 0.87; P0-a
  подтверждает, что дневная волатильностная структура (RV/BV/jump/width) не несёт лифта в форм-факторе
  логистической селекции top-13%. Стена — в **информации фич**, не в форм-факторе сигнала/модели
  (oracle T0.3 0.9324 — потолок достижим, протокол/судья корректны).
- **Честность:** пре-reg + SpecAudit-аменда зафиксированы и запушены до val; β_width знак зафиксирован
  пре-reg и не переопределялся; селекция top-13% по рангу (не train-квантиль) — точно по аменде;
  non-conforming 6-param прогон НЕ использован как канонический (отклонён по аменде 1, честно
  задокументирован здесь); провал коммитится (ADR-0024); «лучшая» модель/признак постфактум не
  выбирались.
- Возвращаемое значение T' = **0.8421** (статический saw-якорь) — для последующих композитов
  (P1-fill / потолки); P0-a как модель не финансируется.
- test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen
  (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена (G7/G8).

## 5. Воспроизведение

```
.\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a
.\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a-repro   # детерминизм (байт-идентичен modulo run_id)
.\scripts\run.ps1 -m pytest tests\test_vol_forecast.py tests\test_trend_state.py tests\test_train_trend_state.py -q   # 40 passed
.\scripts\run.ps1 scripts\lift_ladder.py --run-id P0a-render   # пере-рендер леджера (строка P0a-trend, 21-param)
```

Отчёты: `reports/trend-state-TREND-P0a.{json,md}` (канон), `reports/trend-state-TREND-P0a-repro.{json,md}`.
Леджер: строка `P0a-trend` **FAIL** (L 0.9897 = T'/T_val). Следующий ход — P1-fill / пере-таргет-развилка
(по ceiling-DECOMPOSITION); goal-path-волна закрыта.
