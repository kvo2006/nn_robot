# EXP-20261228-009 — B1: GPU-обучение предиктора Y_book (XGBRanker) + frozen-батарея = FAIL (T-20261228-109 / AMEND-T109-B1)

- **Статус:** **FAIL (закрыта честно)** — material (обучение+скор+батарея) ⇒ VER 2/2 (A1+A2). Канон==RERUN
  байт-в-байт: payload `3237ce1f…` (battery `d9b20ae…`) у обоих прогонов; max|dS|=0 между повторными прогонами.
  GPU ~187 с/прогон (7 фолдов XGB-CUDA + батарея n_workers=8); n_test_read=0. Результат — честный FAIL,
  **NEXT-кандидата нет** (ADR-0044: `test` не читался).
- **Задача:** T-20261228-109 (TRIALS.md) — Stage B после B0-K4 CONTINUE_StageB: обучить предиктор book-осознанного
  целевого `Y_book` (реализованный net-исход судьи v5), проверить направленность D_book@k на val (kill-гейт
  G-B1.1 ДО батареи), затем полной frozen-батареей судьи v5 проверить кандидата на маргин → A1 3×2 → test (ADR-0044).
- **Дата:** 2026-12-28.

## 1. Гипотеза и пре-рег (AMEND-T109-B1, до кода/GPU)

- **Объект:** существует ли обученный скор `G` с `направление=sign(G)`, `конвикшен/сайзинг=|G|`, свободный от уроков
  cand3/cand4, который проходит frozen-батарею с полным маргином. Один вопрос, зафиксирован до кода.
- **Данные (frozen):** df-c1 (base+cal = 70 фич, 62 base + 8 cal; group.json единый источник); строки ≤ VAL_END
  (2025-04-23); `n_test_days=0` fail-fast в скрипте. Панель 20 087×153, супервизия `y_rank_b = per-slot pct-rank
  Y_book` (0..1, avg-ти, NaN→NaN), n_sup 1 192 844.
- **CV (frozen P1/P2):** `make_folds` — relabel split→train, `cv_folds(8, purge_own=8, embargo_own=24)`, fold 0
  warm-up → NaN; impute fold-train median (GBDT standardize=False); OOF по фолдам 1..7 → `build_oof_score_matrix` → `G`.
- **Модель Primary:** `fit_predict_gbdt_rank` (engine auto → xgboost CUDA; device='gpu', fail-fast без CUDA RULES §6;
  frozen hp: LR .05, max_depth 6, min_child 200, ss .8, cs .8, n_est 400, seed 0). **Fallback** (`fit_predict_mlp_rank`
  5 сидов, hp n_epochs 8/lr 1e-3/dropout .1) — условный ОДИН, только если primary убит kill-гейтом. Не более 2
  выстрелов; только один проходит дальше. Никакого подбора hp по val/OOF.
- **Kill-гейт G-B1.1 (ДО батареи, val):** `D_book@8 > 0` И `CI LB > 0` (мера B0, seed 20261228, B=2000; отчёт k∈{4,5,8}).
  Оба выстрела FAIL → честный KILL_StageB → дальние (L2/L3/L4/IV).
- **Батарея (frozen):** `run_experiment(score_path, n_workers=8, use_pool=True, placebo_n≥100)` (B0-оракул-путь;
  `_shared().cache_clear()` перед RERUN). Канон==RERUN байт-в-байт.
- **Приёмка (frozen T-109):** gate `mean≥3.0 ∧ p5≥−3.0 ∧ worst≥−3.0 ∧ maxDD≥−10 ∧ CI LB>0 ∧ placebo≤0.05 ∧ n≥100`;
  inner `worst≥−2.5 ∧ cost≤0.27 ∧ val-mean≥3.0 ∧ by-year≥5/7`; NEXT `PBO≤0.2 ∧ kf∈{4,5} ∧ FDR≤0.10 ∧ month-block≤0.05
  ∧ cluster ∧ conc_ok ∧ stress20≥2.7 ∧ n_test=0`. Структурный кавеат B0 (val-оракул 2.08<3.0) зафиксирован, гейт НЕ меняется.

## 2. Результаты

**OOF-обучение (7 фолдов, xgboost/gpu):** fold-1 n_fit 57 693 → fold-7 n_fit 965 058; `score_finite 1 117 419`
(== frozen-полнота P2, apples-to-apples); n_sup 1 192 844.

**Kill-гейт G-B1.1 (D_book@k, val, бп; CI 95 %, B=2000, seed 20261228):**

| k | D_book | CI | n_slots |
|---:|---:|---|---:|
| 4 | **+78.54** | 70.10…87.28 | 4639 |
| 5 | **+70.48** | 62.37…78.18 | 4639 |
| 8 | **+56.49** | 49.70…62.96 | 4639 |

**G-B1.1 PASS** — сильнейшая направленность из всех входов (frozen gbdt70 +42.78 / mlp70 +18.55; T-108 mlp70 +97.7 — но
та до батареи с валидным отбором не дала книги). Fallback MLP не активируется (пре-рег: только при убийстве primary).

**Frozen-батарея (G = B1 OOF-скор; deployment k=5/q0.85, k_f=5∈{4,5} ✓; payload батареи `d9b20ae…`):**

- книга: n=1028 (≥100 ✓), ev_gross **+5.3 бп**, ev_net14 **−9.2 бп**, **mean +0.138 %/мес ✗** (≥3.0), p5 −2.46 ✓,
  worst **−3.26 ✗**, maxDD **−21.7 ✗**, cost drag **0.301 ✗** (≤0.27), exit-mix time 482 / SL 452 / dstop 62 /
  **TP 32 (3.1 %)**; trades/мес 14.28
- сегменты: train +0.403 / **val −0.57 ✗** (val-mean ≥3.0) · CI LB **−0.382 ✗** · placebo p **0.078 ✗** (≤0.05)
  · by_year 4/7 ✗ (2024 −1.22) · аудит n_test_days=0 ✓, missed 0
- **verdict: МАРГИН-ПРИЁМКА FAIL** (gate_mean_ge_3, gate_p5_ge_m3, gate_worst_ge_m3, gate_maxdd_ge_m10,
  gate_ci_lb_gt_0, gate_placebo_p_le_005, inner_worst_ge_m2p5, inner_cost_le_027, inner_val_mean_ge_3,
  inner_by_year_5of7, next_pbo_le_02, next_month_block_p_le_005, next_concentration_ok, next_stress20_mean_ge_27)

**Канон==RERUN:** два независимых прогона — payload_sha256 и battery payload_sha256 байт-идентичны (`3237ce1f…`/
`d9b20ae…`), D_book и все метрики совпали до последнего знака (детерминированный XGB-GPU). RERUN со `--compare`
завершается exit 0.

## 3. Вердикт

1. **G-B1.1 PASS**, но **кандидат FAIL**: даже прямое обучение на реализованной книге Y_book даёт сильнейшую
   направленность D_book@8 +56.5 (val), а frozen-батарея судьи v5 реализует **mean ≈ 0.14 %/мес — ~3 % от оракула
   (+4.892)**; val-сегмент отрицательный (−0.57), CI LB <0, placebo 0.078.
2. **Урок (подтверждён на новом уровне): D@8 ≠ книга.** Механизм cand4 воспроизведён при супервизии ПРЯМО на Y_book:
   selection-качество есть (D_book растёт), а топ-|G|-политика судьи с `TP=4·sl` почти не реализует TP (32 из 1028
   исходов, 3.1 %), итог −9.2 бп net/сделку. Судья превращает сильный per-slot-ранжирующий сигнал в ~нулевую
   портфельную книгу — узкое место не в качестве предиктора направления, а в конвертации «ранг → исполнение».
3. **Stage B закрыт честно:** входы SURGE-3 исчерпаны (cand1/cand2/cand3/cand4/диагнозы + теперь B0/B1).
   `test` НЕ читался (ADR-0044). Очередь — дальние направления: L2 ансамбль ≤0.7, L3 5m-тайминг, L4 forward-фон
   (нет данных — стоп), options IV.
4. Fallback MLP не запускался (не достиг пре-рег-условия «primary убит на G-B1.1»); второй выстрел не требуется.

## 4. Ограничения и замечания

1. Супервизия на Y_book (изолированный per-(slot,name) длинный исход) — это НЕ портфельная книга судьи (нет топ-k
   отбора, концентрации, риск-капов); батарея поверх добавляет всю портфельную механику. Обучение честно
   оптимизировало selection на правильное целевое, но батарейная конвертация осталась бутылочным горлышком.
2. GPU-детерминированность XGB подтверждена повторными прогонами (max|dS|=0.0, байт-идентичные payload);
   «кампания по детерминизму NN» (кросс-сессионный дрейф, B6-замечание) остаётся в хвостах для MLP — здесь не затронуто.
3. `test` не читался/не сжигался; frozen (s0/judge v4/v5/battery/df-c1/P2-скоры/Y_book-геометрия/гейты) не менялся;
   post-hoc изменений порогов нет (пре-рег зафиксирован до прогона).
4. Структурный кавеат B0 остаётся в силе: даже оракул G=Y_book даёт val 2.08 < inner-val 3.0; это зафиксировано
   пре-регом и не меняет FAIL (mean книги 0.14 ≪ 3.0 в любом режиме).

## 5. Воспроизведение

```powershell
# канон (GPU, ~3-4 мин; kill-гейт + батарея; payload 3237ce1f…)
.\scripts\run.ps1 scripts\diag\surge_b1_book_train_20261228.py --out reports\surge-b1-book-train-20261228
# RERUN byte-for-byte (exit 0 = canon==RERUN: S-маска, max|dS|≤1e-3, payload, battery-payload)
.\scripts\run.ps1 scripts\diag\surge_b1_book_train_20261228.py --out reports\surge-b1-book-train-20261228-rerun `
    --compare reports\surge-b1-book-train-20261228
# артефакты: reports\surge-b1-book-train-20261228.(json|payload.json|md|S.npz); n_test_read=0
```
