# VER-20261225-002-P2-v3 — волна A1 (слепой репликатор)

**Артефакт:** SURGE-1H P2 (T-20261224-84, AMEND-4) — модели v3 на 70 фичах df-c1
(`scripts/diag/surge_p2_20261225.py`, `src/nn_robot/models/surge_model.py`),
канон `reports/surge-p2-20261225-real-a.{json,payload.json,S.npz}`.
**Вердикт: REPRODUCED** (доказательства ниже; «выглядит хорошо» не использовалось — всё пересчитано).

## Что и как пересчитано (собственный код, не импорт метрик харнесса)

Скрипты: `logs/verification/VER-20261225-002-P2-v3/a1/a1_recompute_s.py`,
`a1_supplementary.py`, `a1_nested_rerun.py` (+ `.out.txt`). Метрики
`z-blend / per-slot rank-IC / fold-IC / парный bootstrap (B=1000, seed=20261225)`
реализованы заново; данные df-c1 читаются напрямую (memmap), фолды — только
детерминированная data-plumbing `hg_d3_cv.cv_folds`.

**1. IC по S-матрицам канона (coverage 2..7 = «ic», 1..7 = «ic_full»), max|Δ|=0.0000:**
stack70 **0.1347**, gbdt70 0.1368 (full 0.1375), mlp70 0.1147 (0.1156),
gbdt62 0.1240 (0.1221), m0b70 0.2331 (0.2235), n1 0.1354 (full **0.1353**).
**2. fold_ics послойно (6 конфигов × фолды≥2) — все совпали до 4-го знака.**
**3. Ворота:** G1 PASS (0.1347 ≥ 0.117); G2 FAIL — ΔIC(stack−n1)=**−0.0008**,
CI [−0.0129, +0.0122] ∋ 0, prop_pos 0.436, n_folds_used 6 (совпало).
**4. Дельты:** vs gbdt62 +0.0102 [−0.0004,+0.0216]; vs gbdt70 −0.0023 [−0.01,+0.0073];
vs mlp70 +0.0200 [+0.0127,+0.0268]; m0b70−n1 +0.0833 [+0.0518,+0.111]. Совпали.
**5. Реконструкция S_stack70 из gbdt70+mlp70+w** (`z`, маска fold≥2):
`byte_equal=True`, max|Δ|=0.0, n_finite 1031725.
**6. n1:** `S.npz['n1']` == frozen `.tmp/hh_h2_n1_S_oof.npy` (байты);
IC(n1)=0.1353@λ0.10 воспроизведён; λ→IC на df-h1 — **5/5** (0.0983/0.1171/0.1353/0.1707/0.204).
**7. payload_sha256** пересчитан из payload.json == `e2b45f37…` (байт-равенство a==b).
**8. GPU-перезапуск вложенного блока (fold-1 train, реальные данные):** hp_gbdt
{max_depth 6, lr 0.03, min_child_weight 200, n_estimators 200} best_ic 0.081; hp_mlp
{n_epochs 4, lr 3e-4, dropout 0.0} best_ic 0.0183; **все 16 inner_ic дословно**;
**w=[0.530887,0.469113]** (|Δw0|=0.0), best_loss 1.60206, n_common 10669, n_iter 15. Совпало точно.

## PIT / no-lookahead
Вложенный отбор — только `folds[1].train_mask`: max_day(inner train)=2019-08-20 <
min_day(fold-1 eval)=2019-10-18. inner val 80/20 (boundary 159, n_val 10669 == n_common).
Стек-веса применены только к внешним фолдам 2..7: в S_stack70 финитных ячеек fold-1 = **0**
(у компонент 85694); n_finite stack 1031725 == Σ eval фолдов 2..7. `test` не читается (hard-cut, n_test=0).

## Рерун и данные
S real-a vs real-b — byte-equal (max|Δ|=0.0, все 6 массивов); payload sha a==b;
`--compare` real-b `rerun.fail_fast=False`. input_sha отчёта == SHA файлов df-c1 (6/6);
manifest payload `c9d657d1…`.

## Кавеаты
1. OOF-предсказания 7 фолдов берутся из канона `.S.npz` (полный повторный прогон не гонял —
~10 мин; canon==RERUN byte-equal это уже закрывает; вложенный блок, где фитинг определяет числа,
перезапущен на GPU и совпал точно). 2. Шаг 5 без маски давал n_finite 1117419 vs 1031725 —
ожидаемая разница = fold-1 (85694), с маской byte-equal. 3. `Mean of empty slice` в fold-1 стека
(все NaN) — не влияет (fold-1 не используется).
