# VER-20261225-002 — SURGE P2: модели v3 на наборе base+cal=70 (T-20261224-84, AMEND-4)

- **Артефакт:** (1) модуль `src/nn_robot/models/surge_model.py` (tuned GBDT L2-rank + MLP rank +
  constrained simplex-стек; контракт AMEND-4); (2) канон-раннер `scripts/diag/surge_p2_20261225.py` +
  тесты `tests/test_surge_model.py` (8) / `tests/test_surge_p2.py` (9); (3) измеренные числа
  `reports/surge-p2-20261225-real-a{,-b}.{json,md,payload.json,run.json}` (канон + RERUN).
- **Git SHA:** рабочий HEAD перед закрытием — `fa485da` (раннер+тесты+smoke; модели v3 параллельного
  агента интегрированы); канон-прогон выполнен на `fa485da` (run.json git_sha).
- **Автор (не проверяет):** имплементеры P2 (субагенты: модели v3 / харнесс); вердикты выносили НЕ авторы.
- **Оркестратор:** оркестратор сессии (постановка, GPU-прогон канон==RERUN, VER-slot, интеграция, приёмка).
- **Критерии приёмки:** пре-рег T-20261224-84 + AMEND-4 (`docs/experiments/TRIALS.md` §4040–4098): G1 =
  IC(stack70) ≥ 0.117; G2 = IC(stack70) ≥ 0.135 И парный bootstrap stack70 vs n1 (B=1000, seed 20261225,
  фолды 2..7) CI ∌ 0 с ΔIC > 0; n1 = frozen `.tmp/hh_h2_n1_S_oof.npy` (0.1353); метрика
  `rank_ic(z(S)+0.10·z(orc), ret24)`; канон == RERUN ×2 (D2 fail-fast); λ→IC канона P0 5/5.
- **Пакет контекста:** AMEND-4 (TRIALS.md §4040–4098), `src/nn_robot/models/surge_model.py`,
  `scripts/diag/surge_p2_20261225.py`, `reports/surge-p2-20261225-real-a.{json,md,payload.json}`,
  `tests/test_surge_model.py`, `tests/test_surge_p2.py`.

## Волна 1 — воспроизведение и корректность (VER-пара оркестратора, слепая)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение чисел с нуля против AMEND-4 | **REPRODUCED** (max\|Δ\|=0.0000) | [a1-verdict.md](a1-verdict.md); пересчёт IC/fold_ics/ворота/дельты по S-матрицам канона; GPU-перезапуск вложенного блока fold-1 байт-в-байт (hp, все 16 inner_ic, w=[0.530887,0.469113], best_loss); S-стек реконструирован byte-equal; payload SHA пересчитан == `e2b45f37…`; PIT: 0 финитных fold-1 в стеке |
| A2 | Ревью кода/логики против AMEND-4 (вложенный отбор, стек, гейты, PIT/no-lookahead) | **PASS** (без блокирующих) | [a2-verdict.md](a2-verdict.md); чек-лист 1–8: контракт, честный вложенный отбор, метрика/сплит, гейты, D2-детерминизм, no-lookahead, 17 тестов, честность |

## Результат волны (канон == RERUN ×2, отчёты)

| конфиг | IC | роль |
|---|---:|---|
| **stack70** | **0.1347** | **primary (G1/G2)** |
| gbdt70 | 0.1368 | компонента (post-hoc, не ворота) |
| mlp70 | 0.1147 | компонента |
| gbdt62 | 0.1240 | абляция cal внутри v3 |
| m0b70 (контроль) | 0.2331 | control rank-CE |
| n1 (frozen ref) | 0.1354 | reference |

- **G1:** IC(stack70) = **0.1347 ≥ 0.117 → PASS**.
- **G2:** IC(stack70) = **0.1347 < 0.135** и vs n1 ΔIC = **−0.0008**, CI [−0.0129, +0.0122] **∋ 0**
  (prop_pos 0.436, n_folds_used 6) → **FAIL** (статистически эквивалентен n1; ниже порога 0.135).
- **Канон == RERUN:** payload `e2b45f37…` **байт-идентичен** (SHA256 payload-файлов и S.npz канона/RERUN
  совпали; max|ΔIC|=0.0000; первый RERUN-1 без `--verify-canon-table` дал D2 exit=2 — асимметрия флагов, НЕ
  недетерминизм); λ→IC канона P0 **5/5 PASS**.
- **Вложенный отбор (fold 1, train-часть):** hp_gbdt {max_depth 6, lr 0.03, min_child_weight 200,
  n_estimators 200} (inner best_ic 0.0810, n_candidates 8, 80/20 chrono slots, purge/embargo 8/24,
  n_tr 45 972 / n_val 10 669); hp_mlp {n_epochs 4, lr 3e-4, dropout 0.0} (inner best_ic 0.0183);
  **stack w = [0.531, 0.469]** (projective gradient, MSE z).
- **ΔIC отчётные (не ворота):** stack70 vs gbdt62 +0.0102 [−0.0004,+0.0216]; vs gbdt70 −0.0023
  [−0.01,+0.0073]; vs mlp70 +0.0200 [+0.0127,+0.0268]; m0b70 vs n1 +0.0833 [+0.0518,+0.111].

## Итог

- Все проверки волны: **PASS 2/2** (reduced 2/2 по решению владельца 2026-12-06 для research/FAIL-артефактов;
  полный 3×2 — только при кандидате).
- Блокирующие замечания: **нет**.
- Кавеаты/харденинг для P3 (не блокируют): A2 рекомендует выставить `CUBLAS_WORKSPACE_CONFIG=:4096:8` в
  `scripts/run.ps1` (в доке есть, в коде не выставлен; детерминизм и так доказан байт-идентичным RERUN);
  MDL-карточка модели v3.
- Решение оркестратора: **P2 ЗАКРЫТА (FAIL G2, честно)**; модели/числа приняты; P3 — безусловно
  (T-20261224-85, xLSTM/Mamba). Подпись/дата: оркестратор, 2026-12-25.
