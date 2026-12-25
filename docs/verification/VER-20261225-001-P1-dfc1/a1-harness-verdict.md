# P1-A1 — независимое воспроизведение абляций df-c1 (SURGE-1H, AMEND-3, T-20261224-83)

**Агент:** A1 (субагент; воспроизведение с нуля, своя реализация).
**Дата:** 2026-12-25 · **Ветка:** wip/lp-net (git d108ec4) · **venv:** .venv 3.14.7.
**GPU:** RTX 5060 Ti 16 ГБ (nvidia-smi), torch 2.14.0+cu132, XGBoost 3.4.1 (CUDA; LightGBM без GPU-learner → движок `xgboost` rank:pairwise, как `best_gpu_rank_engine`).
**Слепой протокол:** собственный расчёт написан и выполнен ДО чтения `reports/surge-p1-20261225-real*` и `reports/surge-p1-ablation-20261225.md`; сравнение — после завершения расчёта.

## 1. Контракт-проверка артефакта (SHA256, независимо)

| файл | SHA256 (диск) == манифест |
|---|---|
| features.raw | `ec390902…23ae` ✅ |
| targets.raw | `e3d5f00a…41eb1` ✅ |
| index.parquet | `ede53c8b…7923d8f` ✅ |
| group.json | `087c5a62…93f8a167` ✅ |
| feature_names.json | `5881e50a…02023b` ✅ |
| target_names.json | `c259208b…b724b0` ✅ |

## 2. Сверка метода с каноном P0 (λ→IC, df-h1 + H2-n1 S) — **PASS**

| λ | ожид. | измерено | |
|---|---:|---:|---|
| 0.05 | 0.0983 | 0.0983 | PASS |
| 0.075 | 0.1171 | 0.1171 | PASS |
| 0.10 | 0.1353 | 0.1353 | PASS |
| 0.15 | 0.1707 | 0.1707 | PASS |
| 0.20 | 0.204 | 0.204 | PASS |

→ метрика `rank_ic(z(S)+λ·z(orc), ret24)` (per-slot ранг-процентиль Pearson, min_names=20, orc=rank_pct_h8, ret24=ret_net_h24) тождественна канону P0.

## 3. Мой расчёт (AMEND-3)

CV: `hg_d3_cv.cv_folds`, purge_own=8/embargo_own=24, n_folds=8; строки relabel `split→train` (OOF покрывает train+val ≤ VAL_END, как у канона); fold 0 warm-up исключён, обучаемые fold 1..7. Impute: fold-train median, standardize=False. Модель: GBDT L2-rank (LR 0.05, leaves 63, min_child 200, subsample 0.8, colsample 0.8, NE=400, grades 32, seed 0), y_rank=rank_pct_h8, S→`build_oof_score_matrix`. IC=`rank_ic(z(S)+0.10·z(orc), ret24)`. Парный bootstrap: resample 7 фолдов с возвратом, B=1000, seed 20261225, per-fold ΔIC, uniform mean, CI 2.5–97.5 %.

**IC по конфигам (мои числа):**

| конфиг | колонок | IC | ΔIC | CI 2.5–97.5 % | CI∌0 | вердикт |
|---|---:|---:|---:|---|---|---|
| base | 62 | **0.1134** | — | — | — | base |
| +micro | 82 | 0.1039 | **−0.0088** | [−0.0196, −0.0023] | True | **DROP** |
| +cross | 75 | 0.1060 | **−0.0077** | [−0.0118, −0.0032] | True | **DROP** |
| +cal | 70 | 0.1247 | **+0.0115** | [0.0067, 0.0166] | True | **PASS** |
| full | 103 | 0.1130 | +0.0006 | [−0.0055, 0.0087] | False | DROP |

- n_good_slots = 17 960 (по фолдам 1835/2706/2911/2137/2761/2744/2866); n_finite_S = 1 117 419 (== frozen n1, полное покрытие train+val).
- **selected = base + PASS-группы = [base, +cal]**; отброшены +micro, +cross.
- **Гейт G2 (мой расчёт): IC(full) = 0.1130 < 0.135 → FAIL.**

## 4. Дополнительный контроль (важен): base свежий vs замороженный

| путь | blended IC |
|---|---:|
| (а) свежий рефит GBDT на 62 фичах (мой расчёт, purged WFCV OOF) | **0.1134** |
| (б) замороженный `.tmp/hh_h2_n1_S_oof.npy` (H2-n1, OOF train+val) | **0.1353** |
| разница (свежий − замороженный) | **−0.0219** |

Оба через `rank_ic(z(S)+0.10·z(orc), ret24)` на одной сетке (n_finite_S идентично, 1 117 419). Разница — модельная (честная хронологическая purged-WFCV GBDT OOF ниже OOF H2-n1, обученного с более широким окном/другой архитектурой) и через ту же λ-арифметику сопоставима с G2.

## 5. Сверка с референсом (post-hoc, после завершения моего расчёта)

Источники: `reports/surge-p1-20261225-real.md`, `reports/surge-p1-ablation-20261225.md`.

| ячейка | мой | референс | |Δ| |
|---|---:|---:|---:|
| IC base | 0.1134 | 0.1134 | 0.0000 |
| IC +micro | 0.1039 | 0.1039 | 0.0000 |
| IC +cross | 0.1060 | 0.1060 | 0.0000 |
| IC +cal | 0.1247 | 0.1247 | 0.0000 |
| IC full | 0.1130 | 0.1130 | 0.0000 |
| ΔIC +micro | −0.0088 | −0.0088 | 0.0000 |
| ΔIC +cross | −0.0077 | −0.0077 | 0.0000 |
| ΔIC +cal | +0.0115 | +0.0115 | 0.0000 |
| ΔIC full | +0.0006 | +0.0006 | 0.0000 |
| CI +micro | [−0.0196, −0.0023] | [−0.0196, −0.0023] | 0.0000 |
| CI +cross | [−0.0118, −0.0032] | [−0.0118, −0.0032] | 0.0000 |
| CI +cal | [0.0067, 0.0166] | [0.0067, 0.0166] | 0.0000 |
| CI full | [−0.0055, 0.0087] | [−0.0055, 0.0087] | 0.0000 |
| canon-table | 5/5 PASS | 5/5 PASS | 0.0000 |

**max|Δ| = 0.0000** по всем ячейкам IC / ΔIC / CI / canon. Вердикты совпадают: +micro DROP, +cross DROP, +cal PASS, full DROP; G2 FAIL (0.1130 < 0.135). Полное совпадение (бит-в-бит по всем публикуемым числам).

## 6. Артефакты (.tmp/ver-p1-a1/, gitignored; docs/, git, data/processed НЕ трогались)

- `p1-a1-ablation-v2.json` — финальный отчёт (канон-метод; SHA-контракт, canon-table, IC/ΔIC/CI, gate, step6, reference_comparison).
- `S_fresh_v2.npz` — 5 OOF S-матриц свежего GBDT (base/+micro/+cross/+cal/full), полное покрытие train+val.
- `S_base.npy`…`S_full.npy` — v1 (train-only coverage, для справки: base 0.1094; v1 методология отличалась — не канон).
- `p1_a1_ablation_v2.py`, `p1_a1_ablation.py`, `diag_perfold.py`, `probe_env.py` — исходники.
- `p1-a1-ablation.json` — v1 отчёт.

## 7. Время/ресурсы

- Полный канон-прогон (v2): 35 GBDT-фитов + IC + bootstrap ≈ **258 с** (fit-time: base 47.6 · +micro 51.4 · +cross 50.1 · +cal 48.4 · full 55.6 — GPU xgboost, `device=cuda`; сравним с референсом 260.3 с).
- v1 (train-only) ≈ 209–214 с; итого с диагностикой ≈ 15 мин интерактивно. GPU задействован.

## 8. Команды воспроизведения

```
.\.venv\Scripts\python.exe .tmp\ver-p1-a1\p1_a1_ablation_v2.py
.\.venv\Scripts\python.exe .tmp\ver-p1-a1\diag_perfold.py   (диагностика)
```
