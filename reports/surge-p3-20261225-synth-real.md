# SURGE P3 — sequence-модели xLSTM vs Mamba 120×8 + aggregate-абляция (T-20261224-85, AMEND-5)

- **Ready:** `false` — df-c1-synth-p3 · **models_api:** `surge_seq`
- **payload_sha256:** `7cbbfe95301dfe01e118c42d2e69c592c5fbcb700861bdb2ef78223d84b90ba2`
- **generated_utc:** 2026-12-25T18:49:04.866685+00:00 · **elapsed_s:** 467.0

## Параметры (пре-рег, заморожены)

| параметр | значение |
|---|---|
| C_seq | 8 |
| L_seq | 120 |
| agg_hp | {"lr": 0.0003, "n_epochs": 4, "dropout": 0.0} |
| bootstrap_B | 1000 |
| bootstrap_seed | 20261225 |
| device | "gpu" |
| embargo_own | 24 |
| g1_gate | 0.117 |
| g2_gate | 0.135 |
| lambda | 0.1 |
| min_fold | 2 |
| min_names | 20 |
| min_year_slots | 20 |
| n_folds | 8 |
| orc | "rank_pct_h8" |
| purge_own | 8 |
| ret24 | "ret_net_h24" |
| robust_folds | [2] |
| robust_n | 6 |
| robust_pass_n | 5 |
| seq_channels | ["ret_1h", "rv_1m", "vol_z", "vwap_dev", "range_pos", "ret_overnight", "amihud", "ew_mkt_ret_1h"] |
| years | [2019, 2020, 2021, 2022, 2023, 2024, 2025] |

## Каналы Seq (порядок фиксирован, group=base)

| канал | колонка |
|---|---|
| ret_1h | ret_1h |
| rv_1m | rv_1m |
| vol_z | vol_z |
| vwap_dev | vwap_dev |
| range_pos | range_pos |
| ret_overnight | ret_overnight |
| amihud | amihud |
| ew_mkt_ret_1h | ew_mkt_ret_1h |

## Sequence-построение (AMEND-5, lookahead-страж)

- **builder:** SequenceBuilder (per-fold, векторный gather чанками)
- L=120, C=8, полный тензор 0.13 ГБ; сборка per-fold подматрицами (пик ~ фолд, не весь тензор).
- **Каузальность:** контекст = бары строго раньше текущего того же имени (day/hour <); тест-сегмент (day > VAL_END) не читался (assert в load + SequenceBuilder).
- **cache_dir:** off

## Вложенный отбор hp + победитель (xLSTM vs Mamba; train-часть fold 1)

- inner: `{"boundary_day": 37, "n_days_tr": 37, "n_days_val": 9, "n_tr": 3360, "n_val": 288, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "seed": 20261225, "coverage": "train-часть внешнего fold 1 (строго до его границы)"}`
- hp_xlstm: `{"d": 16, "lr": 0.0003, "epochs": 4}` (inner IC 0.0715)
- hp_mamba: `{"d": 16, "lr": 0.001, "epochs": 4}` (inner IC 0.0504)
- **winner:** `xlstm` (primary; по best inner IC — pre-рег AMEND-5, пост-hoc выбор после чисел запрещён)

## IC конфигов (покрытие фолдов ≥ 2; ic_full — 1..7)

| конфиг | IC | IC_full | n_finite_S | вердикт |
|---|---:|---:|---:|---|
| xlstm | 0.1157 | 0.1102 | 28224 | component |
| mamba | 0.155 | 0.1442 | 28224 | component |
| seq | 0.1157 | 0.1102 | 28224 | FAIL |
| agg | 0.1072 | 0.1069 | 28224 | component |
| n1 | 0.1017 | 0.1009 | 28224 | reference |

## Ворота (primary = S_seq)

- IC(S_seq) = **0.1157** (G1 ≥ 0.117 → **False**)
- S_seq vs n1: ΔIC = **0.014** CI [-0.0033, 0.0307] (B=1000) · IC ≥ 0.135 → **False** · CI ∌ 0 → **False**
- **G1: False · G2: False**
- **Устойчивость G2** (доп.):
  - сетка 6 конфигов: IC ≥ 0.135 в **0/6** (треб. ≥ 5) → **False**
      · base: 0.1222 (pass=False)
      · seed_1: 0.1269 (pass=False)
      · seed_2: 0.1024 (pass=False)
      · seed_3: 0.0979 (pass=False)
      · epochs_up: 0.1168 (pass=False)
      · lr_mult: 0.0885 (pass=False)
  - годовой raw IC (покрытие ≥ 2; blend НЕ применяется):
      · 2019: IC n/a, n_slots 0
      · 2020: IC n/a, n_slots 0
      · 2021: IC n/a, n_slots 0
      · 2022: IC n/a, n_slots 0
      · 2023: IC n/a, n_slots 0
      · 2024: IC 0.003, n_slots 932
      · 2025: IC -0.0303, n_slots 76
  - present_years: [2024, 2025]; not_covered: [2019, 2020, 2021, 2022, 2023]; sparse: []; all_present_positive: False → **False**
  - **Ограничение (зафиксировано):** покрытие S_seq = фолды 2..7; год 2019 лежит целиком в фолдах 0–1 (warm-up + резерв вложенного отбора), поэтому для primary структуно недоступен — оценка по присутствующим годам.

## Отчётные ΔIC (не ворота)

| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |
|---|---:|---|---|---|
| seq - agg (seq_vs_agg) | **0.0085** | [-0.008, 0.0274] | False | 2..7 |
| xlstm - mamba (xlstm_vs_mamba) | **-0.0393** | [-0.0595, -0.0227] | True | 2..7 |

- **Run.json:** {"run_id": "surge-p3-20261225-synth-real", "wave": "P3", "trial": "T-20261224-85", "dataset": "df-c1-synth-p3", "ready": false, "synthetic": true, "device": "gpu", "models_api": "surge_seq", "n1_reference": "synthetic", "seeds": {"nested": 20261225, "mlp": [7, 11, 15, 19, 23], "bootstrap": 20261225}, "git_sha": "10b307302295087181c0158637f8d1e81e8e243b", "nested": {"seed": 20261225, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "coverage": "train-часть внешнего fold 1; winner по inner IC", "fold_coverage": "2..7"}, "fit_time_s": {"xlstm": 222.3, "mamba": 107.8, "agg": 4.5}}
- **GPU:** {"device": "NVIDIA GeForce RTX 5060 Ti", "total_mem_gb": 15.9, "vram_used_mb": 2810, "util_pct": 47}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p3_20261225.py --out reports/surge-p3-20261225-synth-real` (+ `--compare` <другое-stem> для RERUN; smoke на синтетике — `--stub-models`)
