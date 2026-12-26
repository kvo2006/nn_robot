# SURGE P3 — sequence-модели xLSTM vs Mamba 120×8 + aggregate-абляция (T-20261224-85, AMEND-5)

- **Ready:** `true` — df-c1-20261225 · **models_api:** `surge_seq`
- **payload_sha256:** `de3f8cd175fe6dc53354addc5e7dbd0165cd53ff9377068a6753f67ce679cb07`
- **generated_utc:** 2026-12-25T23:37:26.759620+00:00 · **elapsed_s:** 15117.8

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
- L=120, C=8, полный тензор 4.28 ГБ; сборка per-fold подматрицами (пик ~ фолд, не весь тензор).
- **Каузальность:** контекст = бары строго раньше текущего того же имени (day/hour <); тест-сегмент (day > VAL_END) не читался (assert в load + SequenceBuilder).
- **cache_dir:** off

## Вложенный отбор hp + победитель (xLSTM vs Mamba; train-часть fold 1)

- inner: `{"boundary_day": 159, "n_days_tr": 159, "n_days_val": 40, "n_tr": 45972, "n_val": 10669, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "seed": 20261225, "coverage": "train-часть внешнего fold 1 (строго до его границы)"}`
- hp_xlstm: `{"d": 32, "lr": 0.0003, "epochs": 4}` (inner IC 0.0102)
- hp_mamba: `{"d": 32, "lr": 0.001, "epochs": 4}` (inner IC 0.0275)
- **winner:** `mamba` (primary; по best inner IC — pre-рег AMEND-5, пост-hoc выбор после чисел запрещён)

## IC конфигов (покрытие фолдов ≥ 2; ic_full — 1..7)

| конфиг | IC | IC_full | n_finite_S | вердикт |
|---|---:|---:|---:|---|
| xlstm | 0.1756 | 0.1825 | 1117419 | component |
| mamba | 0.5158 | 0.5149 | 1117419 | component |
| seq | 0.5158 | 0.5149 | 1117419 | PASS |
| agg | 0.2483 | 0.2491 | 1117419 | component |
| n1 | 0.1354 | 0.1353 | 1117419 | reference |

## Ворота (primary = S_seq)

- IC(S_seq) = **0.5158** (G1 ≥ 0.117 → **True**)
- S_seq vs n1: ΔIC = **0.3804** CI [0.3657, 0.3947] (B=1000) · IC ≥ 0.135 → **True** · CI ∌ 0 → **True**
- **G1: True · G2: True**
- **Устойчивость G2** (доп.):
  - сетка 6 конфигов: IC ≥ 0.135 в **6/6** (треб. ≥ 5) → **True**
      · base: 0.5296 (pass=True)
      · seed_1: 0.5286 (pass=True)
      · seed_2: 0.5003 (pass=True)
      · seed_3: 0.5277 (pass=True)
      · epochs_up: 0.5272 (pass=True)
      · lr_mult: 0.5262 (pass=True)
  - годовой raw IC (покрытие ≥ 2; blend НЕ применяется):
      · 2019: IC n/a, n_slots 0
      · 2020: IC 0.0046, n_slots 1446
      · 2021: IC 0.0106, n_slots 3603
      · 2022: IC 0.0045, n_slots 2748
      · 2023: IC -0.0246, n_slots 3508
      · 2024: IC 0.0129, n_slots 3552
      · 2025: IC -0.0021, n_slots 1364
  - present_years: [2020, 2021, 2022, 2023, 2024, 2025]; not_covered: [2019]; sparse: []; all_present_positive: False → **False**
  - **Ограничение (зафиксировано):** покрытие S_seq = фолды 2..7; год 2019 лежит целиком в фолдах 0–1 (warm-up + резерв вложенного отбора), поэтому для primary структуно недоступен — оценка по присутствующим годам.

## Отчётные ΔIC (не ворота)

| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |
|---|---:|---|---|---|
| seq - agg (seq_vs_agg) | **0.2671** | [0.2533, 0.2857] | True | 2..7 |
| xlstm - mamba (xlstm_vs_mamba) | **-0.3427** | [-0.4081, -0.2783] | True | 2..7 |

## Сверка метода с каноном P0 (λ→IC таблица)

| λ | ожид. | измер. | pass |
|---|---:|---:|---|
| 0.05 | 0.0983 | 0.0983 | True |
| 0.075 | 0.1171 | 0.1171 | True |
| 0.1 | 0.1353 | 0.1353 | True |
| 0.15 | 0.1707 | 0.1707 | True |
| 0.2 | 0.204 | 0.204 | True |
- overall: **PASS**

- **Run.json:** {"run_id": "surge-p3-20261225-real-a", "wave": "P3", "trial": "T-20261224-85", "dataset": "df-c1-20261225", "ready": true, "synthetic": false, "device": "gpu", "models_api": "surge_seq", "n1_reference": "frozen-h2", "seeds": {"nested": 20261225, "mlp": [7, 11, 15, 19, 23], "bootstrap": 20261225}, "git_sha": "10b307302295087181c0158637f8d1e81e8e243b", "nested": {"seed": 20261225, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "coverage": "train-часть внешнего fold 1; winner по inner IC", "fold_coverage": "2..7"}, "fit_time_s": {"xlstm": 7767.0, "mamba": 5861.3, "agg": 141.3}}
- **GPU:** {"device": "NVIDIA GeForce RTX 5060 Ti", "total_mem_gb": 15.9, "vram_used_mb": 15821, "util_pct": 8}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p3_20261225.py --out reports/surge-p3-20261225-real-a` (+ `--compare` <другое-stem> для RERUN; smoke на синтетике — `--stub-models`)
