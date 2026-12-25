# SURGE P2 — модели v3 (GBDT+MLP+стек) на df-c1 (T-20261224-84, AMEND-4)

- **Ready:** `false` — df-c1-synth-p2 · **models_api:** `surge_model`
- **payload_sha256:** `b9d08af5f3794f161f74fb3c762bd1dbd3eddf1dba48865026ababfa8abacda8`
- **generated_utc:** 2026-12-25T14:56:05.643377+00:00 · **elapsed_s:** 83.4

## Параметры (пре-рег, заморожены)

| параметр | значение |
|---|---|
| bootstrap_B | 1000 |
| bootstrap_seed | 20261225 |
| device | "cpu" |
| embargo_own | 24 |
| engine | "auto" |
| g1_gate | 0.117 |
| g2_gate | 0.135 |
| lambda | 0.1 |
| m0b_epochs | 8 |
| min_names | 20 |
| n_est_cap | null |
| n_folds | 8 |
| orc | "rank_pct_h8" |
| purge_own | 8 |
| ret24 | "ret_net_h24" |
| stack_max_iter | 3000 |
| stack_min_fold | 2 |

## Рабочие конфиги (из group.json; micro/cross исключены)

| конфиг | колонок | группы |
|---|---|---|
| base62 | 62 | base |
| base_cal70 | 64 | base, cal |

## Вложенный отбор hp + стек-веса (один раз, train-часть fold 1)

- inner: `{"boundary_day": 37, "n_days_tr": 37, "n_days_val": 9, "n_tr": 3360, "n_val": 288, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "seed": 20261225, "coverage": "train-часть внешнего fold 1 (строго до его границы)"}`
- hp_gbdt: `{"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 200, "n_estimators": 200}`
- hp_mlp: `{"n_epochs": 8, "lr": 0.001, "dropout": 0.1}`
- stack_w: `[0.4743460092603071, 0.5256539907386928]` (info: `{"loss": "mse", "solver": "projected_gradient", "n_iter": 31, "w": [0.4743460092603071, 0.5256539907386928], "best_loss": 1.5750989077227602, "n_common": 288, "n_eval": 288}`)

## IC конфигов (покрытие фолдов ≥ 2; ic_full — 1..7)

| конфиг | IC | IC_full | n_finite_S | вердикт |
|---|---:|---:|---:|---|
| gbdt70 | 0.2953 | 0.2986 | 28224 | component |
| mlp70 | 0.2952 | 0.2996 | 28224 | component |
| gbdt62 | 0.2935 | 0.296 | 28224 | component |
| m0b70 | 0.2966 | 0.2957 | 28224 | control |
| stack70 | 0.3067 | — | 24192 | PASS |
| n1 | 0.1713 | 0.165 | 28224 | reference |

## Ворота (primary = stack70)

- IC(stack70) = **0.3067** (G1 ≥ 0.117 → **True**)
- stack70 vs n1: ΔIC = **0.1354** CI [0.1124, 0.162] (B=1000) · IC ≥ 0.135 → **True** · CI ∌ 0 → **True**
- **G1: True · G2: True**

## Отчётные ΔIC (не ворота)

| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |
|---|---:|---|---|---|
| gbdt62 -> stack70 | **0.0133** | [0.0094, 0.0169] | True | 2..7 |
| gbdt70 -> stack70 | **0.0114** | [0.0075, 0.0154] | True | 2..7 |
| mlp70 -> stack70 | **0.0115** | [0.0025, 0.0214] | True | 2..7 |
| n1 -> m0b70 | **0.1308** | [0.1145, 0.1476] | True | 1..7 |

- **Run.json:** {"run_id": "surge-p2-20261225-smoke-realmodels-b", "wave": "P2", "trial": "T-20261224-84", "dataset": "df-c1-synth-p2", "ready": false, "synthetic": true, "device": "cpu", "models_api": "surge_model", "engine": "auto", "n1_reference": "synthetic", "seeds": {"nested": 20261225, "gbdt": [0, 1, 2, 3, 4], "mlp": [7, 11, 15, 19, 23], "m0b": [7, 11, 15, 19, 23], "bootstrap": 20261225}, "git_sha": "09ad6db6a8ba3aaa8f8794fa2aa450f5ef014fe4", "impute": "fold-train median; GBDT standardize=False, MLP/M0b standardize=True (z-score) — раздельные пути моделей", "nested": {"seed": 20261225, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "coverage": "train-часть внешнего fold 1", "stack_folds": "2..7"}, "fit_time_s": {"gbdt70": 12.8, "mlp70": 9.2, "gbdt62": 12.4, "m0b70": 44.4}}
- **GPU:** {"device": "NVIDIA GeForce RTX 5060 Ti", "total_mem_gb": 15.9, "vram_used_mb": 1524, "util_pct": 8}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-smoke-realmodels-b` (+ `--compare` <другое-stem> для RERUN; smoke на синтетике — `--stub-models`)
