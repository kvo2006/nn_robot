# SURGE P2 — модели v3 (GBDT+MLP+стек) на df-c1 (T-20261224-84, AMEND-4)

- **Ready:** `false` — df-c1-synth-p2 · **models_api:** `stub`
- **payload_sha256:** `71d76c83137614c2d8a3e14e4ab9be19fe049f07a4a46c8abbb2b710cde76240`
- **generated_utc:** 2026-12-25T14:48:42.797339+00:00 · **elapsed_s:** 47.9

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
- hp_gbdt: `{"max_depth": 4, "lr": 0.03, "min_child_weight": 50}`
- hp_mlp: `{"lr": 0.001, "epochs": 4, "dropout": 0.0}`
- stack_w: `[0.43, 0.5700000000000001]` (info: `{"method": "stub-simplex-grid", "loss": 1.634317, "n_finite": 288, "a_star": 0.43, "max_iter": 3000, "stub": true}`)

## IC конфигов (покрытие фолдов ≥ 2; ic_full — 1..7)

| конфиг | IC | IC_full | n_finite_S | вердикт |
|---|---:|---:|---:|---|
| gbdt70 | 0.2714 | 0.2654 | 28224 | component |
| mlp70 | 0.2937 | 0.2932 | 28224 | component |
| gbdt62 | 0.2722 | 0.2664 | 28224 | component |
| m0b70 | 0.2966 | 0.2957 | 28224 | control |
| stack70 | 0.2894 | — | 24192 | PASS |
| n1 | 0.1728 | 0.1726 | 28224 | reference |

## Ворота (primary = stack70)

- IC(stack70) = **0.2894** (G1 ≥ 0.117 → **True**)
- stack70 vs n1: ΔIC = **0.1165** CI [0.102, 0.1285] (B=1000) · IC ≥ 0.135 → **True** · CI ∌ 0 → **True**
- **G1: True · G2: True**

## Отчётные ΔIC (не ворота)

| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |
|---|---:|---|---|---|
| gbdt62 -> stack70 | **0.0172** | [0.0101, 0.0265] | True | 2..7 |
| gbdt70 -> stack70 | **0.0179** | [0.0106, 0.0278] | True | 2..7 |
| mlp70 -> stack70 | **-0.0043** | [-0.0111, 0.0014] | False | 2..7 |
| n1 -> m0b70 | **0.1231** | [0.1145, 0.1312] | True | 1..7 |

- **Run.json:** {"run_id": "surge-p2-20261225-smoke-c", "wave": "P2", "trial": "T-20261224-84", "dataset": "df-c1-synth-p2", "ready": false, "synthetic": true, "device": "cpu", "models_api": "stub", "engine": "auto", "n1_reference": "synthetic", "seeds": {"nested": 20261225, "gbdt": [0, 1, 2, 3, 4], "mlp": [7, 11, 15, 19, 23], "m0b": [7, 11, 15, 19, 23], "bootstrap": 20261225}, "git_sha": "09ad6db6a8ba3aaa8f8794fa2aa450f5ef014fe4", "impute": "fold-train median; GBDT standardize=False, MLP/M0b standardize=True (z-score) — раздельные пути моделей", "nested": {"seed": 20261225, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "coverage": "train-часть внешнего fold 1", "stack_folds": "2..7"}, "fit_time_s": {"gbdt70": 0.5, "mlp70": 0.5, "gbdt62": 0.5, "m0b70": 45.5}}
- **GPU:** {"device": "NVIDIA GeForce RTX 5060 Ti", "total_mem_gb": 15.9, "vram_used_mb": 1536, "util_pct": 6}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-smoke-c` (+ `--compare` <другое-stem> для RERUN; smoke на синтетике — `--stub-models`)
