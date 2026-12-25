# SURGE P2 — модели v3 (GBDT+MLP+стек) на df-c1 (T-20261224-84, AMEND-4)

- **Ready:** `true` — df-c1-20261225 · **models_api:** `surge_model`
- **payload_sha256:** `e2b45f37f292de7475c8707d2b67bb5be28efc94812a2aeb0f9e91d3a96e5254`
- **generated_utc:** 2026-12-25T15:18:44.610463+00:00 · **elapsed_s:** 626.8

## Параметры (пре-рег, заморожены)

| параметр | значение |
|---|---|
| bootstrap_B | 1000 |
| bootstrap_seed | 20261225 |
| device | "gpu" |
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
| base_cal70 | 70 | base, cal |

## Вложенный отбор hp + стек-веса (один раз, train-часть fold 1)

- inner: `{"boundary_day": 159, "n_days_tr": 159, "n_days_val": 40, "n_tr": 45972, "n_val": 10669, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "seed": 20261225, "coverage": "train-часть внешнего fold 1 (строго до его границы)"}`
- hp_gbdt: `{"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 200, "n_estimators": 200}`
- hp_mlp: `{"n_epochs": 4, "lr": 0.0003, "dropout": 0.0}`
- stack_w: `[0.5308865385343688, 0.469113461464631]` (info: `{"loss": "mse", "solver": "projected_gradient", "n_iter": 15, "w": [0.5308865385343688, 0.469113461464631], "best_loss": 1.6020621555176138, "n_common": 10669, "n_eval": 10669}`)

## IC конфигов (покрытие фолдов ≥ 2; ic_full — 1..7)

| конфиг | IC | IC_full | n_finite_S | вердикт |
|---|---:|---:|---:|---|
| gbdt70 | 0.1368 | 0.1375 | 1117419 | component |
| mlp70 | 0.1147 | 0.1156 | 1117419 | component |
| gbdt62 | 0.124 | 0.1221 | 1117419 | component |
| m0b70 | 0.2331 | 0.2235 | 1117419 | control |
| stack70 | 0.1347 | — | 1031725 | G1 |
| n1 | 0.1354 | 0.1353 | 1117419 | reference |

## Ворота (primary = stack70)

- IC(stack70) = **0.1347** (G1 ≥ 0.117 → **True**)
- stack70 vs n1: ΔIC = **-0.0008** CI [-0.0129, 0.0122] (B=1000) · IC ≥ 0.135 → **False** · CI ∌ 0 → **False**
- **G1: True · G2: False**

## Отчётные ΔIC (не ворота)

| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |
|---|---:|---|---|---|
| gbdt62 -> stack70 | **0.0102** | [-0.0004, 0.0216] | False | 2..7 |
| gbdt70 -> stack70 | **-0.0023** | [-0.01, 0.0073] | False | 2..7 |
| mlp70 -> stack70 | **0.02** | [0.0127, 0.0268] | True | 2..7 |
| n1 -> m0b70 | **0.0833** | [0.0518, 0.111] | True | 1..7 |

## Сверка метода с каноном P0 (λ→IC таблица)

| λ | ожид. | измер. | pass |
|---|---:|---:|---|
| 0.05 | 0.0983 | 0.0983 | True |
| 0.075 | 0.1171 | 0.1171 | True |
| 0.1 | 0.1353 | 0.1353 | True |
| 0.15 | 0.1707 | 0.1707 | True |
| 0.2 | 0.204 | 0.204 | True |
- overall: **PASS**

- **Run.json:** {"run_id": "surge-p2-20261225-real-a", "wave": "P2", "trial": "T-20261224-84", "dataset": "df-c1-20261225", "ready": true, "synthetic": false, "device": "gpu", "models_api": "surge_model", "engine": "auto", "n1_reference": "frozen-h2", "seeds": {"nested": 20261225, "gbdt": [0, 1, 2, 3, 4], "mlp": [7, 11, 15, 19, 23], "m0b": [7, 11, 15, 19, 23], "bootstrap": 20261225}, "git_sha": "fa485da78af62d42c0f5e5fb302a94d9bec6e555", "impute": "fold-train median; GBDT standardize=False, MLP/M0b standardize=True (z-score) — раздельные пути моделей", "nested": {"seed": 20261225, "tr_frac": 0.8, "purge_own": 8, "embargo_own": 24, "coverage": "train-часть внешнего fold 1", "stack_folds": "2..7"}, "fit_time_s": {"gbdt70": 119.4, "mlp70": 59.9, "gbdt62": 117.2, "m0b70": 279.6}}
- **GPU:** {"device": "NVIDIA GeForce RTX 5060 Ti", "total_mem_gb": 15.9, "vram_used_mb": 1853, "util_pct": 6}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-real-a` (+ `--compare` <другое-stem> для RERUN; smoke на синтетике — `--stub-models`)
