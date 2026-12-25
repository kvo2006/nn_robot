# SURGE P1 — абляции ΔIC групп df-c1 (T-20261224-83, AMEND-3)

- **Ready:** `true` — df-c1-20261225
- **payload_sha256:** `7ec3b8824fa527da3528d84c53dee9cd5a39e484acd9b9a5c005c6d50341866a`
- **generated_utc:** 2026-12-25T11:01:35.346982+00:00 · **elapsed_s:** 278.5

## Параметры (пре-рег, заморожены)

| параметр | значение |
|---|---|
| bootstrap_B | 1000 |
| bootstrap_seed | 20261225 |
| dIC_threshold | 0.01 |
| device | "gpu" |
| embargo_own | 24 |
| engine | "auto" |
| g2_gate | 0.135 |
| lambda | 0.1 |
| min_names | 20 |
| n_estimators | 400 |
| n_folds | 8 |
| orc | "rank_pct_h8" |
| purge_own | 8 |
| ret24 | "ret_net_h24" |

## Конфиги (колонки из group.json — единый источник истины)

| конфиг | колонок | состав |
|---|---|---|
| base | 62 | base |
| +micro | 82 | base, micro |
| +cross | 75 | base, cross |
| +cal | 70 | base, cal |
| full | 103 | base, cal, cross, micro |

## IC конфигов + парный bootstrap (B=1000, seed=20261225)

| конфиг | IC | ΔIC | CI 2.5–97.5 % | CI∌0 | вердикт |
|---|---:|---:|---|---|---|
| **base** | **0.1134** | — | — | — | base |
| +micro | 0.1039 | **-0.0088** | [-0.0196, -0.0023] | True | DROP |
| +cross | 0.106 | **-0.0077** | [-0.0118, -0.0032] | True | DROP |
| +cal | 0.1247 | **0.0115** | [0.0067, 0.0166] | True | PASS |
| full | 0.113 | **0.0006** | [-0.0055, 0.0087] | False | full |

- **selected = base + PASS-группы:** ['base', '+cal'] (группы ΔIC<0.01 отброшены)
- **Гейт G2 (full blended IC ≥ 0.135):** {'threshold': 0.135, 'full_ic': 0.113, 'pass': False}

## Сверка метода с каноном P0 (λ→IC таблица, df-h1 + H2-n1 S)

| λ | ожид. | измер. | pass |
|---|---:|---:|---|
| 0.05 | 0.0983 | 0.0983 | True |
| 0.075 | 0.1171 | 0.1171 | True |
| 0.1 | 0.1353 | 0.1353 | True |
| 0.15 | 0.1707 | 0.1707 | True |
| 0.2 | 0.204 | 0.204 | True |
- overall: **PASS**

- **Run.json (device + fit_time):** {"run_id": "surge-p1-20261225-real-rerun", "wave": "P1", "trial": "T-20261224-83", "dataset": "df-c1-20261225", "ready": true, "synthetic": false, "device": "gpu", "engine": {"base": "xgboost", "+micro": "xgboost", "+cross": "xgboost", "+cal": "xgboost", "full": "xgboost"}, "n_estimators": 400, "seed": 0, "fit_time_s": {"base": 47.8, "+micro": 53.5, "+cross": 51.9, "+cal": 50.0, "full": 55.3}, "impute": "fold-train median (standardize=False) — GBDT-путь H2", "y_rank_target": "rank_pct_h8", "bootstrap": {"B": 1000, "seed": 20261225, "dIC_threshold": 0.01}}
- **Reproduce:** `$env:PYTHONPATH=\"src;scripts\"; .\\scripts\\run.ps1 scripts/diag/surge_p1_20261225.py --out reports/surge-p1-20261225-real-rerun` (+ `--compare` <другое-stem> для RERUN)
