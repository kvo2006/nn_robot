# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\_ver_a1_g5t-scores\qv_8_r1_ridge_a1.S.npz` (key-форма, sha `1e6b2540102d…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `fd9a3be20a…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.052 %/мес · r_w 12.84 бп · T 2.727 · c 14.74 бп · Ω 3.08 % · maxDD -16.57 · n 874**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.052 | -2.6 | -3.46 | -16.57 | 874 | 2.727 | 0.402 | 14.74 | 12.84 | 3.08 | 1.967 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 35 | 8 | -0.632 | 0.761 | -68.32 | -47.3 |
| 2020 | 104 | 12 | -0.716 | 1.677 | -27.96 | -29.6 |
| 2021 | 111 | 12 | 0.662 | 1.933 | 48.99 | 45.1 |
| 2022 | 98 | 12 | 0.41 | 1.981 | 35.45 | 51.1 |
| 2023 | 197 | 12 | -0.52 | 3.657 | 0.53 | 10.4 |
| 2024 | 248 | 12 | 0.525 | 4.977 | 25.3 | 25.4 |
| 2025 | 81 | 4 | -0.76 | 4.885 | -0.82 | 16.6 |
| ALL | 874 | 72 | -0.052 | 2.727 | 12.84 | 17.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **1.967 бп/сделку** · n_bets 57241 · hit 0.4863 · prec@k 0.3546
- по-годовая `{"2019": 10.0, "2020": 10.0, "2021": 10.0, "2022": 0.0, "2023": 0.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 157, "ic_spearman_mean": 0.1102, "ic_spearman_se": 0.0245, "n_slots_auc": 146, "auc_dir_mean": 0.5667, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.612651, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\_ver_a1_g5t-scores\qv_8_r1_ridge_a1.S.npz --out reports\_ver_a1_g5t-scores\qv_8_r1_ridge_a1-20261230

