# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_05.S.npz` (key-форма, sha `c017b70a5735…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `2eb0b7b24a…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.489 %/мес · r_w -6.74 бп · T 2.284 · c 14.67 бп · Ω -1.62 % · maxDD -32.31 · n 734**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.489 | -2.68 | -4.68 | -32.31 | 734 | 2.284 | 0.335 | 14.67 | -6.74 | -1.62 | -13.015 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 40 | 8 | -0.039 | 1.306 | 11.68 | 8.0 |
| 2020 | 165 | 12 | -1.023 | 3.236 | -16.94 | -18.4 |
| 2021 | 197 | 12 | -0.273 | 3.725 | 7.33 | 20.0 |
| 2022 | 24 | 12 | 0.15 | 0.408 | 51.42 | -5.2 |
| 2023 | 104 | 12 | -0.107 | 1.681 | 8.29 | -19.2 |
| 2024 | 138 | 12 | -0.96 | 2.603 | -22.21 | -10.9 |
| 2025 | 66 | 4 | -2.082 | 3.547 | -44.04 | -40.8 |
| ALL | 734 | 72 | -0.489 | 2.284 | -6.74 | -6.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.015 бп/сделку** · n_bets 57590 · hit 0.4509 · prec@k 0.3475
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": -20.0, "2022": -10.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 59, "ic_spearman_mean": 0.0436, "ic_spearman_se": 0.0375, "n_slots_auc": 50, "auc_dir_mean": 0.5081, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.139094, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_05.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_05-20261230

