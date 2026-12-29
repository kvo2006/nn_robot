# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\_ver_a1_g5t-scores\tp_before_sl_8_r1_ridge_a1.S.npz` (key-форма, sha `4d04ab1537b3…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `31603bdf1b…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.044 %/мес · r_w 11.93 бп · T 1.786 · c 14.39 бп · Ω 2.86 % · maxDD -24.64 · n 699**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.044 | -2.39 | -2.57 | -24.64 | 699 | 1.786 | 0.257 | 14.39 | 11.93 | 2.86 | 6.247 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 27 | 8 | -0.169 | 0.527 | -17.58 | -40.6 |
| 2020 | 99 | 12 | -0.822 | 1.394 | -44.57 | -27.9 |
| 2021 | 67 | 12 | -0.608 | 0.902 | -53.01 | -54.5 |
| 2022 | 127 | 12 | -0.302 | 1.609 | -4.39 | 9.3 |
| 2023 | 173 | 12 | -0.281 | 2.75 | 4.18 | -8.3 |
| 2024 | 157 | 12 | 1.812 | 2.758 | 80.1 | 46.9 |
| 2025 | 49 | 4 | 0.145 | 2.848 | 19.48 | 10.5 |
| ALL | 699 | 72 | -0.044 | 1.786 | 11.93 | 0.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **6.247 бп/сделку** · n_bets 24646 · hit 0.4705 · prec@k 0.2613
- по-годовая `{"2019": 40.0, "2020": 10.0, "2021": 40.0, "2022": -20.0, "2023": 10.0, "2024": 10.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2369, "ic_spearman_mean": -0.006, "ic_spearman_se": 0.0054, "n_slots_auc": 2273, "auc_dir_mean": 0.5032, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.077353, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\_ver_a1_g5t-scores\tp_before_sl_8_r1_ridge_a1.S.npz --out reports\_ver_a1_g5t-scores\tp_before_sl_8_r1_ridge_a1-20261230

