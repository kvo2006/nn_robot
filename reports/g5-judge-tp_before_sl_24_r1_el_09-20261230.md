# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_09.S.npz` (key-форма, sha `58debe099d3b…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `b2cea1fe3b…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.247 %/мес · r_w 2.4 бп · T 2.088 · c 14.23 бп · Ω 0.58 % · maxDD -27.98 · n 703**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.247 | -2.36 | -3.64 | -27.98 | 703 | 2.088 | 0.297 | 14.23 | 2.4 | 0.58 | 0.6 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 21 | 8 | -0.143 | 0.613 | -9.16 | -23.5 |
| 2020 | 130 | 12 | -0.868 | 2.149 | -26.17 | -24.7 |
| 2021 | 76 | 12 | -0.034 | 1.099 | 11.17 | 7.5 |
| 2022 | 81 | 12 | -0.911 | 1.317 | -54.98 | -42.8 |
| 2023 | 124 | 12 | 0.026 | 2.232 | 15.41 | 2.9 |
| 2024 | 201 | 12 | 0.348 | 3.924 | 23.09 | 22.2 |
| 2025 | 70 | 4 | 0.154 | 4.191 | 17.91 | 14.9 |
| ALL | 703 | 72 | -0.247 | 2.088 | 2.4 | -1.0 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.6 бп/сделку** · n_bets 34454 · hit 0.4408 · prec@k 0.2916
- по-годовая `{"2019": 30.0, "2020": -0.0, "2021": 40.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 692, "ic_spearman_mean": -0.0137, "ic_spearman_se": 0.0097, "n_slots_auc": 658, "auc_dir_mean": 0.495, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.091058, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_09.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_09-20261230

