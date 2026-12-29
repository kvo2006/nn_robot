# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a1.S.npz` (key-форма, sha `a0032fa73908…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `b7ba225d1b…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.237 %/мес · r_w 1.82 бп · T 1.924 · c 14.14 бп · Ω 0.44 % · maxDD -24.47 · n 656**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.237 | -2.48 | -3.64 | -24.47 | 656 | 1.924 | 0.272 | 14.14 | 1.82 | 0.44 | 0.395 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 21 | 8 | -0.143 | 0.613 | -9.25 | -23.5 |
| 2020 | 119 | 12 | -0.991 | 1.883 | -38.5 | -37.2 |
| 2021 | 80 | 12 | 0.512 | 1.125 | 59.59 | 33.2 |
| 2022 | 64 | 12 | -0.541 | 1.024 | -38.65 | -51.7 |
| 2023 | 132 | 12 | -0.715 | 2.336 | -16.49 | -2.2 |
| 2024 | 194 | 12 | 0.22 | 3.823 | 19.89 | 5.6 |
| 2025 | 46 | 4 | 0.567 | 2.836 | 34.13 | 14.5 |
| ALL | 656 | 72 | -0.237 | 1.924 | 1.82 | -6.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.395 бп/сделку** · n_bets 34438 · hit 0.4411 · prec@k 0.2924
- по-годовая `{"2019": 30.0, "2020": -0.0, "2021": 40.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 694, "ic_spearman_mean": -0.009, "ic_spearman_se": 0.0096, "n_slots_auc": 657, "auc_dir_mean": 0.4967, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.091059, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a1.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a1-20261230

