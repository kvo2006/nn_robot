# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\trend_ret_8_xgb_md6_lr03.S.npz` (key-форма, sha `08c83bf5247e…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `869ce14a3f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.598 %/мес · r_w 41.53 бп · T 2.196 · c 14.3 бп · Ω 9.96 % · maxDD -15.41 · n 727**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.598 | -2.25 | -4.0 | -15.41 | 727 | 2.196 | 0.314 | 14.3 | 41.53 | 9.96 | 0.921 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 4 | 8 | 0.138 | 0.082 | 183.07 | 452.4 |
| 2020 | 132 | 12 | 0.226 | 2.481 | 23.42 | 24.7 |
| 2021 | 239 | 12 | 0.574 | 4.383 | 27.4 | 13.7 |
| 2022 | 32 | 12 | -0.37 | 0.569 | -50.82 | -79.5 |
| 2023 | 212 | 12 | 1.746 | 3.758 | 60.75 | 21.7 |
| 2024 | 104 | 12 | 1.436 | 1.861 | 91.48 | 65.3 |
| 2025 | 4 | 4 | -0.351 | 0.21 | -152.56 | -129.5 |
| ALL | 727 | 72 | 0.598 | 2.196 | 41.53 | 22.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.921 бп/сделку** · n_bets 26994 · hit 0.4653 · prec@k 0.2972
- по-годовая `{"2019": 90.0, "2020": -0.0, "2021": 30.0, "2022": -90.0, "2023": -10.0, "2024": -10.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1576, "ic_spearman_mean": 0.0058, "ic_spearman_se": 0.0053, "n_slots_auc": 1542, "auc_dir_mean": 0.5046, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.001379, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\trend_ret_8_xgb_md6_lr03.S.npz --out reports\g5-target-20261230-scores\trend_ret_8_xgb_md6_lr03-20261230

