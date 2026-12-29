# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md4_lr05.S.npz` (key-форма, sha `cd1851ea68e3…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `cecad7308a…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.118 %/мес · r_w 9.68 бп · T 2.263 · c 14.89 бп · Ω 2.32 % · maxDD -25.56 · n 721**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.118 | -2.41 | -3.25 | -25.56 | 721 | 2.263 | 0.337 | 14.89 | 9.68 | 2.32 | -6.148 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 16 | 12 | 0.203 | 0.253 | 95.16 | 88.9 |
| 2021 | 41 | 12 | -0.773 | 0.704 | -94.87 | -94.9 |
| 2022 | 125 | 12 | 1.016 | 2.284 | 59.38 | 35.9 |
| 2023 | 265 | 12 | 0.153 | 5.02 | 17.94 | 10.4 |
| 2024 | 197 | 12 | -0.746 | 3.862 | -4.41 | -6.8 |
| 2025 | 77 | 4 | -1.679 | 4.36 | -23.61 | -17.3 |
| ALL | 721 | 72 | -0.118 | 2.263 | 9.68 | 2.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-6.148 бп/сделку** · n_bets 35234 · hit 0.4204 · prec@k 0.2619
- по-годовая `{"2019": 60.0, "2020": 10.0, "2021": 60.0, "2022": -20.0, "2023": -10.0, "2024": -20.0, "2025": -30.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1238, "ic_spearman_mean": -0.025, "ic_spearman_se": 0.0073, "n_slots_auc": 1195, "auc_dir_mean": 0.4892, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.110858, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md4_lr05-20261230

