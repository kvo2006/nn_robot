# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md4_lr05.S.npz` (key-форма, sha `953983330be4…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `5ec43bf180…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.134 %/мес · r_w 6.93 бп · T 1.933 · c 13.86 бп · Ω 1.66 % · maxDD -29.46 · n 679**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.134 | -2.77 | -3.37 | -29.46 | 679 | 1.933 | 0.268 | 13.86 | 6.93 | 1.66 | -12.392 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 32 | 12 | 0.096 | 0.566 | 30.89 | 10.4 |
| 2021 | 97 | 12 | -1.092 | 1.631 | -53.08 | -35.1 |
| 2022 | 93 | 12 | -0.071 | 1.515 | 9.17 | 28.6 |
| 2023 | 232 | 12 | -0.101 | 3.692 | 11.13 | 9.6 |
| 2024 | 203 | 12 | 0.888 | 3.739 | 37.6 | 15.7 |
| 2025 | 22 | 4 | -1.574 | 1.368 | -101.15 | -100.8 |
| ALL | 679 | 72 | -0.134 | 1.933 | 6.93 | 4.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-12.392 бп/сделку** · n_bets 34807 · hit 0.4689 · prec@k 0.3275
- по-годовая `{"2019": -10.0, "2020": -20.0, "2021": -50.0, "2022": 10.0, "2023": -20.0, "2024": 10.0, "2025": 0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1187, "ic_spearman_mean": 0.0292, "ic_spearman_se": 0.008, "n_slots_auc": 1140, "auc_dir_mean": 0.5028, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.126235, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md4_lr05-20261230

