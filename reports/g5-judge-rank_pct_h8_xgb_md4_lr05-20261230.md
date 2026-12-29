# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h8_xgb_md4_lr05.S.npz` (key-форма, sha `fd6e14647ae5…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `a9a6ad70c8…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.514 %/мес · r_w -9.83 бп · T 2.156 · c 14.01 бп · Ω -2.36 % · maxDD -34.8 · n 633**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.514 | -2.72 | -8.21 | -34.8 | 633 | 2.156 | 0.302 | 14.01 | -9.83 | -2.36 | -18.765 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2021 | 138 | 12 | -0.631 | 2.867 | -8.0 | 6.0 |
| 2022 | 136 | 12 | -1.127 | 2.731 | -27.27 | -22.1 |
| 2023 | 207 | 12 | -0.116 | 4.229 | 11.27 | 9.0 |
| 2024 | 143 | 12 | -1.338 | 2.943 | -31.46 | -27.5 |
| 2025 | 9 | 4 | 0.378 | 0.498 | 89.98 | 165.3 |
| ALL | 633 | 72 | -0.514 | 2.156 | -9.83 | -4.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-18.765 бп/сделку** · n_bets 43732 · hit 0.4837 · prec@k 0.2773
- по-годовая `{"2020": -180.0, "2021": -30.0, "2022": 10.0, "2023": -30.0, "2024": -20.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1903, "ic_spearman_mean": 0.0555, "ic_spearman_se": 0.006, "n_slots_auc": 1863, "auc_dir_mean": 0.5348, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.167449, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h8_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\rank_pct_h8_xgb_md4_lr05-20261230

