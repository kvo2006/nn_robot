# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h8_xgb_md8_lr02.S.npz` (key-форма, sha `cf4f2ce2fdbf…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `07499a013c…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.627 %/мес · r_w -11.7 бп · T 2.435 · c 14.04 бп · Ω -2.81 % · maxDD -38.22 · n 691**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.627 | -2.71 | -3.28 | -38.22 | 691 | 2.435 | 0.342 | 14.04 | -11.7 | -2.81 | -17.896 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 65 | 12 | -0.356 | 1.345 | -12.44 | -1.0 |
| 2021 | 96 | 12 | -1.139 | 1.987 | -43.28 | -34.7 |
| 2022 | 115 | 12 | -0.429 | 2.431 | -3.59 | -10.1 |
| 2023 | 191 | 12 | 0.073 | 4.211 | 15.78 | 17.3 |
| 2024 | 158 | 12 | -1.165 | 3.291 | -21.35 | -35.5 |
| 2025 | 66 | 4 | -2.239 | 4.04 | -41.39 | -25.0 |
| ALL | 691 | 72 | -0.627 | 2.435 | -11.7 | -12.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-17.896 бп/сделку** · n_bets 58742 · hit 0.4786 · prec@k 0.2261
- по-годовая `{"2019": -40.0, "2020": -20.0, "2021": -40.0, "2022": -10.0, "2023": -30.0, "2024": -10.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 4924, "ic_spearman_mean": 0.0559, "ic_spearman_se": 0.0035, "n_slots_auc": 4725, "auc_dir_mean": 0.531, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.061313, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h8_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\rank_pct_h8_xgb_md8_lr02-20261230

