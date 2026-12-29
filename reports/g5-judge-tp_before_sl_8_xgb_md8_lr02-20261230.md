# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md8_lr02.S.npz` (key-форма, sha `5c2863b4bd17…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `602352de72…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.232 %/мес · r_w -1.04 бп · T 1.541 · c 14.02 бп · Ω -0.25 % · maxDD -26.31 · n 580**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.232 | -2.78 | -3.29 | -26.31 | 580 | 1.541 | 0.216 | 14.02 | -1.04 | -0.25 | 7.012 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 49 | 12 | 0.146 | 0.643 | 36.65 | 35.5 |
| 2021 | 61 | 12 | 0.507 | 0.982 | 65.58 | 29.9 |
| 2022 | 83 | 12 | -0.957 | 1.252 | -62.46 | -63.6 |
| 2023 | 166 | 12 | -1.41 | 2.548 | -41.34 | -19.0 |
| 2024 | 150 | 12 | 1.072 | 2.567 | 55.78 | 59.8 |
| 2025 | 71 | 4 | -2.239 | 3.76 | -45.52 | -16.1 |
| ALL | 580 | 72 | -0.232 | 1.541 | -1.04 | 5.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **7.012 бп/сделку** · n_bets 28044 · hit 0.4623 · prec@k 0.2759
- по-годовая `{"2019": 20.0, "2020": -10.0, "2021": 50.0, "2022": -10.0, "2023": 30.0, "2024": -10.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2422, "ic_spearman_mean": 0.0046, "ic_spearman_se": 0.0053, "n_slots_auc": 2333, "auc_dir_mean": 0.5012, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.08107, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md8_lr02-20261230

