# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md8_lr02.S.npz` (key-форма, sha `c6dfbc472e9b…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `5affa76625…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.147 %/мес · r_w 20.06 бп · T 2.637 · c 14.49 бп · Ω 4.81 % · maxDD -28.63 · n 882**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.147 | -2.53 | -2.8 | -28.63 | 882 | 2.637 | 0.382 | 14.49 | 20.06 | 4.81 | -7.818 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 10 | 8 | -0.158 | 0.251 | -48.53 | -44.4 |
| 2020 | 182 | 12 | -0.059 | 2.603 | 12.21 | -0.4 |
| 2021 | 215 | 12 | 2.326 | 3.96 | 73.23 | 40.9 |
| 2022 | 126 | 12 | -0.529 | 2.441 | -7.19 | 2.9 |
| 2023 | 66 | 12 | -0.282 | 1.079 | -11.66 | -6.7 |
| 2024 | 165 | 12 | -1.285 | 3.132 | -26.53 | 9.5 |
| 2025 | 118 | 4 | 2.45 | 7.309 | 48.01 | 40.1 |
| ALL | 882 | 72 | 0.147 | 2.637 | 20.06 | 16.4 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-7.818 бп/сделку** · n_bets 52670 · hit 0.4326 · prec@k 0.2324
- по-годовая `{"2019": 50.0, "2020": -0.0, "2021": 20.0, "2022": -30.0, "2023": -30.0, "2024": -20.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 3022, "ic_spearman_mean": -0.0571, "ic_spearman_se": 0.0048, "n_slots_auc": 2882, "auc_dir_mean": 0.4871, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.091359, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md8_lr02-20261230

