# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03.S.npz` (key-форма, sha `240fc925c9d3…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `ab230cc70f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.578 %/мес · r_w -17.31 бп · T 1.878 · c 13.47 бп · Ω -4.15 % · maxDD -39.15 · n 670**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.578 | -2.86 | -5.07 | -39.15 | 670 | 1.878 | 0.253 | 13.47 | -17.31 | -4.15 | -13.15 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 36 | 12 | -0.1 | 0.628 | -2.47 | -10.7 |
| 2021 | 86 | 12 | -1.833 | 1.548 | -104.95 | -72.4 |
| 2022 | 91 | 12 | 0.306 | 1.447 | 34.6 | 46.3 |
| 2023 | 192 | 12 | -1.024 | 2.949 | -21.26 | -3.3 |
| 2024 | 177 | 12 | -0.449 | 3.092 | -1.04 | -4.9 |
| 2025 | 88 | 4 | -1.104 | 4.809 | -9.49 | -12.7 |
| ALL | 670 | 72 | -0.578 | 1.878 | -17.31 | -7.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.15 бп/сделку** · n_bets 36053 · hit 0.4715 · prec@k 0.3198
- по-годовая `{"2019": 30.0, "2020": -30.0, "2021": -50.0, "2022": 10.0, "2023": -20.0, "2024": 0.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1234, "ic_spearman_mean": 0.0353, "ic_spearman_se": 0.0081, "n_slots_auc": 1185, "auc_dir_mean": 0.5077, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.127752, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03-20261230

