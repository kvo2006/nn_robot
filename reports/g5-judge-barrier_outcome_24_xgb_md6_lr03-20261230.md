# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md6_lr03.S.npz` (key-форма, sha `86f079b48ca5…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `890418b981…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.185 %/мес · r_w 3.26 бп · T 1.717 · c 14.04 бп · Ω 0.78 % · maxDD -31.2 · n 577**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.185 | -2.29 | -2.93 | -31.2 | 577 | 1.717 | 0.241 | 14.04 | 3.26 | 0.78 | -12.602 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 58 | 12 | -0.047 | 1.138 | 9.94 | 0.0 |
| 2021 | 146 | 12 | -1.545 | 2.549 | -46.59 | -22.2 |
| 2022 | 31 | 12 | 0.407 | 0.52 | 92.28 | 40.2 |
| 2023 | 181 | 12 | -0.22 | 3.11 | 6.95 | 23.6 |
| 2024 | 116 | 12 | 0.28 | 2.161 | 27.0 | 8.7 |
| 2025 | 45 | 4 | 0.049 | 2.469 | 16.01 | 0.0 |
| ALL | 577 | 72 | -0.185 | 1.717 | 3.26 | 5.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-12.602 бп/сделку** · n_bets 43315 · hit 0.4519 · prec@k 0.3365
- по-годовая `{"2019": -30.0, "2020": 0.0, "2021": -30.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": 10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 373, "ic_spearman_mean": 0.0359, "ic_spearman_se": 0.0145, "n_slots_auc": 354, "auc_dir_mean": 0.5192, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.138663, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md6_lr03.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md6_lr03-20261230

