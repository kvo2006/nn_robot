# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03_n800.S.npz` (key-форма, sha `c7c8bba83de0…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `9ea3414b66…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.413 %/мес · r_w -8.2 бп · T 1.891 · c 13.64 бп · Ω -1.97 % · maxDD -39.06 · n 669**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.413 | -2.93 | -5.07 | -39.06 | 669 | 1.891 | 0.258 | 13.64 | -8.2 | -1.97 | -12.921 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 36 | 12 | -0.1 | 0.628 | -2.3 | -10.7 |
| 2021 | 86 | 12 | -1.833 | 1.548 | -104.78 | -72.4 |
| 2022 | 91 | 12 | 0.306 | 1.447 | 34.77 | 46.3 |
| 2023 | 192 | 12 | -1.024 | 2.949 | -21.09 | -3.3 |
| 2024 | 216 | 12 | 0.95 | 3.879 | 38.13 | 22.4 |
| 2025 | 48 | 4 | -2.322 | 2.687 | -72.74 | -47.8 |
| ALL | 669 | 72 | -0.413 | 1.891 | -8.2 | -0.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-12.921 бп/сделку** · n_bets 36098 · hit 0.4715 · prec@k 0.3198
- по-годовая `{"2019": 30.0, "2020": -30.0, "2021": -50.0, "2022": 10.0, "2023": -20.0, "2024": 0.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1247, "ic_spearman_mean": 0.0368, "ic_spearman_se": 0.0081, "n_slots_auc": 1198, "auc_dir_mean": 0.5079, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.127752, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03_n800.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_xgb_md6_lr03_n800-20261230

