# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h24_xgb_md4_lr05.S.npz` (key-форма, sha `cab37ffab15c…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `2a83b01743…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.518 %/мес · r_w -9.09 бп · T 2.267 · c 13.76 бп · Ω -2.18 % · maxDD -36.28 · n 677**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.518 | -2.61 | -2.97 | -36.28 | 677 | 2.267 | 0.312 | 13.76 | -9.09 | -2.18 | -23.571 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 14 | 8 | 0.255 | 0.39 | 79.15 | 51.2 |
| 2020 | 43 | 12 | -0.234 | 0.898 | -12.36 | 1.3 |
| 2021 | 4 | 12 | 0.292 | 0.065 | 464.68 | 243.8 |
| 2022 | 87 | 12 | -0.957 | 1.796 | -39.5 | -40.5 |
| 2023 | 235 | 12 | -0.599 | 4.619 | 0.8 | 3.3 |
| 2024 | 228 | 12 | -1.264 | 4.654 | -13.39 | -10.0 |
| 2025 | 66 | 4 | -1.547 | 3.929 | -25.61 | -13.9 |
| ALL | 677 | 72 | -0.518 | 2.267 | -9.09 | -6.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-23.571 бп/сделку** · n_bets 51763 · hit 0.4755 · prec@k 0.2385
- по-годовая `{"2019": -40.0, "2020": -40.0, "2021": -10.0, "2022": -10.0, "2023": -40.0, "2024": -20.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 3120, "ic_spearman_mean": 0.0333, "ic_spearman_se": 0.0048, "n_slots_auc": 3008, "auc_dir_mean": 0.5211, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.239091, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h24_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\rank_pct_h24_xgb_md4_lr05-20261230

