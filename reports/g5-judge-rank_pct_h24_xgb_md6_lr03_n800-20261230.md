# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h24_xgb_md6_lr03_n800.S.npz` (key-форма, sha `79e94554651c…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `a66ebba17f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.764 %/мес · r_w -16.02 бп · T 2.559 · c 13.83 бп · Ω -3.84 % · maxDD -46.54 · n 740**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.764 | -2.64 | -2.87 | -46.54 | 740 | 2.559 | 0.354 | 13.83 | -16.02 | -3.84 | -21.673 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 60 | 12 | 0.132 | 1.246 | 24.44 | 25.8 |
| 2021 | 166 | 12 | -1.775 | 3.493 | -36.99 | -16.2 |
| 2022 | 120 | 12 | -0.444 | 2.381 | -4.83 | 9.7 |
| 2023 | 116 | 12 | -0.561 | 2.375 | -9.79 | -3.8 |
| 2024 | 223 | 12 | -1.336 | 4.641 | -14.95 | -13.8 |
| 2025 | 55 | 4 | -1.799 | 3.65 | -35.47 | -25.6 |
| ALL | 740 | 72 | -0.764 | 2.559 | -16.02 | -6.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-21.673 бп/сделку** · n_bets 57025 · hit 0.4743 · prec@k 0.2685
- по-годовая `{"2019": -50.0, "2020": -20.0, "2021": -40.0, "2022": -0.0, "2023": -30.0, "2024": -20.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2425, "ic_spearman_mean": 0.037, "ic_spearman_se": 0.0055, "n_slots_auc": 2320, "auc_dir_mean": 0.523, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.160462, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h24_xgb_md6_lr03_n800.S.npz --out reports\g5-target-20261230-scores\rank_pct_h24_xgb_md6_lr03_n800-20261230

