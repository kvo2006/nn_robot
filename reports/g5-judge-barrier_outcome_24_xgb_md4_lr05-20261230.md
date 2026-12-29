# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md4_lr05.S.npz` (key-форма, sha `6fd0d1cb184b…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `21e235df11…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.431 %/мес · r_w -13.08 бп · T 1.567 · c 14.42 бп · Ω -3.14 % · maxDD -31.29 · n 533**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.431 | -2.73 | -3.63 | -31.29 | 533 | 1.567 | 0.226 | 14.42 | -13.08 | -3.14 | -12.581 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 55 | 12 | -0.201 | 1.025 | -5.2 | -28.8 |
| 2021 | 167 | 12 | -0.904 | 3.046 | -15.27 | -3.3 |
| 2022 | 16 | 12 | -0.222 | 0.264 | -69.35 | -77.7 |
| 2023 | 194 | 12 | -0.114 | 3.223 | 10.88 | 26.6 |
| 2024 | 85 | 12 | -0.921 | 1.539 | -45.39 | -40.0 |
| 2025 | 16 | 4 | -0.68 | 0.914 | -59.99 | -40.1 |
| ALL | 533 | 72 | -0.431 | 1.567 | -13.08 | -4.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-12.581 бп/сделку** · n_bets 41238 · hit 0.4448 · prec@k 0.3357
- по-годовая `{"2019": -10.0, "2020": -0.0, "2021": -30.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": 30.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 391, "ic_spearman_mean": 0.0308, "ic_spearman_se": 0.0139, "n_slots_auc": 374, "auc_dir_mean": 0.4992, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.131476, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md4_lr05-20261230

