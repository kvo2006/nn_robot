# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\qv_8_xgb_md6_lr03.S.npz` (key-форма, sha `34ff33894a41…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `3105b04e75…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.294 %/мес · r_w 24.14 бп · T 3.136 · c 14.76 бп · Ω 5.79 % · maxDD -22.73 · n 894**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.294 | -2.43 | -3.73 | -22.73 | 894 | 3.136 | 0.463 | 14.76 | 24.14 | 5.79 | 0.237 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 22 | 12 | -0.148 | 0.41 | -21.32 | -98.5 |
| 2021 | 230 | 12 | 1.963 | 4.709 | 56.44 | 53.2 |
| 2022 | 94 | 12 | -1.339 | 2.086 | -49.42 | -36.6 |
| 2023 | 255 | 12 | 0.387 | 5.499 | 21.81 | 11.1 |
| 2024 | 227 | 12 | 0.236 | 4.699 | 19.78 | 19.7 |
| 2025 | 66 | 4 | 1.995 | 4.249 | 61.72 | 61.1 |
| ALL | 894 | 72 | 0.294 | 3.136 | 24.14 | 20.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.237 бп/сделку** · n_bets 49100 · hit 0.4634 · prec@k 0.2696
- по-годовая `{"2019": 30.0, "2020": 10.0, "2021": 10.0, "2022": 0.0, "2023": -0.0, "2024": -10.0, "2025": 0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1562, "ic_spearman_mean": 0.0565, "ic_spearman_se": 0.0068, "n_slots_auc": 1514, "auc_dir_mean": 0.5555, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.766822, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\qv_8_xgb_md6_lr03.S.npz --out reports\g5-target-20261230-scores\qv_8_xgb_md6_lr03-20261230

