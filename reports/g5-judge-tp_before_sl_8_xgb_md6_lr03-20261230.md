# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md6_lr03.S.npz` (key-форма, sha `a15da4a63bb7…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `51aa7115e4…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.332 %/мес · r_w 36.84 бп · T 1.498 · c 14.68 бп · Ω 8.83 % · maxDD -14.88 · n 566**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.332 | -2.56 | -3.55 | -14.88 | 566 | 1.498 | 0.22 | 14.68 | 36.84 | 8.83 | 10.279 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 42 | 12 | 0.406 | 0.564 | 86.76 | 56.4 |
| 2021 | 50 | 12 | -0.246 | 0.76 | -17.68 | -28.0 |
| 2022 | 103 | 12 | 0.054 | 1.403 | 18.54 | 45.0 |
| 2023 | 175 | 12 | 0.238 | 2.825 | 23.1 | -2.1 |
| 2024 | 139 | 12 | 1.336 | 2.401 | 70.32 | 40.1 |
| 2025 | 57 | 4 | 0.619 | 3.108 | 34.59 | 36.2 |
| ALL | 566 | 72 | 0.332 | 1.498 | 36.84 | 22.8 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **10.279 бп/сделку** · n_bets 25855 · hit 0.4661 · prec@k 0.2849
- по-годовая `{"2019": -50.0, "2020": -0.0, "2021": 60.0, "2022": -10.0, "2023": 30.0, "2024": -10.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2025, "ic_spearman_mean": 0.0032, "ic_spearman_se": 0.0059, "n_slots_auc": 1946, "auc_dir_mean": 0.5038, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.083265, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md6_lr03.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md6_lr03-20261230

