# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md4_lr05.S.npz` (key-форма, sha `329e688b0059…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `3089000d6e…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.007 %/мес · r_w 15.11 бп · T 1.357 · c 14.59 бп · Ω 3.62 % · maxDD -19.13 · n 511**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.007 | -2.47 | -2.68 | -19.13 | 511 | 1.357 | 0.198 | 14.59 | 15.11 | 3.62 | 11.768 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 25 | 12 | -0.41 | 0.333 | -108.69 | -96.6 |
| 2021 | 32 | 12 | -0.237 | 0.541 | -29.31 | -33.6 |
| 2022 | 125 | 12 | 1.029 | 1.797 | 71.87 | 54.9 |
| 2023 | 142 | 12 | -1.374 | 2.205 | -47.72 | -36.8 |
| 2024 | 149 | 12 | 1.273 | 2.568 | 64.15 | 53.5 |
| 2025 | 38 | 4 | -0.709 | 2.097 | -19.23 | 5.0 |
| ALL | 511 | 72 | 0.007 | 1.357 | 15.11 | 12.4 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **11.768 бп/сделку** · n_bets 22765 · hit 0.4665 · prec@k 0.2643
- по-годовая `{"2019": -20.0, "2020": 20.0, "2021": 70.0, "2022": -10.0, "2023": 30.0, "2024": 0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2133, "ic_spearman_mean": -0.0023, "ic_spearman_se": 0.0058, "n_slots_auc": 2055, "auc_dir_mean": 0.5053, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.085164, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_xgb_md4_lr05-20261230

