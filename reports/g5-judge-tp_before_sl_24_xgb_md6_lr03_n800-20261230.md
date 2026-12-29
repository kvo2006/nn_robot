# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md6_lr03_n800.S.npz` (key-форма, sha `13c11e034840…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `b2979550a8…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.503 %/мес · r_w -15.27 бп · T 1.722 · c 13.94 бп · Ω -3.66 % · maxDD -38.82 · n 554**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.503 | -2.57 | -2.9 | -38.82 | 554 | 1.722 | 0.24 | 13.94 | -15.27 | -3.66 | -2.282 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2021 | 100 | 12 | -0.393 | 1.806 | -7.84 | -8.5 |
| 2022 | 51 | 12 | -0.332 | 0.937 | -21.49 | 10.2 |
| 2023 | 187 | 12 | -0.288 | 3.269 | 5.12 | -6.1 |
| 2024 | 140 | 12 | -1.772 | 2.819 | -48.92 | -28.2 |
| 2025 | 76 | 4 | -0.7 | 4.505 | -1.61 | -7.6 |
| ALL | 554 | 72 | -0.503 | 1.722 | -15.27 | -10.8 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-2.282 бп/сделку** · n_bets 34059 · hit 0.4343 · prec@k 0.2673
- по-годовая `{"2019": 20.0, "2020": -10.0, "2021": 40.0, "2022": -20.0, "2023": 0.0, "2024": -10.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1701, "ic_spearman_mean": -0.0052, "ic_spearman_se": 0.0061, "n_slots_auc": 1645, "auc_dir_mean": 0.4995, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.110173, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md6_lr03_n800.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_xgb_md6_lr03_n800-20261230

