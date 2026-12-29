# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r1r2-20261230-scores\xgb_md4_lr05.S.npz` (key-форма, sha `394954f261db…`, shape [20087, 153], n_finite 666379, CS mean 0.0) · payload `35fe79010f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.153 %/мес · r_w 26.89 бп · T 1.227 · c 14.42 бп · Ω 6.45 % · maxDD -9.4 · n 420**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.153 | -2.25 | -2.64 | -9.4 | 420 | 1.227 | 0.177 | 14.42 | 26.89 | 6.45 | 20.166 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 104 | 8 | 0.547 | 2.904 | 33.25 | 13.0 |
| 2020 | 29 | 12 | 0.048 | 0.439 | 25.35 | 34.0 |
| 2021 | 115 | 12 | 0.664 | 2.004 | 47.54 | 28.5 |
| 2022 | 79 | 12 | 0.209 | 1.332 | 30.08 | 49.0 |
| 2023 | 93 | 12 | -0.369 | 1.653 | -7.9 | -33.4 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 420 | 72 | 0.153 | 1.227 | 26.89 | 15.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **20.166 бп/сделку** · n_bets 15970 · hit 0.4722 · prec@k 0.2468
- по-годовая `{"2019": 20.0, "2020": 0.0, "2021": 10.0, "2022": 50.0, "2023": 10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1710, "ic_spearman_mean": 0.0121, "ic_spearman_se": 0.005, "n_slots_auc": 1695, "auc_dir_mean": 0.5041, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "a4c7760c599bf44d2fbae8211d65446f668969c4", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.001086, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r1r2-20261230-scores\xgb_md4_lr05.S.npz --out reports\g5-r1r2-20261230-scores\xgb_md4_lr05-20261230

