# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r1r2-20261230-scores\xgb_md6_lr03.S.npz` (key-форма, sha `68ce8deed04b…`, shape [20087, 153], n_finite 666379, CS mean -0.0) · payload `ff04b6f566…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.568 %/мес · r_w 43.83 бп · T 1.891 · c 13.8 бп · Ω 10.51 % · maxDD -12.36 · n 634**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.568 | -2.5 | -3.68 | -12.36 | 634 | 1.891 | 0.261 | 13.8 | 43.83 | 10.51 | 10.789 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 92 | 8 | 0.233 | 2.607 | 22.73 | 32.6 |
| 2020 | 126 | 12 | 0.08 | 2.26 | 17.33 | 20.8 |
| 2021 | 209 | 12 | 2.92 | 3.719 | 92.3 | 75.8 |
| 2022 | 110 | 12 | 0.293 | 1.825 | 29.84 | 21.4 |
| 2023 | 97 | 12 | -0.036 | 1.805 | 11.78 | -19.0 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 634 | 72 | 0.568 | 1.891 | 43.83 | 34.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **10.789 бп/сделку** · n_bets 17645 · hit 0.4744 · prec@k 0.2464
- по-годовая `{"2019": 20.0, "2020": 0.0, "2021": 20.0, "2022": 10.0, "2023": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1873, "ic_spearman_mean": 0.0215, "ic_spearman_se": 0.0049, "n_slots_auc": 1843, "auc_dir_mean": 0.5093, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "a4c7760c599bf44d2fbae8211d65446f668969c4", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.001098, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r1r2-20261230-scores\xgb_md6_lr03.S.npz --out reports\g5-r1r2-20261230-scores\xgb_md6_lr03-20261230

