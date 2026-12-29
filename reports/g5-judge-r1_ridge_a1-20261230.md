# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r1r2-20261230-scores\r1_ridge_a1.S.npz` (key-форма, sha `20f29a4dff7d…`, shape [20087, 153], n_finite 666379, CS mean -0.0) · payload `3ece81f966…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.191 %/мес · r_w 27.61 бп · T 1.391 · c 13.88 бп · Ω 6.62 % · maxDD -20.07 · n 540**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.191 | -2.41 | -3.05 | -20.07 | 540 | 1.391 | 0.193 | 13.88 | 27.61 | 6.62 | 6.823 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 77 | 8 | -0.623 | 1.675 | -23.31 | -23.4 |
| 2020 | 179 | 12 | 0.128 | 2.788 | 18.48 | 2.8 |
| 2021 | 197 | 12 | 1.983 | 3.021 | 79.51 | 48.8 |
| 2022 | 41 | 12 | -0.271 | 0.625 | -29.44 | -55.1 |
| 2023 | 46 | 12 | -0.279 | 0.794 | -21.19 | -30.1 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 540 | 72 | 0.191 | 1.391 | 27.61 | 8.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **6.823 бп/сделку** · n_bets 24775 · hit 0.4707 · prec@k 0.3012
- по-годовая `{"2019": -0.0, "2020": -10.0, "2021": 30.0, "2022": 0.0, "2023": 20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 940, "ic_spearman_mean": 0.0235, "ic_spearman_se": 0.0076, "n_slots_auc": 924, "auc_dir_mean": 0.507, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "a4c7760c599bf44d2fbae8211d65446f668969c4", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.003653, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r1r2-20261230-scores\r1_ridge_a1.S.npz --out reports\g5-r1r2-20261230-scores\r1_ridge_a1-20261230

