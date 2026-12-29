# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r5-ens-20261230-scores\ens_parcorr.S.npz` (key-форма, sha `cdf6c3d5d072…`, shape [20087, 153], n_finite 666379, CS mean -0.0) · payload `e80daaec50…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.035 %/мес · r_w 16.69 бп · T 1.396 · c 14.19 бп · Ω 4.0 % · maxDD -13.43 · n 496**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.035 | -2.18 | -5.4 | -13.43 | 496 | 1.396 | 0.198 | 14.19 | 16.69 | 4.0 | 8.008 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 99 | 8 | -0.817 | 2.617 | -17.04 | -1.2 |
| 2020 | 192 | 12 | -0.374 | 3.456 | 3.36 | -9.0 |
| 2021 | 126 | 12 | 1.165 | 2.008 | 72.17 | 51.1 |
| 2022 | 64 | 12 | 0.135 | 0.912 | 28.96 | 15.5 |
| 2023 | 15 | 12 | -0.173 | 0.254 | -53.96 | -36.8 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 496 | 72 | 0.035 | 1.396 | 16.69 | 10.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **8.008 бп/сделку** · n_bets 27390 · hit 0.4683 · prec@k 0.3034
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": 40.0, "2022": 30.0, "2023": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 907, "ic_spearman_mean": 0.0106, "ic_spearman_se": 0.0079, "n_slots_auc": 887, "auc_dir_mean": 0.5025, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "55125eb11fa25e1dab2852947ce698e81b764712", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.414918, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r5-ens-20261230-scores\ens_parcorr.S.npz --out reports\g5-r5-ens-20261230-scores\ens_parcorr-20261230

