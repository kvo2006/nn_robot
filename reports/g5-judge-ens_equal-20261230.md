# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r5-ens-20261230-scores\ens_equal.S.npz` (key-форма, sha `a832ce11b710…`, shape [20087, 153], n_finite 666379, CS mean 0.0) · payload `a1f02da665…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.205 %/мес · r_w -0.45 бп · T 1.343 · c 14.82 бп · Ω -0.11 % · maxDD -20.63 · n 513**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.205 | -2.8 | -4.17 | -20.63 | 513 | 1.343 | 0.199 | 14.82 | -0.45 | -0.11 | 8.372 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 92 | 8 | -1.021 | 2.308 | -29.42 | -23.6 |
| 2020 | 210 | 12 | -0.398 | 3.397 | 3.09 | -10.8 |
| 2021 | 117 | 12 | -0.042 | 1.787 | 12.44 | 23.5 |
| 2022 | 70 | 12 | -0.004 | 0.954 | 14.41 | 18.9 |
| 2023 | 24 | 12 | -0.104 | 0.38 | -12.59 | -17.7 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 513 | 72 | -0.205 | 1.343 | -0.45 | -1.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **8.372 бп/сделку** · n_bets 26160 · hit 0.4713 · prec@k 0.3049
- по-годовая `{"2019": -0.0, "2020": -10.0, "2021": 40.0, "2022": 20.0, "2023": 0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 961, "ic_spearman_mean": 0.0142, "ic_spearman_se": 0.0075, "n_slots_auc": 944, "auc_dir_mean": 0.5085, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "55125eb11fa25e1dab2852947ce698e81b764712", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.427678, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r5-ens-20261230-scores\ens_equal.S.npz --out reports\g5-r5-ens-20261230-scores\ens_equal-20261230

