# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_09.S.npz` (key-форма, sha `19432d9a27c0…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `24e763d7aa…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.619 %/мес · r_w -12.61 бп · T 2.26 · c 14.78 бп · Ω -3.02 % · maxDD -39.08 · n 724**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.619 | -2.88 | -4.68 | -39.08 | 724 | 2.26 | 0.334 | 14.78 | -12.61 | -3.02 | -13.653 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 42 | 8 | -0.157 | 1.303 | 2.73 | 20.4 |
| 2020 | 149 | 12 | -1.085 | 2.966 | -21.8 | -32.1 |
| 2021 | 201 | 12 | -0.915 | 3.854 | -8.96 | -4.1 |
| 2022 | 24 | 12 | 0.15 | 0.408 | 51.54 | -5.2 |
| 2023 | 104 | 12 | -0.107 | 1.681 | 8.4 | -19.2 |
| 2024 | 138 | 12 | -0.96 | 2.603 | -22.1 | -10.9 |
| 2025 | 66 | 4 | -2.082 | 3.547 | -43.93 | -40.8 |
| ALL | 724 | 72 | -0.619 | 2.26 | -12.61 | -15.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.653 бп/сделку** · n_bets 57515 · hit 0.4512 · prec@k 0.3468
- по-годовая `{"2019": -10.0, "2020": -20.0, "2021": -20.0, "2022": -10.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 61, "ic_spearman_mean": 0.0583, "ic_spearman_se": 0.0372, "n_slots_auc": 52, "auc_dir_mean": 0.5226, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.139212, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_09.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_r1_el_09-20261230

