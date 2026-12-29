# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_r1_el_05.S.npz` (key-форма, sha `36accfad9e21…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `14dd57cda2…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.043 %/мес · r_w 12.54 бп · T 2.328 · c 14.39 бп · Ω 3.01 % · maxDD -26.1 · n 812**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.043 | -2.74 | -3.24 | -26.1 | 812 | 2.328 | 0.335 | 14.39 | 12.54 | 3.01 | -13.189 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 4 | 8 | 0.131 | 0.117 | 126.64 | 76.4 |
| 2020 | 68 | 12 | 0.565 | 1.262 | 59.15 | 44.5 |
| 2021 | 163 | 12 | -0.443 | 2.805 | -1.4 | 4.7 |
| 2022 | 151 | 12 | -0.771 | 2.392 | -17.85 | -5.9 |
| 2023 | 175 | 12 | -0.297 | 3.043 | 4.64 | 2.7 |
| 2024 | 184 | 12 | 1.079 | 3.221 | 47.88 | 27.6 |
| 2025 | 67 | 4 | -1.433 | 3.506 | -26.48 | -3.4 |
| ALL | 812 | 72 | -0.043 | 2.328 | 12.54 | 10.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.189 бп/сделку** · n_bets 57598 · hit 0.4483 · prec@k 0.3464
- по-годовая `{"2019": -0.0, "2020": -20.0, "2021": -30.0, "2022": -0.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 50, "ic_spearman_mean": 0.0336, "ic_spearman_se": 0.0381, "n_slots_auc": 46, "auc_dir_mean": 0.5033, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.244423, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_r1_el_05.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_r1_el_05-20261230

