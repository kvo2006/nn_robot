# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_05.S.npz` (key-форма, sha `efff591e7fe0…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `449c8685be…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.109 %/мес · r_w 20.59 бп · T 1.768 · c 14.42 бп · Ω 4.94 % · maxDD -18.46 · n 699**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.109 | -2.53 | -2.89 | -18.46 | 699 | 1.768 | 0.255 | 14.42 | 20.59 | 4.94 | 6.546 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 27 | 8 | -0.134 | 0.499 | -12.31 | -36.8 |
| 2020 | 91 | 12 | -0.183 | 1.145 | -1.54 | -35.3 |
| 2021 | 67 | 12 | -0.609 | 0.902 | -53.14 | -54.8 |
| 2022 | 126 | 12 | -0.414 | 1.571 | -11.89 | -6.3 |
| 2023 | 174 | 12 | -0.088 | 2.757 | 11.22 | -6.3 |
| 2024 | 158 | 12 | 1.87 | 2.789 | 81.5 | 59.0 |
| 2025 | 56 | 4 | 0.499 | 3.333 | 29.4 | 17.2 |
| ALL | 699 | 72 | 0.109 | 1.768 | 20.59 | 0.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **6.546 бп/сделку** · n_bets 24666 · hit 0.4713 · prec@k 0.2625
- по-годовая `{"2019": 40.0, "2020": 20.0, "2021": 40.0, "2022": -20.0, "2023": 10.0, "2024": 10.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2367, "ic_spearman_mean": -0.0075, "ic_spearman_se": 0.0054, "n_slots_auc": 2272, "auc_dir_mean": 0.5023, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.077388, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_05.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_05-20261230

