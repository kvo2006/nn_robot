# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_09.S.npz` (key-форма, sha `8878e6573006…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `88ee2368be…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.178 %/мес · r_w 24.37 бп · T 1.822 · c 14.6 бп · Ω 5.84 % · maxDD -11.87 · n 719**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.178 | -2.41 | -3.15 | -11.87 | 719 | 1.822 | 0.266 | 14.6 | 24.37 | 5.84 | 7.567 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 27 | 8 | -0.206 | 0.527 | -24.39 | -44.0 |
| 2020 | 92 | 12 | -0.182 | 1.155 | -1.18 | -34.7 |
| 2021 | 70 | 12 | -0.141 | 0.936 | -0.49 | -29.7 |
| 2022 | 151 | 12 | 0.177 | 1.892 | 23.96 | 17.1 |
| 2023 | 177 | 12 | -0.386 | 2.832 | 0.96 | -12.6 |
| 2024 | 150 | 12 | 1.504 | 2.715 | 69.98 | 38.6 |
| 2025 | 52 | 4 | 0.704 | 3.144 | 36.99 | 24.6 |
| ALL | 719 | 72 | 0.178 | 1.822 | 24.37 | 1.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **7.567 бп/сделку** · n_bets 24731 · hit 0.4727 · prec@k 0.2643
- по-годовая `{"2019": 40.0, "2020": 20.0, "2021": 40.0, "2022": -20.0, "2023": 10.0, "2024": 10.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2363, "ic_spearman_mean": -0.0065, "ic_spearman_se": 0.0054, "n_slots_auc": 2267, "auc_dir_mean": 0.5022, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.07738, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_09.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_r1_el_09-20261230

