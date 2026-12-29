# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_05.S.npz` (key-форма, sha `3ac3997bd533…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `f0fb13b113…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.209 %/мес · r_w 4.18 бп · T 2.079 · c 14.24 бп · Ω 1.0 % · maxDD -28.82 · n 714**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.209 | -2.37 | -3.64 | -28.82 | 714 | 2.079 | 0.296 | 14.24 | 4.18 | 1.0 | 0.113 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 21 | 8 | -0.143 | 0.613 | -9.15 | -23.5 |
| 2020 | 120 | 12 | -0.979 | 1.917 | -36.86 | -34.7 |
| 2021 | 77 | 12 | -0.046 | 1.098 | 10.07 | 3.8 |
| 2022 | 83 | 12 | -0.862 | 1.302 | -51.95 | -36.5 |
| 2023 | 133 | 12 | -0.003 | 2.334 | 14.11 | 19.1 |
| 2024 | 236 | 12 | 0.638 | 4.532 | 28.31 | 13.5 |
| 2025 | 44 | 4 | 0.289 | 2.644 | 25.18 | 13.2 |
| ALL | 714 | 72 | -0.209 | 2.079 | 4.18 | -1.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.113 бп/сделку** · n_bets 34473 · hit 0.4402 · prec@k 0.2916
- по-годовая `{"2019": 30.0, "2020": -0.0, "2021": 40.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 687, "ic_spearman_mean": -0.0176, "ic_spearman_se": 0.0097, "n_slots_auc": 653, "auc_dir_mean": 0.4908, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.091045, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_05.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_r1_el_05-20261230

