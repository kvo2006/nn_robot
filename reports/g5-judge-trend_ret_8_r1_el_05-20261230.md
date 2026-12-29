# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\trend_ret_8_r1_el_05.S.npz` (key-форма, sha `0667f4828bfd…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `e14905321f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.021 %/мес · r_w 16.16 бп · T 1.182 · c 14.39 бп · Ω 3.88 % · maxDD -19.36 · n 460**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.021 | -2.68 | -3.09 | -19.36 | 460 | 1.182 | 0.17 | 14.39 | 16.16 | 3.88 | 2.573 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 45 | 8 | 0.166 | 0.859 | 33.77 | 16.0 |
| 2020 | 152 | 12 | -1.062 | 2.293 | -31.95 | -31.6 |
| 2021 | 168 | 12 | 0.398 | 2.591 | 29.75 | 10.2 |
| 2022 | 29 | 12 | -0.306 | 0.456 | -52.86 | 32.5 |
| 2023 | 51 | 12 | 0.049 | 0.922 | 19.66 | 27.4 |
| 2024 | 11 | 12 | 0.614 | 0.172 | 370.34 | 319.0 |
| 2025 | 4 | 4 | 0.969 | 0.251 | 401.22 | 303.4 |
| ALL | 460 | 72 | 0.021 | 1.182 | 16.16 | 10.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **2.573 бп/сделку** · n_bets 27575 · hit 0.4746 · prec@k 0.3084
- по-годовая `{"2019": 20.0, "2020": -0.0, "2021": 30.0, "2022": -30.0, "2023": 20.0, "2024": 10.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 905, "ic_spearman_mean": 0.0215, "ic_spearman_se": 0.008, "n_slots_auc": 885, "auc_dir_mean": 0.5093, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.003738, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\trend_ret_8_r1_el_05.S.npz --out reports\g5-target-20261230-scores\trend_ret_8_r1_el_05-20261230

