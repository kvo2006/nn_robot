# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\trend_ret_8_r1_el_09.S.npz` (key-форма, sha `22d73bd13b36…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `e40315039c…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.037 %/мес · r_w 17.44 бп · T 1.227 · c 14.43 бп · Ω 4.18 % · maxDD -16.66 · n 476**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.037 | -2.56 | -3.09 | -16.66 | 476 | 1.227 | 0.177 | 14.43 | 17.44 | 4.18 | 2.48 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 46 | 8 | 0.104 | 0.909 | 25.85 | 14.3 |
| 2020 | 167 | 12 | -0.726 | 2.518 | -14.4 | -23.8 |
| 2021 | 169 | 12 | 0.35 | 2.613 | 27.84 | 10.6 |
| 2022 | 28 | 12 | -0.458 | 0.446 | -88.33 | -21.0 |
| 2023 | 51 | 12 | 0.05 | 0.922 | 19.89 | 27.6 |
| 2024 | 11 | 12 | 0.614 | 0.172 | 370.38 | 319.0 |
| 2025 | 4 | 4 | 0.969 | 0.251 | 401.27 | 303.4 |
| ALL | 476 | 72 | 0.037 | 1.227 | 17.44 | 8.4 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **2.48 бп/сделку** · n_bets 27520 · hit 0.4744 · prec@k 0.3063
- по-годовая `{"2019": 20.0, "2020": -0.0, "2021": 30.0, "2022": -40.0, "2023": 20.0, "2024": 0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 915, "ic_spearman_mean": 0.0233, "ic_spearman_se": 0.0079, "n_slots_auc": 895, "auc_dir_mean": 0.51, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.003723, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\trend_ret_8_r1_el_09.S.npz --out reports\g5-target-20261230-scores\trend_ret_8_r1_el_09-20261230

