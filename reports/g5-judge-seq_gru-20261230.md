# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r4-seq-20261230-scores\seq_gru.S.npz` (key-форма, sha `8244ddb2ae40…`, shape [20087, 153], n_finite 666379, CS mean 0.0) · payload `b6f15c24c8…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.182 %/мес · r_w 1.8 бп · T 1.39 · c 14.9 бп · Ω 0.43 % · maxDD -22.74 · n 501**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.182 | -2.73 | -5.57 | -22.74 | 501 | 1.39 | 0.207 | 14.9 | 1.8 | 0.43 | 6.825 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 103 | 8 | -0.015 | 2.943 | 14.38 | 32.8 |
| 2020 | 103 | 12 | -0.374 | 1.591 | -8.62 | -38.1 |
| 2021 | 73 | 12 | 0.552 | 1.2 | 60.87 | 65.9 |
| 2022 | 99 | 12 | -0.394 | 1.593 | -9.85 | 18.8 |
| 2023 | 123 | 12 | -0.866 | 1.991 | -28.59 | -24.2 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 501 | 72 | -0.182 | 1.39 | 1.8 | 6.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **6.825 бп/сделку** · n_bets 27540 · hit 0.4739 · prec@k 0.3333
- по-годовая `{"2019": -10.0, "2020": -20.0, "2021": 20.0, "2022": 30.0, "2023": 10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 429, "ic_spearman_mean": 0.039, "ic_spearman_se": 0.0119, "n_slots_auc": 414, "auc_dir_mean": 0.5222, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "e4874cd0e50cf4f12037e8b079fa138880b6f607", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.005872, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r4-seq-20261230-scores\seq_gru.S.npz --out reports\g5-r4-seq-20261230-scores\seq_gru-20261230

