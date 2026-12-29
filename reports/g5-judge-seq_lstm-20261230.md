# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r4-seq-20261230-scores\seq_lstm.S.npz` (key-форма, sha `950cddfb121d…`, shape [20087, 153], n_finite 666379, CS mean -0.0) · payload `67efc40e0f…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.288 %/мес · r_w -4.74 бп · T 1.393 · c 15.94 бп · Ω -1.14 % · maxDD -31.48 · n 489**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.288 | -2.89 | -3.17 | -31.48 | 489 | 1.393 | 0.222 | 15.94 | -4.74 | -1.14 | 5.962 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 39 | 8 | 0.312 | 1.056 | 45.47 | 38.2 |
| 2020 | 168 | 12 | 0.411 | 2.935 | 29.96 | 14.4 |
| 2021 | 139 | 12 | -0.118 | 2.471 | 11.16 | 22.3 |
| 2022 | 75 | 12 | -1.284 | 1.134 | -97.29 | -67.1 |
| 2023 | 68 | 12 | -0.946 | 1.111 | -69.18 | -62.8 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 489 | 72 | -0.288 | 1.393 | -4.74 | -4.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **5.962 бп/сделку** · n_bets 29035 · hit 0.4693 · prec@k 0.3367
- по-годовая `{"2019": 0.0, "2020": -20.0, "2021": 20.0, "2022": 20.0, "2023": 20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 430, "ic_spearman_mean": -0.0, "ic_spearman_se": 0.0134, "n_slots_auc": 414, "auc_dir_mean": 0.5042, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "e4874cd0e50cf4f12037e8b079fa138880b6f607", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.007005, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r4-seq-20261230-scores\seq_lstm.S.npz --out reports\g5-r4-seq-20261230-scores\seq_lstm-20261230

