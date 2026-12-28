# SURGE-3 кандидат-2: цепочка подзадач (T-20261228-104)

- **Составной скор** `G = sign(gbdt70_cs) * c`, c = CS-rank[0,1] по `conviction = rank(p_tp)*w_inplay*w_mag` (w_inplay = 1[rank(p_inplay)>=0.5], w_mag = 0.5+0.5*rank(p_mag)).
- **Кирпичи** (re-trained, канон-детерминизм): p_tp=S4 (spw 12.8005), p_inplay=S2 (q90_train 3.543 %), p_mag=S6 spw=1.0, qv_pred=S8 (aux), rv_next=S1 (aux). Направление — из frozen gbdt70 (S7 FAIL).
- **Покрытие**: OOF (фолды 1..7) ∪ final-val; GAP (train, day>2023-09-12) → NaN (207601 строк / 207601 ячеек).
- **Порог**: q85 = 0.587032 (0.85-квантиль p_tp по OOF-train, PIT).
- **git**: артефакт `surge-cand2-chain-20261228-vrfy.S.npz`; payload f1c4bee5279f8423…
- **test**: n_test=0 (ADR-0044); строкам > VAL_END = 0.

## Якоря кирпичей (пасхальные метрики ретрейна vs лестничные отчёты)
- **s1** — oof_r2: rep=0.6544 / meas=0.6544, oof_rankic: rep=0.8194 / meas=0.8194, val_r2: rep=0.5272 / meas=0.5272, val_rankic: rep=0.7639 / meas=0.7639
- **s2** — oof_p5: rep=0.3348 / meas=0.3348, oof_auc: rep=0.843 / meas=0.843, val_p5: rep=0.3341 / meas=0.3341, val_auc: rep=0.7577 / meas=0.7577
- **s4** — spw: rep=12.8005 / meas=12.8005, oof_auc: rep=0.7683 / meas=0.7683, val_auc: rep=0.7532 / meas=0.7532
- **s6** — spw: rep=1.0 / meas=1.0, oof_auc: rep=0.557 / meas=0.557, val_auc: rep=0.5391 / meas=0.5391
- **s8** — oof_rankic: rep=0.4095 / meas=0.4095, oof_r2: rep=0.0909 / meas=0.0909, val_rankic: rep=0.4419 / meas=0.4419

## Покрытие и статистика G
- Клетки покрытия: 938041 (OOF 667297 / val 270744).
- Слоты с >=4/>=5 имён покрытия: 15425/15425; val: 3427/3427.
- G ненулевых ячеек: 134449, mean|G| = 0.12511, share_nonzero = 0.1433.

## Cluster-превью (val top-5; НЕ гейт)
- mean_top1_share = 0.9272, max = 1.0, p90 = 1.0, distinct_clusters mean = 1.345.

## Воспроизведение
```powershell
./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-a
./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-b
copy /Y reports/surge-cand2-chain-20261228-a.S.npz reports/surge-cand2-chain-20261228.S.npz
```
- Приёмка: `tests/test_surge_cand2_chain_20261228.py` (light) + NNR_HEAVY=1.