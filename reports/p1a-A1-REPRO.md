# P1-a cross-sectional relative U' — A1-REPRO

- trial: **T-20261207-03** · plan: PLAN-20261207-goal-path · git `ef105e5`
- val_end (PIT assert): `2025-09-26` · config: `configs\train_cross_rank.yaml`
- anchors: adm pairs 10883, val T 1557, dy-balance 0.5042
- signal: carry_z_252, x_ret_21_raw · primary split: median (primary)
- coverage: 1157/1557 val T-pairs (0.7431)

## Gate (median split; primary = excess over geo-null)

| metric | value | bit |
|---|---:|---:|
| U' (absolute, reference) | 0.4609 | — |
| U0(geo) (x=0: long 0.37736, short 0.62264) | 0.4804 | — |
| excess (U' − U0geo) | -0.0195 (se 0.0145, z -1.35) | PRIMARY: day-CI [-0.0498, +0.0134] LB>0 ⇒ False |
| n_pop / n_days | 1124 / 156 | — |
| WFCV | 1/5 folds excess>0 ['-0.0730', '-0.0192', '+0.0406', '-0.0168', '-0.0387'] | ≥ 4/5 ⇒ False |
| economics | p_comp = T'_saw·U' = 0.3881; law F·((1+b_net)·p−1) = -0.053 ≥ 7.5 ⇒ False | PASS-гейт ⇒ False |
| abstention | NaN feat 400, single-pair day 33, dy=0 0 | — |

**Verdict: FAIL** — excess day-CI contains 0 (no info) -> P1-b (T-04)

## Report-only: по-year (честный знаменатель eligible-пар)

| year | n | U' |
|---|---:|---:|
| 2024 | 404 | 0.4381 |
| 2025 | 720 | 0.4736 |

## Report-only: терциль-сплит (top/bottom third, n/day≥4)

| n | U' | U0(geo) | excess | CI |
|---|---:|---:|---:|---:|
| 725 | 0.4414 | 0.4792 | -0.0378 | [-0.0799, +0.0033] |

## Report-only: одиночные фичи (rank композит = одна фича)

| variant | n | U' | U0(geo) | excess | CI |
|---|---:|---:|---:|---:|---:|
| carry_only | 1124 | 0.4600 | 0.4919 | -0.0320 | [-0.0612, -0.0007] |
| momentum_only | 1525 | 0.5252 | 0.4933 | +0.0319 | [-0.0026, +0.0641] |

## Артефакты
- decisions: `data\processed\cross_rank\v1\A1-REPRO\decisions.parquet` sha `98b70f5de0d422119fd9d067f5cae11bd8bb2ade193f3eab99ed38a69fdfd694`
- payload: sha `796aebabf3af170388de50fc11abf3d8a0d73f5707357b6c168b97d73aefe0e4` · json: `reports\p1a-A1-REPRO.json`
- воспроизведение: `.\.venv\Scripts\python.exe scripts\train_cross_rank.py --config configs/train_cross_rank.yaml --run-id A1-REPRO --repro`
