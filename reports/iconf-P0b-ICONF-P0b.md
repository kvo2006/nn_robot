# P0-b intraday entry-confirmation — ICONF-P0b

- trial: **T-20261207-02** · plan: PLAN-20261207-goal-path · git `650767e`
- val_end (PIT assert): `2025-09-26` · config: `configs\train_intraday_confirm.yaml`
- anchors: adm pairs 10883, val T 1557, dy-balance 0.5042

## Coverage (val T-pairs)

| k | val_T | covered | rate | abstain no-bars | abstain ret=0 | honest pop | unfiltered U' | unfiltered n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1557 | 1553 | 0.9974 | 4 | 15 | 1147 | 0.6951 | 1538 |
| 2 | 1557 | 1549 | 0.9949 | 8 | 5 | 730 | 0.7811 | 1544 |
| 3 | 1557 | 1548 | 0.9942 | 9 | 1 | 462 | 0.8449 | 1547 |

## Gate (primary k=1, honest population `T & adm_30 & val & dec!=0 & rd>k`)

| bit | value | target | ok |
|---|---:|---:|---:|
| U' | 0.6330 | ≥ 0.55 | True |
| day-CI LB | 0.5979 | > 0.50 | True |
| acc_naive (train-pinned, same rows) | 0.5048 (side +1) | — | — |
| ΔL | 0.2539 | ≥ 0.05 | True |
| within-day null p | 0.0010 | ≤ 0.05 | True |
| WFCV | 5/5 (fold U' ['0.669', '0.606', '0.710', '0.583', '0.614']) | ≥ 4/5 | True |
| n_pop | 1147 | — | — |

**Verdict: PASS** (PASS: все биты; PARTIAL: 0.52≤U'<0.55 и LB>0.50; иначе FAIL)

## By-year (primary honest population)

| year | n | U' |
|---|---:|---:|
| 2024 | 535 | 0.4860 |
| 2025 | 1022 | 0.4560 |

## Composite reference (report-only, не гейт)
- T' (saw, W0.5) = 0.8421; U' (этот шаг) = 0.6330 ⇒ p = T'·U' = 0.5330
- закон F·((1+b_net)·p−1) ≥ 7.5 (F = honest fill @8 слотов 17.62/мес): 6.508 ⇒ НЕ достигнут

## Артефакты
- decisions: `data\processed\intraday_confirm\v1\ICONF-P0b\decisions.parquet` sha `90bfbb4775d94613e8193faf8420f45e43ed869614ec2b4f2bd435eef8b35f7b`
- payload: sha `b9d9f04da5f6daa5edcb38f23868da6531e53b5a256deed2138a9b7792b1afd7` · json: `reports\iconf-P0b-ICONF-P0b.json`
- воспроизведение: `.\.venv\Scripts\python.exe scripts\train_intraday_confirm.py --config configs/train_intraday_confirm.yaml --run-id ICONF-P0b --repro`
