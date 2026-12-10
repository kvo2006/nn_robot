# E0 событийный леджер — RUN-20261210-165452-83b8f93

- **verdict**: `PASS`
- **ledger_version**: `ev-e0-1`
- **git_sha** 83b8f93 / generated 2026-12-10T16:54:52.707878+00:00
- **inputs**: dividends `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`, panel `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **canonical**: `reports/verify-events-LPNET-20261210.json` (reconcile pass=True, issues=0)

## Вселенная
- n_raw_events = **1157** (raw seg {'train': 628, 'test': 293, 'val': 236})
- mask BEFORE aggregation: tv = **784** ({'train': 574, 'val': 210})
- n_unique_secid (tv) = 138
- mean gap at d_ex = -1.14 %; mean dyield = 5.04 %

## Квинтили yield (train/val only)
| q | n | yield % | R | CI95 | hit | R_train | R_val | hit_train | hit_val |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 157 | 1.25 | 0.275 | [0.081, 0.463] | 0.592 | 0.217 | 0.412 | 0.6 | 0.574 |
| 2 | 157 | 2.65 | 0.069 | [-0.19, 0.305] | 0.51 | -0.081 | 0.478 | 0.513 | 0.5 |
| 3 | 156 | 4.24 | 0.227 | [-0.016, 0.465] | 0.59 | 0.103 | 0.533 | 0.577 | 0.622 |
| 4 | 158 | 6.37 | 0.462 | [0.245, 0.701] | 0.614 | 0.574 | 0.152 | 0.655 | 0.5 |
| 5 | 156 | 10.72 | 0.776 | [0.526, 1.026] | 0.731 | 0.757 | 0.844 | 0.762 | 0.618 |

## All (train/val)
- R **0.362** / hit **0.607**  (train 0.322/0.624, val 0.469/0.562)
- Spearman(dyield, R) = **0.1403**
- placebo: real 0.776 vs mean 0.499 / q95 0.623 / p_real_ge **0.002**

## Yield-фильтр (артефактов)
- bounds 0.003 < yield < 0.2: pre 864 -> dropped 80 (<=min 66, >=max 14)

## Аудит дубликатов
- (secid,d_ex) groups: raw 23 / trainval 17; co-clearing 16; true lake dup 1
- note: Канонический воспроизвёд все 784 строки без дедупликации (как committed JSON). 16 групп (secid,d_ex) — это ДВЕ РАЗНЫЕ дивиденды (regular+special), приходящиеся на одну отсечку (легитимно; E1 суммирует yields для одной сделки); 1 группа — истинный дубликат лейка (AQUA 2024-07-08).

## Календарные заглушки
- rebalance: BLOCKED-for-data (0)
- expiry: BLOCKED-for-data (0)

## Audit (quarantine test)
- n_test_events_read_but_never_used = 293 (after yield filter 285)
- test_events_in_report_aggregates = 0
- note: test rows are read from the lake/panel but NEVER enter any statistic/report aggregate: segment mask is applied before any aggregation.

## Record-date audit (справочно, не каноническая статистика)
- mean gap_rd = -1.19 % (n 784)
- record_date == d_ex in 699/784, == d_lb in 12
- note: audit-only, not a canonical statistic. In the frozen lake record_date coincides with d_ex for 699/784 and equals d_lb for 12; the rest are calendar-adjacent (often non-trading, e.g. the day after d_ex). Mapping record_date at-or-after the panel days with the same pre gives mean_gap_rd ~ -1.2 % ~ the d_ex gap (-1.14 %) -- it does NOT reproduce the withdrawn '+0.25 % on record_date' of div_trainval.py (superseded record-date mapping; intentionally not reproduced).


## Артефакты
- events.parquet: `data/processed/events/RUN-20261210-165452-83b8f93/events.parquet` (sha 1e77e246c7637129860a429738d7765b0f9731fa9f21edb8da17a6c8d486d05c)
- manifest.json: `data/processed/events/RUN-20261210-165452-83b8f93/manifest.json` (sha 98aab07e8140b1e5d3ca2bfc0c3aec07da2458e2389bb806e7f5343c758a675e)