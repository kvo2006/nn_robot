# E1 событийный baseline — RUN-20261210-192322-4d4c39a

- **verdict**: `PASS`
- **ledger_version**: `ev-e1-1`
- **git_sha** 4d4c39a / generated 2026-12-10T19:23:22.225575+00:00
- train/val событий = **784** ({'train': 574, 'val': 210})

## Baseline (канон, гейт E1)
- computed: R **0.362** / hit **0.607** (train 0.322/0.624, val 0.469/0.562)
- canonical: R **0.362** / hit **0.607** (tol +-0.02/+-0.02)
- within_tolerance: {'R': True, 'hit': True} -> **pass=True**
- note: E1 baseline = re-computed canonical train/val frame (events.compute_events) -> must equal committed 0.362/0.607 within +/-0.02. Mismatch -> разбор/повтор; 2 failures -> ADR-0031 (данные).

## Издержки (в R)
- 2*commission + 2*Roll-PIT half-spread (1m shares lake, PIT window of previous 20 trading days of the name, min_valid 5)
- commission **0.0500%/сторона** (round-trip 0.1000%)
- спред 2h: mean **27.47 бп** / median 12.07 / p95 93.12
- cost_R: mean **0.2133** / median 0.1525 / p95 0.5799
- покрытие h: **0.9949** (780/784); h_na 4; gaps []
- **gross (all)**: R 0.362 / hit 0.607
- **gross (costed)**: R 0.364 / hit 0.606
- **net (costed)**: R **0.151** / hit **0.533** (train 0.535, val 0.529)
- **Q5 (costed)**: n 156, yield 10.72%, gross R 0.776/hit 0.731, net R 0.558/*hit 0.679* (train 0.697, val 0.618)
- НДФЛ 13% — отдельной строкой: НДФЛ 13 % reported SEPARATELY (never folded into R); a per-trade after-tax R would be net_R*(1-0.13) only on the aggregate financial result -- not on a per-trade R.

## Шорт-доступность (T-Invest Shares, read-only)
- as_of: **2026-12-10T19:23:22.158352+00:00**; снимок `data/processed/events_baseline/shares_tqbr_smal.snapshot.parquet` (sha aa06a3f509a620b3)
- шортуемых TQBR/SMAL : **97** (non-qual 97)
- покрытие событий: **67/138 secids**, **437/784 событий (55.74%)**
- unmatched secids: 0
- tradable (шортуемые, costed): n 433, gross R 0.233/hit 0.589, net R 0.093/hit 0.524
- note: event secid == T-Invest TQBR/SMAL ticker (dividend-ingest convention). 'shortable' = shortEnabledFlag & apiTradeAvailableFlag; 'nonqual' additionally forQualInvestorFlag==False and no required tests.

## DD (месячная, 0.4 % риска × sum(net_R))
| серия | n_мес | n_событ | mean % | p5 % | worst % | std % |
|---|---|---|---|---|---|---|
| gross_all | 64 | 784 | 1.771 | -2.856 | -5.606 | 3.576 |
| net_costed | 64 | 780 | 0.737 | -3.562 | -6.434 | 3.178 |
| net_costed_train | 48 | 570 | 0.432 | -3.465 | -6.434 | 2.535 |
| net_costed_val | 17 | 210 | 1.555 | -3.18 | -4.013 | 4.468 |
| net_costed_q5 | 31 | 156 | 1.123 | -2.051 | -4.006 | 2.169 |
| net_costed_dedup_one_trade_per_exdate | 64 | 763 | 0.681 | -3.562 | -6.434 | 3.148 |
| net_tradable_costed | 55 | 433 | 0.291 | -1.858 | -3.635 | 1.507 |
- p5(month) >= -3 % : **False** (target -3.0 %; Q5: True)
- note: monthly return = 0.4 % risk x sum(net_R) over the month's events (per-trade 0.4 %); p5 = 5th pct of monthly net returns; 'dedup' counts co-clearing (secid,d_ex) duplicates as one position (E0 note: E1 sums yields for one trade).

## Throughput
- событий: 784 -> costed 780 (`12.19`/мес; шортуемые `6.83`/мес)

## Audit (quarantine test)
- n_test_events_read_but_never_used = 293
- test_events_in_report_aggregates = 0

## Артефакты
- отчёт: `reports/event-baseline-E1.json` (payload sha 618e9577be7efd53)