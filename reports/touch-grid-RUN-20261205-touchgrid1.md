# touch-grid pool — RUN-20261205-touchgrid1
- created_utc: `2026-12-05T00:00:00+00:00`
- population (front dedup × 2): **57526**
- pool rows (computable): **56052**
- segment counts: `{'train': 37304, 'val': 9420, 'test': 9328}`
- grid: K_SL 8 × K_TP 12 × H 6 = **576**

## Mandatory control (frozen geometry 1.0/1.65/30)
- intersection (contract_id, day, side): **25880** (expected 25 880)
- recomputed y == frozen y: mismatch **0** (expected 0)
- barrier match: mismatch **0** (expected 0)
- base (all control rows): **0.37218** (expected 0.37218)
- pool-only rows not in frozen: 0
- **control_ok: True**
