# W6 meta-portfolio — RUN-20261206-w6canon-repro

- val_end: `2025-09-26` (test never read)
- rows train / val: 8756 / 2112
- selection: q_train=0.826058 (rate 15.0/мес) → train 610 rows / val 0 rows; meta feats 188
- MED-3 asymmetry (n/base_rate): train 610/8756 (1.0000 vs all 0.4028) | val 0/2112 (nan vs all 0.3707)
- WFCV meta>no-meta: 0/0 (>= 4/6); conformal α=0.1, q̂=nan, kept val 0; E[r|1]=nan, E[r|0]=nan
- base (always_long, val): 0.3400

## Gate (T-20261206-06, M1–M3)

| N | rate/мес | prec | EV | L_meta | L_no-meta | ΔL | null p | wfcv-fold | tier1 | tier2 | stress15 | pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|

**VERDICT: FAIL**  (degenerate: funnel degeneracy: q_train=0.8261 > val p_raw max 0.8122 -> 0 selected val rows; selected train is single-class y (n=610) - XGB not fit; no N reaches tier-1/tier-2 with stress x1.5 >= 0; wfcv 0/0; null max p nan > 0.05; funnel selected 0 val rows -> meta not evaluable)

### tier-1 (ADR-0025 paper) — M3: n ≥ 100 is HARD


### tier-2 (goal) — M1: EV ≥ 7.5/N_realized, M2: realized N


### Сontrols + capacity

- random null max p over N: — (≤ 0.05)
- controls_ok (wfcv∧null): False
- gradient spearman(EV̂,y) — / roc_auc — (kept val)


| slots | fill/мес | p5(p*) N8 | p5(p*) N13 | p5(p*) N20 | p5(p*) N30 | s2 pass |
|---|---:|---:|---:|---:|---:|---|
| 3 | 5.5556 | 0.0000 | -0.4190 | -0.9800 | -1.4837 | True |
| 4 | 5.7531 | 0.0000 | -0.3125 | -0.9741 | -1.5233 | True |
| 6 | 5.8395 | 0.0000 | -0.2848 | -0.8776 | -1.5751 | True |

EOF
