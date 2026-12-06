# Lift-ledger — траектория к 9 %/квартал (PLAN-20261206 W1)

Read-only: test (day > 2025-09-26) не читается.

| wave | channel | seg | base | lift | null_p | ev | ev_ci | state |
|---|---|---|---|---|---|---|---|---|
| W1-base | static side per-asset (train->val) | val | 0.3713 | 1.008 | None | None | — | DEAD (baseline #0) |
| W1-base | static side expanding-PIT (2020-2025) | train+val | 0.3699 | 0.998 | None | None | — | DEAD (baseline #0) |
| W1-base | M_* close_loc_ma21|hi (edge-bank A) | val | 0.4321 | 1.199 | None | -0.126 | [-0.398, +0.159] | NOT-VALIDATED (judge EV<0, CI contains 0) |
| W1-base | B_* b_eur_ret_21 (long) | train+val | 0.4696 | 1.27 | 0.001 | None | — | DEAD (EUR/RUB discontinued 2024-06-11) |
| W1-base | oracle side ceiling (either=0.7398) | train+val | 0.7398 | 2.0 | None | None | — | CEILING (protocol headroom) |
| W1-base | map max EV cell (0.75/3.0/H60) | train+val | 0.212 | 1.109 | None | 0.037 | — | MAP-EXHAUSTED (geometry only) |
| W2 | drift side GBDT (18 PIT, dynamic) | val | 0.5 | 1.008 | 1.0 | -0.243 | [-0.466, +0.019] | FAIL (no dynamic side signal; acc 0.5042 < 0.56) |
| W4 | multigeom-576 | val | 0.3790246212121212 | 0.9771670483725449 | 7.163457354172172e-09 | 0.042534179881327724 | [-0.38040549973872584, 0.507089350452245] | FAIL |
| W4 | multigeom-576 | val | 0.3790246212121212 | 0.9771670483725449 | 7.163457354172172e-09 | 0.042534179881327724 | [-0.38040549973872584, 0.507089350452245] | FAIL |
