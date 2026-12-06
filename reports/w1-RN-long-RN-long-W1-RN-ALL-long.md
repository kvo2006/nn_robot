# W1 lift harness — block RN · side long (W1-RN-ALL-long)

seed 20261203 · n_perm 999 · wfcv 5 folds (purge 30/embargo 5) · 3 features / 12 cells (9 accept) · train 1400 / val 299 / test 299 days · search 700 / confirm 999 · git b0f5aa5 · json sha256 b7d976c454796d2bfec7bf20ba1f0ff3fc85648bfba1d45f7aa9c2dbd1f754ee

## Confirm — global base_cost_ok 0.36036772216547497 (n_pool_cost_ok 4895, base_all 0.39012875536480685)

| feature | bin | n | n_cost_ok | base_cost_ok | lift | p(perm) | wfcv pos/comp | gate |
|---|---|---|---|---|---|---|---|---|
| q_rn_long | lo | 1820 | 1537 | 0.3162003903708523 | 0.8774381580869173 | 1.0 | 1/5 |  |
| q_rn_long | mid | 1450 | 913 | 0.35815991237677985 | 0.9938734529956561 | 0.589 | 5/5 |  |
| q_rn_long | hi | 2527 | 1257 | 0.38663484486873506 | 1.0728897764356338 | 0.017 | 4/5 |  |
| q_rn_long | _na | 1193 | 1188 | 0.39141414141414144 | 1.0861520534139582 | - | - |  |
| q_rn_short | lo | 1855 | 1587 | 0.3144297416509137 | 0.8725247082659991 | 1.0 | 1/5 |  |
| q_rn_short | mid | 1437 | 888 | 0.3738738738738739 | 1.0374788053359483 | 0.2 | 5/5 |  |
| q_rn_short | hi | 2505 | 1232 | 0.37987012987012986 | 1.0541180758017492 | 0.056 | 4/5 |  |
| q_rn_short | _na | 1193 | 1188 | 0.39141414141414144 | 1.0861520534139582 | - | - |  |
| q_rn_ratio | lo | 2063 | 1099 | 0.3575978161965423 | 0.9923136679603597 | 0.6 | 3/5 |  |
| q_rn_ratio | mid | 1809 | 1030 | 0.38932038834951455 | 1.080342007353103 | 0.019 | 4/5 |  |
| q_rn_ratio | hi | 1916 | 1574 | 0.3202033036848793 | 0.8885460156108187 | 1.0 | 1/5 |  |
| q_rn_ratio | _na | 1202 | 1192 | 0.39093959731543626 | 1.0848352204416443 | - | - |  |

## Max-cell permutation null (confirm, accept cells)

- observed max base_cost_ok: 0.38932038834951455
- null: mean 0.37661206849933676 · std 0.008203380559680592 · q50 0.3757281553398058 · q90 0.3871753246753247 · q95 0.3907910511826174 · q99 0.4009411353100673
- empirical p: 0.07

## Verdict

- block_accepted: False
- passing cells: 0 (none)

