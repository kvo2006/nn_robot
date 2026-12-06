# W1 lift harness — block RN · side short (W1-RN-ALL-short)

seed 20261203 · n_perm 999 · wfcv 5 folds (purge 30/embargo 5) · 3 features / 12 cells (9 accept) · train 1400 / val 299 / test 299 days · search 700 / confirm 999 · git b0f5aa5 · json sha256 406bf902938bbcbf8f126b3bfe22c9c6da110a6b28d0acdb060b9328ed95c00a

## Confirm — global base_cost_ok 0.37351859419697586 (n_pool_cost_ok 4894, base_all 0.3457796852646638)

| feature | bin | n | n_cost_ok | base_cost_ok | lift | p(perm) | wfcv pos/comp | gate |
|---|---|---|---|---|---|---|---|---|
| q_rn_long | lo | 1820 | 1537 | 0.38386467143786596 | 1.0276989617160373 | 0.159 | 4/5 |  |
| q_rn_long | mid | 1450 | 913 | 0.3833515881708653 | 1.0263253131883014 | 0.26 | 1/5 |  |
| q_rn_long | hi | 2527 | 1256 | 0.35111464968152867 | 0.940019198873852 | 0.964 | 2/5 |  |
| q_rn_long | _na | 1193 | 1188 | 0.37626262626262624 | 1.0073464403333112 | - | - |  |
| q_rn_short | lo | 1855 | 1587 | 0.38437303087586644 | 1.0290599634061763 | 0.154 | 4/5 |  |
| q_rn_short | mid | 1437 | 888 | 0.37725225225225223 | 1.0099959094762159 | 0.409 | 1/5 |  |
| q_rn_short | hi | 2505 | 1231 | 0.35418359057676685 | 0.9482354990605564 | 0.945 | 2/5 |  |
| q_rn_short | _na | 1193 | 1188 | 0.37626262626262624 | 1.0073464403333112 | - | - |  |
| q_rn_ratio | lo | 2063 | 1098 | 0.3907103825136612 | 1.0460265930097692 | 0.098 | 3/5 |  |
| q_rn_ratio | mid | 1809 | 1030 | 0.34757281553398056 | 0.9305368485904273 | 0.977 | 1/5 |  |
| q_rn_ratio | hi | 1916 | 1574 | 0.3767471410419314 | 1.008643604080532 | 0.378 | 3/5 |  |
| q_rn_ratio | _na | 1202 | 1192 | 0.37583892617449666 | 1.0062120922855506 | - | - |  |

## Max-cell permutation null (confirm, accept cells)

- observed max base_cost_ok: 0.3907103825136612
- null: mean 0.39010767322901196 · std 0.008392011858079676 · q50 0.38963963963963966 · q90 0.40194174757281553 · q95 0.40437158469945356 · q99 0.411660990708986
- empirical p: 0.452

## Verdict

- block_accepted: False
- passing cells: 0 (none)

