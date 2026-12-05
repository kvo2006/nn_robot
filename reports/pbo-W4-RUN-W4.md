# PBO / selection-bias audit — W4 (RUN-W4)

- run_id: `RUN-W4` · model: `n/a` · segment: `n/a`
- input: sha256 `6178ab2a771028c5…` · git_sha: `f1f48ea`
- seed 42 · n_trials(perm) 1000 · n_deflation 91 (TRIALS.md)

## Candidate (judge v2, val)

| metric | value |
|---|---|
| precision@k (=hit rate) | 0.2903 |
| n_hits / n_selected | 27 / 93 |
| wilson_lb_95 (recomputed) | 0.2079 |
| wilson_lb_95 (reported) | 0.2079 |
| ev_net (c_R) | -0.2944 R |
| auc_pr | 0.3763 |
| rate (trades/month) | 9.9137 |

## Controls (null) and lift

| control | value |
|---|---|
| random@rate mean ± std | 0.344086 ± 0.028245 (n_pick=93) |
| always_long precision | 0.3400 |
| **z(precision)** | -1.903 |
| **p(precision, one-sided)** | 0.971510 |
| z(auc_pr) | n/a |
| p(auc_pr, one-sided) | n/a |

## W2 acceptance gates (report-only)

| gate | result |
|---|---|
| hit >= 0.70 | no |
| EV >= +0.75R | no |
| Wilson LB >= 0.60 (diagnostic) | no |
| trigger 7.5–10 trades/month | yes |
| **clears W2 acceptance** | no |

## Deflated Sharpe — n/a
- reason: no n_obs available (supply --n-obs or meta.n_obs)

## Deflated AUC-PR (P9-B §3.2 order statistic)

| stat | value |
|---|---|
| AUC-PR obs | 0.3763 |
| N trials | 91 |
| null mu0 / sigma | 0.10000 / 0.03100 |
| **E[max|N] = mu0+σ·zbar(N)** | **0.1774** |
| **P(obs beats max of N noise)** | **0.000000** |
| beats E[max] | yes |

## Verdict (report-only; decision is the orchestrator's)

- report-only; decision is the orchestrator's
