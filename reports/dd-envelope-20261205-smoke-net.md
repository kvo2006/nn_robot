# DD envelope — S2 frequency-cap decision (W0.4)

run 20261205-smoke-net · seed 20261205 · n_rep 200 · sha256 `266fc25b86426073b4c83b6b62ace92757990749513c377aea66ba6bc052c46d`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months.

Fill (trades/month, deterministic entry under limits): N10 6.53, N20 7.99, N30 8.05.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 10 | base | 6.53 | -0.1983 | -2.3138 | -3.2881 | 0.0328 | 1.3192 | -2.7697 |
| 10 | pstar | 6.53 | 1.9502 | -0.0270 | -1.0391 | 0.0001 | 1.7695 | -0.8735 |
| 20 | base | 7.99 | -0.2368 | -2.7668 | -4.1319 | 0.0404 | 1.4597 | -3.1330 |
| 20 | pstar | 7.99 | 1.1736 | -0.9800 | -2.1855 | 0.0028 | 1.7561 | -1.7032 |
| 30 | base | 8.05 | -0.2471 | -2.8089 | -4.1884 | 0.0405 | 1.4776 | -3.1576 |
| 30 | pstar | 8.05 | 0.7637 | -1.4418 | -2.6657 | 0.0069 | 1.6070 | -2.0874 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.4418 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
