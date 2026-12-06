# DD envelope — S2 frequency-cap decision (W0.4)

run w6cap-RUN-20261206-w6canon-repro-s3 · seed 20261205 · n_rep 2000 · sha256 `6ec101370c370b3e31571baae296363208580c12e1c30350c207f0564ccb852e`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months (64 with >=1 filled trade; 17 flat 0% gap months — pre-existing label/liquidity holes).

Fill (trades/month, deterministic entry under limits): N8 5.56, N13 7.30, N20 7.99, N30 8.05.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 8 | base | 5.56 | -0.1691 | -2.3566 | -3.3824 | 0.0139 | 1.2085 | -2.4003 |
| 8 | pstar | 5.56 | 2.0858 | 0.0000 | -0.3054 | 0.0000 | 1.6504 | -0.6879 |
| 13 | base | 7.30 | -0.2156 | -2.5728 | -3.6526 | 0.0330 | 1.3880 | -2.9667 |
| 13 | pstar | 7.30 | 1.6622 | -0.4190 | -1.3538 | 0.0005 | 1.7925 | -1.2796 |
| 20 | base | 7.99 | -0.2389 | -2.7780 | -4.1600 | 0.0405 | 1.4592 | -3.1474 |
| 20 | pstar | 7.99 | 1.1638 | -0.9800 | -2.1991 | 0.0026 | 1.7321 | -1.7157 |
| 30 | base | 8.05 | -0.2495 | -2.7946 | -4.2056 | 0.0416 | 1.4624 | -3.2006 |
| 30 | pstar | 8.05 | 0.7532 | -1.4837 | -2.6657 | 0.0063 | 1.6132 | -2.1264 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.4837 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
