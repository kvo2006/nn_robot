# DD envelope — S2 frequency-cap decision (W0.4)

run DECOMP-W0-s8 · seed 20261205 · n_rep 2000 · sha256 `614a5d5c39f7081d7a8180aa0da231644295827d8f01e2be351486ebf2848e16`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months (64 with >=1 filled trade; 17 flat 0% gap months — pre-existing label/liquidity holes).

Fill (trades/month, deterministic entry under limits): N8 5.91, N13 9.12, N20 13.35, N30 17.62.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 8 | base | 5.91 | -0.1782 | -2.3769 | -3.3952 | 0.0153 | 1.2488 | -2.4110 |
| 8 | pstar | 5.91 | 2.2204 | 0.0000 | -0.2963 | 0.0000 | 1.6690 | -0.8257 |
| 13 | base | 9.12 | -0.2740 | -3.2485 | -4.4431 | 0.0540 | 1.5654 | -3.4039 |
| 13 | pstar | 9.12 | 2.0749 | -0.2882 | -1.3526 | 0.0004 | 1.9994 | -1.2956 |
| 20 | base | 13.35 | -0.3992 | -3.7409 | -5.3830 | 0.1020 | 1.8899 | -4.2495 |
| 20 | pstar | 13.35 | 1.9346 | -0.9344 | -2.2646 | 0.0044 | 2.2967 | -1.9806 |
| 30 | base | 17.62 | -0.5306 | -4.4580 | -6.4373 | 0.1325 | 2.1855 | -5.0631 |
| 30 | pstar | 17.62 | 1.6612 | -1.4740 | -3.3441 | 0.0141 | 2.5201 | -2.7448 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.4740 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
