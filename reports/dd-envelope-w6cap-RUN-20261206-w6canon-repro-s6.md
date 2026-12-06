# DD envelope — S2 frequency-cap decision (W0.4)

run w6cap-RUN-20261206-w6canon-repro-s6 · seed 20261205 · n_rep 2000 · sha256 `b229ac14188caa3b2813501d89085fc9c183a5daedcb518f7a950edd651568e3`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months (64 with >=1 filled trade; 17 flat 0% gap months — pre-existing label/liquidity holes).

Fill (trades/month, deterministic entry under limits): N8 5.84, N13 9.04, N20 12.84, N30 14.77.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 8 | base | 5.84 | -0.1751 | -2.3727 | -3.3926 | 0.0154 | 1.2424 | -2.4125 |
| 8 | pstar | 5.84 | 2.1924 | 0.0000 | -0.3125 | 0.0000 | 1.6615 | -0.8268 |
| 13 | base | 9.04 | -0.2663 | -3.1092 | -4.3784 | 0.0530 | 1.5529 | -3.3844 |
| 13 | pstar | 9.04 | 2.0608 | -0.2848 | -1.3480 | 0.0005 | 2.0008 | -1.2956 |
| 20 | base | 12.84 | -0.3780 | -3.6711 | -5.2922 | 0.0947 | 1.8523 | -4.1233 |
| 20 | pstar | 12.84 | 1.8698 | -0.8776 | -2.2453 | 0.0045 | 2.2630 | -1.9688 |
| 30 | base | 14.77 | -0.4369 | -4.0768 | -5.8571 | 0.1051 | 1.9987 | -4.5829 |
| 30 | pstar | 14.77 | 1.4084 | -1.5751 | -3.1021 | 0.0118 | 2.2835 | -2.5780 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.5751 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
