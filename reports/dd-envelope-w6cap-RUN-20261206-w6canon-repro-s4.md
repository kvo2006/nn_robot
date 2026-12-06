# DD envelope — S2 frequency-cap decision (W0.4)

run w6cap-RUN-20261206-w6canon-repro-s4 · seed 20261205 · n_rep 2000 · sha256 `3234444ca8badef12ec9bf1c3bba8a957e46fbbdedca991dbfc6535d8e427476`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months (64 with >=1 filled trade; 17 flat 0% gap months — pre-existing label/liquidity holes).

Fill (trades/month, deterministic entry under limits): N8 5.75, N13 8.48, N20 10.06, N30 10.37.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 8 | base | 5.75 | -0.1681 | -2.3659 | -3.3951 | 0.0152 | 1.2349 | -2.4086 |
| 8 | pstar | 5.75 | 2.1589 | 0.0000 | -0.3420 | 0.0000 | 1.6631 | -0.8225 |
| 13 | base | 8.48 | -0.2468 | -2.8203 | -4.0908 | 0.0463 | 1.5012 | -3.2470 |
| 13 | pstar | 8.48 | 1.9398 | -0.3125 | -1.3368 | 0.0006 | 1.9475 | -1.2871 |
| 20 | base | 10.06 | -0.2976 | -3.2248 | -4.5391 | 0.0664 | 1.6414 | -3.5957 |
| 20 | pstar | 10.06 | 1.4688 | -0.9741 | -2.1934 | 0.0036 | 1.9825 | -1.7922 |
| 30 | base | 10.37 | -0.3126 | -3.2763 | -4.7916 | 0.0685 | 1.6707 | -3.6904 |
| 30 | pstar | 10.37 | 0.9814 | -1.5233 | -2.9910 | 0.0099 | 1.8596 | -2.2774 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.5233 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
