# DD envelope — S2 frequency-cap decision (W0.4)

run RUN-20261205-ddenv1 · seed 20261205 · n_rep 2000 · sha256 `fb4539c5e3b69c2c29bb356a8ef0795ad5859ba004e9d57332379d5956b5a0b1`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months (64 with >=1 filled trade; 17 flat 0% gap months — pre-existing label/liquidity holes).

Fill (trades/month, deterministic entry under limits): N10 6.53, N20 7.99, N30 8.05.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 10 | base | 6.53 | -0.1971 | -2.2838 | -3.2881 | 0.0316 | 1.3121 | -2.7518 |
| 10 | pstar | 6.53 | 1.9554 | -0.0247 | -0.9404 | 0.0001 | 1.7611 | -0.8727 |
| 20 | base | 7.99 | -0.2398 | -2.8023 | -4.1600 | 0.0420 | 1.4618 | -3.1838 |
| 20 | pstar | 7.99 | 1.1631 | -1.0762 | -2.1991 | 0.0023 | 1.7403 | -1.7173 |
| 30 | base | 8.05 | -0.2394 | -2.7780 | -4.1884 | 0.0406 | 1.4642 | -3.1645 |
| 30 | pstar | 8.05 | 0.7582 | -1.4753 | -2.6657 | 0.0064 | 1.6186 | -2.1192 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.4753 %).

Note: the map's returns_quarter_pct/throughput use the **net** EV formula p(1+b_net)-1 with the idealized throughput 3*21/hold (= 10.87/мес). The envelope uses pooled per-month Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss -> empirical y=0 r_multiple, default per-trade netting `r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives the PROMPT-literal variant). Fill here is the honest greedy sequential capacity under the <=3-position / <=1-per-cluster / monthly cap rules, and is LOWER than the map's idealized throughput, so base mean month is slightly more negative than the map's projection and the DD tail is conservative. The pool cannot physically fill N=20/30 under the portfolio rules (capacity ~8/мес), so the frequency-cap question is decided on the reachable fill.

EOF
