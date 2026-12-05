# DD envelope — S2 frequency-cap decision (W0.4)

run 20261205-smoke · seed 20261205 · n_rep 50 · sha256 `a59ab676f492f2f220992e9f98af4fc126fe8f6c3cc5138cdf6b96c3fd3a2fe9`

Control (frozen 1.0/1.65/H30): base_cost_ok 0.367936 · b_net 1.569043 · throughput 10.868/мес · quarter -0.7141 % (monthly -0.2380 %).

Pool: 14634 cost-ok train+val rows, base 0.367842 · loss pool n 9251, mean r -0.9745 · 81 calendar months.

Fill (trades/month, deterministic entry under limits): N10 6.53, N20 7.99, N30 8.05.

| N | p | fill/мес | mean month % | p5 month % | p1 month % | P(month<-3 %) | sd % | p5 intra-DD % |
|---|---|---|---|---|---|---|---|---|
| 10 | base | 6.53 | -0.0262 | -2.1400 | -2.9967 | 0.0101 | 1.3172 | -2.5400 |
| 10 | pstar | 6.53 | 2.0867 | 0.0000 | -0.8200 | 0.0000 | 1.8466 | -0.8000 |
| 20 | base | 7.99 | -0.0039 | -2.4200 | -3.7600 | 0.0259 | 1.4760 | -2.8110 |
| 20 | pstar | 7.99 | 1.3590 | -0.8000 | -1.7400 | 0.0012 | 1.8120 | -1.4800 |
| 30 | base | 8.05 | -0.0125 | -2.4200 | -3.4800 | 0.0200 | 1.3989 | -2.7000 |
| 30 | pstar | 8.05 | 0.9953 | -1.3302 | -2.3211 | 0.0032 | 1.7069 | -1.8800 |

S2 acceptance (p5 month >= -3% at p=p*, N=30): **PASS** (p5 -1.3302 %).

Note: the PROMPT payoff model uses a gross +k_tp win and empirical y=0 losses, so base-case EV/mean month is systematically less negative than the map formula p(1+b_net)-1; capacity (fill ~ throughput ~ 10.9) binds at every N target, so N=20/30 do not add trades -- the pool cannot support a higher rate under the 3-position/1-cluster rules.

EOF
