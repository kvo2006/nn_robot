# E2 LP-Event-Net (OOF)

- run_id: `RUN-20261211-024718-ev2net` (git 6c8e38008a3a0fb228d76c9424fa2eb575c32483)
- model_version: ev-e2-net-1
- dataset_run: RUN-20261210-E2DS2
- kernel: {'cuda': True, 'name': 'NVIDIA GeForce RTX 5060 Ti', 'capability': [12, 0], 'memory_gb': 15.9}
- kill_ev_low: 0.5; kill_triggered: True

## Chosen config: `b1.0_main`

- n 47 | hit 0.2128 | EV 0.0149 | ECE 0.3252 | CI LB -0.1754
- gate bits {'hit': False, 'ev': False, 'n': False, 'ece': False, 'ci_lb': False, 'delta_blind': False, 'placebo': True} → **verdict False**
- placebo {'real_hit': 0.2128, 'q99': 0.2128, 'null_mean': 0.2128, 'p': 1.0}

## Все 20 конфигов (нет post-hoc re-выбора)

| config | n | hit | EV | ECE | CI_LB | blind | placebo real/q99 | lgbm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `b1.0_main` | n 47 | hit 0.2128 | EV 0.0149 | ECE 0.3252 | CI_LB -0.1754 | blind -0.0736 | placebo 0.2128/0.2128 | lgbm n85 EV-0.0705 | False |
| `b1.0_eve` | n 44 | hit 0.2955 | EV -0.1383 | ECE 0.2474 | CI_LB -0.4169 | blind -0.0829 | placebo 0.2955/0.2955 | lgbm n72 EV-0.0942 | False |
| `b1.5_main` | n 145 | hit 0.131 | EV -0.0608 | ECE 0.3182 | CI_LB -0.1959 | blind -0.0166 | placebo 0.131/0.131 | lgbm n64 EV0.0801 | False |
| `b1.5_eve` | n 145 | hit 0.1931 | EV -0.1173 | ECE 0.2555 | CI_LB -0.2821 | blind -0.0664 | placebo 0.1931/0.1931 | lgbm n52 EV0.0268 | False |
