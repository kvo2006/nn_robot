# xsec-factory xsec-factory-W1CANON2

- real cells: 2240 / placebo: 2240
- months 93, years 8
- gate: pass=False (real 0 / placebo 0)

## best passing cell
{
  "index": 1844,
  "family": "risk",
  "transform": "tz",
  "h": 10,
  "weight": "quint",
  "condition": "reg3",
  "costs": {
    "0.001": {
      "n_days": 53,
      "mean_mo_pct": 0.013112,
      "sd_mo_pct": 0.076258,
      "sharpe_mo": 0.171941,
      "t": 1.658136,
      "q_pct": 0.039336,
      "dd_p5_pct": -0.112333,
      "pos_month_frac": 0.086022,
      "turnover_daily": 0.081562
    },
    "0.0007": {
      "n_days": 53,
      "mean_mo_pct": 0.014506,
      "sd_mo_pct": 0.079413,
      "sharpe_mo": 0.18267,
      "t": 1.761603,
      "q_pct": 0.043519,
      "dd_p5_pct": -0.116128,
      "pos_month_frac": 0.086022,
      "turnover_daily": 0.081562
    }
  },
  "years": {
    "2016": 0.0,
    "2017": 0.0,
    "2018": 0.0,
    "2019": 0.0,
    "2020": 0.007779,
    "2021": 0.010295,
    "2022": -0.000971,
    "2023": -0.000585
  },
  "sharpe_mo": 0.171941,
  "deflated_lb_pct": -0.014538,
  "ci_low_pct": -0.000475,
  "ci_high_pct": 0.029667
}

## top-5 cells by primary Sharpe/mo

| # | family | transform | h | weight | condition | sharpe/mo | mean %/mo | dd p5 % | n_days |
|---|---|---|---|---|---|---:|---:|---:|---:|
| 1 | mom | minr | 1 | quint | reg1 | 0.260198 | 0.202486 | -1.077652 | 304 |
| 2 | mom | minr | 1 | rw | reg1 | 0.243475 | 0.204286 | -1.175941 | 304 |
| 3 | mom | minr | 1 | rw | disp_lo | 0.227081 | 0.126554 | -0.790215 | 247 |
| 4 | pos | z | 10 | quint | reg3 | 0.226493 | 0.03341 | -0.209242 | 53 |
| 5 | mom | minr | 1 | quint | disp_lo | 0.22481 | 0.103929 | -0.656547 | 247 |

## sync / structure
- sim window: 2016-01-04 .. 2023-09-12 (1925 days)
- structure_ok: True
