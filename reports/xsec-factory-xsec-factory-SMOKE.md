# xsec-factory xsec-factory-SMOKE

- real cells: 2240 / placebo: 2240
- months 21, years 2
- gate: pass=n/a (real 0 / placebo 0)

## best passing cell
- none

## top-5 cells by primary Sharpe/mo

| # | family | transform | h | weight | condition | sharpe/mo | mean %/mo | dd p5 % | n_days |
|---|---|---|---|---|---|---:|---:|---:|---:|
| 1 | mom | minr | 1 | quint | disp_lo | 0.649883 | 0.667523 | -1.022128 | 121 |
| 2 | mom | minr | 1 | rw | disp_lo | 0.643526 | 0.753027 | -1.171883 | 121 |
| 3 | onin | rank | 3 | rw | disp_lo | 0.633241 | 0.628522 | -1.004218 | 114 |
| 4 | onin | rank | 3 | quint | disp_lo | 0.627856 | 0.481936 | -0.780749 | 114 |
| 5 | mom | rank | 1 | quint | disp_lo | 0.6182 | 0.693108 | -1.151219 | 121 |

## sync / structure
- sim window: 2022-01-18 .. 2023-09-12 (400 days)
- structure_ok: True
