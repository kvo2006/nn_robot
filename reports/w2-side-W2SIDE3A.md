# W2 side selector — W2SIDE3A

- predictions.parquet SHA256: `ab34c4da3806931173bac34a61200f290312e60f6b6431c08b7697b2733750c7`
- git SHA: `26741c4`
- pairs total / train / val: 10883 / 8769 / 2114
- dy rows val: 1557

## Gradient check (honesty: any usable rank signal?)

- spearman(p_raw, longwin | dy) val = 0.0258
- roc_auc(p_raw, longwin | dy) val = 0.5149

## Gate (T-20261206-02)

| criterion | value | target | ok |
|---|---|---|---|
| accuracy | 0.5042 | >= 0.62 | False |
| 95% day-CI LB | 0.4680 | >= 0.56 | False |
| L_side | 1.0083 | >= 1.20 | False |
| WFCV | 1/6 | >= 4/5 | False |
| within-day null p | 1.000 | <= 0.05 | False |
| max-cell null p | 0.005 | <= 0.05 | True |
| years strong/adequate | 1/7 | >=5 | False |
| judge EV_net | -0.2157R | > 0 | False |
| rate | 9.91/мес | >= 7.5 | True |
| stress x1.5 EV | -0.3243R | > 0 | False |

**VERDICT: FAIL**

## Features

- 33 features; ablation with_asset=True
