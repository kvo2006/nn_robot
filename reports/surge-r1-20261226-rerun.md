# surge-r1-20261226 — вложенный отбор политики judge v5 по train-фолдам (T-20261226-96)

- payload_sha256: `0495be466b814fb6f98e423bfcd69f79e43e2bb7facd75b9983fefecb3f6fe0b` · elapsed_s: 1515.1 · n_test_read: 0

- фолды: 8 purged WFCV (purge 8 / embargo 24), сетка 324

## per_fold_selection

```json
[
 {
  "fold": 1,
  "selected": {
   "k": 5,
   "dec": 0.55,
   "floor": -0.025,
   "mask": "none",
   "k_sl": 1.5
  },
  "train_mean": 0.0,
  "train_worst": 0.0,
  "train_dd": 0.0,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 2,
  "selected": {
   "k": 5,
   "dec": 0.55,
   "floor": -0.025,
   "mask": "none",
   "k_sl": 3.0
  },
  "train_mean": 0.672,
  "train_worst": -0.8,
  "train_dd": -4.54,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 3,
  "selected": {
   "k": 5,
   "dec": 0.55,
   "floor": -0.025,
   "mask": "none",
   "k_sl": 3.0
  },
  "train_mean": 1.549,
  "train_worst": -2.66,
  "train_dd": -7.58,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 4,
  "selected": {
   "k": 5,
   "dec": 0.55,
   "floor": -0.02,
   "mask": "h11",
   "k_sl": 2.0
  },
  "train_mean": 2.191,
  "train_worst": -2.56,
  "train_dd": -8.64,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 5,
  "selected": {
   "k": 5,
   "dec": 0.55,
   "floor": -0.02,
   "mask": "h11",
   "k_sl": 2.0
  },
  "train_mean": 3.031,
  "train_worst": -2.56,
  "train_dd": -8.64,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 6,
  "selected": {
   "k": 5,
   "dec": 0.65,
   "floor": -0.02,
   "mask": "h11",
   "k_sl": 2.0
  },
  "train_mean": 3.47,
  "train_worst": -2.7,
  "train_dd": -8.39,
  "train_months": 52,
  "fold_fail": false
 },
 {
  "fold": 7,
  "selected": {
   "k": 5,
   "dec": 0.65,
   "floor": -0.02,
   "mask": "h11",
   "k_sl": 2.0
  },
  "train_mean": 3.747,
  "train_worst": -2.7,
  "train_dd": -8.39,
  "train_months": 52,
  "fold_fail": false
 }
]
```

## fold_spread (4 уникальных, stable=False)

- k5/none/dec0.55/floor-0.025/ksl1.5 / k5/none/dec0.55/floor-0.025/ksl3.0 / k5/h11/dec0.55/floor-0.02/ksl2.0 / k5/h11/dec0.65/floor-0.02/ksl2.0

## OOF (per_fold_pool)

- mean 4.139 · p5 -2.78 · worst -3.22 · dd -12.69 · months 49

## val (модальный {'k': 5, 'dec': 0.55, 'floor': -0.025, 'mask': 'none', 'k_sl': 3.0})

- val-mean 4.819 · worst -3.02 · dd -9.15 · months 19

## by_year (полная траектория ≤ VAL_END)

```json
{
 "2019": {
  "mean": 2.089,
  "ev_bp": 82.0,
  "n_trades": 83
 },
 "2020": {
  "mean": 6.261,
  "ev_bp": 92.7,
  "n_trades": 296
 },
 "2021": {
  "mean": 4.096,
  "ev_bp": 131.1,
  "n_trades": 299
 },
 "2022": {
  "mean": 1.866,
  "ev_bp": 117.1,
  "n_trades": 230
 },
 "2023": {
  "mean": 2.36,
  "ev_bp": 76.2,
  "n_trades": 472
 },
 "2024": {
  "mean": 2.359,
  "ev_bp": 136.2,
  "n_trades": 358
 },
 "2025": {
  "mean": 0.434,
  "ev_bp": 83.5,
  "n_trades": 70
 }
}
```

- n_positive_years 7/7 · 5of7=True · pass_2025=True

## parity_control ok=True (3115 / 64.4 / 2.376 / -3.69 / -4.19 / -11.21)

## G1: oof_ok=False val_ok=True byyear_ok=True -> pass=False
