# probe-plan-decompose-20261227 — декомпозиция: слот-тайминг (ADR-0058)

- payload_sha256: `0758c02383133a5761153044ab2f245dd67a1a3ed57e3fe59b2e7d5b115986cb` · n_test_read: 0

```json
{
 "generated_by": "scripts/diag/probe_plan_decompose_20261227.py",
 "dataset": "df-h1-20261220",
 "n_test_read": 0,
 "base_ev_rank1_bp": {
  "train": 140.7,
  "val": 171.9
 },
 "val_ev_rank1_by_p_decile_bp": [
  6.1,
  16.4,
  65.2,
  64.5,
  55.6,
  100.6,
  161.8,
  204.1,
  394.6,
  649.5
 ],
 "policy": {
  "k4_q0.88": {
   "mean": 3.09,
   "p5": -1.51,
   "worst": -2.66,
   "dd": -5.64,
   "n": 1120,
   "tpm": 15.56,
   "evg": 138.4,
   "cost": 0.293,
   "tr_mean": 3.637,
   "tr_worst": -2.21,
   "va_mean": 1.618,
   "va_worst": -2.66,
   "PASS": true
  },
  "k4_q0.9": {
   "mean": 2.982,
   "p5": -1.33,
   "worst": -2.67,
   "dd": -4.73,
   "n": 1015,
   "tpm": 14.1,
   "evg": 133.9,
   "cost": 0.298,
   "tr_mean": 3.404,
   "tr_worst": -2.67,
   "va_mean": 1.883,
   "va_worst": -2.53,
   "PASS": false
  },
  "k4_q0.92": {
   "mean": 2.968,
   "p5": -0.52,
   "worst": -2.1,
   "dd": -4.47,
   "n": 945,
   "tpm": 13.12,
   "evg": 134.1,
   "cost": 0.299,
   "tr_mean": 3.223,
   "tr_worst": -1.16,
   "va_mean": 2.34,
   "va_worst": -2.1,
   "PASS": false
  },
  "k4_q0.95": {
   "mean": 2.737,
   "p5": -1.42,
   "worst": -2.28,
   "dd": -5.46,
   "n": 763,
   "tpm": 10.6,
   "evg": 128.2,
   "cost": 0.276,
   "tr_mean": 3.001,
   "tr_worst": -2.28,
   "va_mean": 2.157,
   "va_worst": -2.04,
   "PASS": false
  },
  "k5_q0.88": {
   "mean": 3.284,
   "p5": -0.67,
   "worst": -2.48,
   "dd": -5.26,
   "n": 1394,
   "tpm": 19.36,
   "evg": 135.6,
   "cost": 0.321,
   "tr_mean": 3.837,
   "tr_worst": -0.8,
   "va_mean": 1.815,
   "va_worst": -2.48,
   "PASS": false
  },
  "k5_q0.9": {
   "mean": 3.116,
   "p5": -1.55,
   "worst": -2.59,
   "dd": -4.42,
   "n": 1261,
   "tpm": 17.51,
   "evg": 122.8,
   "cost": 0.327,
   "tr_mean": 3.584,
   "tr_worst": -2.59,
   "va_mean": 1.904,
   "va_worst": -2.55,
   "PASS": false
  },
  "k5_q0.92": {
   "mean": 3.045,
   "p5": -0.87,
   "worst": -2.11,
   "dd": -4.46,
   "n": 1168,
   "tpm": 16.22,
   "evg": 122.7,
   "cost": 0.338,
   "tr_mean": 3.293,
   "tr_worst": -1.14,
   "va_mean": 2.443,
   "va_worst": -2.11,
   "PASS": false
  },
  "k5_q0.95": {
   "mean": 2.865,
   "p5": -1.08,
   "worst": -2.34,
   "dd": -5.23,
   "n": 948,
   "tpm": 13.17,
   "evg": 120.3,
   "cost": 0.308,
   "tr_mean": 3.056,
   "tr_worst": -2.31,
   "va_mean": 2.493,
   "va_worst": -2.34,
   "PASS": false
  }
 },
 "payload_sha256": "0758c02383133a5761153044ab2f245dd67a1a3ed57e3fe59b2e7d5b115986cb"
}
```
