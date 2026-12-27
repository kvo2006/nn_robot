# bench-batch-20261227 — CPU-batch vs GPU для книги судьи (ADR-0057)

```json
{
 "generated_by": "scripts/diag/bench_batch_20261227.py",
 "dataset": "df-h1-20261220",
 "n_test_read": 0,
 "shape": [
  20087,
  153
 ],
 "argsort_s": 0.06,
 "batch_screen_128perm_x5k_s": 0.615,
 "batch_screen_runs": 640,
 "numpy_stateful_20k_x_B256_s": 3.99,
 "numpy_ms_per_run": 15.6,
 "gpu": "NVIDIA GeForce RTX 5060 Ti",
 "cuda_stateful_20k_x_B256_s": 5.8,
 "judge_single_s_per_run": 0.8,
 "projection_25200_runs": {
  "judge_serial_h": 5.6,
  "numpy_batch_min": 6.5,
  "with_8_procs_min": 0.8,
  "screen_layer_min": 0.4
 }
}
```
