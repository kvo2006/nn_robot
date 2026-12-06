# W4 train_multigeom — RUN-20261206-w4smoke4

- git_sha: `a36f7470a4513fa3f3fea3124c31e17ea6aac2b4`; device `cuda`; smoke `True`
- rows train/val: 17512 / 4224 (21736); marketable 21736 / no-trade 0
- features [256] -> embed 128, cells 576; eligible(train_n_cost_ok>=300) 564
- WFCV PR-AUC (control cell) per seed: ['0.3769', '0.3796'] (folds 3/3)
- judge val: precision **0.4107** (CI [0.2830188679245283, 0.5636963979416806]), AUC-PR 0.3979, EV_net 0.0267 (CI [-0.5806670298691082, 0.7275207087503904]), rate 5.97/mo, n_selected 56
- bases (same W4 rows): always_long 0.4351, L_control 0.3664 -> **L = 0.9439, dL = +0.5775**
- stress: x1.5 EV -0.47944349479383097, x2 EV -0.20600651428785016
- deflated AUPR (N=576): E[max|null] 0.19593922958425675, p_beat_max 2.089240006863199e-19
- gate: PASS=False (L>=1.25 False / dL>=0.12 True, ev_ci_pos False, stress_x1_5_pos False)
- predictions sha256: `b4f18feb69ceeb7eb4a0c5ab18ec9ddef40ac620e975e66d77b30943782b0e93`

## Репродукция
```
.\\scripts\\run.ps1 python scripts\\train_multigeom.py --run-id RUN-20261206-w4smoke4 --config configs/train_multigeom.yaml
```
