# W4 train_multigeom — RUN-20261206-w4canon2

- git_sha: `a36f7470a4513fa3f3fea3124c31e17ea6aac2b4`; device `cuda`; smoke `False`
- rows train/val: 17512 / 4224 (21736); marketable 21736 / no-trade 0
- features [256] -> embed 128, cells 576; eligible(train_n_cost_ok>=300) 564
- WFCV PR-AUC (control cell) per seed: ['0.3733', '0.3738', '0.3777', '0.3763', '0.3717'] (folds 7/7)
- judge val: precision **0.3704** (CI [0.2592483660130719, 0.5]), AUC-PR 0.3069, EV_net 0.0425 (CI [-0.38040549973872584, 0.507089350452245]), rate 8.63/mo, n_selected 81
- bases (same W4 rows): always_long 0.3790, control_base(1.0/1.65/30) 0.3664, prec_ctrl_same(selected) 0.3704 -> **L = 0.9772, L_ctrl(same rows) = 0.9772, dL = +0.0000**
- stress: x1.5 EV -0.15462460916988094, x2 EV -0.06695040035976553
- deflated AUPR (N=576): E[max|null] 0.19593922958425675, p_beat_max 7.163457354172172e-09
- gate: PASS=False (L>=1.25 False / dL>=0.12 False, ev_ci_pos False, stress_x1_5_pos False)
- predictions sha256: `161cc9c8a8287958580cd2c13cab91994d452262b6c3b6b42b5f63a146701f5f`

## Репродукция
```
.\\scripts\\run.ps1 python scripts\\train_multigeom.py --run-id RUN-20261206-w4canon2 --config configs/train_multigeom.yaml
```
