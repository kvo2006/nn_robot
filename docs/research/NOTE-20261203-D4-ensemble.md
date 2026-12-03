# NOTE-20261203 — D4/D5: constrained ensemble stack на F3 (P8) — честный NO_GO

**Дата:** 2026-12-03 · **Статус:** реализовано + smoke + судья T3 + real-run; полный 3×2 — на P9
**Артефакт:** `data/processed/models_v3/E4ens/v1/RUN-20261203-035518-ens/` (+ байт-идентичный репро `RUN-20261203-REPRO-ens`; predictions/weights/conformal SHA256 совпадают). Хэш predictions `8baa1667cebd…`.
**Код:** `src/nn_robot/models/ensemble_v4.py`, `scripts/train_d4.py`, `configs/train_d4.yaml`, `tests/test_ensemble_v4.py` (22 теста; **полный pytest 780 passed**).

## Что сделано
Стек «constrained logit»: convex-комбинация `p = Σ wᵢxᵢ` (xin[0,1], Brier, SLSQP + детерминированный projected-gradient fallback для плоского дизайна) на собственном purged WFCV (7 фолдов, purge 7/embargo 5, require≥6; OOF-покрытие 0.580, 13 637/23 524), финал = среднее по фолдам; isotonic **по 4 кластерам** (n_pos 271/111/53/248); conformal split (α=0.10, score 1−p, fit 5 238/conf 8 399); veto (carry∧trend оба в нижнем терциле); EV-гейт `p_min` (ev_min_p_rule).

Входы: **within-day %-ранги** `p_raw` (D1 rank-margin, D2/D3 дегенеративны ≈[0.9999,1.0]) + 3 приора `carry_rank/mkt_trend_60/x_vol_percentile_252` (train median-impute + min-max).

## Результаты на real-data (val, k=96, судья T3)
- **Веса (симплекс w≥0, Σw=1 ✓):** tree **0.630** / tcn 0.087 / attn 0.063 / carry 0.127 / trend **~0.000** / regime 0.093.
- **Судья val:** decision `p_calibrated`: precision **0.0729** (LB 0.0358), AUC-PR **0.1108** — ниже `always_long 0.1035` и `random 0.1188±0.014`; signal `p_raw`: precision 0.125, AUC-PR 0.1172. **Оба слоя ≤ random; AUC-PR хуже baseline E1 (0.1288).**
- **Отказ:** conformal `q=1.0`, rejected 0 (дегенеративная калибровка не даёт отказа); threshold `p_min=0.1042` снимает 2095 val, veto 190 → rejected val 2 285/3 827.
- **Калибровка:** ECE по кластерам (in-fit) 0.038–0.097, но **OOS ECE val 0.1186 / test 0.1145 ≫ 0.05** — isotonic деградирует за пределами OOF (та же дегенерация, что у D2).
- **Економика:** EV(val) +0.007R; test (report-only power-check) prec 0.103, AUC-PR 0.090, EV −0.045 — **не использован, не сожжён**.

## Вывод
**NO_GO честный.** Взвешенное среднее входов, у которых уже нет сигнала (все base-скор — функции F3-фич), edge не создаёт; стек ограничен `[0,1]`-симплексом (in-sample-base-inputs caveat — ранги/калибровка считались на train/OOF). Подтверждает диагноз блокера #0 STATE: проблема — информация в фичах, не модели. P9 stress/PBO + полный 3×2 — до решений.
