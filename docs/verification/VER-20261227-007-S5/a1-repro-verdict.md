# VER-20261227-007-S5 — A1: независимое воспроизведение S5 (meta) с нуля

- **Субзадача:** S5 (meta «сделка прибыльна после издержек», план-бар **AUC ≥ 0.55 ∧ EV фильтра > 0**),
  PLAN-20261227x SURGE-3, trial T-20261227-103.
- **Агент:** A1 (независимое воспроизведение), слепой; ведомственный артефакт `scripts/diag/surge_s5_meta_20261227.py`,
  отчёт `reports/surge-s5-20261227-*` **не читался**.
- **Скрипт проверки:** `.tmp/ver_s5_repro_a1_20261228.py`, SHA256 `5E6600322F8C7E9C21830A153E33A5CB375E9D2FE337E14E5B5F91B1516F10A2`
  (JSON вывода: `.tmp/ver_s5_repro_a1_20261228.json`, report_sha256 `9b72ebf5…`, device cuda).
- **Дата:** 2026-12-28.

## Вердикт

**PASS** — все заявленные числа воспроизводятся с нуля (скаффолдинг S1/S2 + собственная реализация метки/AUC/EV-фильтра);
расхождения в пределах допусков (по большинству метрик **бит-в-бит**). Вердикт план-бара **«НЕ решается»** воспроизведён
(AUC_OOF 0.4724 < 0.55, EV_filt_val −30.52 бп < 0). `n_test = 0` (audit: 0 строк day > 2025-04-23).

## Сравнение (claimed vs reproduced)

| метрика | заявлено | воспроизведено | Δ | допуск | PASS |
|---|---|---|---|---|---|
| OOF pooled AUC | 0.4724 | 0.4724 | 0.0000 | ±0.02 | ✅ |
| per-fold AUC (range) | 0.4828…0.5246 | [0.4828, 0.4841, 0.4849, 0.5146, 0.5231, 0.5246, 0.5246] | 0.0000 | — | ✅ |
| EV_filt_OOF, бп | +9.11 | +9.11 | 0.00 | ±2 | ✅ |
| n_trades OOF | 37 719 | 37 719 | 0 | ±1000 | ✅ |
| base EV OOF, бп | +16.56 | +16.56 | 0.00 | ±2 | ✅ |
| improvement OOF, бп | −7.45 | −7.45 | 0.00 | — | ✅ |
| EV_filt_val, бп | −30.52 | −30.52 | 0.00 | ±4 | ✅ |
| n_trades val | 10 308 | 10 308 | 0 | ±1000 | ✅ |
| base EV val, бп | −46.54 | −46.54 | 0.00 | ±2 | ✅ |
| by-year val 2024, бп | −64.21 | −64.21 | 0.00 | — | ✅ |
| by-year val 2025, бп | +22.18 | +22.18 | 0.00 | — | ✅ |
| base meta (доля 1) | 0.450 | 0.45006 | +0.00006 | — | ✅ |
| бар-вердикт | «НЕ решается» | «НЕ решается» (bar_ok=false) | идентично | — | ✅ |

Справочно (воспроизведено): по годам val base EV — 2024 −65.41, 2025 −16.48 бп.

## Методика и HP

- **Метка (моя условность, совпадает с пре-рег):** `meta = 1[ret_net_h24 − 0.00145 > 0]`; `rt_cost = 0.00145` = 2×7.25 бп = 14.5 бп RT, применяется **поверх** уже-net-значений `ret_net_h24` (см. provenance).
- **Признаки:** 70 = base 62 + cal 8 (тот же отбор `feature_columns_70` из скаффолдинга); train-only стандартизация (NaN → train-медиана, z-скор по train; для деревьев нейтрально на конечных, меняет импутацию NaN).
- **Модель:** XGBClassifier, `objective=binary:logistic` / `eval_metric=logloss`, hist, `n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `min_child_weight=100`, `subsample=1.0`, `colsample_bytree=1.0`, `random_state=20261227`, `n_jobs=1`, early-stopping 30 на 15 % хвосте train-части фолда (fit_share=0.85). Device cuda (fallback cpu существовал в коде, не сработал).
- **CV:** 8 purged WFCV, purge 8 / embargo 24, границы `c=[0,146,….,1167]` (verbatim `s1.build_folds`, assert в коде); OOF = фолды 1..7; финальный fit на train → val.
- **AUC:** Mann–Whitney/Wilcoxon (scipy `rankdata`), pooling по OOF.
- **EV фильтра:** per-slot top-3 по P(meta) (stable sort, слоты с <3 конечными пропущены), **объединение сделок** (pooled), `EV = mean(ret_net_h24 − 0.00145)` в бп (×1e4).
- **Детерминизм:** повтор после правки единиц дал идентичные AUC/n_trades (rerun-контроль).

## Provenance `ret_net_h24` (проверено мной)

`src/nn_robot/data/hg_d2h1_features.py`: строка 194 `COST_BP_RT = 14.5` (бп RT); строка 812
`out[f"ret_net_h{hh}"] = fwd - COST_BP_RT / 1e4` — `ret_net_h24` строится как own-24h close-to-close минус
14.5 бп RT, т.е. уже net. Пре-рег формула `1[ret_net_h24 − 0.00145 > 0]` сохраняется ⇒ экономически метка =
gross own-24h возврат > 29 бп. Согласуется с S0-отчётом («ret_net_h24 — уже net (COST_BP_RT)»).

## Команды воспроизведения

```
.\.venv\Scripts\python.exe .tmp\ver_s5_repro_a1_20261228.py
Get-FileHash .tmp\ver_s5_repro_a1_20261228.py -Algorithm SHA256   # 5E660032…B1516F10A2
```

## Сан check артефакт-тестов (sanity, не мои)

`.\.venv\Scripts\python.exe -m pytest tests\test_surge_s5_meta_20261227.py -q -k "not heavy"` →
**10 passed, 2 skipped** (7.2 с).

## Ограничения

- Воспроизведено численное ядро (метка → модель → OOF/val), но не «1-в-1» код артефакта; использован принятый
  скаффолдинг S1/S2 (`s1.build_folds/standardize/feature_columns_70`) — как в артефакте по описанию.
- Integer-метрики (AUC на 4 знака, n_trades) совпали байт-в-байт — воспроизводимость детерминированная (n_jobs=1, seed).
- `test` не читался; draws только ≤ 2025-04-23 (n_test=0).
