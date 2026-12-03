# MDL-20261203-001 — XgbRankerV3 (E1r/xgb_ranker) на F3/v1

- **Статус:** NO_GO (precision ≈ base/random; ΔAUC-PR −0.006 vs E1 baseline) — заморожен как baseline D1
- **Дата:** 2026-12-03 · **Git SHA:** `da32412` (код), F3 `a799405` · **RUN:** `RUN-20261203-P5D1`
- **Назначение:** within-day ранжирование решений (rank:pairwise, группа = день) на feature store F3/v1
  (140 фич: G1–G4-asof + C_* + M_* + X_*/R_*/E_* model_columns + `_na`-флаги), 1 строка = решение
  (барьеры 1.5/3.0/H7, ADR-0015; комиссия от ГО, ADR-0018).
- **Архитектура:** xgboost `rank:pairwise`, 800 деревьев, lr 0.05, depth 6, subsample/colsample 0.8,
  early stopping (последние 15 % дней train); isotonic-калибровка (OOF 13 637, verified);
  monotone carry_rank=+1; gap_d0 winsor ±0.10 (MED-4); WFCV 7 фолдов purge=7/embargo=5 (used 7/7).
- **Артефакт:** `data/processed/models_v3/E1r/v1/xgb_ranker/RUN-20261203-P5D1/`; predictions sha `5282336efe71…` (детерминизм: повторный прогон байт-идентичен).
- **Метрики (val, судья T3, k=96, канонический RUN-20261203-P5D1C):** precision@96 **0.1458** (LB 0.0889), EV_net +0.116R,
  AUC-PR **0.1243** (E1 baseline 0.1288; random@96 0.1188±0.014); WFCV PR-AUC 0.1312±0.030; исходный P5D1 (140 фич) — 0.0938/0.1229.
- **Калибровка:** isotonic; на val вероятности почти константа [0.1315, 0.1444] → дискриминации тонкого хвоста нет; ECE/power-check в `train_d1`-отчёте.
- **Ограничения:** сигнала на F3 нет (совпадает с E1 v1/v1b и edge-экраном NOTE-20261202);
  0.70-hit селекция при ≤10 сделок/мес недостижима. test не использован.
- **Риск/мониторинг:** автосброс порога; rollback → E1 baseline; retrain не требуется (артефакт для ablation).
- **Rollback:** прогнозы D1 не используются в принятии — baseline D1 для сравнения D2–D4.
- **КОРРИГЕНДУМ 2026-12-03:** исходный прогон RUN-20261203-P5D1 включал label-метаданные `tp/fill_price/k_sl/k_tp/h` (140 фич; k_* — константы, tp/fill_price — детерминированные price-level на момент D, без будущего). Исправленный **RUN-20261203-P5D1C (135 фич, канонический)** — NO_GO без изменений (prec@96 0.1458, Wil LB 0.089, AUC-PR 0.1243; δ-noise vs orig). Детерминизм подтверждён (sha `A7F472B7…` = репро).
- **Подробности:** [EXP-20261203-002-P5-D1-trees-F3.md](../experiments/EXP-20261203-002-P5-D1-trees-F3.md).
- **Воспроизведение:** `.\scripts\run.ps1 scripts\train_d1.py --run-id RUN-<id> --config configs\train_d1.yaml --kind xgb_ranker`
