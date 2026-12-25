# VER-20261225-002-P2-v3 — A2: ревью кода/логики P2 (T-20261224-84, AMEND-4)

- **Вердикт: PASS** (2 неблокирующих замечания; блокирующих дефектов нет).
- Объём: контракт `surge_model.py`, канон-раннер `surge_p2_20261225.py`, helper'ы P1,
  тесты 8+9, отчёты `real-a/b`; репродукция чисел из frozen `real-a.S.npz` (IP/fold_ics/гейты) — байт-точное
  совпадение; `sh -c pytest test_surge_model.py test_surge_p2.py -q` → **17 passed in 3.29s** (CPU).

## Чек-лист

1. **Контракт AMEND-4 — PASS.** `SEEDS_GBDT=(0..4)` `surge_model.py:62`, `SEEDS_MLP=(7,11,15,19,23)` `:63`.
   GBDT: `fit_predict_gbdt_rank_v3:298-351` — XGB `rank:pairwise`/`tree_method=hist` (движок принудительно
   xgboost `:309-312`), CUDA fail-fast `:315-318`, без раннего стопа, OOF=mean 5 сидов. MLP:
   `fit_predict_mlp_rank:425-471` + `_fit_rank_mlp_seed:395-422` — `deterministic_torch` (tcn_v3:588) + fp32
   (без AMP), pairwise-CE по слоту, фикс. эпохи. Стек: `stack_simplex_weights:582-618` (симплекс w≥0 Σ=1,
   проективный градиент, MSE z) + `apply_stack_score:621-638`. Отклонения (вложенный отбор — один 80/20 срез;
   выбор hp MLP одним сидом `:480-481`; OOF финальный — 5 сидов) задокументированы (EXP §6.1, docstring) →
   допустимо §0.1c п.6.

2. **Честность вложенного отбора — PASS.** `stack_weight_selection` (surge_p2:544-586) использует ТОЛЬКО
   `f1.train_mask`; `inner_purged_split` (surge_model:176-214) и `nested_inner_split` (surge_p2:175-233) —
   хронологический 80/20 + purge/embargo 8/24 (own-bar). hp/веса заморожены на все внешние фолды
   (`model_oof_cv:478-515`); веса стека считаются на inner-val (строго внутри train-части fold 1) —
   внешний eval весам недоступен. MLP без раннего стопа (фикс. `n_epochs`). Impute — только fold-train median
   (`fold_stats`); standardize: GBDT=False, MLP/M0b=True (run.json соответствует коду `:491-497`).

3. **Метрика/сплит — PASS.** `rank_ic(z(S)+0.10·z(orc), ret24)` — `blend_score`+`rank_ic` (surge_p1:154-163),
   orc=`rank_pct_h8`, ret24=`ret_net_h24`, min_names=20; purged WFCV 8 (fold 0 warm-up, purge 8/embargo 24,
   `cv_folds`), relabel split→train (`make_folds:288-297`); только хронология, shuffle нет
   (`own_positions` assert порядка). n_test=0: `load_dataset` assert день ≤ VAL_END (surge_p1:228-232), df-c1
   hard-cut. Моя репродукция из `a.S.npz`: IC точечно совпали — gbdt70 0.1368, mlp70 0.1147, gbdt62 0.124,
   m0b70 0.2331, stack70 0.1347, n1 0.1354.

4. **Гейты — PASS.** `gate_verdict:593-604`: G1=IC≥0.117 (True), G2=IC≥0.135 ∧ ΔIC>0 ∧ CI∌0 (False: 0.1347<0.135;
   ΔIC=−0.0008 CI[−0.0129,0.0122]∋0). Bootstrap — fold-IC cogen на фолдах 2..7 (`:722-729`); мой независимый
   расчёт: boot == отчёту (n_folds 6, prop_pos 0.436).

5. **Детерминизм D2 — PASS.** `compare_runs_ok:840-856` fail-fast (S≤1e-3, IC≤1e-3); real-b: byte_equal=True,
   ic_diffs все 0.0, fail_fast=False; payload `e2b45f37…` и `S.npz` a/b байт-идентичны (SHA совпали);
   canon_table λ→IC P0 5/5 (0.0983/0.1171/0.1353/0.1707/0.204). RERUN-1 (без `--verify-canon-table`) честно
   дал exit=2 — задокументировано (EXP §6.7).

6. **No-lookahead/утечки — PASS.** Веса стека обучаются на вложенном fold-1 срезе, применяются к OOF фолдов
   2..7 (fold 1 → NaN, `:684-685`); n1 frozen `S_H2_N1` — внешний файл, с df-c1-обучением не пересекается;
   метрика — по OOF-скорам.

7. **Тесты — PASS с каveat.** 17 passed (CPU, 3.29s) при лимите волны 12. Превышение мотивировано как долг
   D3-харденинга ADR-0053 (P1) и задокументировано (EXP §5/§6.6); тесты быстрые/CPU, `test` не читается —
   **не блокирует**.

8. **Документация честности — PASS.** EXP-20261225-002: gbdt70 0.1368 явно помечен post-hoc (не ворота),
   M0b 0.2331 — контроль (не ворота), primary=stack70 по пре-регу; test не читался/не сжигался (ADR-0044).

## Блокирующие дефекты
Нет.

## Рекомендации P3 (неблокирующие)
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` (контракт AMEND-4) задан только в доках, в коде/`run.ps1` не выставлен.
  Детерминизм подтверждён эмпирически (S.npz байт-идентичен), но выставить env в `run.ps1` для робастности
  на новых шейпах/операциях.
- Зафиксировать MDL-карточку моделей v3 (архив) перед P3.
- Стек не улучшает первичный GBDT (Δ stack−gbdt70 CI∋0): для P3 учесть, что primary-стек «менеджера» может
  гасить сильного компоненту; выбор компоненты post-hoc запрещён.
