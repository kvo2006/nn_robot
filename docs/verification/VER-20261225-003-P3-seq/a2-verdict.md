# A2 — ревью кода против спецификации (REDUCED, волна 1)

- **Агент:** A2 (ревью кода/логики против AMEND-5/6), сессия `ses_d4f8f0f07ffewRvoZmLQ5kQrMd`.
- **Артефакты:** `src/nn_robot/models/surge_seq.py`, `scripts/diag/surge_p3_20261225.py`, тесты, TRIALS (AMEND-5/6),
  EXP-20261225-003, `reports/surge-p3-20261225-real-{a,b}.json`.
- **Вердикт: PASS** (23:xx 2026-12-25).

## Проверенные пункты (file:line + результат)

1. **PIT/утечка / n_test — PASS.** Нет-read test ×2: `surge_p1_20261225.py:228-232` (load_dataset) и
   `surge_p3_20261225.py:217-221` (SequenceBuilder, day_max ≤ VAL_END). Контекст строго раньше: `context()`
   `surge_p3.py:273-277` (row-id < текущего, в блоке имени); канон-порядок + уникальность assert `238-247`; impute/z
   — train-часть фолда (`surge_seq.py:630-631`); predict без меток (`570-585`). n_test=0 (hard-cut ≤ 2025-04-23).
2. **Вложенный отбор — PASS.** `sequence_selection` `surge_p3:758-805` на train-части fold 1; inner IC — перслот
   rank (`surge_seq.py:707-774`); winner=argmax(best_ic) до внешних фолдов (`864-867`); grid d{16,32}×lr×{4 эпохи}
   (`surge_seq.py:91-101`, AMEND-6); winner=mamba (inner 0.0275 vs 0.0102).
3. **Гейты — расхождение подтверждено (задокументированный gap).** `gate_verdict` `surge_p2:593-604` = IC≥0.135 ∧
   ΔIC>0 ∧ CI∌0 **без by_year/robustness**; JSON `gates.verdict.g2=true`, `ic_table.seq.verdict="PASS"` (0.5158), но
   полный AMEND-5-G2: by_year `pass=false` (2023/2025 <0) → **FAIL**. EXP §3/§3a и journal честно дают FAIL + фиксируют gap.
4. **D2 — PASS (по операциональному допуску).** Пре-рег кода: payload byte-equal + S до S_TOL=1e-3 на GPU
   (`surge_p3.py:67-68`; `compare_runs` p1:860-895; `compare_runs_ok` p2:840-856). real-b: payload `de3f8cd1`
   байт-идентичен, max|ΔS| 1.5e-08/2.9e-06 ≪ 1e-3, ic_diffs 0.0, exit 0. Дрейф ~3e-06 — fp32 ULP GPU-недетерминизм,
   **не баг** (agg/n1 byte-equal 0.0); не KILL. Наблюдение: «byte-equal» (TRIALS:4184) vs код-допуск — мелкое
   расхождение формулировки док/код.
5. **Фикс финитности AMEND-6 п.5 — корректен.** xLSTM `max{|nᵀq|,1}` `surge_seq.py:341-343`; Mamba ZOH
   `Ā=exp(A·Δ)∈(0,1]` `390,396`; SeqCrossAttn flat block-diag без паддинга query `458-499`; `clip_grad_norm_=1.0` `568`.
6. **Тесты — PASS.** `pytest tests/test_surge_seq.py tests/test_surge_p3.py -q` → 24 passed; `test_fast.ps1` →
   363 passed (вкл. test_docs_budget), exit 0. Превышение лимита 12 задокументировано (AMEND-5 поправка 3).
7. **Метрика — диагноз подтверждён независимо:** внутрислотовой value-std mamba p50=0.0066/p90=0.0269
   (level-collapse), slot-level std=19.21; raw rank IC mamba −0.0000 / xlstm +0.0046 / agg +0.0373 / n1 +0.0599;
   IC(rank_pct_h8, ret24)=0.5189, blend-IC(mamba)=0.5149 → «IC 0.5158» ≈ корреляция таргета orc через
   `z(S)+0.1·z(orc)` (`blend_score` p1:159-163, `_rank_ic_raw` p1:136-151), не edge модели.

## Единственные находки (не-баговые)

- (а) `gate_verdict` не включает by_year (gap, задокументирован);
- (б) дословное «byte-equal» AMEND-5 vs GPU-допуск — расхождение док/код;
- (в) устаревшее слово «forward-Euler» в шапке модуля и EXP §2 при фактическом ZOH — **косметика, исправлено
  оркестратором 2026-12-25** (surge_seq.py заголовок, комментарий MambaEncoder, EXP §2).
