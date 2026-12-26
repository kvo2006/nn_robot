# VER-20261225-003-P3-seq — P3: sequence-кодировщик (xLSTM/Mamba 120×8 + cross-sectional attention), модельный модуль + канон-раннер

- **Артефакт:** код/модель/числа волны P3 (T-20261224-85, AMEND-5): `src/nn_robot/models/surge_seq.py`,
  `scripts/diag/surge_p3_20261225.py`, тесты, `reports/surge-p3-20261225-real-*`, EXP-20261225-003.
- **Git SHA:** волна P3 — `surge-p3-close` (заполняется после коммита+push)
- **Автор (не проверяет):** имплементеры P3 (параллельные субагенты A — модель, B — харнесс).
- **Оркестратор:** git-интеграция, GPU-прогон канон==RERUN ×2, VER-slot, STATE.
- **Критерии приёмки:** TRIALS.md AMEND-5 (пре-рег до кода): G1 IC ≥ 0.117; G2 IC ≥ 0.135 ∧ парный CI∌0 к
  n1 ∧ устойчивость 5/6 параметров ∧ **все present-год-блоки 2020–2025 raw IC > 0** (2019 `not_covered`
  структурно, AMEND-5 поправка 2); canon==RERUN ×2; D1/D2; n_test=0
  (test не читается); REDUCED verification 2/2 (решение владельца 2026-12-06 для research/FAIL-артефактов).
  Поправки: AMEND-6 (+п.5 фикс финитности — xLSTM denom, Mamba ZOH, SeqCrossAttn flat block-diag; гипотеза/
  гейты/пороги не меняются; robustness-сетка на fold 2; grid эпох {4}; 2019 `not_covered` структурно).
- **Пакет контекста:** `docs/experiments/TRIALS.md` (AMEND-5), `docs/experiments/EXP-20261225-002.md`
  (закрытие P2, сплит/метрика/гейты-логика), `scripts/diag/surge_p2_20261225.py` (образец харнесса),
  `src/nn_robot/models/surge_model.py` (образец deterministic MLP-rank), `docs/architecture/
  surge-model-structure.md` (M2 sequence-encoder + cross-sectional attention).

Кавеат reduced-объёма: research-волна верифицируется парой A1+A2 (как все research/FAIL-волны до первого
кандидата). Волны 2–3 добиваются ТОЛЬКО при появлении кандидата и перед merge в `main`.

## Волна 1 — воспроизведение и корректность (reduced)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение чисел с нуля против AMEND-5 (по OOF/S-матрицам канона + PIT-билдер Seq) | **PASS** (Δ=0.0 все IC/fold_ics/by_year; payload byte-equal `de3f8cd1`, maxΔS 2.9e-06 ≤ S_TOL 1e-3; canon_table 5/5) | [a1-verdict.md](a1-verdict.md) |
| A2 | Ревью кода/логики против AMEND-5 (PIT-билдер, вложенный отбор, гейты, D2, no-lookahead, устойчивость, фикс финитности AMEND-6 п.5) | **PASS** (24 теста + 363 fast-gate; gap gate_verdict/by_year подтверждён; не-баговые находки задокументированы) | [a2-verdict.md](a2-verdict.md) |

## Итог

- Все проверки (reduced 2/2): **PASS 2/2**.
- Блокирующие замечания: **нет** (гапы/наблюдения не-баговые и задокументированы: (а) `gate_verdict` не включает
  by_year; (б) «byte-equal» формулировка vs GPU-допуск; (в) косметика «forward-Euler»→ZOH — исправлена).
- Решение оркестратора: волна P3 закрыта **честный FAIL** (G2 по пре-регированному критерию AMEND-5 — by_year 2023/
  2025 raw IC<0; «IC 0.5158» — артефакт blend-метрики при level-collapse, диагноз в EXP §3a). `test` не сжигался
  (n_test=0, ADR-0044). Тег `sg-P3-done`, commit+push `wip/lp-net --tags`. — оркестратор, 2026-12-25/26.
