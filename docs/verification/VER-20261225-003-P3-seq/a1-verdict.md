# A1 — независимое воспроизведение (REDUCED, волна 1)

- **Агент:** A1 (слепое воспроизведение с нуля против AMEND-5/6), сессия `ses_d4f8f0f08ffePWJ1XbABQtSTrY`.
- **Артефакт:** P3 sequence-кодировщик (xLSTM/Mamba 120×8 + cross-sectional attention + агрегаты),
  `reports/surge-p3-20261225-real-{a,b}.*`.
- **Вердикт: PASS** (22:xx 2026-12-25).

## Доказательства (команды/числа)

Воспроизведение по сохранённым артефактам (GPU-рефиты недоступны за бюджет — пересчёт по S-матрицам канона,
метод `_cov_blend`/`rank_ic`/`fold_ics`/`paired_bootstrap` = `surge_p1_20261225.py:136-183,348-383`):
1. **blend-IC, фолды ≥2:** `rank_ic(z(S)+0.10·z(orc), ret_net_h24)` — **Δ=0.0 по всем 5 конфигам** vs `ic_table`
   (seq/mamba 0.5158, xlstm 0.1756, agg 0.2483, n1 0.1354); `ic_full` 0.5149/0.1825/0.2491/0.1353; `fold_ics` 2..7 —
   Δ=0.0. (Допуск 1e-3.)
2. **by_year (raw, без blend):** точное совпадение: 2020 +0.0046(1446) · 2021 +0.0106(3603) · 2022 +0.0045(2748) ·
   2023 **−0.0246**(3508) · 2024 +0.0129(3552) · 2025 **−0.0021**(1364); 2019 `not_covered`.
   `by_year_verdict.pass=false` → критерий «все present-годы raw IC>0» **FAIL** — воспроизведён верно.
3. **D2:** payload `.json` A/B байт-идентичны (SHA `627134d9…`); `payload_sha256` пересчитан по `_payload_p2`
   (=`de3f8cd1…` у обоих); max|ΔS| xlstm 1.49e-08 / mamba 2.86e-06 / agg+n1 0.0 = `rerun.per_config`;
   `ic_diffs` все 0.0 → `up_to_tolerance/s_ok/ic_ok = true`.
   Замечание (non-material): `byte_equal=true` у agg/n1 через `nan_to_num` (NaN→0); literal-массивы с NaN ≠ битово,
   но ΔS=0.0.
4. **Канон-таблица λ→IC:** `verify_canon_ic_table()` — **5/5** точно (0.05→0.0983 … 0.2→0.204).
5. **Согласованность:** run.json a=b: git_sha `10b30730`, seeds 20261225 / mlp(7,11,15,19,23), device gpu,
   manifest payload `c9d657d1…`, `day_max 2025-04-23 = VAL_END` ⇒ **n_test=0**; панель S (20087×153) =
   n_slots×n_names. fit_time a/b различаются (GPU-тайминг) — ожидаемо.

## Наблюдения (метрика, не вердикт волны)

- `S[seq]==S[mamba]` — winner=mamba корректен (inner best_ic mamba 0.0275 > xlstm 0.0102).
- blend-IC 0.5158 = IC(rank_pct_h8 vs ret_net_h24)=0.5189 при per-slot level-collapse S_seq (slot-std p50 0.0066);
  raw IC mamba −0.0000 / xlstm +0.0046 / agg +0.0373 / n1 +0.0599 — модели слабее n1; robustness 0.50–0.53 —
  тот же артефакт.
- Gap: `gates.verdict.g2=true` (surge_p2:593) считает только IC≥0.135 ∧ CI∌0, НЕ включает by_year (`pass=false`);
  полный пре-рег критерий AMEND-5 = FAIL.
- Ограничение окна: robustness-сетка и вложенный отбор требуют GPU (S-сетки не сохраняются), не перефитируемы здесь;
  значения самосогласованы a/b.
