# VER-20261228-013-CAND2 / A1 — независимое воспроизведение с нуля: кандидат-2 SURGE-3 (T-20261228-104)

- Триал: `### T-20261228-104` (TRIALS.md:4817-4838, пре-рег + AMEND-1: не-кандидаты в покрытии = конечный 0)
- Артефакты: `reports/surge-cand2-chain-20261228-a.S.npz` / `reports/surge-cand2-accept-20261228-a.json`
- Агент: **A1** (слепое независимое воспроизведение; чужие вердикты не читались — VER-20261228-012/013 не открывались)
- Дата: 2026-12-28
- **Вердикт: PASS** — оба числа (скор-цепочка + батарея FAIL) воспроизведены точно, байт-в-байт.

## Контекст

Цепочка `G = sign(gbdt70_cs)·c` на панели df-c1 (20087×153); батарея NEXT-приёмки (judge v5 frozen,
k=5/q0.85/mask both/dec 0.65/floor −0.02/k_sl 2.0, PLACEBO 128, PBO CSCV 9 кфг, cost-стресс, concentration,
SL worst-fill). Оба прогона повторены поверх данных панели (кирпичи S1/S2/S4/S6/S8 — повторное обучение на GPU).

## Таблица проверок

| # | Проверка | Доказательство | Результат |
|---|---|---|---|
| 1 | Форма `G` 20087×153, `gbdt70` 20087×153 | `.tmp/ver_cand2_a1_sanity.py` (shape_G/shape_gbdt70) | PASS |
| 2 | `sign(G)` == знак CS-центрированного frozen gbdt70 == npz `sign_skeleton` (n=134449 ненул.) | sanity: sign_equals_rowcentered_frozen=True, sign_equals_skeleton=True | PASS |
| 3 | `|G| ∈ [0,1]` (min 0.5, max 1.0; c — CS-ранг) | sanity: absG_min=0.5, absG_max=1.0, assert |G|≤1 | PASS |
| 4 | Разбиение G: кандидаты(≠0) / не-кандидаты в покрытии(=0.0, AMEND-1) / вне покрытия(NaN) | sanity: rebuild `cand` из aux-ключей (p_tp, w_inplay, p_mag, sign_skeleton, c_full, q85) + матрица + выборка 500 слотов: partition_full_match=True; выборка G>0 1908 / G==0 20054 / G<0 1964 / NaN 52574 совпала с ожидаемой | PASS |
| 5 | q85_thr = 0.587032 (0.85-квантиль p_tp по OOF-train, PIT) | sanity: q85_npz=0.5870319605 == q85_recomputed=0.5870319605 (n=667297, == n_cells_oof) | PASS |
| 6 | Статы npz: fin_share 0.2941, med 48, slots>=10 15423 | sanity: fin_share=0.2941 (903752/3073311), median per-slot=48.0 (по всем 20087 слотам), slots_fin_ge10=15423 | PASS |
| 7 | **Перезапуск цепочки** (GPU): payload_sha256 === `f1c4bee5…`, npz G байт-идентичен `-a` | `run.ps1 surge_cand2_chain_20261228.py --out ...-vrfy` → payload f1c4bee5279f…27d32; npz file SHA 6aadf817… == -a; npz byte_equal=True; payload.json идентичен; stats: n_cells_cov 938041, c_cov 15425/58.59, n_g_nonzero 134449, mean_abs_G 0.12511 | PASS |
| 8 | **Перезапуск батареи** (GPU): payload_sha256 === `17a4179c…` | `run.ps1 surge_cand2_accept_20261228.py --score ...S.npz --out ...-vrfy-a` → payload 17a4179c1f7d…8cc8d4; payload.json идентичен committed `-a` | PASS |
| 9 | Вердикт FAIL воспроизведён точно | vrfy-a verdict: «МАРГИН-ПРИЁМКА FAIL — gate_mean_ge_3, gate_p5_ge_m3, gate_worst_ge_m3, gate_maxdd_ge_m10, gate_ci_lb_gt_0, inner_worst_ge_m2p5, inner_cost_le_027, inner_val_mean_ge_3, inner_by_year_5of7, next_pbo_le_02, next_month_block_p_le_005, next_concentration_ok, next_stress20_mean_ge_27» | PASS |
| 10 | **Независимый пересчёт n_trades=1133** (CPU, мимо wrapper батареи) | `.tmp/ver_cand2_a1_judge.py`: s0._load() + M_BOTH + q-гейт 0.85 на |G| (thr=0.0, совпадает с gate_thresholds.q0.85=0.0) + `judge_hh_v5` (k=5, dec 0.65, floor −0.02, k_sl 2.0, cluster=независимая сектор-карта) → **len(trade_geo)=1133**, n_missed=0, n_attempts=1150, monthly_mean=0.218, n_test_in_aggregates=0 | PASS |
| 11 | Аудит n_test: оба скрипта assert-ят n_test=0 и день ≤ VAL_END 2025-04-23 | `surge_cand2_chain_20261228.py:491-494` (assert day>VAL_END==0, split train/val); `surge_cand2_accept_20261228.py:128,368` (VAL_END_TS=2025-04-23, assert n_test_in_aggregates==0 в каждом judge); npz day_ps.max=2025-04-23, слотов>2025-04-23 = 0; margin n_test=0, n_test_days=0 | PASS |

## Числа: заявленные vs пересчитанные

| Метрика | Заявлено (committed) | Пересчитано (vrfy / независимо) | Совпало |
|---|---|---|---|
| chain payload_sha256 | `f1c4bee5…b27d32` | `f1c4bee5279f8423e544a5e620f8110ecf254128015b9634c5da578778b27d32` | да |
| battery payload_sha256 | `17a4179c…8cc8d4` | `17a4179c1f7d16a7d3616e7e493131497da6cba84b7a8e403bedfff6248cc8d4` | да |
| q85_thr | 0.587032 | 0.5870319605 (пересчитан) | да |
| fin_share / med / slots≥10 | 0.2941 / 48 / 15423 | 0.2941 / 48.0 / 15423 | да |
| кандидаты G≠0 | 134449 | 134449 (пересчитаны из aux) | да |
| canon n (deployment k5 q0.85) | 1133 | 1133 (независимый judge) | да |
| margin mean / p5 / worst / maxdd | −0.085 / −3.43 / −7.08 / −32.97 | −0.085 / −3.43 / −7.08 / −32.97 | да |
| margin cost / n | 0.316 / 1133 | 0.316 / 1133 | да |
| val-mean / train-mean | 0.303 / 0.092 | 0.303 / 0.092 | да |
| PBO / k_f / month_block_p | 0.3571 / 5 / 0.3516 | 0.3571 / 5 / 0.3516 | да |
| placebo_p / fdr_q / CI LB | 0.0078125 / 0.0 / −0.527 | 0.0078125 / 0.0 / −0.527 | да |
| conc_ok / stress20 mean / n | false / 0.093 / 1114 | false / 0.093 / 1114 | да |
| n_test / n_test_days | 0 / 0 | 0 / 0 (grep asserts + judge audit + npz day_ps) | да |
| canon==RERUN (`-a`==`-b`, автор) | payload идентичны | committed `-a.payload.json` == `-b.payload.json` (True) | да |

## Отклонения

**0** (ожидаемые). Отмечено: `elapsed_s` различается (136.3/146.1 цепочка; 137.92/129.5 батарея) —
поле исключено из payload_sha256 (закономерно, детерминизм не затронут). `gate_thresholds.q0.85=0.0` —
следствие AMEND-1 (нули не-кандидатов доминируют в train-квантили |G|; q-гейт при q0.85 ничего не
отфильтровывает) — это не отклонение, а воспроизведённый факт (независимо: gate_q085=0.0).

## GPU/время

- Цепочка (CUDA, XGB headless): elapsed_s 136.3 ≈ 2.3 GPU-мин.
- Батарея (Pool[8], судья-вычисления; «GPU-heavy» по постановке): elapsed_s 137.92 ≈ 2.3 мин.
- Итого задокументированного времени прогонов ≈ **4.6 мин**; GPU-джобов серийно, конфликтов нет.

## Артефакты воспроизведения (SHA256)

- `reports/surge-cand2-chain-20261228-vrfy.S.npz` = `6aadf817af3fdf4d881aefd36c84a2aab990d02b7bd365bb5480c22e1898fab7` (== `-a.S.npz` байт-в-байт)
- `reports/surge-cand2-chain-20261228-vrfy.json` — payload_sha256 `f1c4bee5279f8423e544a5e620f8110ecf254128015b9634c5da578778b27d32`
- `reports/surge-cand2-accept-20261228-vrfy-a.json` — payload_sha256 `17a4179c1f7d16a7d3616e7e493131497da6cba84b7a8e403bedfff6248cc8d4`
- Слепые скрипты A1: `.tmp/ver_cand2_a1_sanity.py`, `.tmp/ver_cand2_a1_judge.py` (аналитике не передавались)

Заключение: скрипты детерминистичны (код/данные/артефакты не изменялись), FAIL батареи подтверждён
независимым пересчётом (в т.ч. книга n=1133 без wrapper). Повторяемость — OK.
