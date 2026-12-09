# VER-20261209-001 — S2a (ранговый буфер + EWMA) честный FAIL

- **Артефакт:** волна S2a IC-first `wip/ic-first` — ранговый буфер (гистерезис) + EWMA для удешевления торговли базы `lowturn`; паспорт 6 ячеек судьёй-квадруплетом; честный FAIL + измеренный потолок.
- **Git SHA:** HEAD `32a06af` (+ коммит A pre-reg `4920277`); тег `s2a-done`.
- **Автор (не проверяет):** opencode-оркестратор.
- **Оркестратор:** opencode.
- **Критерии приёмки:** pre-reg TRIALS `T-20261208-12`; PLAN-20261208e §S2a (done_when оборот ≤0.10/день ∧ net-Sharpe ≥0.25 в обоих; при FAIL — измеренный потолок → S2b).
- **Пакет контекста:**
  - `src/nn_robot/data/xsec_eval.py` — `ewma_smooth`/`_buffer_indicators`/`rank_buffer_book`/`evaluate_signal(book=None)`;
  - `scripts/xsec_s2a.py`; `tests/test_xsec_s2a.py` (15);
  - `reports/xsec-s2a-RUN-20261209-065052-4920277.{json,md}` (канон);
  - `reports/xsec-s2a-CRITIC-A-check.{json,md}` (A1-повтор);
  - `docs/experiments/EXP-20261208-004-S2a-rank-buffer.md`, `docs/experiments/TRIALS.md` (T-20261208-12);
  - канон базы `reports/xsec-s0-baseline.json` + `scripts/xsec_eval_baseline.py` (commit `2b20b5b`).

Проверка — reduced-scope **2/2 (A1+A2)** по решению владельца 2026-12-06 (research/FAIL-артефакты до первого кандидата). Субагенты слепые (не видят вердиктов друг друга).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (CRITIC-A) | **PASS** | свежий CLI-прогон → verdict FAIL; после удаления `run_id/git_sha/generated_utc` `json.dumps(sort_keys=True)` **идентичен** канону (len 19153 == 19153); 6/6 `sig_sha256`+`book_sha256` совпали; гейт-биты всех 18 (6×3) пересчитаны независимо — совпали; ceiling: min_turn_day_max 0.0977 (span5/hold15), max_net_sharpe_mo_min 0.012 (span3/hold15) — совпали; `n_test_days_read_but_never_used=412`; в ячейках только `train`/`val`; `pytest tests/test_xsec_s2a.py tests/test_xsec_eval.py -q` → **25 passed** в 6.77 с |
| A2 | Слепое ревью кода против спеки/пре-рег (CRITIC-B) | **PASS** | 7/7 проверок PASS: EWMA каузальность (adjust=False/min_periods≥2), буфер каузален (состояние обновляется только по rank≤t; тесты мутации будущего «кусаются»), конвенции 5–7 канона сохраняются 1-в-1 (rank внутри дня/ноги 0.5 до маски/транши rolling(H) по активным дням), `book=None` → default ветка байт-идентична S0 (diff `abee0d1..32a06af` — только добавлен параметр), гейт-математика `_cell_ok` == done_when, безопасность (нет RNG/сети; только train/val; audit-бит 412; нет абсолютных путей), тесты 25 passed в 7.43 с. 2 LOW (не материальны): `lowrange_signal` импортирован, но не исполнен в S2a-отчёте (анти-тест не перезапущен — дефекта нет, S0-анти-тест стоит); хрупкий `min(if x is not None)` при обеих сегментах без netSh (не сработал на frozen). |

## Итог

- Все 2 PASS: **да** (reduced-scope 2/2).
- Блокирующие замечания: **0**.
- Что исправлено и какие волны перезапущены: вердикт FAIL достоверен; 2 LOW приняты задокументированно (код не менялся после вердиктов).
- Решение оркестратора: **S2a закрыт честным FAIL**; потолок записан (min_turn 0.0977 / max_netSh 0.012); переход в **S2b** (веер семейств, пре-рег в TRIALS до прогона).
- Подпись/дата: opencode, 2026-12-09.
