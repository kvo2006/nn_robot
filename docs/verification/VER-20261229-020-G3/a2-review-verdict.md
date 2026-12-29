# A2 — ревью кода G3 против спецификации (вердикт: PASS)

- **Дата:** 2026-12-29 · **Сессия субагента:** ses_d3efe6b0cffeQHWNzYMjYuyl1h
- **Объект:** `scripts/diag/surge_g3_canon_20261229.py`, `tests/test_surge_g3_canon_mask.py`,
  `reports/g3-canon-20261229.{json,md}`; эталон — `scripts/diag/surge_g1_tradable_20261229.py`,
  `src/nn_robot/signal/surge_judge_v5.py`, `docs/research/PLAN-20261229-goal3.md` §4/§0, `data/reference/corp_actions/RUN-g2/table.json`.

## Чек-лист (все — да, с file:line)

1. **Маска:** тип строго {split, consolidation} (`:70`, `maskable_events:88-106`); big_dividend не маскируется;
   события из `table.json` (`main:320`), не хардкод; whitelist sha в артефакте (`1557d99c…`, json:1719);
   GEMA вне панели отфильтрован по secids; ROLO в панели, но вне allлена → колонка NaN через `restrict_columns:278`.
2. **Нуление:** копии close/open/high/low/valid (copy=True, `masked_panel_copy:126-152`) — read-only не ломает;
   `G[slots,col]=NaN` (`mask_score_events:155-163`); shared-cache/исходная панель не мутируются (тест 5 подтверждает).
3. **Паритет с G1:** CFG и `_judge` идентичны G1 (`:79` vs `g1:71`; `:200-208` vs `g1:189-199`):
   risk_cap_nav=True, k=4, dec .65, floor −2 %, q .85, warmup/H/wall_cap/SL_ATR/k_sl 2.0/tp_rule 4sl/cap 0.05;
   q-гейт на полном пуле.
4. **n_test:** assert `n_test_in_aggregates==0` в `_judge:211` (каждый прогон); `panel_max_date ≤ 2025-04-23`
   (`:332-334`) + guard `build_hourly_panels` (`hg_hourly_judge.py:111-112`); `audit.n_test_read=0` (`:442`).
5. **Хэши:** git_sha/judge/script/whitelist из файлов (`:292-293,443-445`); Get-FileHash: script `3a0c7b68…`,
   judge `2d37b938…`, table `1557d99c…` — совпадают с артефактом.
6. **RERUN (с оговоркой):** повторный прогон 8 прогонов бит-в-бит идентичен; payload `936d6685… ≠ 8841c4ce…`
   — исключительно из-за `audit.git_sha` (fa0683c7 → caf93d0, канон на родителе commit G3). Пересчёт канона из
   репорта даёт ровно `8841c4ce`; payload детерминирован на фиксированной ревизии; git_sha внутри — по дизайну (ADR-0069).
7. **Тест:** синтетические фикстуры, без сети/тяжёлых данных; в `scripts/test_fast.ps1:42`; shared не мутируется.
8. **Гигиена:** секретов/сети нет; пути в проекте; вывод в reports/ и `.tmp`; тесты не правились.
9. **Отчёт:** 8 прогонов, T/c_bp/r_w_bp/Ω/EV/mean/p5/worst/maxDD/n + сегменты + provenance + g1_delta; md читается.

## Дефекты/риски (минорные, non-blocking)

(а) payload-сверка валидна лишь на фиксированной ревизии (по дизайну); (б) позиция, живая на дне события,
метится по entry (судья:257,304) — день «плоский», входы заблокированы (`mask_entry_violations==[]`);
(в) мёртвый guard `:337` (argparse required=True ловит раньше).

## Итог

**PASS** — маска корректна, паритет с G1-каноном, n_test=0, хэши честные, числа воспроизводятся (payload
различается только ревизией git_sha — по дизайну ADR-0069).
