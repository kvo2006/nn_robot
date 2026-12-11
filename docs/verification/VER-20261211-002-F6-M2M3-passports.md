# VER-20261211-002 — F6 forced-flow: паспорта механизмов M2/M3 (тег `ff-F6-done`)

- **Артефакт:** код (`src/nn_robot/data/ff_mechanisms.py`, `scripts/ff_f6.py`,
  `configs/ff_mechanisms.yaml`, `tests/test_ff_mechanisms.py`) + вывод (канон
  `reports/ff-F6-M2M3-RUN-20261211-145056-80d4a4f.{json,md}`, вердикт M2-PASS / M3-FAIL) + метрики
  (M2 z 3.5346 / corr(M1) −0.1181; M3 z −0.3581 / CI ∋ 0) — материальный.
- **Git SHA:** коммит волны F6 на `wip/lp-net`; generation HEAD канона `80d4a4f`; тег `ff-F6-done`.
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта до волны).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/research/PLAN-20261211i-forced-flow.md` §3 (портфель/гейты) и §6-F6
  (паспорта механизмов широты) + §8 (дерево решений); pre-reg `docs/experiments/TRIALS.md`
  T-20261211-26 (26M2/26M3, doc-фикс границ val/test 2025-04-23/24); EXP-20261211-002.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Пакет контекста

- **Канон (цель проверки):** `reports/ff-F6-M2M3-RUN-20261211-145056-80d4a4f.json` (payload_sha256
  `536566e61229ac194ab067abecc087fb6f873704a4dc91983e5c9dd9aaa42814`); manifest фреймов
  `data/processed/ff_f6/RUN-20261211-145056-80d4a4f/manifest.json` (4 parquet: m2_events/m2_tv/
  m3_events/m3_tv + sha).
- **Входы (frozen, read-only):** `configs/ff_mechanisms.yaml` (ff6.shared/m2/m3: z_gate 0.4,
  corr_gate 0.3, B 2000, seed 20261211);
  M2 — `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet` (300 имён);
  M3 — `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet` (516 свитчей)
  + `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily` (v3-дневки);
  segment-календарь — `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (sha `a04866cd…`);
  corr-референс M1 — `data/processed/ff_f0/RUN-20261211-112752-0adeadc/ev.parquet`.
- **Ключевые числа канона (сверяемые):** **M2** n 94 748 train/val (61 151/33 597, days 1557),
  z **3.5346**, mean **0.0078 R**, hit 0.4675, naive_t 3.5384, CI95 **[0.0043, 0.0155]** LB>0,
  signed_share mean −0.0011 (names 241), corr(M1) **−0.1181** (379 общих дней), by_year 2019…2024
  все положительные (2025 −0.0114, n 6082), coverage files 300 / events_before_seg 135 235 /
  names 284, gate {z True, corr True, pass True}; **M3** n 205 (119/86, days 101), z **−0.3581**,
  mean **−0.3777 R**, hit 0.4927, naive_t −1.9293, CI95 [−0.5196, 0.41] ∋ 0, basis n_pos 67/
  n_neg 138, mean_abs_b 0.0175, corr(M1) −0.1731 (28 дней), coverage switches 516 / events 302
  (12 price-missing) / families 16, gate {z False, corr True, pass False};
  **verdict `M2-PASS / M3-FAIL`**; audit `n_test_events_read_but_never_used=32306` (M2 32 215 +
  M3 91), `test_events_in_aggregates=0`.
- **Команды:** `.\\scripts\\run.ps1 scripts\\ff_f6.py`; `.\\scripts\\run.ps1 -m pytest -q`;
  pytest-таргет: `.\\scripts\\run.ps1 -m pytest -q tests\\test_ff_mechanisms.py` (12 тестов).
- **Запрещено субагентам:** изменять любые файлы в репо (read-only аудит; рэпро пишет в новый
  run_id); читать test-данные/агрегировать test в статистики вне audit-бита; использовать `python`
  напрямую (только `.\scripts\run.ps1`); передавать секреты.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое байт-репро с нуля | PASS/FAIL | см. блок «A1» ниже |
| A2 | Слепое ревью кода/логики против спеки | PASS/FAIL | `file:line`, тесты, расхождения |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (не требуется, reduced-scope) | — |
| A4 | CV, калибровка, CI, множественные сравнения | — (не требуется, reduced-scope) | — |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс, ликвидность, издержки | — (не требуется, reduced-scope) | — |
| A6 | Приёмка, runbook, документация | — (не требуется, reduced-scope) | — |

## Итог

- A1: (заполняется после вердикта)
- A2: (заполняется после вердикта)
- Все 2 PASS: **—**
- Блокирующие замечания: **—**
- Что исправлено и какие волны перезапущены: **—**
- Решение оркестратора: **—**
- Подпись/дата: opencode, 2026-12-11 (коммит волны; sidecar: тег `ff-F6-verified`)

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
