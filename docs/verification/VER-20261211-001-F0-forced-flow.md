# VER-20261211-001 — F0 forced-flow (тег `ff-F0-done`)

- **Артефакт:** код (`src/nn_robot/data/event_controls.py`, `scripts/ff_f0.py`, `configs/forced_flow.yaml`,
  `tests/test_event_controls.py`) + вывод (канон `reports/ff-f0-RUN-20261211-112752-0adeadc.{json,md}`,
  вердикт FAIL, branch `M1-closed-M2M3`) + метрики (Q5 y 0.6209 / EV_max tail 2.8/мес) — материальный.
- **Git SHA:** `bb9d5cf` (коммит волны); generation HEAD канона `0adeadc`; тег `ff-F0-done`.
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта до волны).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/research/PLAN-20261211i-forced-flow.md` §4.1 (контроли/остаток), §4.2
  (EV_max), §6 (конвенции/аудит), §8 (дерево решений); pre-reg `docs/experiments/TRIALS.md` T-20261211-20;
  EXP-20261211-001.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Пакет контекста

- **Канон (цель проверки):** `reports/ff-f0-RUN-20261211-112752-0adeadc.json` (payload_sha256
  `8e654708e3c7820e2020da7a8a00d34b47a13761739f5340651223f5f5a3680e`); manifest фреймов
  `data/processed/ff_f0/RUN-20261211-112752-0adeadc/manifest.json` (7 parquet + sha).
- **Входы (frozen, read-only):** `configs/events.yaml`, `configs/forced_flow.yaml`,
  `reports/plan-ev-budget-20261211.json` (шаг-1 канон Q5 0.7892/0.7338/10.76),
  `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (sha `a04866cd…`),
  `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`,
  `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/*.parquet` (1m).
- **Ключевые числа канона (сверяемые):** шаг-1 767 (train 574/val 210), Q5 R **0.7892**
  CI[0.5469,1.0472] / hit **0.7338** / yield 10.76 %; matched 387/767; Q5 y **0.6209** CI[0.3341,1.0619];
  factor mean_z **0.0239** (hit_short 0.5177); cost_R mean 0.2113 / med 0.1517 / p95 0.5748;
  n(cost_R≤0.069)=**77**; n(EV_max≥0.72)=**179 (2.8/мес)**; verdict FAIL / branch `M1-closed-M2M3`;
  audit `n_test_events_read_but_never_used=293`, `test_events_in_report_aggregates=0`,
  `n_test_days_used_as_control_exclusion=130`.
- **Команды:** `.\scripts\run.ps1 scripts\ff_f0.py`; `.\scripts\run.ps1 -m pytest -q`;
  pytest-таргет: `.\scripts\run.ps1 -m pytest -q tests\test_event_controls.py`.
- **Запрещено субагентам:** изменять любые файлы в репо (read-only аудит; рэпро пишет в новый run_id);
  читать test‑данные/агрегировать test в статистики вне audit-бита; использовать `python` напрямую (только
  `.\scripts\run.ps1`); передавать секреты.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое байт-репро с нуля | **PASS** | см. блок «A1» ниже |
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

- A1: PASS + доказательства:

  **A1 — байт-репро с нуля (run `RUN-20261211-115531-bb9d5cf`, exit 0):** 7/7 фреймов sha256 1-в-1
  (events 1e77e246…, tv 984a51a2…, ev 09e2d4b7…, controls_by_event 84eb36a8…, controls_long b5e37193…,
  residual b1e52480…, ev_max f7248cf1…); payload_sha256 нового отчёта == `8e654708…a3680e` == эталон,
  независимый пересчёт fingerprint (json.dumps sort_keys, volatile-ключи исключены): REF==NEW; core
  глубоко эквивалентен modulo {run_id,git_sha,generated_utc,payload_sha256,frames}; ключевые числа 31/31
  1-в-1 (767/Q5 R 0.7892 hit 0.7338; y 0.6209 LB 0.3341; factor 0.0239; cost 77; EV_max 179 (2.8/мес);
  audit 293/0/130; verdict FAIL / `M1-closed-M2M3`); pytest `test_event_controls.py` **22 passed** (1.92 s);
  эталон/фреймы не тронуты.
- A2: PASS + доказательства:

  **A2 — слепое ревью 12/12 пунктов против §4.1/§4.2/§6/§8 (file:line):** контроли secid/месяц/weekday/
  σ±20 % (:101)/оборот±50 % (:102)/train-val-only (:381)/день≠d_ex (:432); `y` short-знак (:463-478);
  PIT σ20 shift(1), val_lookup запрос только train/val (:427); audit 293/0/130 (:387-394,:456-459,:765-771);
  `first_passage_p` closed-form + пределы μ→0 (expm1/масштаб :139-173); `ev_geometry` verbatim §4.2 (:196-204);
  `ev_top` only `b≥c0/0.069`, rr_cap=None (:207-227); cost_R E1-схема verbatim; factor dedup (secid,day)
  (<0.5 → False); step-1 fail-closed 2 путями (:306-341); детерминизм только seeded day-block B=2000;
  дерево §8 строка 3 → `M1-closed-M2M3` (:735-747); config fail-closed на отсутствие `f0` (:126-133);
  pytest test_event_controls **22 passed** через run.ps1. Findings: 0 BLOCKER/MEDIUM; LOW-1 (MC-тест допуск
  0.02 п.п. против «1 %» плана — closed-form сверена к точным пределам 1e-6/1e-9, SE MC ≈0.9 п.п., не влияет);
  LOW-2 (val_lookup из полной панели, запросы train/val — только эффективность); INFO ×2 (seed reuse
  детерминирован; знак формулы плана long/код short — код верен для шорта M1). Приняты задокументированно.
- Все 2 PASS: **да** (reduced-scope 2/2 по решению владельца 2026-12-06; полная 3×2 — только при кандидате/merge в main)
- Блокирующие замечания: **нет** (0 BLOCKER, 0 MEDIUM; 2 LOW + 2 INFO приняты задокументированно, код не менялся)
- Что исправлено и какие волны перезапущены: **ничего** — после вердиктов код не менялся; правки — только append тикета/STATE/journal (docs)
- Решение оркестратора: **VER-20261211-001 ЗАКРЫТ 2/2 PASS**; канон F0 и вердикт FAIL (`M1-closed-M2M3`) подтверждены; резолюции LOW/INFO на метрики не влияют
- Подпись/дата: opencode, 2026-12-11 (коммит волны `bb9d5cf`; sidecar: тег `ff-F0-verified`)

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
