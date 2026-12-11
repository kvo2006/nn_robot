# VER-20261211-002 — F6 forced-flow: паспорта механизмов M2/M3 (тег `ff-F6-done`)

- **Артефакт:** код (`src/nn_robot/data/ff_mechanisms.py`, `scripts/ff_f6.py`,
  `configs/ff_mechanisms.yaml`, `tests/test_ff_mechanisms.py`) + вывод (канон
  `reports/ff-F6-M2M3-RUN-20261211-160619-7a2c986.{json,md}`, вердикт M2-PASS / M3-FAIL) + метрики
  (M2 z 3.5602 / corr(M1) −0.1163; M3 z −0.3581 / CI ∋ 0) — материальный.
- **Git SHA:** коммит волны F6 на `wip/lp-net`; generation HEAD канона `7a2c986`; тег `ff-F6-done`.
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта до волны).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/research/PLAN-20261211i-forced-flow.md` §3 (портфель/гейты) и §6-F6
  (паспорта механизмов широты) + §8 (дерево решений); pre-reg `docs/experiments/TRIALS.md`
  T-20261211-26 (26M2/26M3, doc-фикс границ val/test 2025-04-23/24); EXP-20261211-002.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Пакет контекста

- **Канон (цель проверки):** `reports/ff-F6-M2M3-RUN-20261211-160619-7a2c986.json` (payload_sha256
  `690dbc06…`); manifest фреймов
  `data/processed/ff_f6/RUN-20261211-160619-7a2c986/manifest.json` (4 parquet: m2_events/m2_tv/
  m3_events/m3_tv + sha). **РЕРРО/POST-FIX:** канон wideset `145056-80d4a4f` (payload `536566e6…`,
  без фильтра `high==low`) — superseded (история), т.к. протокол M2 уточнён post-hoc MEDIUM:
  `m2.require_hl_equal: true` (аукционный принт 18:45 = ровно один бар c `high==low`).
- **Входы (frozen, read-only):** `configs/ff_mechanisms.yaml` (ff6.shared/m2/m3: z_gate 0.4,
  corr_gate 0.3, B 2000, seed 20261211);
  M2 — `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet` (300 имён);
  M3 — `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet` (516 свитчей)
  + `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily` (v3-дневки);
  segment-календарь — `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (sha `a04866cd…`);
  corr-референс M1 — `data/processed/ff_f0/RUN-20261211-112752-0adeadc/ev.parquet`.
- **Ключевые числа канона (сверяемые):** **M2** n 94 748 train/val (61 151/33 597, days 1557),
  z **3.5602**, mean **0.0078 R**, hit 0.4675, naive_t 3.5667, CI95 **[0.0044, 0.0155]** LB>0,
  signed_share mean −0.0011 (names 241), corr(M1) **−0.1163** (379 общих дней), by_year 2019…2024
  все положительные (2025 −0.0106, n 6082), coverage files 300 / events_before_seg 117 778 /
  names 279, gate {z True, corr True, pass True}; **M3** n 205 (119/86, days 101), z **−0.3581**,
  mean **−0.3777 R**, hit 0.4927, naive_t −1.9293, CI95 [−0.5196, 0.41] ∋ 0, basis n_pos 67/
  n_neg 138, mean_abs_b 0.0175, corr(M1) −0.1731 (28 дней), coverage switches 516 / events 302
  (12 price-missing) / families 16, gate {z False, corr True, pass False};
  **verdict `M2-PASS / M3-FAIL`**; audit `n_test_events_read_but_never_used=19625` (M2 19 534 +
  M3 91), `test_events_in_aggregates=0`.
- **Ключевой эффект задачи (fix MEDIUM, объясняет счёт):** `m2.require_hl_equal: true` — принт 18:45
  должен быть одиночным баром c `high==low` (аукцион). В train/val ВСЕ дни удовлетворяют фильтру
  (эра: 2019–2024 принт 18:45 всегда одиночный, `high==low`), поэтому train/val `(name,day)`
  байт-идентичны wideset-канону; в test аукционный принт начал дробиться (2025 ~81 % дней,
  2026 ~17 %) → отсечено 12 681 тест-событие честно (проверено `.tmp/probe_f6_diff.py`,
  `.tmp/probe_f6_aucfrac.py`: test auction-доля 0.5821). Это эра-эффект данных, не баг.
- **Команды:** `.\\scripts\\run.ps1 scripts\\ff_f6.py`; `.\\scripts\\run.ps1 -m pytest -q`;
  pytest-таргет: `.\\scripts\\run.ps1 -m pytest -q tests\\test_ff_mechanisms.py` (14 тестов).
- **История (не удалять):** пре-fix канон `145056-80d4a4f` (payload `536566e6…`, audit 32 306)
  + RERUN `150014-80d4a4f` остаются в коммите `7a2c986` и `reports/` как закрытый wideset-протокол;
  post-fix канон `160619-7a2c986` + RERUN `160937-7a2c986` (payload `690dbc06…`, 4/4 фрейма
  байт-идентичны) — проверяемый артефакт.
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

- A1: **PASS** — независимый байт-репро с нуля из committed-состояния (HEAD `d665eef`): свежий прогон
  `.\scripts\run.ps1 scripts\ff_f6.py` → `RUN-20261211-165442-d665eef`, exit 0; `payload_sha256`
  **`690dbc06badadb4f…28b560` == канон `160619`**; **4/4 sha фреймов == канон-манифест** (m2_events
  `993888d4…`, m2_tv `b652b7e8…`, m3_events `4c75c5de…`, m3_tv `dcb00821…`); **весь non-volatile payload —
  0 diff**; 31 ключевое число 1-в-1 (M2 z 3.5602 / hit 0.4675 / CI95 [0.0044,0.0155] / corr(M1) −0.1163 /
  coverage files 300 / events 117 778 / names 279; M3 z −0.3581 / hit 0.4927 / CI95 [−0.5196,0.41] /
  basis 67/138 / corr −0.1731; verdict M2-PASS/M3-FAIL); **audit 19 625/0**; pytest `test_ff_mechanisms.py`
  **14 passed**. Находка (doc, не repro): в тикете/доках M2 `naive_t` был записан 3.5384 (значение старого
  wideset-канона `145056`), факт канона `160619` = **3.5667** (naive_t входит в payload → идентичный payload
  доказывает 3.5667 и у канона, и у свежего прогона) — опечатка документов, исправлена в 5 доках
  (см. ниже).
- A2: **PASS** — слепое ревью кода/логики против пре-рега T-20261211-26M2/26M3 (TRIALS.md:1486-1512) и
  §6-F6: M2 реализован точно — окно `m∈[1115,1124]` ≥5 (`ff_mechanisms.py:364,366`, `yaml:44`), ровно
  один принт 18:45 `high==low` во всех **3 кодовых местах** за `require_hl_equal` (default True,
  `:85-89`): σ20-ряд `:300-301`, `ok_print` `:334-336`, фильтр события `:368-370`; next-day open
  599-primary/600-fallback sorted-first `:337-349`; tick-rule-signed объём c prev m−1 `:374-386`;
  реверс `pos=−sign(V_sig)`, `ret=open(D+1)/print_close−1`, `R=pos·ret/σ20` PIT shift-1:
  `:245-250,390-399`; M3 корректно (`:449-491`). Audit-маски `segment∈{train,val}` до всех агрегатов
  (`scripts/ff_f6.py:87,126`), audit-биты `:317-323` ⇒ **test 19 625 (19 534+91), 0 в агрегатах
  структурно**; гейт fail-closed (`ff_mechanisms.py:209-220`); детерминизм — `_VOLATILE` исключён
  (`ff_f6.py:57,74-77`), seeded CI — единственный RNG (`:160`), **3 прогона (160619/160937/165442) —
  payload один и тот же**; pytest 14 passed; era-эффект подтверждён пробниками: train/val auction frac
  **1.0000**, test **0.5821**, train/val `(name,day)` байт-идентичны, test 32 215→19 534 (±12 681) —
  фильтр вакуумен в train/val, честное отсечение test. **0 BLOCKER / 0 MEDIUM**; non-material
  примечания (M3: 202 неучтённых σ20/ret_conv дропа `:484-490`; σ20 ребазирован на
  auction-only closes объясняет z 3.5346→3.5602 при неизменных событиях; `min_day_bars`; хронология
  лейков) — задокументированы, на приёмку не влияют.
- Все 2 PASS: **да (reduced-scope 2/2 по решению владельца, RULES §10.5)**
- Блокирующие замечания: **нет**
- Что исправлено и какие волны перезапущены: **(1)** протокольный фикс `require_hl_equal=True` —
  в коммите волны `d665eef` (код/конфиг/тесты), новый канон `160619` supersedes `145056` (история
  сохранена); **(2) пост-аудит doc-fix (non-material):** M2 `naive_t` 3.5384→**3.5667** в
  VER/EXP-20261211-002/TRIALS/STATE/journal (описания нового канона), доклад A1. Код/данные/метрики/
  канон не менялись → повторные волны не требуются (doc-only).
- Решение оркестратора: **VER-20261211-002 закрыт 2/2 PASS** (reduced-scope, слепая пара A1+A2);
  sidecar — тег `ff-F6-verified`.
- Подпись/дата: opencode, 2026-12-11 (commit d665eef + VER-closure commit; sidecar: тег `ff-F6-verified`)

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
