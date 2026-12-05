# VER-20261205-001 — touch-grid: continuous first-passage engine + 576-cell economics (P0+P1)

- **Артефакт:** `src/nn_robot/backtest/first_passage.py`, `scripts/build_touch_grid.py`,
  `scripts/geometry_econ.py`, real прогон `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/`
  + `reports/touch-grid-RUN-20261205-touchgrid1*.{json,md}` (numed 0.37218 / 57 526, 576 cells)
- **Git SHA:** `wip/touch-grid` @ **`6cd9c6f`** (коммит после 6/6 PASS; `main` не тронут)
- **Автор (не проверяет):** оркестратор (написал движок/CLI/тесты)
- **Оркестратор:** opencode
- **Критерии приёмки:** [PLAN-20261205-first-passage](../research/PLAN-20261205-first-passage.md)
  §2.3/§2.4/§2.5 + [TRIALS](T-20261205-01..07); RULES §1
- **Пакет контекста:**
  - Движок: `src/nn_robot/backtest/first_passage.py` (весь; `_window_cum`, `_first_touch`,
    `label_for_array`, `build_pool`, `load_family_costs`, `day_block_ci`, `label_for_pool`).
  - CLI пула: `scripts/build_touch_grid.py` (контроль §2.4: `run_control` 25 880 / 0.372179).
  - CLI экономики: `scripts/geometry_econ.py` (576 ячеек, gates, block-CI).
  - Эталонный лейблер: `src/nn_robot/data/labels_v2.py` (`label_daily_contract`, `_span_reason`,
    `_is_front_day`, `_build_front_index`, `_normalize_daily`).
  - Издержки: `src/nn_robot/backtest/costs.py::attach_costs_to_labels` (ADR-0018 margin).
  - Входы: `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`
    (28 843 стр., 80 NaN-secid, dedup 28 763), lake `load_daily_lake(...)`,
    frozen метки `data/processed/labels_v2/RUN-20261203-W02lab-1/long` +
    `RUN-20261203-W03lab-short/short`, конфиг `configs/labels_v2.yaml`,
    `configs/contract_families.yaml`, `configs/costs.yaml`, `configs/risk.yaml`.
  - Артефакты эталона: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/{pool.parquet,run.json,manifest.json}`,
    `reports/touch-grid-RUN-20261205-touchgrid1.{json,md}`,
    `reports/touch-grid-RUN-20261205-touchgrid1-econ.{json,md}`.
  - Тесты: `tests/test_first_passage.py`, `tests/test_geometry_econ.py`, `tests/test_eval_harness.py` (P0).
  - Запуск через `scripts\run.ps1`; read-only python для быстрых проверок
    `& .\.venv\Scripts\python.exe -c "..."`.

Заявленные числа (проверяются, не принимаются на веру):
- population = 57 526 (front dedup 28 763 × 2, после дроп NaN-secid);
- pool rows = 56 052; segment_counts {train 37 304, val 9 420, test 9 328};
- контроль: intersection 25 880, y_mismatch 0, barrier_mismatch 0, base 0.372179, control_ok=True;
  pool sha256 = `c27a2f9e0a5f6df6b5bdd6ce6193819b29d92d6fd3053db23aede3050166da46`;
- econ: 576 cells / B=2000 seed=20261205; control (1.0,1.65,30) train+val n_valid 21 766,
  base_cost_ok 0.367936, EV@measured −0.05476, EV@0.70 +0.79833, required_lift 1.9025,
  throughput 10.87/мес; gate_ok 278, all gate_ok EV<0 (top −0.0125), underpowered 0;
- anatomia клетки: base_all / base_cost_ok / hold / throughput=3·21/hold / c_R_median / b_net /
  ev@measured / ev@0.70 / required_lift / returns_quarter / underpowered(n<300) / CI по дням.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | см. §«Результаты» |
| A2 | Ревью кода/логики против спецификации | **PASS** | см. §«Результаты» |

### Результаты A1 (2026-12-05)
- Свежий прогон `RUN-20261205-A1R1` (+ `A1R2` на детерминизм): pool sha256
  `c27a2f9e0a…` — **байт-идентичен** эталону; run.json идентичен кроме run_id.
- Контроль: n_intersect 25 880, y_mismatch 0, barrier_mismatch 0, base
  **0.3721792890262751**, control_ok True, n_pool_only 0.
- Population 57 526 (28 763×2), pool rows 56 052, segment {train 37 304, val 9 420,
  test 9 328}.
- Econ: 576 клеток, **gate_ok 278, underpowered 0** (независимый пересчёт с пула —
  то же); контроль-ячейка base_cost_ok 0.3679361179361179, EV@measured −0.05475617218706896,
  EV@0.70 +0.7983303275052023, required_lift 1.9025041736227044, throughput 10.86764463491017 —
  все совпали с независимым пересчётом. B=2000, seed=20261205, block=day.
- **Находка A1 (артефакт, исправлена):** econ-JSON сериализовал `cells` как dict по `k_sl`
  (8 ключей) — терялись 568/576 строк. Фикс (serialization-only, числа не меняются):
  `cells` — список из 576 записей; перегенерация `touch-grid-…-econ.{json,md}`;
  проверено: уникальных комбо 576, дублей 0. Числа A1 не затронуты (совпадали байт-в-байт).

### Результаты A2 (2026-12-05)
- Real-data spot-check AFH1/RIH1/GZH1: pool `adm_30` == `label_daily_contract` **180/180**
  (0 left-only / 0 right-only), y/barrier/entry/atr_pct **0 mismatch, max diff 0.0**
  (first_passage.py:221-280 vs labels_v2.py:364-441). PIT `atr ≤ D−1`, entry `open[D+1]·(1+side·2bps)`;
  admission order (window ≤ n−1, PIT atr, `_is_front_day(D)`, `_span_reason(D,D+H)`) = канон.
  `label_for_array` tie-кейсы (5/5→0/'sl', 61/5→timeout) — SL-first ADR-0002; sentinel 61→t1=H.
  Concat-выравнивание lockstep; int16 safe; формулы экономики = план §2.5; test исключён;
  гейты через>=7.5 ∧ c_R_med≤0.10; CI B=2000 seed=20261205 day-block.
- Тесты: engine 21 passed; полный **1025 passed**.
- **Находки A2 (2 minor + 2 info):**
  1. **minor** — population: код и данные дают **57 526** (80 NaN-secid), план §0.2.1/§3 ошибочно
     57 538. **Исправлен план** (28 769→28 763, 57 538→57 526, пометка про 80 NaN-secid).
  2. **minor** — `run_control` не требовал `n_pool_only==0`. **Исправлено** (guard superset,
     build_touch_grid.py:116-135); перепрогон: control_ok=True, n_pool_only=0, pool sha
     `c27a2f9e…` не изменился (байт-идентичен).
  3. **info** — `c_R` пере-берёт 2bps entry-слиппедж (в `entry` уже вшит); это frozen/W0.2
     convention, single source, не дивергенция.
  4. **info** — pool `segment` — чистые day-границы без purge/embargo (по плану §2.1);
     pool train+val ≠ frozen-purged counts.

### Результаты A3 (2026-12-05)
- **PIT atr:** читается с бара D−1 (`first_passage.py:230-231`); 243/243 сэмпла и 318/318
  adm-30 строк по 9 контрактам == `atr_wilder@D−1` точно, 0 строк == atr@D; atr[D−1]≠atr[D]
  на 310/318.
- **Entry:** `open[D+1]·(1+side·2e-4)`; 243/243 == raw open[D+1]; **25 880/25 880 контроль ==
  frozen entry** (max |Δ|=0), atr идентичен.
- **Window/roll:** adm_h = (ppos+h≤n−1) AND `_span_reason([D,D+H])=None`; пересчёт по всем
  строкам: span-bad=0 для H∈{5,10,20,30,45,60} (49 864/44 664/34 392/25 880/13 574/2 186).
  Гэпов/роков/экспир-недель внутри адмитттированных окон нет.
- **Survivorship:** пул с полного front-календаря (28 763×2=57 526); adm_H монотонно
  49 864→…→2 186; **H=30 adm == frozen ровно** (intersect 25 880, pool-only 0, frozen-only 0);
  522 контракта в пуле vs 420 в frozen — survivor-restriction нет.
- **Alignment:** конкат-порядок (side=1, затем side=−1) совпадает с records-порядком;
  пересчёт tp_1.65/sl_1.00: 96/96 exact по 8 контрактам.
- **Costs:** `cR=(cash+slippage)/sl_dist`, margin ADR-0018; пересчёт на 20 000 строк через
  `attach_costs_to_labels`: max|Δ cR_1.00|=0; cOk==(cR≤0.10) 20 000/20 000; NaN семейств 0.
- **Econ test-exclusion:** code path `segment != "test"` до агрегации; контроль-ячейка
  n_valid_H 21 766 == независимый train+val пересчёт; base_all 0.3698888 / n_cost_ok 14 652 /
  base_cost_ok 0.3679361 / hold 5.7970 / timeout 0.009740 / c_R_median 0.080957 — bit-for-bit.
- **Tie/sentinel:** tp=sl=j → y=0/'sl' (SL-first ADR-0002); sentinel → timeout t1=H;
  синтетика совпадает с каноном.
- **Doc-правки по A3:** план §2.1 «496 с данными из 523» → «522 в пуле» (факт).

### Результаты A4 (2026-12-05)
- Независимый полный пересчёт 576 ячеек с raw pool (свои скрипты): n=576, **gate_ok 278,
  underpowered 0**; top-5 EV: (1.25,2.0,60) −0.012473, (1.25,1.5,60) −0.018045, (1.0,1.5,60)
  −0.019261, (1.0,2.0,60) −0.019976, (1.25,1.75,60) −0.020583 — exact; 10 hand-picked cells
  (H 5–60, обе стороны гейта) совпали.
- **Контроль-ячейка — все 13 чисел exact** (n_valid 21 766, n_cost_ok 14 652,
  base_cost_ok 0.3679361179361179, EV@m −0.05475617218706896, EV@0.70 +0.7983303275052023,
  req_lift 1.9025041736227044, thr 10.86764463491017, base_all 0.3698888174216668,
  hold 5.797024297024297, c_R_median 0.0809566749925679, CIs [0.36239054015025307,
  0.3736146621656209] и [−0.06900300178115457, −0.0401677460385049]).
- **Day-block CI:** `day_block_ci(days,y,B=2000,seed=20261205)` два вызова → идентичные границы;
  наблюдаемое среднее внутри; CI по cost-ok подмножеству (14 652 строк) — репродуцирует отчёт.
- **Глобальная база:** mean(y_control|adm_30, все сегменты) = **0.3721792890262751** exact;
  seg counts {37 304/9 420/9 328} совпали; контроль — все сегменты, econ — train+val (подтверждено кодом+числами).
- **MC-honesty (ключевое):** лучшее gate_ok EV −0.0125 — максимум по 278 ячейкам; CI
  (−0.057, +0.029) **включает 0** → точечная оценка неотличима от нулевого эджа;
  **8/278** gate_ok имеют EV-CI верх > 0; 270/278 значимо < 0. Формулировка:
  **«consistent with no positive edge», а не «все значимо отрицательные» и не жёсткое −0.0125**.
- **required_lift nuance:** 136/278 gate_ok имеют req_lift < 1.6, но 67 из них дегенеративны
  (b_net < 0.43 ⇒ EV@0.70 < 0 — убыточны даже при 70% hit, напр. (3.0,0.5) base 0.835, b_net 0.140);
  экономически осмысленные (EV@0.70>+0.5R): min 1.60, медиана 2.80, только 20/94 < 1.85 →
  **1.85× (ADR-0020) достижим узко; контроль-ячейка (req_lift 1.90) — на узком конце**.
- **Test-exclusion:** добавление test-строк (4 114 adm_30) меняет n_valid 21 766→25 880,
  base_cost_ok 0.3679→0.3719 — отчётные числа заведомо без test.
- **Детерминизм:** два свежих `geometry_econ` → JSON байт-идентичны; report sha
  `0CD7035C…`; pool sha `c27a2f9e…` (совпал с A1).
- **Действие:** EXP §5 переформулирован A4-языком (consistent with no positive edge;
  8/278 на уровне CI; 1.85× узко; контроль на узком конце).

### Результаты A5 (2026-12-05, red team)
- **claim 1 «все 278 gate_ok EV<0» — VERIFIED** (независимый пересчёт: 278 gate_ok, 0 с
  ev≥0, top −0.0125 @ (1.25,2.0,60)); но **лучшая НЕ значимо отрицательна** (CI
  [−0.057,+0.029] ∋ 0; 8/278 на уровне CI). **Вне гейта 10 ячеек с точечной EV>0**
  (max **+0.0370 @ (0.75,3.0,60)**, base 0.212, b_net 3.894, n 859 — исключена только
  c_R_median 0.1056 vs 0.10; CI [−0.078,+0.163] = шум). Break-even лучшей ячейки:
  p*=1/1.5367=0.394 vs base 0.389 → относительный lift всего 1.25 %; (2.5,1.0,60)
  p*=0.731, base CI [0.683,0.722] исключает break-even → **значимо отрицательна**.
  «No positive edge at measured base» — корректно; тонкий условный эдж не исключён.
- **claim 2 — CONFIRMED** (required_lift 1.9025 = 0.70/0.36794; > ADR-0020 1.8462 —
  мягкая ревизия вверх: база 0.368 vs 0.379). **101 gate-ячейка с base>0.5224 →
  req_lift<1.34**, но ни одна не имеет EV≥0 (b_net≤0.37) — связывающее ограничение
  **EV/payoff, не lift**.
- **claim 3 — robustness:** c_R-база (все adm vs cost-ok) — гейт 278→**416** при
  cost-ok-медиане (+138, все k_sl∈{0.5,0.75}); 11 добавленных с EV>0, все CI∋0;
  база «все adm» — консервативная. **Стресс fee×1.5/slip×2:** top-ячейка c_R 0.063→0.113
  >гейт, n_cost_ok 1608→740, thru 8.39→7.05 (<7.5), EV −0.0125→−0.0319, gate_ok 278→152;
  **лучшая ячейка падает собственный гейт под стрессом** (зеркало MED-A5-2). Ранжир
  top-ячеек — шум.
- **claim 4 — edge-кейсы чистые:** 0 дублей, 0 NaN/≤0 entry/atr, касания min 1 max 61
  (нет 0/>61), sentinel/граница корректны (tp на exact-horizon = 61 = no-touch),
  all-False→61, `day_block_ci` 1-день/1-строка/NaN → None без краша. Кавеат: H=60 admits
  только 1 992 train+val строки (3.6 % пула) — длинные H — survivorship-суженный взгляд
  (PT=19.5 %).
- **claim 5 — семейная справедливость НЕ равномерна:** при k_sl=1.0 медиана c_R:
  Si 0.104, GD 0.137, EU 0.101, NA 0.116, SF 0.151 — **все >0.10 (5/16 семейств
  исключены)**; top-ячейка (1.25,2.0,60) cost-ok = 24 % PT, ~8 % Si — перекос
  торгуемости.
- **claim 6 — детерминизм CONFIRMED:** ребилд тем же run-id → pool sha C27A2F9E…
  идентичен, run.json/manifest байт-идентичны, control_ok=True.
- **claim 7 — интерпретация:** `ev@0.70` до +2.445 (1.0,4.0,5, req_lift 28.4) в опубликованном
  md **без сноски** (спека §2.5 флагает, отчёт — нет) — читатели могли прочитать неверно.
  38 gate-ячеек с base CI верх ≥0.70, но все EV-отрицательны → ни одна ячейка не
  поддерживает profitable «0.70». **Контрпримера карте нет** (ближайший (0.75,3.0,60) —
  вне гейта и в шуме).
- **Рекомендации A5 (приняты, non-material):** (i) сноска в md, что `ev@0.70`
  предполагает селекцию с точностью 0.70 (required_lift×), а не существующий эдж;
  (ii) честная пометка 10 положительных вне-гейт ячеек + c_R-база как границы карты.
  **Реализовано:** сноска добавлена в `_md_report` (geometry_econ.py), отчёт
  перегенерирован; econ-JSON sha `0CD7035C…` **байт-идентичен** (A4-пин) — non-material.

### Результаты A6 (2026-12-05, acceptance)
- **Контент готов на 100 %** (docs-as-code полный, repro команды работают, pytest
  **1025 passed exit 0** (82.1 с), manifest.sha256 == pool sha, control_ok=true,
  test исключён, конфиги не тронуты, секретов/абсолютных путей нет, артефакты внутри
  проекта, live запрещён).
- **Блокер (SCM, устранён оркестратором после 6/6 PASS):** работа лежала незакоммиченной
  на `main` (HEAD 263bcb6 чист); ветка `wip/touch-grid` не существовала. Коммит+push на
  `wip/touch-grid` — в разделе «Решение».
- **Minor (исправлен):** в EXP/journal числа тестов engine 13/8 → **15/6** (сумма 21).

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | **PASS** | см. §«Результаты» |
| A4 | CV/калибровка/CI/множественные сравнения (block-CI) | **PASS** | см. §«Результаты» |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки, edge-case движка | **PASS** | см. §«Результаты» |
| A6 | Приёмка, EXP/journal/STATE, команда воспроизведения | **PASS** (после SCM-коммита) | см. §«Результаты» |

## Итог

- Все 6 PASS: **да**
- Блокирующие замечания: нет (SCM-блокер A6 устранён коммитом на `wip/touch-grid`)
- Что исправлено и какие волны перезапущены: A1-фикс сериализации econ-JSON (non-material,
  числа байт-идентичны); A2-minor (план 57 538→57 526; guard `n_pool_only==0`); были
  non-material → полный повтор волн не требовался, но A1/A2 пере-прогонали движок/пул после
  фиксов (sha не изменился); A5-рекомендации (сноска в отчёте) — non-material, JSON
  байт-идентичен (sha `0CD7035C…`).
- Решение оркестратора: **P0+P1 приняты как инженерный базис** — merge на
  `wip/touch-grid` (не `main`), далее по PLAN-20261204 «no-wait»; цель/риск/сплит/тест
  не менялись; карта экономики — вход для будущего выбора геометрии (кандидата для test нет).
- Подпись/дата: opencode, 2026-12-05

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> Волны идут парами (≤2 субагента одновременно), агенты слепы к вердиктам друг друга.
