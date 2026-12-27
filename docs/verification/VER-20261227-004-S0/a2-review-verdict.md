# VER-20261227-004-S0 — A2: ревью кода против спецификации (T-20261227-103, PLAN-20261227x SURGE-3)

- **Вердикт: PASS** (0 BLOCKER / 0 HIGH / 0 MED; 4 LOW/informational).
- Объём: контракт — `docs/experiments/TRIALS.md` §T-20261227-103 + `docs/research/PLAN-20261227x-surge3.md`
  (§3.3 данные, §B лестница S0–S8); код — `scripts/diag/surge_s0_labels_20261227.py`, тесты
  `tests/test_surge_s0_labels_20261227.py`, отчёты `reports/surge-s0-20261227-{a,b}.json|.payload.json|.md`.
- A2 работал слепо: финальные числа отчёта как ground-truth НЕ использовались; каждая якорь проверена
  независимым расчётом по сырым данным `df-c1-20261225` (см. Еvidences).

## Чек-лист (check — file:line — результат)

| # | check | file:line | результат |
|---|---|---|---|
| 1 | **n_test=0 / split**: весь индекс ≤ 2025-04-23; нет чтения за VAL_END; доли по индексу | `surge_s0_labels_20261227.py:54,395-397,427-457,468-472`; тест `:131-136` | PASS — day_max 2025-04-23 (незав. расчёт), `rows_gt_val_end=0`, `mixed_slots=0`, days 1351/238 (14.98 %); метки считаются по полной панели с разрезом по `index.split` (`is_train` `:116`, B1 `:170-171`, B2 `:234-235`), by_year на val (`years_val=[2024,2025]`) и full 2019–2025 |
| 2 | **Имена/порядок таргетов**: порядок колонок = `target_names.json`; memmap float32; index row→(slot,name) | `:104-117` (`tn` из json, `Y=np.memmap float32 shape=(len(idx),len(tn))`) | PASS — независимо сверено: `target_names.json` ровно 12 колонок в порядке ret_net_h1/h4/h8/h24, rank_pct_h4/h8/h24, barrier_outcome_8/24, tp_before_sl_8, magnitude_8, meta_8; `ti` строится из файла, не захардкожен; feat rv_1m/rv_15/rv_60 присутствуют (idx 0/63/64) |
| 3 | **Definition fidelity B1**: barrier8 = 3 класса SL/TP/timeout, базы 0.248/0.074/0.679 | `:156-202`, `BAR_MAP:58`; тест `:66-74` | PASS — независимо: 0.24748/0.07405/0.67847; classes `{sl,tp,timeout}`; барьерные доли по train и val есть |
| 4 | **tp_before_sl_8 = 0.074; magnitude_8 бинарная share1=0.546 (assert {0,1})** | `:178-191` (binary_only), `:343-365`; тест `:84-93` | PASS — share1 0.07405, magnitude уникальные {0.0,1.0}, share1 0.5462; бинарность проверена и протестирована |
| 5 | **meta_8 ≡ tp_before_sl_8 на 100 % строк (assert)** | `:192-201,474-477` (raise AssertionError в main); тест `:96-103` | PASS — n_both=1197105, n_equal=1197105, xor_nan=0, frac=1.0, duplicate_columns=True; жёсткий assert в main() и в тесте (точное равенство) |
| 6 | **q90 |r8|=3.58 %, |r8|≥4 %=8.25 %, |r24|≥4 %=20.99 % по строкам** | `:205-244` (`seg` `:221-230`, глобальный `np.quantile` `:213`); тест `:106-118` | PASS — 3.575 %, 0.08249, 0.20986 по строкам (не per-slot), независимо сверено |
| 7 | **S7 канон — глобальный q90 (0.10 строк), up=0.492, n=119657; per-slot вариант — ИНФО** | `:207-215,239-245` (canon) и `:246-263` + `:728-731` (отчёт, явно «ИНФО, не канон»); md `:606-608` | PASS — canon n=119657, up 0.4923, frac_above 0.1; per-slot rank вариант (up ~0.5288) явно помечен `ИНФО, не канон` в json и md |
| 8 | **S2-оракул: precision@k per-slot по |r8|≥q90, только метки, k=3 и 5, усреднение по слотам с ≥k конечных** | `:311-343` (argsort−|r8| `:323`, знаменатель — слоты с `nums[s]>=k` `:327-332`, среднее по слотам `:334-337`) | PASS — @3 0.6988 / @5 0.5947, n_slots=20079, train/val 16627/3452; знаменатель = число слотов с ≥k конечных имён, каждая метка-строка в top-k — как в определении отчёта; 0.405 ADR-0058 — пометка «иные определения» `:340-342` |
| 9 | **S1-вола: per-name lag-1 автокорр. rv и R² OLS next~lag, train-only, сдвиг по имени (PIT)** | `:267-308` (маска `is_train` `:269-276`, сдвиг по имени `:278-289`, pooled+per-name) | PASS — только train-строки в панель; сдвиг per-name (`p[f[:-1],j]→p[f[1:],j]`); rv_1m lag-1 0.7035 / R² 0.4949, rv_15 0.5418/0.2935 (тесты `:156-159`); прокси h1 — train-only |
| 10 | **S5 справочно: q85(train) gbdt70 и score>0 на ret_net_h24, порог только из train, не ворота** | `:368-386` (q85 по `s_train & gok` `:373`), `:470-472`, md `:656-668` | PASS — порог из train; фильтры q85(train)/val/overall + score>0; явно «справочно (reference), НЕ ворота»; npz `gbdt70` shape (20087,153) совпадает с панелью |
| 11 | **Детерминизм: нет RNG; canon==RERUN payload байт-идентичен** | `:29-30,55` (seed в params, `rng_used:False`), `:479-489` (payload без utc/elapsed, sort_keys) | PASS — grep: `np.random|random.|shuffle|default_rng` — 0 совпадений; payload a==b байт-в-байт (незав. расчёт), SHA=6c01de92… воспроизведён; тест `:204-214` подтверждает |
| 12 | **Скрипт не даёт вердикт: только {база, оракул, доступность, стоимость} + планки S1–S8** | `:1-5` (docstring «S0 — НЕ вердикт»), `:465` (PB_plan_bars), md `:685-695` | PASS — нет PASS/FAIL; B6 — reference; планки S1–S8 эхом в PB_plan_bars (порядок S1,S2,S5,S3,S4,S7,S6,S8 — тест `:217-219`) |
| 13 | **Тесты: лёгкие якоря с разумным допуском; heavy — NNR_HEAVY=1/skip; нет ослабленных ассертов** | `tests/…:39-49` (гейты), `:66-143` light, `:150-214` heavy | PASS — 12 light passed + 5 heavy skipped (fast-гейт); с NNR_HEAVY=1 — все **17 passed**; grep `assert True|pass$|noqa` — только легитимный `# noqa: E402` |

## Блокирующие дефекты
Нет.

## HIGH / MED
Нет.

## LOW / informational (не блокируют)
1. **n_test==0 — только отчёт/тест, не fail-fast в самом скрипте.** Скрипт вычисляет и пишет
   `n_test_rows_day_gt_val_end`/`all_rows_le_VAL_END` (`:395-397,457`), но не делает `raise` при n_test>0
   (жёсткий assert — только про метки `:476-477`). Инвариант закрыт тестом `test_n_test_zero_audit`
   (`:131-136`) и данными hard-cut; для S0-диагностики приемлемо.
2. **Пре-рег T-20261227-103 п.1 упоминает `tp_before_sl_8/24`, а в df-c1 только `_8`.** В
   `target_names.json` колонки `tp_before_sl_24` нет (12 таргетов подтверждено манифестом); скрипт корректно
   обрабатывает 12 существующих (`B7` `:398-405`). Не дефект кода — расхождение текста пре-рега с данными.
3. **П.3 пре-рега «базовые RankIC случайного скора» для S6/S7/S8 не считается отдельно** — в B5 даны
   макро-AUC случайного = 0.5 (по построению) и мажор-классы/базы (`:346-365`); случайный RankIC ≈ 0 по
   построению — информационный базис покрыт. Не влияет на якорные числа.
4. **Неточность формулировки в `BUILT_LABELS`: S2 «q90 = train-квантиль», фактический S0-оракул — глобальный
   q90** (`:89`, `:317`). Это соответствует T-20261227-103/плану «q90(3.58 %)» (глобальная 3.575 %); запись
   «train-квантиль» относится к будущему правилу PIT при построении метки S2 в обучаемых шагах. Рекомендация:
   уточнить формулировку, чтобы не выглядело противоречием.

## Evidence (перечень независимых проверок A2)
- `.\scripts\run.ps1 python -m pytest tests\test_surge_s0_labels_20261227.py -q -k "not heavy"` →
  **12 passed, 5 skipped in 1.98s** (CPU, fast-гейт).
- `$env:NNR_HEAVY='1'; .\scripts\run.ps1 -m pytest tests\test_surge_s0_labels_20261227.py -q` →
  **17 passed in 5.85s** (CPU).
- Независимые расчёты A2 (`.tmp/va2_s0_check.py`, `.tmp/va2_s0_check2.py`, `logs/console/20261228_…`):
  - index: N=1 197 785, train 926 752 / val 271 033 (by rows), day_max=2025-04-23, rows_gt_val_end=0,
    mixed_slots=0, days 1351/238 = 14.98 %.
  - target_names.json — 12 колонок в заявленном порядке; `ti` из файла.
  - barrier8 0.2475/0.0740/0.6785; barrier24 0.4364/0.1667/0.3969; mag unique {0,1} share1 0.5462;
    meta≡tp: n_equal=1197105=n_both, xor_nan=0.
  - q90|r8|=3.575 %, |r8|≥4 %=0.08249, |r24|≥4 %=0.20986, up_overall=0.4452; S7-canon n=119657 up=0.4923.
  - payload a == b байт-идентичны (23054 б); recompute SHA(6c01de9222…) == отчёт; `generated_utc`/`elapsed_s`
    в payload нет; gbdt70 npz shape (20087,153).
  - SHA256: targets.raw `e3d5f00a…` / features.raw `ec390902…` / index `ede53c8b…` — совпадают с manifest.
- Покрытие колонок: nan_frac всех 12 таргетов ≤ 0.0031 (`B7`), независимо подтверждено.

## Команда воспроизведения
- Канон: `.\scripts\run.ps1 scripts\diag\surge_s0_labels_20261227.py --out reports\surge-s0-20261227-a` (+ `-b`)
- Тесты: `.\scripts\run.ps1 python -m pytest tests\test_surge_s0_labels_20261227.py -q -k "not heavy"`
  (полные + heavy: `NNR_HEAVY=1`).
