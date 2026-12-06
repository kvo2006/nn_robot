# EXP-20261206-006 — W6: meta-labeling + EV-портфель + capacity (PLAN-20261206 §6, T-20261206-06)

- **Статус:** **FAIL (degenerate funnel)** — pre-reg T-20261206-06; reduced-scope verification 2/2 (A1+A2),
  тикет VER-20261206-005 (слепой; результаты ниже известны оркестратору, НЕ репликаторам)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** ветка `wip/lift-program` (HEAD после коммита волны W6 — git log; тег `lift-W6-done`)
- **Конфиг:** `configs/train_w6.yaml` (pinned): frozen primary = W5 arm-B GBDT
  `predictions_B.parquet` (sha `6d9e61a6…`), meta XGB CUDA `deterministic_histogram`, purged WFCV
  7/purge7/embargo5/require ≥6, изотоническая калибровка по 4 кластер-квартилям ликвидности, split-conformal
  abstention α=0.10, EV̂ = p̂·E[r|1] − (1−p̂)·|E[r|0]| − c_R_cash, судья `eval_harness.py` (threshold,
  cap 10/мес, c_R≤0.10, ≤3 поз., ≤1/кластер, t1_ts), N ∈ {8,13,20,30}, capacity `dd_envelope` слоты {3,4,6}.

## Гипотеза и гейт (pre-reg T-20261206-06, TRIALS W6; SpecAudit M1–M3 + 2 MEDs зафиксированы ДО прогона)

На «отобранной» популяции (`p_raw ≥ q_train`, квантиль train, таргет ~15 сделок/мес, PIT к train/val)
вторичная meta-модель `P(win | F4+SG)` + EV-ранжированный портфель под лимиты собирают положительную
нетто-экономику там, где одиночный порог не дал.

- **tier-1 (ADR-0025, paper):** `EV_net ≥ +0.10R` ∧ 95 %-CI не накрывает 0 ∧ DD p5 ≥ −3 % ∧ **n ≥ 100 (M3, жёстко)**;
- **tier-2 (цель):** `EV ≥ 7.5/N_realized` (**M1**: 7.5, не 0.75) по **реализованному** rate (**M2**);
- прочее: meta > no-meta в ≥4/6 фолдов WFCV, random-null (25 сидов) p ≤ 0.05, стресс ×1.5/×2,
  детерминизм ×2 байт-id, MED-1 (пер-N judge CLI байт-идентичен in-process), MED-3 (n/base_rate по сегменту).
- FAIL → леджджер-строка `meta-portfolio` + документы; паузы нет (ADR-0024).

## Данные (входы НЕ пересчитывались; frozen read-only)

- frozen **primary** W5 arm-B: `data/processed/w5_predictions/v1/RUN-20261206-w5canon/predictions_B.parquet`
  (sha `6d9e61a6…`): 10 883 строк, columns `y/r_multiple/t1_ts/c_R/c_R_cash/cluster/…`.
- F4 long-подмножество (160 фич) + SG-блок (27 + `sg_na`); сплит train 8 756 / val 2 112 (после
  test-дропа), **test (`segment=='test'` ∪ `day>2025-09-26`) жёстко дропается + fail-fast (`day.max() ≤ 2025-09-26`) — test не читался.**
- Pres-probe (до канона): predictions_B 10 883 → test-drop 10 868 (train 8 756 / val 2 112), F4-long и SG 1:1
  (0 left_only), `day` datetime64[ns] max 2025-09-25, p_raw конечны [0.0084, 0.9822], y train 0.4028 / val 0.3707,
  cluster 15.

## Канон (GPU) + репро — детерминизм

- **Канон `RUN-20261206-w6canon`** / **репро `RUN-20261206-w6canon-repro`** (smoke=False, device=cuda).
- `predictions_meta.parquet` sha **`C70A0826…`** — **байт-идентичен** канон ⇄ репро.
- Отчётные блоки `selection / funnel_diagnostics / degenerate / controls / base_always_long / b_net /
  tier2_b_net / n_rows / gradient / wfcv` — байт-идентичны; capacity (dd_envelope слоты 3/4/6) — числа
  идентичны (p5 @N30 −1.4837/−1.5233/−1.5751 %, fill/мес одинаковы).

## Что измерено (канон) — дегенеративная воронка (мета-слой неоцениваем)

Первичный `p_raw` frozen W5 arm-B **не генерализует OOS**: spearman(p_raw, y) **train 0.8287 / val 0.0252**
(in-sample почти точен; OOS сигнала нет). Порог `q_train = 0.826058` (15 сделок/мес × 855 train-дней) →
**val: 0 из 2 112 строк** (`val p_raw max 0.8122 < q_train 0.8261`; val p50 0.2807). Отобранный train —
**610/610 строк `y=1` (single-class, sel-train y-rate 1.0)** → `XGBClassifier` отказывается от
single-class `y`. Мета-слой физически нечему учить и не на чём оценивать.

**Измерение, а не баг:** XGB выбрасывает `ValueError: Invalid classes … [0], got [1]`. Разрешение —
явный дегенеративный путь `train_w6._degenerate_report`: честный FAIL с полной диагностикой воронки,
пустой портфель (gate FAIL), пустой judge-frame (схема цела → артефакт пишется), леджджер-строка.

**Медианная экономика воронки не возникает:** «выбор по p_raw из TRAIN верхушка = переобученные
in-sample скоры; на val ничего». Это объясняет и W5 (train-скоры in-sample, OOS flat), и всю серию
W2/W3/W4/W5: стена — в информации фич, не в форм-факторе супервизии и не в протоколе.

## Метрики (val, канон) — гейт FAIL по конструкции

| criterion | value | target | ok |
|---|---|---|---|
| base (always_long, val) | 0.3400 | — | — |
| q_train (PIT train) | 0.826058 | — | — |
| n_sel_val / n_sel_train | **0 / 610** | > 0 / ≥ 32 | ❌ |
| sel-train y-rate | 1.0 (single-class) | 0< · <1 | ❌ |
| spearman(p_raw,y) train / val | 0.8287 / 0.0252 | — | ❌ (диагноз) |
| meta WFCV | 0/0 (не выполнялось) | ≥ 4/6 | ❌ |
| tier-1 n | 0 (val неотобран) | ≥ 100 (M3) | ❌ |
| tier-2 EV ≥ 7.5/N_realized | — (нет сделок) | — | ❌ |
| тест | не читался/не сжигался | — | ✅ (соблюдено) |

**Гейт:** `controls.pass = false` (wfcv 0/0 ∧ null NaN; ни один N не достигает tier-1/tier-2).
M3: `n=0 < 100` — FAIL по мощности в явном виде. MED-3 асимметрия отражена: train `base_rate_selected
1.0` vs `all 0.4028`; val `0/2112`.

**Capacity (независимо, dd_envelope, слоты {3,4,6}):**
| slots | N8 p5(p*) | N13 p5(p*) | N20 p5(p*) | N30 p5(p*) | fill/мес @N30 |
|---|---:|---:|---:|---:|---:|
| 3 | 0.0 % | −0.42 % | −0.98 % | **−1.48 %** | 8.05 |
| 4 | 0.0 % | −0.31 % | −0.97 % | **−1.52 %** | 10.37 |
| 6 | 0.0 % | −0.28 % | −0.88 % | **−1.58 %** | 14.77 |

s2 PASS (p5 @N30 ≥ −3 %) во всех слот-конфигурациях — ёмкость портфеля DD не связывает (как в W0.4/T-15),
связывает информация (0 отобранных val-строк).

## Вердикт: честный FAIL (degenerate funnel)

Frozen primary (W5 arm-B) не даёт OOS-сигнала (spearman val 0.025), поэтому даже первый шаг W6 —
PIT-отбор 15 сделок/мес — оставляет **0 val-строк**; мета-слой и EV-портфель не имеют популяции.
Вердикт метрически эквивалентен «meta over nothing» и фиксируется как FAIL со всей диагностикой.
Кумулятивно с W2/W3/W4/W5: стена — в информации фич. hit ≥ 0.70 / 9 %/квартал не достижимы на текущих
данных; **test НЕ запускался/не сжигался**; живая торговля запрещена; цель/риск/сплит/геометрия не менялись;
frozen-входы (labels/F4/SG/W5-preds) не тронуты; единственная новая запись — прогнозный артефакт W6
(пустой, схема цела).

Технические примечания (не меняют вердикт):
- `np.std` константного массива ≈ 1e-16 (fp) → guard `_spearman` переписан на точную проверку
  `np.all(x[m] == x[m][0])` (убирает ConstantInputWarning).
- Леджер: канон и репро добавляют по строке `meta-portfolio` (прецедент W4/W5: канон+репро = 2 строки).

## Проверка

- Reduced-scope verification 2/2 (A1+A2) — VER-20261206-005 (слепой; решение владельца 2026-12-06;
  полная 3×2 — только при кандидате и перед merge в `main`). Тикет закрыт без чтения оркестратором.
- Полный pytest **1308 passed exit 0** (1279 baseline + 27 W6 + 2 дегенеративных = 29 W6-тестов).

## Команда воспроизведения

```text
.\scripts\run.ps1 scripts\train_w6.py --run-id RUN-20261206-w6canon          # канон
.\scripts\run.ps1 scripts\train_w6.py --run-id RUN-20261206-w6canon-repro    # детерминизм (байт-id)
.\scripts\run.ps1 -m pytest tests\test_train_w6.py tests\test_meta_portfolio_v1.py -q
```

## Артефакты

- `data/processed/w6_predictions/meta/v1/RUN-20261206-w6canon/` → `predictions_meta.parquet`
  (sha `C70A0826…`; пустой схематический frame), `run.json`; `-repro` байт-идентичен.
- Отчёты: `reports/w6-meta-RUN-20261206-w6canon.{json,md}` (+ `-repro`, байт-эквивалент вне run_id),
  `reports/capacity-RUN-20261206-w6canon.{json,md}` (+ `-repro`), dd-envelope-досье `-s3/s4/s6`.
- Леджер: 2 строки `meta-portfolio` **FAIL** (канон+репро; L/EV undefined, wfcv 0/0, base 0.3400).
