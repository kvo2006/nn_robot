# MDL-20261206-004 — W6: meta-labeling + EV-портфель (слой над frozen primary W5 arm-B)

- **Версия:** v1
- **Тип:** meta-слой XGBClassifier (GPU, `deterministic_histogram`) `P(y=1 | F4+SG)` на отобранной по
  `p_raw ≥ q_train` популяции + изотоника по 4 кластер-квартилям + split-conformal α=0.10 + EV-ранжированный
  портфель под лимиты (W6, PLAN-20261206 §6)
- **Git SHA:** ветка `wip/lift-program`, коммит волны W6 (см. git log; тег `lift-W6-done`)
- **Статус:** research, **FAIL (degenerate funnel)** — meta-модель **не обучена** (нечему), не кандидат,
  не подлежит деплою/дообучению
- **Назначение и границы:** измерить, собирает ли вторичный слой + EV-портфель нетто-экономику на
  «отобранной» популяции там, где одиночный порог не дал. **Отрицательный результат волны**: frozen primary
  W5 arm-B не генерализует OOS, поэтому воронка отбора пуста на val — мета-слой не имеет популяции для
  обучения и оценки. Измерение для истории + леджера (`channel meta-portfolio`), не модель решений.
- **Данные/фичи/версия pipeline (входы НЕ пересчитывались, frozen read-only):**
  - Универсум 12 940 long-строк (ADR-0020), сплит train ≤ 2024-07-26 (8 756) / val ≤ 2025-09-26 (2 112);
    test жёстко исключён при загрузке (fail-fast, `day.max() ≤ 2025-09-26`), 0 test-строк.
  - Primary: frozen W5 arm-B GBDT predictions (`6d9e61a6…`); фичи meta: F4 160 + SG 27 + `sg_na` = 188.
  - Воронка: `q_train = 0.826058` (15 сделок/мес × 855 train-дней, PIT-квантиль train) → **val 0/2 112**
    (`val p_raw max 0.8122 < q_train`); отобранный train — **610/610 `y=1` (single-class)**.
- **Архитектура и артефакт:** артефакт слоя — `data/processed/w6_predictions/meta/v1/
  RUN-20261206-w6canon/predictions_meta.parquet` (sha `C70A0826…`; **схематический пустой frame** — мета
  не выполнялась); репро `-repro` байт-идентичен. Полный источник детерминизма — отчётные блоки
  `selection/funnel_diagnostics/degenerate/controls/...` байт-идентичны канон ⇄ репро.
- **Метрики (val, канон `RUN-20261206-w6canon`, репро байт-идентичен):**

| показатель | значение | ок |
|---|---|---|
| base (always_long, val) | 0.3400 | — |
| q_train (PIT train) | 0.826058 | — |
| spearman(p_raw, y) train / val | 0.8287 / 0.0252 | ❌ (диагноз) |
| n_sel_val / n_sel_train | **0 / 610** | ❌ |
| sel-train y-rate | 1.0 (single-class) | ❌ |
| meta WFCV | 0/0 (не выполнялось) | ❌ |
| tier-1 n (M3) | 0 | < 100 ❌ |
| tier-2 EV ≥ 7.5/N_realized | — (нет сделок) | ❌ |
| stress ×1.5/×2 | — (нет сделок) | ❌ |
| random / oracle | — / 0.9324 @7.9/мес (T0.3) | потолок достижим, стена — информация |

- **Диагноз (funnel diagnostics, канон):** `read = "frozen primary is in-sample on train (spearman train ≫
  val); PIT funnel selects 0 OOS rows -> meta layer not evaluable"`. XGB отказывается от single-class `y`
  (`ValueError: Invalid classes … [0], got [1]`) — разрешено дегенеративным путём `_degenerate_report`
  (честный FAIL с диагностикой, пустой портфель/empty-schema judge-frame, леджджер-строка).
- **Ограничения и режимы деградации:** мета-слой не существует (невозможен) при 0 отобранных val-строках;
  этот режим — главный режим всей серии W2/W3/W4/W5/W6: primary-скоры in-sample повторяют `y`, OOS плоские.
  Кумулятивный вывод цикла — стена в информации фич, не в форм-факторе супервизии и не в протоколе
  (oracle T0.3 0.9324 — ёмкостно потолок достижим).
- **Risk controls:** нет (research, позиций не открывает); живая торговля запрещена (G7/G8 нет); test не
  читался/не сжигался; цель/риск/сплит/геометрия не менялись; frozen-входы (labels/F4/SG/W5-preds) не тронуты.
- **Мониторинг/retrain/rollback:** не деплоится; леджджер `meta-portfolio` FAIL (L/EV undefined, wfcv 0/0,
  base 0.3400); capacity dd_envelope слоты {3,4,6} — s2 PASS (p5 @N30 −1.48/−1.52/−1.58 % ≥ −3 %), DD
  не связывает — связывает информация.
