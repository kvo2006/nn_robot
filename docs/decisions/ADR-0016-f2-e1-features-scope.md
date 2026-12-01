# ADR-0016: E1 baseline — F2/v1 daily-first feature set и протокол обучения

- **Статус:** принято (research; выбор признаков/метода только на train/val; test
  не используется)
- **Дата:** 2026-12-01
- **Контекст:** frozen labels V2 (`1.5/3.0/H7`, ADR-0015) готовы; следующий шаг
  плана (неделя 3) — dataset F2 + GBDT baseline, purged WFCV, калибровка, порог на
  val. v1-фичи не применимы напрямую (минутные t0 против дневных решений). Входы
  E1-F2: frozen labels, merged daily-лейк v1+v2, front-календарь, 1m-coverage
  (28 исключений), contract_families. Мед-вводные A5 (VER-20261201-008): (1)
  cost_ok→0.665 при slippage×1.2/fee×1.1 — зафиксировать чувствительность; (2)
  ~251 решений/мес, крос-TP-корреляция — селективность ≤4% под лимит ≤10 сделок/мес;
  (3) 1m-coverage-гейт для 1m-признаков (MMI теряет почти все 1m).
- **Решение:**
  1. **F2/v1 = daily-first** (G1 daily + G2 контракт/фронт + G3 cross-asset),
     `include_intraday=false`. G4 (1m intraday) — отдельной версией/F2/v1b после
     валидного daily-baseline, той же схемой и без смены границ/меток.
  2. PIT: daily ≤D-1, только `OPEN[D]` для `gap_d0`, 1m (когда вкл.) бары
     `< decision_ts` (16:05 UTC); `front_switch/oi/volume` дня D в фичи не входят
     (OI(D) — конец дня D). Сплит/сегмент = ровно split frozen labels (rows
     15 799/3 827/3 898), purge=H7, embargo=5; границы до гейтов.
  3. Гейты: `min_daily_days=30` (drop-stat в manifest); 1m-гейт — только G4.
  4. Протокол обучения E1: purged WFCV ≥6 фолдов, early stopping; калибровка
     isotonic/Platt на OOF train+val (ECE ≤0.05); порог на val при селективности
     ≤4% (8–10 сделок/мес), precision (hit) ≥0.70 и `EV>0` с полными издержками
     и фильтром `c_R≤0.10`; сравнение с random-entry/always_long на том же F2.
  5. Cost-чувствительность (MED A5) фиксируется в отчёте E1 как
     **stress-sensitive** (base-случай в eligibility; stress ×1.5/×2 — в движке).
  6. Test — только power-check (n≥100 при ~4% от 3 898); выбор — никогда.
- **Альтернативы (отклонены):** включить G4 в F2/v1 (риск: MMI/1m-гэпы, MED A5,
  первый цикл дороже); реюзить v1-фичи (минутные бары ↔ daily-решения — несовместимо);
  обучать на full-population без liquidity-гейта (против v1-паттерна и честности).
- **Последствия:** первый E1-артефакт чисто дневной и легко воспроизводим;
  явные критерии до запуска (анти-overfit, RULES §9); G4 добавляется как аддитивная
  версия без пересмотра границ; риск «мало фич» — компенсируется кросс-ассет/G3 и
  промежуточным решением, а не шумом от 1m с гэпами.

## Дополнение по итогам VER-20261201-009 (A4 MED1/MED2, A6)

- **Контракт фич (MED1):** `train_gbdt` подаёт ровно `FEATURE_V2_NAMES` (40) +
  `cluster` + 4 `*_na`-флага. Прочие колонки served-паркета
  (`r_multiple/barrier/is_timeout/is_gap_sl/y/segment/au/cls_w`) — **не фичи**
  (r_multiple/barrier — будущее метки; подача = протечка таргета).
- **Калибровка (MED2):** y_rate нестационарен (train 11.4 % → val 10.5 % →
  test 9.3 %, χ² p=0.0006, режим рынка); ECE считать по сегментам, EV — по
  фактическому test-rate; OOF train+val ECE≤0.05 может не переноситься на test.
- **Команда воспроизведения F2/v1:** `.\scripts\run.ps1 scripts\features_v2.py
  --run-id RUN-<id> --out-root <dst>` (эталон: `--run-id RUN-20261201-154118`;
  байт-сравнение 515 parquet с manifest-ом эталона).
