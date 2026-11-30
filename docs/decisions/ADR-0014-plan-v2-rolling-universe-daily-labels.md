# ADR-0014: План V2 — rolling front-вселенная, дневные метки, time-based split

- **Статус:** принято (research; по запросу владельца; test не тронут)
- **Дата:** 2026-11-30
- **Контекст:** ADR-0013 зафиксировал, что снимок tradable-6 + минутные метки +
  row-count сплит дают 3 779 независимых дневных решений и 42 события, test без
  событий и невозможность G7 «≥100 сделок». При этом 1m-история MOEX ISS с
  2019-01-10 доступна по широкому набору FORTS-инструментов (проверено: Si, RI,
  GD, SV, SR, GZ, EU, AF, LK, PT, PD), а T-Invest `history-data` даёт второй
  источник и turnover. Ограничение — не объём данных, а дизайн вселенной/меток/сплита.
- **Решение:**
  1. **Вселенная:** rolling front-контракты 2019–2026 по 15–20 инструментам
     (`configs/universe_v2.yaml`), front по max OI (fallback volume), roll за 5
     торговых дней до экспирации; `contract_id/days_to_expiry/is_roll_window`.
  2. **Метки:** ровно одно решение на `(contract_id, день)` в окне 15:45–16:05 UTC
     (entry next open + slip, ATR PIT, SL/TP/H), без минутных псевдодублей.
     Sweep `k_sl/k_tp/H` только на train/val, целевая событийность 8–15% при
     `b ≥ 1.7` после издержек.
  3. **Сплит:** time-based 70/15/15 по торговым дням; test ≈14 месяцев; purge
     H+lookback, embargo 5; test замораживается и используется один раз; до
     обучения проверяется ожидаемое `n ≥ 100` сделок в test.
  4. **Данные:** ISS 1m/daily/specs — основной; T-Invest `history-data` — второй
     источник, turnover/VWAP и gap-fill; сверка ISS↔T-Invest на пересечении.
  5. **Модели:** E1 GBDT → E2 TCN → E3 cross-asset Transformer → E4 regime →
     E5 meta-labeler → E6 ensemble; purged WFCV, калибровка isotonic, conformal,
     5 сидов; финальный fit train+val; test один раз.
- **Последствия:** старые метки/датасет F1/v1 остаются замороженными для
  воспроизведения; новый RUN и F2 строятся с нуля; объём ingest ≈21 млн 1m-строк
  (5–15 ГБ); compute ≤24 ч на ансамбль; ADR-0013 закрывается как диагностика,
  его варианты реализуются этим планом.
- **Альтернативы:** остаться на снимке 2026 (отклонено — 42 события); минутные
  метки (отклонено — псевдодубли/перекрытие); подгонка test (запрещено).
- **Ссылки:** `docs/PROJECT_PLAN_V2.md`, `configs/universe_v2.yaml`,
  ADR-0003/0009/0012/0013, `docs/architecture/labeling.md`.
