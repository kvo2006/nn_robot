# T1 — front-universe calendar и покрытие 1m (PROJECT_PLAN_V2)

**Статус:** реализовано на `wip/phase2-v2` (первый прогон на v1-лейке).
**Вход:** `configs/universe_v2.yaml`; daily-озеро **MOEX ISS** (`data/raw/moex_iss/daily/<run>/<SECID>.parquet`).
**Выход:** rolling front-календарь + отчёт покрытия 1m по (контракт, год).

## 1. Назначение

По ADR-0014 (план V2 §2.2) трейдуем **rolling front-контракт**: на каждый торговый
день выбираем контракт с максимальным `OPENPOSITION` (fallback `VOLUME`). T1
собирает этот календарь за 2019–2026 и проверяет, что по каждому front-контракту
есть 1m-свечи (нужны для признаков, план §5). Отчёт покрытия — вход для T2
(какие контракты/годы докачивать).

## 2. Конфиг `configs/universe_v2.yaml`

- 16 семейств: 12 базовых (`Si,RI,BR,GD,SV,SR,GZ,EU,AF,LK,PT,PD`, с 2019-01-10)
  + 4 поздних листинга (`CR 2022-04-21, MMI 2022-02-08, NA 2022-09-06, SF 2021-05-25`).
- `secid_prefix` — **реальный** исторический префикс SECID (проверен на живом ISS
  2026-11-30): MMI торгуется как `MA…`, не `MMI…`; SV = `SILV`, но префикс `SV`;
  EU = `EUR`, но префикс `EU`; и т.п. Кандидат = `<prefix><месяц><год%10>`.
- Roll: max OI (fallback volume), `days_before_expiry=5` (торговых), неделя
  экспирации исключается.
- Ликвидность-гейт (PIT): медианный дневной оборот ≥ 50 млн ₽, ≥ 500 сделок/день,
  ≥ 60 дней истории — **используется позже, в T3/features**, не при выборе front.

## 3. Алгоритм (`src/nn_robot/data/front_v2.py`)

1. `load_daily_lake(dirs)` — собрать daily-серии всех контрактов из одного/нескольких
   озёр (позднее озеро перекрывает раннее по SECID). Нормализация: даты UTC-naive,
   числа, сортировка, дедуп по `TRADEDATE`.
2. Торговый календарь = объединение `TRADEDATE` всех контрактов лейка (FORTS —
   общие сессии) либо явный `trading_calendar` (календарь MOEX/IMOEX).
3. Для каждого семейства: кандидаты = контракты из лейка, чей SECID принадлежит
   семейству (`family_of_secid` по реальному префиксу). Матрица (day, OI, VOL)
   outer-merge по дням, reindex по глобальному календарю в окне
   `[fam_start, min(cal_hi, fam_tail)]`, где `fam_tail` — последний день данных
   семейства (без «хвоста» из NaN для усечённых лейков).
4. На день D контракт **селектируем**, если он торговался в D **и**
   `days_to_expiry ≥ roll.days_before_expiry` (не входит в неделю экспирации).
   `days_to_expiry` = число торговых дней строго после D до экспирации (включительно),
   по глобальному календарю; экспирация — из спеки `LASTTRADEDATE`, иначе последний
   `TRADEDATE` контракта.
5. Front = селектируемый контракт с max OI (fallback volume); связь — лексикографически
   меньший SECID (детерминизм).
6. Поля строки: `day, asset, cluster, secid, days_to_expiry, is_roll_window,
   front_switch, oi, volume, n_candidates, is_gap`. `is_gap=True` — ни один контракт
   семейства не селектируем в D (нет данных/неделя экспирации без альтернативы).

### Семантика `coverage_report`

Покрытие 1m по паре (front-контракт, календарный год):
`coverage = |дней, где контракт был front И есть ≥1 1m-бар| / |дней, где был front|`.
Bar принадлежит дню по `floor(begin, 'D')` UTC. Порог QA (план §2.4.1): ≥ 95%/год.
`coverage_1m.parquet` + таблица в отчёте.

## 4. Артефакты

- `data/reference/front_v2/<RUN>/front_calendar.parquet` — календарь front-контрактов.
- `data/reference/front_v2/<RUN>/coverage_1m.parquet` — покрытие 1m.
- `data/reference/front_v2/<RUN>/manifest.json`, `summary.json`, `run.json` (+ SHA256).
- `reports/front-universe/front-<RUN>.md|json` — читаемый отчёт.

## 5. Первый прогон (v1-лейк, RUN-20261130-201034-60f3316)

- daily-озеро v1 = `data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b` (361 контракт).
- Front-строк: **13 152**, семейств: **7** (Si, RI, BR, GD, SR, GZ, CR), контрактов: 274,
  gap-дней: 35 (0.27%), диапазон 2019-01-10 … 2026-11-27.
- **Покрытие 1m: 151/320 пар (47%) ≥ 0.95; 154 контракта имеют ≥1 1m-день.**
  Половина front-контрактов без 1m (например BRF*, SRZ*, SRU9) → докачивать в T2.
- **9 семейств без daily в v1-лейке:** SV, EU, AF, LK, PT, PD, MMI, NA, SF → T2
  качает их daily + 1m по front-контрактам, затем T1 пересобирается на полном лейке.

## 6. Воспроизведение

```powershell
.\\scripts\\run.ps1 scripts\\build_front_universe.py \
  --config configs/universe_v2.yaml \
  --daily-dir data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b \
  --candles-dir data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b
```

Тесты: `tests/test_front_v2.py` — 10 passed; полный pytest **457 passed**.
Детерминизм: без сети/рандома; `config_sha256` и манифест в каждом артефакте.
