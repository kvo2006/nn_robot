# N3 — g7: спека фич кросс-актива и дневного масштаба (PLAN-20261230 «SIGNAL-RESET» §N3)

**Статус: спека (до сборки), 2026-12-30.** Датасет `g7-20261230` добавляет к сетке g5
кросс-активные (IMOEX/external/базис) и дневные (моментум/дистанция/оборот/ex-флаг) фичи.
Датасет кладёт ТОЛЬКО `features.raw` + `feature_names.json` + `manifest.json`; index/targets/
folds — из `g5-20261230` (не дублируются). `test` не читается (n_test=0, слоты ≤ 2025-04-23).

## 1. Правило PIT (жёсткое, анти-утечка)

Все фичи g7 — **дневные константы слота (day, hour)**: значение известно «к закрытию
слота» первого часа решения дня ⇒ трактуем консервативно — **as-of close(пред. торгового
дня D-1)**. Никакой информации текущего дня D (не intraday-close, не признаков часа) в g7
не используется. Это исключает утечку в первые часы слота (решение T+5′..T+7′).

- Дневные серии (панель/IMOEX/external/базис) берутся с указанием «as-of день T <= D-1»:
  `merge_asof(side='backward')` по календарю каждого источника.
- Рет-окна — по позициям серии источника (`ret_5d = C[t]/C[t-5] − 1`), не календарные дни.
- Фьючерс-базис: активный контракт на дату T по «минимум срока экспирации» (последняя дата
  контракта — публичный календарь, не утечка цены); roll — юнит-инвариантный
  `fwd_ret − spot_ret` (множитель контракта неизвестен — цены базиса не считаем).
  При смене активного контракта в окне roll = NaN.

## 2. Группы и фичи (30 фич / 4 группы)

### `index` (6) — состояние рынка (from IMOEX daily + панель)
1. `imoex_ret_5d` — IMOEX close(D-1)/close(5 поз. назад) − 1
2. `imoex_ret_20d` — close(D-1)/close(20 поз. назад) − 1
3. `imoex_vol_5d` — std 5 дневных IMOEX-доходностей, as-of D-1
4. `imoex_vol_20d` — std 20 дневных
5. `breadth_d1` — доля имён панели с положительным adj-ретом на D-1 (153u)
6. `breadth_5d` — среднее breadth за D-1..D-5

### `global` (12) — внешний риск-контекст (weeklies `w_venue` RUN-20261205-w1w)
Для активов `brn,dxy,gld,hg,spx,ust10,vix,vix9d,wti` (календарь источника):
7–15. `{a}_ret_1w` = close(D-1)/close(5 поз. назад) − 1
16. `dxy_ret_4w` = close(D-1)/close(21 поз. назад) − 1
17. `brn_ret_4w` — то же
18. `vix_term_1w` = `vix_ret_1w − vix9d_ret_1w` (терм-структура волатильности)

### `basis` (6) — FORTS-ролл (активный контракт; LKOH нет — снято числом)
19. `sber_roll_1d` — SR: fwd_ret_1d − spot_ret_1d, только для строк SBER (др. имена NaN)
20. `sber_roll_5d` — то же 5д-окно
21. `gazp_roll_1d` — GZ, только строки GAZP
22. `gazp_roll_5d` — то же
23. `imox_roll_1d` — IMOEXF roll_1d, рынок-широкий (все имена), NaN до 2023-11
24. `imox_roll_5d` — то же

### `daily_mom` (6) — пер-имя дневной масштаб (adj close панели v2.1, as-of D-1)
25. `mom_5d` — adjclose(D-1)/adjclose(5 поз. назад) − 1
26. `mom_20d` — adjclose(D-1)/adjclose(20 поз. назад) − 1
27. `dist_52w` — adjclose(D-1)/max(adjclose, ≤252 поз. назад) − 1
28. `prev_ret` — adjclose(D-1)/adjclose(D-2) − 1
29. `vol_trend_5d` — turnover(D-1)/mean(turnover D-2..D-6) − 1 (панель `value` — деньги ₽/слот; оборот дня = Σ по слотам дня)
30. `ex_10d_flag` — 1 если скачок back-adjustment F_day в (D-10..D-1] (ex-дивиденд/корп. действ.), иначе 0

## 3. Источники

| группа | файл | где |
|---|---|---|
| imoex | `data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet` | TRADEDATE/CLOSE |
| external | `data/raw/external/w_venue/RUN-20261205-w1w/{brn,dxy,gld,hg,spx,ust10,vix,vix9d,wti}.parquet` | TRADEDATE/CLOSE |
| basis | `data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b/{SR*,GZ*,IMOEXF}/1m.parquet` → `data/processed/datasets/g7-fut-daily-20261230/daily.parquet` | begin UTC/close |
| панель (adj/mom/улица/оборот/F) | `g5_judge_20261230.provider()` | panel_adj/F/value |
| сетка | `g5-20261230/index.parquet` | secid/day/hour |

## 4. Сборка и контроль

- Билдер `scripts/diag/g7_dataset_20261230.py`: CPU-only, без RNG, canon==RERUN побайтово
  (второй прогон в `.tmp/g7-rerun`), payload = SHA256 features.raw; `day.max() ≤ 2025-04-23`
  (assert, n_test=0). Хелсы: NA по группам/годам/фичам; market-фичи константа дня (0 нарушений
  per (secid,day)); breadth в [0,1]; dist_52w ≤ 0; ex_10d_flag ∈ {0,1}; basis NaN для не-связанных
  имён; детерминизм RERUN.
- Ориентир N3 (как N2): ΔIC h24 ≥ +0.01 и Δr_w ≥ +15 бп против same-day g5-контроля, по OOF-all
  и 2024–25, ПО ГРУППАМ (g5+группа); группа с Δ ≤ 0 — снятие группы фич числом, не остановка.
- Кавеат: IMOEXF-ролл доступен с 2023-11 (NaN раньше); LKOH-фьючерса нет.
