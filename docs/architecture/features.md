# Спецификация: feature store + dataset + baseline-модели (шаг 8)

**Фаза 2 · шаг 8 · статус:** черновик · **дата:** 2026-11-30 · ветка `wip/phase2-baselines`

Цель шага 8 — построить **честные прогнозные бейзлайны** поверх замороженных меток
(эталон `RUN-20261128-211210-3fe426b/long`, 2 575 146 строк, y-rate ~1.4%) и
интегрировать их с event-driven бэктестом (шаг 7, VER-20261130-006). Это **не**
финальная мета-модель (G-гейт 70% на test) — это плановая база «бейзлайн прежде
нейросети» (PROJECT_PLAN §7.1): логит + XGBoost-GPU против always-long/momentum/random
после издержек.

Механика решений (план §5.3, шаг 7): основной канал — **раз в день** бар `t0`
в окне [15:45, 16:05] UTC (≈18:55 MSK). Признаки считаются строго PIT на `t0`.

---

## 1. Границы и принципы

- Все модули — **чистые функции** без сети/секретов; I/O только в CLI-скриптах
  (`scripts/features.py`, `scripts/train_baseline.py`).
- Признаки/метки — **один код** для backtest и live (§7 RULES); никакого второго
  «ручного» расчёта.
- PIT: решение `t0` использует только информацию `<= t0` (1m) и завершённые
  прошлые дни `<= D-1` (daily) + open дня D (известен к моменту решения).
- Test используется **ровно один раз** в самом конце сквозного прогона принятой
  стратегии; на шаге 8 бейзлайны оцениваются на **train + validation**, test из
  выбора/валидации исключён (не сжигается). Об этом — ADR-0012.
- Всё в `d:\Projects\nn_robot`; запуски через `scripts/run.ps1`; детерминизм
  байт-в-байт (seed, config-sha, git-sha, manifest).

## 2. Входные данные (read-only, заморожены)

| Источник | Путь | Схема |
|---|---|---|
| Метки (эталон) | `data/processed/labels/RUN-20261128-211210-3fe426b/long/<SECID>.parquet` | `secid,t0,t1,side,entry,sl,tp,y,barrier,is_timeout,gap_sl,atr_pct,fill_price,r_multiple,atr_na` |
| 1m свечи (конкат) | `data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b/<SECID>/1m.parquet` | `begin(UTC),open,high,low,close,volume,value` |
| Дневные бары | `data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b/<SECID>.parquet` | `TRADEDATE,OPEN,HIGH,LOW,CLOSE,VOLUME,OPENPOSITION` |
| Мета-контракты | `configs/contracts.yaml` | `money_per_point,cluster,additional_list,buy_sell_fee,go` |
| Календарь торговых дней | `data/processed/labels/.../manifest.json` (t0-дни) | — |

`<SECID>` ∈ tradable-6: `SiZ6, SRZ6, GZZ6, IMOEXF, CNYRUBF, USDRUBF`.

## 3. Признаки (PIT, все float64; NaN — отсутствие данных)

Обозначения: `D` — календарный день `t0` (UTC); `D-1` — последний завершённый
торговый день строго раньше `D` (по дневному ряду контракта); `B` — 1m-бары дня
`D` с `begin < t0` (завершённые до решения; бар решения `begin == t0` в момент
`t0` ещё не закрыт и **не читается** — §4); `B0` — первый бар дня `D`;
`L` — последний бар `B`.

### 3.1 Дневные (завершённые дни, `<= D-1`; gap_d0 — open дня D)

| Имя | Формула (PIT) | Комментарий |
|---|---|---|
| `ret_1` | `close[D-1]/close[D-2] - 1` | |
| `ret_5` | `close[D-1]/close[D-6] - 1` | то же, что momentum-5 движка |
| `ret_20` | `close[D-1]/close[D-21] - 1` | |
| `ret_60` | `close[D-1]/close[D-61] - 1` | |
| `vol_daily_5` | `std(ret_i)` за последние 5 дней | простая реализ. волатильность |
| `vol_daily_20` | `std(ret_i)` за 20 дней | |
| `parkinson_5` | `sqrt(mean( (log(high)-log(low))^2 / (4 ln 2) ))` за 5 дней | |
| `garman_klass_5` | `sqrt(mean( .5*(log(h)-log(l))^2 - (2ln2-1)*(log(c)-log(o))^2 ))` за 5 дней | |
| `range_5` | `mean( (high-low)/close )` за 5 дней | |
| `gap_d0` | `OPEN[D]/close[D-1] - 1` | open D известен к t0 |
| `vol_z_5` | `(VOLUME[D-1] - mean20(VOLUME)) / std20(VOLUME)` | NaN→флаг |
| `oi_z_5` | `(OPENPOSITION[D-1] - mean20) / std20` | NaN→флаг |
| `atr_pct` | из строки метки (PIT, расчёт labeling) | сильный vol-признак; `atr_na` → флаг |

### 3.2 Внутридневные (день D, `begin < t0` — только завершённые бары)

| Имя | Формула | Комментарий |
|---|---|---|
| `intra_ret_d0` | `close[L]/open[B0] - 1` | доходность сессии до решения |
| `intra_vol_d0` | `std(log c_{i+1}/c_i)` по 1m `B` | |
| `intra_range_d0` | `(max high[B] - min low[B]) / close[L]` | |
| `vwap_dev_d0` | `close[L] / VWAP(B) - 1`, `VWAP = Σvalue/Σvolume` | `Σvalue==0` → NaN→флаг. **Кавет (2026-11-30):** MOEX ISS отдаёт `value=0` для 1m-фьючерсов, поэтому признак полностью NaN; logit его отбрасывает, XGB игнорирует. Замена источника/фичи — новый `version` (v2) |
| `cum_vol_ratio_d0` | `Σvolume[B] / mean20(VOLUME)` (завершённые дни) | ликвидность в день D |
| `time_since_open_min` | минуты от начала `B0` до начала `L` | внутридневное время |
| `vol_1m_5d` | `mean( intraday std 1m-логарифм.доход.) ` по 5 завершённым дням | уровень микро-волатильности |

### 3.3 Мета-признаки контракта (PIT)

| Имя | Значение |
|---|---|
| `cluster` | категория: `currency/stock/index` |
| `secid` | категория (6 значений) |
| `contract_age_days` | `(день D) - (день первого 1m-бара контракта)`, в днях |
| `money_per_point_log10` | `log10(money_per_point)` |
| `go_log10` | `log10(go)` |
| `buy_sell_fee` | руб/контракт |

### 3.4 Флаги пропусков

`vol_z_na, oi_z_na, vwap_dev_na, atr_na` — 0/1 (план §5.2 missingness).

## 4. No-lookahead (жёстко)

- Признак на `t0` читает: 1m-бары `begin < t0` (завершённые); дневные бары `TRADEDATE <= D-1`
  (close дня D НЕ читается нигде); open дня D — только из дневного ряда дня D.
- Никаких `shift(-k)`, групповых статистик «по всей истории», нормализации по
  будущему. Все окна — «завершённые дни / бары `<= t0`».
- Feature-тест no-lookahead: изменение `close[L]`/`close[D]` (бар/день решения) не
  меняет ни одного признака; изменение `close[D-1]` меняет ровно те, что на него
  опираются.
- Скалер/квантили/кривые калибровки: fit только на train (или train+val для
  финального артефакта), никогда на test.

## 5. Liquidity-gate (ADR-0009 Q6 / LOW «разреженная история», PIT)

При сборке датасета строка отбрасывается, если (пороги — `configs/features.yaml`):

- дней завершённой истории `< 1` (нет `close[D-1]`): невозможно посчитать даже
  `ret_1`/`gap_d0` → дроп, **и**
- баров дня D до `t0` `< min_bars_day_before_decision` (дефолт 5): внутридневные
  признаки деградированы → дроп.

Дальняя история даёт NaN в длинных окнах (`ret_60` и т.п.) — это переносится
флагами пропусков, а не дропом (XGBoost обрабатывает NaN нативно; логит — медианная
импутация по train). Параметры гейта фиксируются в конфиге, дроп-доля по контрактам
и сегментам пишется в manifest (нельзя молча дропать). Гейт PIT: использует только
D-1 и день D до t0.

## 6. Датасет и feature store

- Layout: `data/processed/datasets/<feature_set>/<version>/<SECID>.parquet` + `manifest.json`.
- Схема строки: `secid, t0, t1, y, side, segment, au, cls_w` + все признаки §3 +
  флаги пропусков.
  - `segment` ∈ {`train`,`val`,`test`} — маска `split.purge_embargo` на **полной
    популяции меток до гейта** (границы фиксированы по full-набору, см. §7);
    гейт-дропа нет в сегменте («unavailable»).
  - `au` — average uniqueness по train (на полном train ширине, но значения 0 для
    не-train строк); `cls_w` — class weights внутри train (0 для не-train).
- `manifest.json`: run_id, side, feature_set, version, git_sha, sha256(configs/features.yaml),
  sha256 кода, список признаков, per-contract counts (вход/drop/выход), дроп-доля по
  причинам гейта, границы сплита `train_val`/`val_test`, SHA256 parquet-файлов,
  **`segment_stats`** — `n`/`n_pos` (y=1) по train/val/test/excluded до и после гейта
  (нулевая событийность сегмента видна в артефакте, а не только в суммарном y-rate).
- Feature store: привязан к замороженному RUN; новые фичи — новый
  `<feature_set>/<version>` (не перезапись).

## 7. Сплит и веса

- Сплит: `split.purge_embargo(t0, t1, boundaries, trade_days, embargo=5)` с
  фракциями 70/15/15 (дефолты модуля). Границы вычисляются детерминированно по
  полной популяции: `chrono_split` → `B1=max(t0[train])`, `B2=max(t0[train∪val])`.
- `walk_forward_folds(t0, t1, trade_days, folds=6, step='1M', min_train_fraction=0.40)`
  — purged CV внутри train для выбора гиперпараметров.
- Веса тренировки: `sample_weight = au ⊙ cls_w` (train-строки); на val/test веса 0.
- Календарь торговых дней — уникальные дни `t0` из полной метки (UTC).

## 8. Бейзлайн-модели (trained on train, hyperparams — WFCV, порог/калибровка — val)

1. **Logit**: `StandardScaler` (fit на train) + `LogisticRegression(C tune, max_iter 2000)` —
   контроль линейного сигнала; 20–50 признаков (те же).
2. **XGBoost-GPU**: `XGBClassifier(device='cuda', tree_method='hist', n_estimators=600,
   learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
   min_child_weight=5, reg_lambda=1.0, eval_metric='aucpr')`, `scale_pos_weight` не
   нужен — веса идут через `sample_weight`. **Fail-fast**: если CUDA недоступна —
   ошибка, не тихий CPU (RULES §6).
   - Гиперпараметры: стартовые из конфига; настройка — по среднему PR-AUC по фолдам
     WFCV (не более нескольких сеток); выбор фиксируется в model card.
3. **Калибровка**: isotonic (при достаточном числе положительных в OOF-train, иначе
   Platt) на OOF-предсказаниях purged WFCV по train; применяется к train/val.
4. **Порог**: по **daily-каналу** validation (один бар на `(secid, день)` вокруг 15:55 UTC —
   та же функция `select_daily_candidates`, что в движке) подобрать `t` так, чтобы
   precision на этих кандидатах была ≥ 0.70, а ожидаемое число сделок/мес ≈ 6–10
   (доля отбора × плотность кандидатов/мес). Метрики на всех минутных строках не
   используются для порога (иначе размерность «доля минутных строк × daily-плотность»
   некорректна). Если в val нет daily-кандидатов, допускается fallback на все строки,
   но он **явно** пишется в артефакт (`threshold.channel = all_rows_fallback`).
   Если цель недостижима — фиксируем честный `NO_GO` (precision/recall/ECDF), test не
   сжигается (ADR-0012). Алгоритм выбора — `O(n log n)` (сортировка + префиксные суммы).
5. **Метрики (val, шаг 7 `backtest.metrics`)**: hit rate, Wilson LB, PR-AUC, ECE/Brier,
   PF_net, expectancy_R, trades/month; сравнение с always_long/momentum/random.

## 9. Интеграция с движком (шаг 7)

- Политика `model_probability_mask(daily_candidates, prob_table, threshold)`:
  для каждого daily-кандидата (`secid`, `t0`) берётся калиброванная вероятность из
  `prob_table` (DataFrame с `prob` или mapping `(secid, t0) -> p`); кандидат остаётся при
  `p >= threshold`. Функция чистая (таблица — аргумент, без I/O); отсутствующие
  вероятности считаются отдельно `missing_probability_mask` и **не дропаются молча**.
- Прогон: `scripts/backtest_model.py` загружает артефакт (`fit_result.json` → порог,
  `model.*` + `preprocessor.joblib` + `calibrator.joblib`), считает вероятности только для
  daily-канала и запускает движок шага 7 (метрики/стресс/отчёты). **Границы:** в движок
  попадают только `segment ∈ {train, val}`; строки test считаются и исключаются
  (`test_touched=false` в манифесте/отчёте). Отчёты:
  `reports/backtest-model/<RUN>/<side>/<model>.json|.md` + `manifest.json`,
  сравнение — `reports/baselines-<RUN>-<side>.md` (val-сегмент обоих сторон).
- Сравнение: always_long / momentum(5,0) / random(0–4) — из шага 7
  (`reports/backtest/<RUN>/<side>/`) на том же val-сегменте; test в сравнении не участвует.

## 10. Воспроизводимость

`seed` (default_rng/SKLEARN) в конфиге; manifest со sha256 кода+конфига+git; model
artifact — XGBoost `json` + calibration params + feature list, SHA256; `run.json`.
Один и тот же код признаков для backtest и live (шаг 8 фиксирует pipeline).

## 11. Golden-тесты (синтетика, без сети)

- Признаки на 5-баровом синтетическом 1m + 30-дневный daily: ручной расчёт
  `ret_1/ret_5/gap_d0/intra_ret_d0/vwap_dev_d0` — совпадение с формулами;
  изменение `close` бара решения не меняет признаки (no-lookahead);
  гейт: строка без истории/d0-баров отбрасывается.
- XGBoost: обучаем/logit на синтетической бинарной метке (100% разделимой) →
  PR-AUC ≈ 1; класс-веса ребалансируют; порог даёт ожидаемое число сделок.
- Каждая функция сборки/обучения — pure, детерминирована (одинаковый вход → байт-в-байт).

## 12. Обязательные тесты

`tests/test_features.py`, `tests/test_dataset.py`, `tests/test_baselines.py`:
splits (доли/хронология/purge/embargo), labels-joins, no-lookahead, gate (PIT),
weights (AU/cls), reproducibility (seed/SHA), XGBoost-cuda fail-fast (мок),
печать запрещена, абсолютные пути запрещены.

## 13. CLI

```text
scripts/features.py --run-id RUN-20261128-211210-3fe426b --side long --feature-set F1 --version v1
scripts/train_baseline.py --run-id RUN-20261128-211210-3fe426b --side long --feature-set F1 --version v1 --models logit,xgb
scripts/backtest_model.py  --run-id RUN-20261128-211210-3fe426b --side long --model xgb [--threshold 0.02]
```

Списки (`--models`, `--baselines`, `--secids`) принимают разделители `,`, `;` и пробел:
PowerShell разбивает `a,b` на два аргумента, поэтому парсер нормализует оба варианта.
`--models` по умолчанию `logit,xgb`; `backtest_model.py` отказывается запускаться без
`--threshold`, если в `fit_result.json` статус `NO_GO` (явное решение, не тихий выбор).

Manifest/отчёты: `data/processed/datasets/<fs>/<ver>/manifest.json`,
`data/processed/models/<model>/<ver>/…`, `reports/baselines-<RUN>-<side>.md`.

## 14. Приёмка шага 8 (G2-бейзлайны)

- Признаки/датасет/модели/калибровка/порог/интеграция существуют и воспроизводимы;
  полный pytest зелёный.
- Бейзлайны честно оценены на train+val (test не тронут), сравнение с
  always_long/momentum/random после издержек задокументировано, множественные
  сравнения учтены (Бонферрони/дефл. Sharpe — по шагу 7 метрикам).
- ANY-айб «модель бьёт бейзлайны после издержек на val» зафиксирован (да/нет) —
  вход в решение о нейросетях (план §7.1).
- Verification 3×2 (VER-20261130-007), мерж в main.

## 15. Результат первого прогона (2026-11-30) и блокеры

- Датасет F1/v1 детерминирован (parquet SHA256 байт-в-байт); события: train 31 570,
  val 3 430, **test 0** (y=1) — `manifest.segment_stats`.
- Logit и XGB обучены на GPU/CPU с purged WFCV; оба **NO_GO**: precision на daily-val
  1.6–1.8% при требуемых 70%, PR-AUC ≈ base rate (logit) / 0.087 WFCV (xgb).
- Интеграция с движком работает; на val обе модели проигрывают always_long/momentum/random
  (0 побед из 14–16 сделок; PF 0.135/0.868), тренировочный срез оптимистичен (PF 0.775/1.893).
- **Тест не является валидным окном приёмки**: 0 событий при k_tp=3.4/H=3 и test=2.8 месяца
  (row-count сплит при растущей плотности строк) — G7 «≥100 сделок» недостижим.
  Причины/решения — ADR-0013: расширение истории на rolling front-контракты 2019–2026,
  отдельный ADR по time-based сплиту, пересмотр k_tp/H только на train/val.
- `vwap_dev_d0` мёртв из-за `value=0` в ISS 1m; заполнение/смена источника — v2.
- Итог шага 8: честный **NO_GO**, нейросети не запускаются до закрытия блокеров.
