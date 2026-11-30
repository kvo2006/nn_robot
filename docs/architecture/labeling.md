# Labeling: triple-barrier + meta-label + weights + chrono split

**Статус:** черновик спецификации, реализация — фаза 2 (шаг 5 плана). Принятые решения —
[ADR-0002](../decisions/ADR-0002-labeling.md), план §3.3/§6, `configs/risk.yaml`, `configs/costs.yaml`,
`configs/validation.yaml`. Проверка реализации — 3 волны × 2 субагента (VER-...-004).

## 1. Скоуп (что входит в этот модуль)

1. `src/nn_robot/data/labels.py` — triple-barrier labeling (долгие/шорт) + мета-метка + fill-цены + r_multiple.
2. `src/nn_robot/data/weights.py` — average uniqueness, time-decay веса, class weights (внутри train).
3. `src/nn_robot/data/split.py` — хронологический сплит с purge/embargo и walk-forward expanding CV.
4. `configs/labels.yaml` — параметры метки/ATR/весов/сплита (схема ниже).
5. Тесты `tests/test_labels.py`, `tests/test_weights.py`, `tests/test_split.py`, `tests/test_no_lookahead.py`.
6. (Опционально, не в скоупе субагентов) `scripts/label.py` — прогон по лейку для tradable-6, интеграция оркестратором.

НЕ входит: cost model (шаг 6), event-driven backtest (шаг 7), модели/обучение (шаги 7–8). Это — фаза 2.

## 2. Входные данные (контракт из лейка)

Все — из `data/raw/moex_iss/<run_id>/...` (схема — `data-ingest-cycle2.md §5`):

- **candles 1m** `candles/<run_id>/<SECID>/1m.parquet`:
  колонки `begin` (`datetime64[us, UTC]`, монотонно, без дублей), `open, high, low, close, volume, value` (`int64`, цены в пунктах).
- **daily** `daily/<run_id>/<SECID>.parquet`:
  колонки `TRADEDATE` (`datetime64[ns]`, naive), `OPEN,HIGH,LOW,CLOSE,VOLUME` (`float64`, NaN для неторговых дней), `OPENPOSITION` (`int64`).
- **securities/specs** — для метаданных (не обязательны для меток; `LOTVOLUME`/`STEPPRICE` понадобятся на шаге costs).

Модуль должен работать на **фикстурах** (pytest) и на реальном лейке (интеграция) — без сети/токенов.

## 3. configs/labels.yaml (схема и дефолты)

```yaml
# Целевая переменная: triple-barrier + meta-label + weights + chrono split (ADR-0002, план §3.3/§6)
labeling:
  k_sl: 2.0                      # SL = entry * (1 - side*k_sl*ATR_pct)  (risk.yaml sl_atr_multiple)
  k_tp: 3.4                      # TP = entry * (1 + side*k_tp*ATR_pct)  (risk.yaml tp_atr_multiple)
  h_trading_days: 3              # вертикальный барьер H (стартово; тюнинг на validation)
  timeout_is_loss: true          # таймаут => y=0, но is_timeout=True (отдельный класс/вес)
  atr:
    period: 14                   # Wilder (RMA)
    anchor: daily                # ATR считается по дневным барам
    point_in_time: prev_day_close  # ATR и close — как на момент завершённого торгового дня ДО t
  entry_slippage_bps: 2          # entry = next_open * (1 + side*entry_slippage_bps/1e4)  (costs.yaml entry_bps)
  stop_gap_slippage_bps: 10      # гэп через SL: fill по open со сдвигом (costs.yaml stop_market_bps)
  tp_limit_slippage_bps: 0       # TP лимитом, флустуем по tp (costs.yaml tp_limit_bps)
  decide_every: 1m               # решение в конце каждого 1m-бара (все бары)
split:
  train_fraction: 0.70           # дублируют validation.yaml (assert согласованности в тестах)
  validation_fraction: 0.15
  test_fraction: 0.15
  purge: horizon                 # t1 <= boundary (окно метки не пересекает границу)
  embargo_trading_days: 5        # exclude первые 5 торговых дней сегмента после границы (план §3.3)
weights:
  use_average_uniqueness: true
  decay_half_life_bars: 30       # time-decay для bootstrap/sequential
  class_weights_within_train_only: true
```

Запрещены магические числа в коде: все значения берутся из конфига (pydantic-модель `LabelsConfig`, как в `universe.py`/`ingest.py`).

## 4. ATR (point-in-time, без будущего)

- Торговые дни контракта: уникальные `TRADEDATE` из daily со строками, где `CLOSE` не NaN (неторговые дни ISS — NaN/0-сентинел). Для каждого торгового дня D:
  `TR(D) = max(H-L, |H - C_prev|, |L - C_prev|)` на истинных (не-NaN) дневных барах (пропуски не искажают: C_prev — предыдущий ненулёвый close).
- `ATR_daily(D)` — Wilder RMA с периодом `atr.period` (14): `ATR_0 = среднее первых 14 TR`, далее `ATR_D = (ATR_{D-1}*(p-1) + TR_D) / p`.
- Для решения в момент `t` (внутри дня) ATR берётся **по последнему завершённому торговому дню раньше t**: `D_ref = last TRADEDATE < date(t)` (т.е. предыдущий торговый день; сегодняшний дневной бар в t ещё не закрыт — нельзя использовать его close). `atr_pct = ATR(D_ref) / C(D_ref)` (close этого дня). Если `D_ref` нет (первые 14 дней истории) — сэмпл пропускается (недобор ATR) с пометкой `atr_na=True`; такие сэмплы не входят в метки.
- Доказательство PIT: для каждого сэмпла берём данные строго до `t`.
- **Задокументированные консервативные случаи (не утечки, VER-20261130-004 A3):**
  (1) субботние/праздничные 1m-сессии без соответствующего бара в daily (~3.5% меток) дают ATR на 1 торговый день «старее», чем формальный `D_ref` (`_day_ordinals` мапит бар на ближайший предшествующий торговый день) — всегда прошлые данные, никогда будущее;
  (2) таймауты вблизи конца данных (нет полных H дней) обрезаются на последнем доступном баре — обработка без будущего.
  Оба случая не влияют на валидированный лейк (tradable-6 имеет плотную историю), задокументированы для трекера LOW при сборке обучающего датасета.

## 5. Triple-barrier labeling

Для каждого контракта (одна 1m-таблица, отсортирована по `begin`) и стороны `side ∈ {+1, -1}`:

1. Кандидат-моменты `t` = каждый бар, для которого существует следующий бар (`next_open`) и существует `D_ref` (см. §4).
2. `entry_price = open(next_bar_after_t) * (1 + side * entry_slippage_bps/1e4)`.
3. `sl = entry * (1 - side * k_sl * atr_pct)`; `tp = entry * (1 + side * k_tp * atr_pct)` (для long: sl<entry<tp).
4. Сканируем бары строго после `t` (от `next_bar` и дальше), до горизонта H=3 торговых дня:
   - для long: `TP hit` когда `bar.high >= tp`; `SL hit` когда `bar.low <= sl`; для short — инверсия.
   - **Правило неоднозначности (ADR-0002):** если в ОДНОМ баре затронуты и TP, и SL — консервативно **SL**.
   - Если TP-бар предшествует SL-бару строго и наоборот — первый. (TP и SL в разных барах на одной временной оси.)
   - Вертикальный барьер: если ни один барьер не затронут к концу 3-го торгового дня (включительно) — таймаут: `barrier='time'`, `y=0`, `is_timeout=True`.
5. **Гэп через SL:** если бар, где сработал SL, открывается за пределами SL (`side=+1`: `open <= sl`), то исполнение — по `open(bar)` **со сдвигом** `stop_gap_slippage_bps` в невыгодную сторону (`gap_fill=True`). Обычное срабатывание SL (бар коснулся уровня, open внутри) — fill по `sl` (маркет; доп. слиппедж на шаге costs).
6. **Fill-цены и r_multiple:**
   - `fill_tp = tp` (лимит; `tp_limit_slippage_bps=0`).
   - `fill_sl = sl` при не-гэпе (маркет на триггере; доп. слиппедж учтёт cost model на шаге 6);
     при гэпе через SL (`side=+1`: `open <= sl`) — `fill = open - side*stop_gap_slippage_bps/1e4*open`
     (для long гэп вниз: open − 10 bps·open; fill хуже/равен sl — консервативно).
   - `fill_timeout = close(last_bar_of_H)`.
   - `pnl_pct = side * (fill - entry) / entry`; `r_multiple = side * (fill - entry) / (entry - sl)`
     (для long знаменатель>0; для short `(sl - entry)`, т.е. `|entry - sl|`).
7. Выход — DataFrame (схема §7). Все сэмплы детерминированы; seed не нужен.

## 6. Meta-label target

- Вход: те же `t` + колонка `side` (сторона первичной модели; на этом шаге — placeholder long=+1).
- Выход — тот же triple-barrier для данной стороны (+ первичная метка `y`). Мета-цель = `y` (`tp_before_sl`).
- Модель обучения мета-классификатора — НЕ здесь (фаза 3, шаги 7–8); здесь — только конструкция таргета и тесты.

## 7. Выходная схема labels (КОНТРАКТ для weights/split)

```text
t0            datetime64[us, UTC]   # время решения (begin бара t)
t1            datetime64[us, UTC]   # время касания TP/SL или конца H-го дня
secid         str  (опц.)
side          int8  (+1/-1)
entry, sl, tp float64               # пункты
y             int8  # 1 = TP раньше SL, иначе 0 (таймаут => 0)
barrier       str   # 'tp' | 'sl' | 'time'
is_timeout    bool
gap_sl        bool
atr_pct       float64
fill_price    float64
r_multiple    float64               # в R (знаменатель |entry - sl|)
```

Окно метки = `[t0, t1]` (оба включительно). Именно по нему считаются purge/embargo/weights. Тесты на единый контракт — строго такие колонки; интеграция по нескольким контрактам добавляет `secid`.

## 8. weights.py (план §6.3)

- `average_uniqueness(df)` — по `t0/t1`: для каждого сэмпла уникальность = mean по его окну доли `1 / concurrency` (число одновременно «живых» окон в каждый момент); стандартная векторная реализация (сортированные t0/t1 + префиксные суммы, без O(N²)).
- `time_decay_weights(t1, half_life_bars=30)` — экспоненциальный спад по порядковому номеру бара (для sequential/bootstrap).
- `class_weights(y, *, within_train_only)` — веса обратно пропорциональны частоте класса в заданной выборке; вызывается только на train внутри модулей обучения (здесь — функция + тест, что веса не зависят от val/test частот вручную).
- Все функции — чистые, работают на любом DataFrame со схемой §7.

## 9. split.py (план §3.3; согласовать с configs/validation.yaml)

- `chrono_split(t0, train=0.70, val=0.15, test=0.15)` — по глобальному упорядоченному списку меток (все контракты) хронологически: train = первые 70% (по времени), val = след. 15%, test = последние 15% (непрерывный хвост). Порядок — только время, без shuffle.
  - Требование теста: `validation <= 15%`, `test <= 15%` (по числу сэмплов), test — последний отрезок.
- `purge_embargo(t0, t1, boundaries, embargo_trading_days)`:
  - **Purge:** сэмпл train/validation исключается, если `t1 > boundary` (окно метки пересекает границу). (Прямая реализация «из train удаляются метки, чьё окно [t0,t1] пересекает тестовый интервал».)
  - **Embargo:** из сегмента (validation/test) исключаются сэмплы с `t0`, попадающим в первые `embargo_trading_days` торговых дней после границы (т.е. сегмент начинает оцениваться с (E+1)-го торгового дня после границы).
  - Торговые дни — из общего календаря (объединение daily по контрактам или параметра `trade_days`).
  - Возвращает булевы маски train_mask/val_mask/test_mask на исходных сэмплах (после purge/embargo).
- `walk_forward_folds(t0, t1, folds=6, step='1M', min_train_fraction=0.40)` — expanding: каждый фолд = трен на всех сэмплах до границы фолда (с purge/embargo) vs eval = следующий 1M отрезок. Свободный API для шага 8; тесты на фикстурах.
- Все функции детерминированы; assert в коде: доли <= 15% для val/test, хронология.

## 10. Обязательные тесты (примеры, не исчерпывающе)

- **no-lookahead/leakage:** (1) метка строится строго по барам > t и ATR по дню < t; после построения добавляем искусственный шок ПОСЛЕ t1 — метка не меняется; (2) ATR на момент t не содержит сегодняшнего дневного close; (3) сэмпл, чьё окно пересекает экспирацию/конец данных — обрабатывается без ошибки и не тянет будущее.
- **triple-barrier:** TP-раньше-SL → y=1; SL-раньше → y=0; оба в одном баре → SL (y=0); таймаут → y=0 + is_timeout=True; гэп через SL → gap_sl=True, fill по open со сдвигом; entry = next_open со слиппеджем; r_multiple знак/величина на хрестоматийных примерах (long: entry=100,sl=99,tp=106 → r_multiple=+6; timeout с fill ниже entry → отрицательный/малый).
- **ATR:** Wilder RMA на маленькой фикстуре сверяется с ручным расчётом; первый период (недобор) → atr_na/skip.
- **weights:** unique-concurrency на двух перекрывающихся метках = 0.5; отсутствие O(N²) на граничном размере; time-decay монотонен; class weights не трогают val/test.
- **split:** доли <=15%/15%; test — непрерывный хвост; purge удаляет метки с t1>B; embargo исключает первые E торговых дней сегмента; воспроизводимость (тот же вход → те же маски); assert сходимость с `configs/validation.yaml` (0.70/0.15/0.15).
- **reproducibility:** seed-независимость (метки без случайности); два прогона — побайтно равные DataFrame.

## 11. Стиль/ограничения

- Python >= 3.11, типизация публичных функций, `pathlib`, pydantic-конфиг (`LabelsConfig`), без магических чисел.
- Всё офлайн, только фикстуры; никакой сети/токенов/`.env`.
- Файлы: `src/nn_robot/data/{labels,weights,split}.py`, `configs/labels.yaml`, `tests/test_{labels,weights,split,no_lookahead}.py`.
- Существующий код не ломать: `pytest -q` — все старые тесты (195) остаются зелёными, новые — проходят.
- Документация на русском, код/имена на английском; комментарии в коде — английский.
- Запрещены абсолютные пути; `data/processed/labels/...` — только через `base.yaml paths.data_processed`.

## 12. Команды воспроизведения

```powershell
.\scripts\run.ps1 -m pytest -q            # все тесты (старые + новые)
.\scripts\run.ps1 -m pytest tests/test_labels.py tests/test_weights.py tests/test_split.py tests/test_no_lookahead.py -q

# Генерация меток из лейка (пример: tradable-6 side=long, RUN-20261128-211210-3fe426b)
.\scripts\run.ps1 scripts\label.py --run-id RUN-20261128-211210-3fe426b --secids SiZ6,SRZ6,GZZ6,IMOEXF,CNYRUBF,USDRUBF --side long
# Выход: data\processed\labels\<run_id>\<side>\{<SECID>.parquet, manifest.json}; отчёт reports\labels-<run_id>-<side>.json
# Детерминизм: повторный запуск даёт байт-в-байт одинаковые *.parquet (SiZ6 sha256 88942bff…)
```
