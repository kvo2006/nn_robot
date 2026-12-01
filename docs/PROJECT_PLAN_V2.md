# PROJECT_PLAN_V2 — рабочий план обучения ансамбля (2026-11-30)

Действующий план research-обучения. Заменяет в части данных/разметки/сплита шаг 8
`PROJECT_PLAN.md`; цели, риск-лимиты и gates G0–G10 сохраняются.

## 0. Что меняется и почему это работает

- v1: 6 контрактов-снимка 2026 года, метка на **каждую минуту** → 2.5 млн
  псевдодублей, но всего **3 779 независимых дневных решений и 42 события**.
- v2: **rolling front-контракты 2019–2026**, 16 инструментов (конфиг), **одно решение
  в день на контракт** → **31 712 независимых решений**, ~3 171 событие при 10%.
- Цель не меняется: `P(TP раньше SL) ≥ 0.70`, Wilson LB ≥ 0.60, ≥100 сделок test,
  ≥9%/квартал, месячная DD ≥ −3%, ≤10 сделок/мес.

## 1. Целевая математика (проверено 2026-11-30)

- Торговых дней 2019-01-10 … 2026-11-27 по календарю MOEX (IMOEX): **1 982**.
- 16 инструментов × 1 982 = **31 712** решений; при event rate 10% → **3 171 событие**.
- test = 15% торговых дней = **297 дней ≈ 14.2 месяца**.
- 8–10 сделок/мес × 14.2 = **113–142 сделки** в test → требование ≥100 выполнено.
- 70%: Wilson 95% LB при n=100 = **0.604**, n=126 = **0.613**, n=140 = **0.620**.
- 30 сделок/квартал × риск 0.4% × `E_net ≈ 0.75R` → **≈9%**; нужно `b=TP/SL ≥ 1.7`
  после издержек (план §2).
- Вывод: ограничение было не в объёме данных, а в дизайне вселенной/меток/сплита.
- **Проверка 2026-11-30:** IMOEX history 2019-01-10…2026-11-27 = **1 982** уникальных
  `TRADEDATE`; ISS 1m `SiH9` (2019-01-10) и `SiZ6` (2026-11-26) — по 500 баров/день
  (лимит запроса); `BRN9` — front Brent на 2019-06-13, 1m есть. Wilson LB пересчитан
  по стандартной формуле (n=100→0.6042, 126→0.6134, 140→0.6196).

## 2. Данные

### 2.1 Источники (основной + резерв)

| Источник | Что берём | Роль |
|---|---|---|
| MOEX ISS | 1m-свечи с 2019-01-10 (проверено: Si, RI, GD, SV, SR, GZ, EU, AF, LK, PT, PD; BR — front BRN9), daily history, specs, BUYSELLFEE, GO | основной backfill |
| T-Invest `history-data` | годовые zip 1m (2019–2026), turnover/`value`, gap-fill | второй источник, сверка, VWAP |
| T-Invest REST | инструменты, specs, GO, расписания | live/сверка |
| MOEX ISS daily | OPENPOSITION/VOLUME для выбора front-контракта | roll |

Если по контракту/году нет данных в ISS — берём T-Invest архив; если нет в обоих —
инструмент исключается на этот период (PIT-гейт), а не «добирается» долей test.

### 2.2 Universe v2 (rolling front)

- Кандидаты: `Si, RI, BR, GD, SV, SR, GZ, EU, AF, LK, PT, PD` (2019+; BR проверен:
  front BRN9 на 2019-06-13, 1m есть), `CR (CNY), MMI (MXI), NA (Nasdaq), SF (SPYF)` —
  с даты листинга. Итого 16 семейств в `configs/universe_v2.yaml`.
- Каждый торговый день: front = контракт с максимальным `OPENPOSITION`
  (fallback `VOLUME`); roll за 5 торговых дней до экспирации; неделя экспирации
  исключается; `contract_id`, `days_to_expiry`, `is_roll_window` — обязательные поля.
- Ликвидность: медианный дневной оборот ≥ 50 млн ₽, ≥500 сделок/день (PIT,
  по завершённым дням); спред/глубина — только forward-контроль (исторического
  стакана нет).
- Кластеры: index/currency/commodities/stocks; ≤1 позиция на кластер.

Конфиг: `configs/universe_v2.yaml`.

### 2.3 Объём и хранение

18 инструментов × 1 970 дней × ~600 1m-баров ≈ **21 млн строк**, parquet 5–15 ГБ;
daily/specs — единицы ГБ. Диск 872 ГБ — достаточно. Всё в `d:\Projects\nn_robot`.

### 2.4 Data quality (блокирующие до обучения)

1. Покрытие по инструменту/году: дни с барами / торговые дни ≥ 95%.
2. OHLC-инварианты, дубли `(secid, begin)`, монотонность времени.
3. Разрывы vs расписание; auction/clearing отдельно.
4. Сверка ISS ↔ T-Invest на пересечении: open ≥99.5%, |Δclose|>0.1% ≤10%.
5. Roll: нет меток через экспирацию; нет дублей контрактов.
6. Манифест на каждый датасет + SHA256; fail-fast при нарушении.

## 3. Разметка (одно решение в день)

- Решение: **один бар на `(contract_id, торговый день)`** в окне 15:45–16:05 UTC
  (≈18:55 MSK); entry = next open + entry_slippage.
- ATR — Wilder daily, строго `<= D-1` (PIT); `SL = k_sl·ATR`, `TP = k_tp·ATR`,
  вертикаль `H` торговых дней; SL-first при одновременном касании; гэп — open+slip.
- **Sweep только на train/val (ADR-0015):** расширенный поиск `k_sl ∈ [1.0, 2.5]`,
  `k_tp ∈ [1.5, 3.5]`, `H ∈ [1, 10]`; eligibility — cost-aware: событийность
  **9–15%** на cost-ok дневных кандидатах, `b_net = k_tp/k_sl − median(c_R) ≥ 1.9`
  (буфер над 1.7), `cost_ok_share ≥ 0.70` при `c_R ≤ 0.10`, `H ≤ 7` (лимит 3 позиции
  при 8–10 сделках/мес). Выбор — по `ev_net` после полных издержек, затем
  rate/покрытие/стабильность по годам, **не по test**.
- **Frozen:** `k_sl=1.5, k_tp=3.0, H=7` (rate 10.25%, b_net 1.937, EV +0.0103R,
  cost_ok 72.3%, 523 контракта, 23 890 меток; train 15 799 / val 3 827 / test 3 898,
  test positives 362). `1.25` отклонён (c_R>0.10 у ~40% решений, EV<0), H8 — из-за
  экспозиции >3 позиций.
- `y=1` = TP раньше SL; timeout — отдельный класс/вес; метки через roll/expiry
  исключаются.
- Артефакты: `data/processed/labels_v2/<run>/long/<secid>.parquet` + manifest +
  таблица событий по месяцам/инструментам.

## 4. Сплит (time-based)

- 70/15/15 **по торговым дням** (не по строкам), хронология.
- test = последние ~14 месяцев (≈295 дней), заканчивается на cut-off.
- purge = H + feature lookback; embargo = 5 торговых дней; assert `val,test ≤ 15%`.
- test используется один раз; после провала — новый forward-период.
- Проверка мощности до обучения: ожидаемое число сделок в test ≥ 100 при целевом
  пороге 8–10/мес.

## 5. Признаки

- Tabular 100–200: multi-timeframe returns (1m/5m/15m/1h/1d), realized/Parkinson/GK
  vol, range, gap, VWAP deviation (turnover из T-Invest), volume/OI z-score,
  term structure front/next, cross-asset returns/spreads/corr, regime (vol/trend/
  liquidity/HMM posterior), contract metadata (days_to_expiry, age, GO, tick value),
  calendar (expiry/roll, CBR, macro).
- Sequences для NN: 1m/5m/1h/1d окна 128–512 баров + asset embedding + контекст.
- PIT/no-lookahead: только завершённые бары/дни; scaler/quantiles — train.
- Feature store: `data/processed/features_v2/F2/<version>/` + manifest.

## 6. Модели и обучение

| ID | Модель | Вход | Роль |
|---|---|---|---|
| E1 | XGBoost/LightGBM/CatBoost-GPU | tabular | обязательный baseline |
| E2 | TCN (6–10 dilated causal blocks, 64–128 ch, kernel 3, residual, dropout 0.1–0.2) | sequences 128–512 × TF | временная динамика |
| E3 | Causal Transformer (4–6 слоёв, d_model 128–256, 4–8 голов, <10M параметров) | cross-asset tokens | межынструментные связи |
| E4 | Regime classifier (HMM/GMM/MLP) | vol/trend/liquidity | гейтинг/веса |
| E5 | Meta-labeler (CatBoost/MLP) | OOF E1–E4 + контекст | `P(TP раньше SL)` |
| E6 | Ensemble | constrained logit stacking, diversity penalty | финальный сигнал |

- Калибровка: isotonic/Platt на purged OOF train+val; ECE ≤0.05.
- Abstention: conformal; торгуем только при нижней границе выше порога.
- Seeds: 5 на NN; mean/std; final fit train+val (85%); test не трогаем.
- Отказ от NN, если не бьёт GBDT после издержек на val (план §7.8).


## 7. Политика решений и риск

- Порог — на validation: 8–10 сделок/мес, precision ≥0.70, `EV=p·b−(1−p)−c>0`.
- Каждая сделка: SL по рынку + TP; при сбое постановки — закрытие.
- Риск 0.4%/сделку, дневной −1.0%, месячный −3.0%, ≤3 позиции, ≤1 на кластер,
  ГО ≤35%, буфер 2.5×, заявка ≤30 млн ₽, `c_R ≤0.10`.
- Kill-switch: 4 убытка подряд, дрейф PSI/ECE, ошибка API/стопа → halt.

## 8. Валидация и приёмка

- Train: purged expanding WFCV (≥6 фолдов), early stopping внутри train.
- Validation: сравнение E1–E6, ablation, калибровка/порог на OOF train+val.
- Test (один раз): `n≥100`, hit ≥0.70, Wilson LB ≥0.60, PF_net ≥1.5,
  max monthly DD ≥ −3%, stress PF (×1.5/×2) >1.0.
- PBO/CPCV/deflated Sharpe; все триалы логируются; test не подбирается.
- PASS → freeze (веса, scaler, feature list, калибровка, порог, SHA256) → smoke
  1 контрактом → live; FAIL → test сжигается, новый forward-период.

## 9. GPU и воспроизводимость

- RTX 5060 Ti 16 ГБ, bf16 AMP, AdamW, cosine, grad clip 1.0, batch 256–1024,
  workers 6, pin_memory, persistent_workers; GPU util ≥70%; один GPU-джоб.
- `run.json`: git SHA, seed, config hash, data manifest SHA256, GPU/драйвер,
  версии, время, метрики. Чекпоинты/логи — внутри проекта.

## 10. План по неделям

| Неделя | Deliverable |
|---|---|
| 0 (1–2 дня) | `configs/universe_v2.yaml`; `scripts/build_front_universe.py`; проверка покрытия 2019+ по кандидатам |
| 1 | ingest 1m+daily по front-контрактам (ISS, T-Invest fallback), QA-гейты, манифесты |
| 2 | `labels_daily` + sweep k/H на train/val, таблица событийности, freeze labels v2 |
| 3 | dataset F2, GBDT/logit baselines, purged CV, калибровка, порог на val |
| 4 | TCN (5 сидов), сравнение с GBDT на val |
| 5 | Transformer + regime + meta + ensemble + conformal; ablation |
| 6 | stress/PBO/CPCV, один test, приёмка G7 или честный NO_GO |

## 11. Код/команды (новые артефакты)

```text
scripts/build_front_universe.py   # daily ISS -> front-контракт на каждый день
scripts/ingest_front.py           # 1m/daily/specs по front-контрактам (ISS + T-Invest)
scripts/labels_daily.py           # daily-decision triple-barrier
scripts/label_sweep.py            # event-rate sweep на train/val
scripts/features_v2.py            # tabular + sequences, feature store F2
scripts/train_gbdt.py             # E1, purged WFCV
scripts/train_tcn.py              # E2, 5 seeds, GPU
scripts/train_transformer.py      # E3, cross-asset
scripts/train_ensemble.py         # E4/E5/E6, calib/conformal
scripts/backtest_model.py         # уже есть, адаптировать под F2
```

## 12. Первые 48 часов (T1–T3)

1. **T1:** собрать front-календарь 2019–2026 по 12 базовым инструментам из ISS
   daily (OI/volume), проверить покрытие 1m по каждому контракту/году.
2. **T2:** скачать 1m/daily/specs для front-контрактов; T-Invest архивы — для
   turnover и gap-fill; QA-гейты; манифест нового RUN.
3. **T3:** сгенерировать daily-метки и таблицу событийности; зафиксировать
   k_sl/k_tp/H по train/val (цель 8–15% событий) — это вход в обучение E1.

Всё остальное (E1–E6) запускается только после T1–T3 и зелёных QA-гейтов.

