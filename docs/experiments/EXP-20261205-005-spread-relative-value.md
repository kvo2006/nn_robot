# EXP-20261205-005-SP-v1-relative-value-spread

- **Статус:** failed (честный NO_GO, pre-registered gate T-20261205-12 не пройден)
- **Автор/оркестратор:** субагент T-20261205-12 (opencode)
- **Дата:** 2026-12-05
- **Git SHA:** не коммитилось (рабочее дерево, артефакты на `wip/`-потоке; merge после 3×2)
- **Конфиг:** `configs/labels_v2.yaml` (геометрия ADR-0020: k_sl=1.0, k_tp=1.65, H=30, atr=14, entry_slip 2 bps) + `configs/costs.yaml`
- **Данные (манифест):** `data/processed/labels_spread/RUN-20261205-235000-daily/{long,short}/manifest.json`; v3-daily лейк `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily` (вход)
- **Сплит:** 1400/299/299 (границы 2024-07-25/2025-09-25, purge=H30/embargo=5 в split_summary; экономика — train+val **без** purge, recheck-протокол; test исключён до агрегатов)
- **GPU:** не требуется (CPU-only labeling pipeline)
- **Связанные ADR:** ADR-0020 (геометрия), ADR-0018 (комиссия от ГО), ADR-0021 (short/кросс-секция), ADR-0024 (no-idle), S3 из PLAN-20261205-target-recovery

## 1. Гипотеза (до просмотра test)

S3: относительная стоимость — спред front/next по календарю (внутри семьи). Лейбл-пространство
спреда ни разу не строилось. Гипотеза: база `P(TP раньше SL)` на cost-ok train+val строках
`≥ 0.55` при `throughput ≥ 7.5/мес` и `c_R_median ≤ 0.10` на 16 семействах × long/short
(T-20261205-12, TRIALS.md:264). Иначе — честный NO_GO по спреду **без модели** (запуск модели не
оправдан).

## 2. Метод

- Вход: v3-daily лейк (11 колонок, incl. OPENPOSITION), front-календарь `front_v2` (ось решений).
- Пара по завершённому дню D: OI-ранк `argsort(-OPENPOSITION, kind='stable')` по всем контрактам
  семьи; rank0=front, rank1=next (тот же закон, что `features_v4.family_curve_frame`). Окно болтается
  на **фактических SECID** пары, зафиксированных в D.
- Спред `s = ln(P_front/P_next)`. ATR = Wilder-14 `|Δs|` по истории **той же пары**, as-of-D-1
  (решение в D не читает close D; вход — open D+1) — семантика `<= D-1` как в `labels_v2`.
- Бариеры по закрытиям близким (интрадей high/low спреда нет — документированная консервативность);
  SL-first при неоднозначности; fill = tp/sl при касании, последний наблюдаемый close на
  timeout/expiry. `ATR_MIN=1e-9` — ниже (нулевая условная волатильность) спред-день не торгуем.
- Вход в open D+1 с по-ножным слиппеджом: long = buy front/sell next (`entry=ln(ef/en)`, buy `*(1+s)`,
  sell `*(1-s)`), short — зеркально.
- Двух-нога издержки `attach_two_leg_costs` (mirror `CostModel.breakdown`, 1 контракт, тир-1,
  margin ADR-0018, **без ГО-неттинга** — консервативно): `sl_dist_L = k_sl·atr·notional_L`,
  `sl_total = slf+sln`, `c_R=(cash+slip)/sl_total`, `cost_ok = c_R ≤ 0.10`.
- Экономика клетки (train+val, recheck): `base_cost_ok` = mean(y) на cost-ok;
  `throughput = 3·21/hold` (POSITION_CAP=3); `c_R_median` на всех train+val; `b_net = k_tp/k_sl − c_R_median`;
  `EV_measured = p·k_tp − (1−p)·k_sl − c_R_median`; day-block bootstrap CI (B=2000, seed 20261205).
- Детерминизм: `created_utc` из run-id, rerun-проверка.

## 3. Результаты (train+val, gate)

| Метрика (long / short) | Значение | Гейт | Вердикт |
|---|---:|---:|---|
| n_labels | 25 755 / 25 755 | — | — |
| n_trainval | 21 981 / 21 981 | — | — |
| n_cost_ok (share) | 629 (2.86 %) / 629 (2.86 %) | — | — |
| **base_cost_ok** | **0.1558 / 0.1669** (CI long [0.127, 0.186]) | **≥ 0.55** | FAIL |
| **throughput** | **6.06 / 6.11**/мес (hold 10.40/10.32 дн) | **≥ 7.5** | FAIL |
| **c_R_median** | **0.6579 / 0.6579** | **≤ 0.10** | FAIL |
| b_net | 0.9921 / 0.9921 | — | — |
| EV@measured | −0.690R / −0.667R (CI ∋ 0, сильно <0) | — | — |
| EV@0.70 | +0.394 / +0.394R | — | — |
| required_lift | 4.493 / 4.193 | — | — |
| returns_quarter_pct | −5.01 % / −4.89 % | — | — |
| cost_ok_share | 0.0286 / 0.0286 | — | — |
| **Вердикт** | **NO_GO** / **NO_GO** | — | **NO_GO** |

Распределение y на cost-ok: hold 9.6 дн, y_rate 0.1595 (vs 0.3065 на всех) → cost-фильтр
выбирает очень тонкий и неквалифицированный хвост.

## 4. Test

**НЕ читался / НЕ сжигался.** Стоп-правило сработало на train+val: база, throughput и c_R_median
все три за пределами гейта — запуск модели/судей не оправдан, test остаётся нетронутым.

## 5. Проверка

- [ ] Волна 1: воспроизведение (A1) + код (A2) — PENDING (после merge-решения оркестратора)
- [ ] Волна 2: утечки (A3) + статистика (A4)
- [ ] Волна 3: адверсариальная (A5) + приёмка (A6)
- Внутренние проверки на этом этапе: 9 unit-тестов `tests/test_spread_v2.py` (pair-switch по фактическим
  SECID, no-lookahead «poison C», монотонный спред → все TP/SL + зеркальность long/short,
  expiry-forced close, mirror двух-ногих издержек, notional-guard, ATR_MIN, детерминизм);
  полный pytest **1089 passed exit 0**; независимый пересчёт экономики из parquet — совпал
  (base 0.1558, c_R 0.6578, hold 10.40, throughput 6.06, b_net 0.9921); rerun с тем же run-id —
  SHA **байт-идентичны** (long `1c9d45ca…`, short `508d7672…`).

## 6. Решение

**Отклонено (честный NO_GO).** Спред front/next (S3/SP/v1) не даёт операционно торгуемого
лейбл-пространства при frozen-геометрии и двух-ногих издержках. Причина — измеренная, не
предположенная: абсолютная защитная дистанция спреда (SL = k_sl·ATR, ATR_спреда медиана 0.24 %,
p90 0.80 %) настолько мала, что round-trip издержки двух ног (слиппедж 12 bps/нога + комиссия
от ГО, margin) дают `c_R_median ≈ 0.66` → только 2.9 % строк проходят `cost_ok ≤ 0.10`, и на этом
выжившем хвосте база 0.156 ≪ 0.55 (далее: недостаточность throughput 6.1 < 7.5 из-за hold 10.4 дн).
- Согласуется с траекторией проекта: близкие relative-value сигналы (M_* grid max lift 1.199,
  edgebank A/B FAIL) тоже упираются в стоимость (см. §8 PLAN-20261205).
- Кавеаты консервативности (в сторону NO_GO): close-resolution без интрадей high/low; двух-нога
  издержки без ГО-неттинга; ATR as-of-D-1; per-leg слиппедж. Ослабление любого из них могло бы
  поднять cost-ok-долю, но это смена правил издержек — вне scope S3, требует ADR.
- Следующее: (a) I5 (полная daily-кривая: целостная term-structure/ко-варная структура из v3,
  не только front/next пара) — уже начато как EXP-20261205-004; (b) I2 (1m-последовательности
  окна D) — по плану no-idle. W3 forward-сбор фоном, не гейт. Цель/риск/сплит/геометрия не менялись.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\build_spread_labels.py --run-id RUN-20261205-235000-daily --side both
# артефакты: data/processed/labels_spread/RUN-20261205-235000-daily/{long,short}/all-{side}.parquet
# отчёты:   reports/spread-RUN-20261205-235000-daily-{long,short}.{json,md}, -daily.json
# однострочная проверка экономики из parquet — в журнале/у оркестратора
```

SHA256:

- `all-long.parquet`  = `1c9d45caff86a95ebe5e508afa0ffaff87e4409378992156f27c9f17930f614a`
- `all-short.parquet` = `508d7672d185d20d5f0ecfe564becc5b27410482a20b0cce6c0f957996905d20`
