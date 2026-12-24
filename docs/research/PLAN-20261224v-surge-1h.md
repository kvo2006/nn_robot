# PLAN-20261224v «SURGE-1H», ревизия 4 — проходная рецептура найдена: IC ≥ 0.10–0.135 + ATR-стопы + vol-targeting + k=8/20

- **Статус:** **предложен 2026-12-24, ревизия 4** (после R1→R2→R3; ревизии 1–3 отозваны, их посылки
  проверены и уточнены числами — §0.1). Ветка `wip/lp-net`.
- **Основание (числа):** [reports/surge-r1-recheck-20261224](../../reports/surge-r1-recheck-20261224.md)
  (`fde205c8…`), [reports/surge-r2-v4-books-20261224](../../reports/surge-r2-v4-books-20261224.md),
  [reports/surge-r3-vt-20261224](../../reports/surge-r3-vt-20261224.md) (исправлен Σrisk-гейт, ATR-книги,
  vol-targeting, проходные точки); `test` не читался (n_test=0).
- **Решения:** [ADR-0049](../decisions/ADR-0049-surge-event-trigger-scaled-barriers.md) — ATR-масштаб стопов
  (принято по книге: +0.68 пп mean, хвост лучше); [ADR-0050](../decisions/ADR-0050-portfolio-capacity-k8.md) —
  ёмкость k=8/20 (+ пол f_i 0.25 % → 0.10 % для k=20); [ADR-0051](../decisions/ADR-0051-voltarget-weight-scaling.md) —
  vol-targeting веса (`w ∝ √(v_med/v_t)`, clip 0.4–1).
- **Пре-рег:** T-20261224-82…87 ([TRIALS](../experiments/TRIALS.md)) — вносится **до кода** волны P0.
- **Бюджет:** ≤6 рабочих дней, ≤12 GPU-ч. **Цель и порог** — T-20261217-54 без изменений.

## 0. Что измерено (R1 → R3) и почему ревизия 4 «проходная»

### 0.1 Снято/исправлено (каждое — числом)

| утверждение | факт | вывод |
|---|---|---|
| rev.1: событийный лонг \|ret1h\|≥4 % + σ-стопы | +217…+430 бп в train, 2024 −36, 2025 −2 (val) | снято (R1) |
| rev.1: 15m-сетка = рычаг nw | `nw_free = (слоты/мес)/hold_slots × occ` — инвариант | снято (R1) |
| rev.1: час-гейт = бесплатные бп | allow main 10–17: mean 1.26 (хуже 1.645); h10–14: 2.146 | только nested (R1) |
| rev.2/rev.3: «ATR-стопы в книге не дают Δ» | это был **баг Σrisk-гейта** (сравнение с 5 % вместо 5 % NAV); после исправления parity v4 ≡ v2 точный (2200/41.4/1.645/−4.77/−7.80/−17.78) и ATR-стопы (TP 8 %) дают **+0.68 пп mean** при k=8 (1.645 → 2.321), p5 −3.11, worst −4.18, maxDD −11.38 | **принято** (ADR-0049) |
| rev.3: «полный гейт требует IC ≈ 0.35» | верно **без** vol-targeting; с vt проходная точка — IC 0.098 (k=20) / 0.135 (k=8) | **уточнено** (R3) |
| пол −2.5 % как лечение хвоста | k=8: worst −6.49 → −6.70; k=20 −3.69 → −5.19 | не лечит (R2) |

### 0.2 Опорные числа (judge v2 frozen, OOF-скор n1, 20 087 слотов × 153 имени)

База n1 (H24/c48/SL2/TP4): EVg 41.4, nw 6.11, mean 1.645, σ 5.353, p5 −4.77, worst −7.80, maxDD −17.78;
**IC 0.0599**. Оракул `rank_pct_h8`: k=5 — worst −3.35/maxDD −11.85 (гейт невыполним); k=8 — worst +1.83/
maxDD −6.21; k=20 — worst +4.77/maxDD −3.16.

**Проходные точки (judge v4: ATR `SL_i=max(2 %,2·ATR20_i)`, TP 8 %, Σrisk NAV-относительный, vol-targeting
`w ∝ √(v_med/v_t)` clip 0.4–1, гарды judge v2, `w = nav/k`):**

| IC (смесь n1+оракул) | k | vt | EVg бп | mean | σ | p5 | worst | maxDD | PASS |
|---:|---:|---|---:|---:|---:|---:|---:|---:|:--:|
| 0.060 (реальный n1) | 8 | none | 52.3 | 2.321 | 4.93 | −3.11 | −4.18 | −11.38 | — |
| 0.060 | 20 | sqrt | 36.0 | 1.262 | 2.91 | −2.65 | −4.67 | −9.51 | — |
| **0.098** | **20** | **sqrt** | 61.7 | **3.037** | 3.01 | −0.49 | **−2.13** | **−5.54** | **PASS** |
| 0.098 | 8 | sqrt | 64.8 | 2.772 | 3.90 | −2.76 | −5.20 | −11.14 | — |
| 0.117 | 20 | sqrt | 70.0 | 3.619 | 3.24 | −0.55 | −3.81 | −7.13 | — |
| **0.135** | **20** | **sqrt** | 84.7 | **4.578** | 3.28 | 0.00 | **−1.84** | **−4.31** | **PASS** |
| **0.135** | **8** | **sqrt** | 106.6 | **5.604** | 5.76 | −1.19 | **−2.59** | **−7.94** | **PASS** |
| **0.171** | 20 | q90 | 93.6 | **5.946** | 3.79 | 0.00 | **−1.94** | **−7.13** | **PASS** |
| **0.204** | 8 | sqrt | — | **6.152** | 5.15 | 0.00 | **−1.61** | **−9.15** | **PASS** |

**Без vt** те же точки по хвосту не проходят (IC 0.135 k=8: worst −6.70/maxDD −17.6; IC 0.171 k=8:
worst −6.49/maxDD −8.77). Vol-targeting снимает именно хвост (σ падает: 5.31→3.28 при k=20), почти не
трогая mean.

### 0.3 Почему это план с реальной вероятностью (декомпозиция цели)

Цель T-20261217-54 раскладывается на три измеряемые части, две из которых **уже закрыты**:

1. **Хвост** (`p5 ≥ −3`, `worst ≥ −3`, `maxDD ≥ −10`) — **закрыт механикой**: ATR-стопы (ADR-0049) +
   vol-targeting (ADR-0051) + k=8/20 (ADR-0050). Измерено: IC 0.098/k=20 → p5 −0.49, worst −2.13, maxDD −5.54.
2. **Mean** — линейно по IC (фронтир): IC 0.098 → 3.04 (k=20); 0.135 → 4.58 (k=20) / 5.60 (k=8); 0.171 → 5.95.
   Требуется **IC ≈ 0.10–0.135** против текущего **0.060** — рост ×1.65…2.25.
3. **IC** — единственная оставшаяся работа. Опора: (a) 1m-лейк 153 имён ещё не превращён в признаки
   (использовано 8 из десятков возможных); (b) потолок 62 признаков 0.060–0.067; (c) кросс-актив/индекс/
   фьючерсы как признаки не строились; (d) модели с вложенным выбором гиперпараметров на 62 признаках не
   обучались (n1 — фикс. 8 эпох).

**Ворота плана (числа, а не мнения):**
- **G1:** IC ≥ 0.10 на OOF (парный CI ∌0 к n1) → при k=20/ATR/vt книга проходит гейт (измерено: mean 3.04,
  worst −2.13, maxDD −5.54).
- **G2:** IC ≥ 0.135 → комфортный запас (mean 4.58, worst −1.84, maxDD −4.31 при k=20; или k=8 без смены
  пола f_i: mean 5.60, worst −2.59, maxDD −7.94).
- Если IC-плато < 0.10: расширять признаки до всех 1m-микроструктурных и кросс-активных блоков; следующий
  цикл — forward-микроструктура (ADR-0022, ≥60 торг. дней) и опционные IV.

### 0.4 Очередь волн (P0–P5; GPU-волны безусловны)

| # | волна | что делает | число-опора | критерий |
|---|---|---|---|---|
| P0 | **judge v4 + канон** (CPU ≤1 д) | `surge_judge_v4.py`: механика judge v2 + per-trade `SL_i/TP_i` + Σrisk (NAV-относительный) + `w_scale` (vt); parity fixed ≡ v2; канон R1/R2/R3; nested-выбор параметров vt (окно/клип/степень) на train-фолдах | ATR-книга k=8: mean 2.321; vt: IC 0.098 k=20 PASS | parity True; канон совпал; vt nested; тесты; EXP, VER 2/2 |
| P1 | **признаки 1m + кросс-актив** (CPU/I-O ≤2 д) | 1m: OFI/tick-rule, VPIN, realized skew/kurt (5/15/60м), jump-статистика, POC/value area, аукционный дисбаланс; кросс-актив: индекс/фьючерсы/сектор, lead-lag, спред; календарь PIT; абляция rank-IC по группам | 62 признака: потолок 0.060–0.067 | ΔIC ≥ +0.01/группа; суммарно IC ≥ 0.10 |
| P2 | **модели v3** (GPU ≤6 ч) | GBDT L2-rank (tuned) + MLP + constrained-стек; ≤300 признаков; purged WFCV 8; 5 сидов; контроли n1 и rank-CE; аблации P1 | G1: IC 0.10 → mean 3.04 (k=20) | **G1: IC ≥ 0.10** (парный CI ∌0 к n1) |
| P3 | **последовательности/кросс-секция** (GPU ≤4 ч) | xLSTM и Mamba 120×8 + cross-sectional attention (MASTER/HIST); абляция «120→агрегаты» | G2: IC 0.135 → mean 4.58 | **G2: IC ≥ 0.135** |
| P4 | **сборка книги** (CPU ≤1 д) | ATR (k_sl, TP nested), vt (nested), k=8/20, гарды, hour-маска/порог (nested), пол; OOF-книга; отчёт T-20261217-54 | проходные точки §0.2 | PASS или честный FAIL с числом требуемого IC |
| P5 | freeze + один `test` | model card, SHA256 | — | только при цели (ADR-0044) |

## 1. Цель, инварианты, метрики

- **Цель:** 3.0 %/мес; **единственный числовой порог — T-20261217-54 (не менять):** `mean ≥ 3.0 %/мес ∧
  p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB > 0 ∧ placebo`, cost drag ≤ 0.30 %/мес, missed ≤ 1 %,
  n ≥ 100, ECE ≤ 0.05 (на test).
- **Инварианты:** сплит train ≤2023-09-12 / val ≤ **2025-04-23 (VAL_END)** / test ≥ **2025-04-24**; `test`
  не читать до P5; PIT; 14.5 бп RT (строка 10 бп RT); ≤1 на кластер; `f_i = w·SL_i ∈ [0.25 %, 1.5 %]`
  (при k=20 — пол 0.10 % по ADR-0050); `Σrisk ≤ 5 %` NAV; gross ≤ 100 %; `TP ≥ 2×SL_i`; SL-first; gap-fill;
  вход ≥ T+7 мин; дневной стоп 2 %/3 %; чекпоинт −3 % → defensive; пустой портфель штатен; живая торговля
  запрещена; judge v2/v3 read-only; субагентов ≤ 2 одновременно.
- **Метрики:** rank-IC per-slot (выбор модели), EV_gross/net бп, `nw_free`, mean/p5/worst/maxDD/σ, cost drag,
  парный Δ (month-block bootstrap) с CI, placebo ≥ 100, FDR, PBO/CPCV, by-year (≥ 5/7).

## 2. Принципы (что запрещено)

1. Производные абсолютные пороги — запрещены; терминал «план исчерпан» не применяется (ADR-0042).
2. IC — метрика выбора, книга judge v4 — метрика решения.
3. Per-trade эффект не считается доказанным без книги (урок R1→R2).
4. MSE-доходность — только baseline-контроль; дивиденды без PIT — запрещены.
5. Пре-рег в TRIALS **до** кода; все триалы логируются; `test` — один раз; frozen read-only.
6. Правило вклада: идея без Δ (CI включает 0) снимается; непрошедший вариант заменяется следующим.
7. Любой судья/симулятор обязан проходить parity с judge v2; Σrisk — NAV-относительный (урок R3).
8. Nested-выбор: k_sl, TP, vt (окно/клип/степень), k, hour-маска, порог — на внутренних фолдах train.
9. Никаких «улучшений отчёта» — только механика (уровни, ёмкость, vt, абстенция).

## 3. Детали волн

**P0 (CPU ≤1 д; T-20261224-82).** `src/nn_robot/signal/surge_judge_v4.py`: механика judge v2 (кэш `cash < w`,
гарды day_stop 2 %/day_cash 3 %/checkpoint −3 %, warmup 60, PIT-liq ≥ 3 млн ₽/ч, вход T+7′, SL-first,
gap-fill, own-bar time-exit, wall_cap = 2H) + per-trade `SL_i = max(sl_floor, k_sl·ATR20_i)`,
`TP_i = tp_rule(SL_i)` (`8pct`), Σrisk-гейт `Σf_i ≤ 5 %·nav` (NAV-относительный!), `w_scale` (vt).
Parity fixed ≡ v2 точный. Nested-выбор vt-параметров (окно 20/60/120, степень 0.5/1.0, клип 0.25/0.4/0.5,
порог q50/q75/q90) на train-фолдах + подтверждение на val. `tests/test_surge_judge.py` (≤12): parity,
`TP_i ≥ 2·SL_i`, Σrisk (NAV), vt-монотонность (s_t ≤ 1), SL-first, gap-fill, шорт-зеркало, детерминизм,
`n_test = 0`. Выход: `reports/surge-d0-*.{json,md}` (канон==RERUN ×2), EXP-20261224-002, VER 2/2.

**P1 (CPU/I-O ≤2 д; T-20261224-83).** `df-c1`: 62 канона `df-h1` + блоки:
- 1m-микроструктура (153 имени): tick-rule/OFI signed volume, VPIN, realized skew/kurt (5/15/60 мин),
  jump-статистика, профиль объёма (POC, value area), аукционный дисбаланс (open/close), активность минут;
- кросс-актив: индекс/фьючерсы/сектор (доходность, вол, спред), lead-lag соседей;
- календарь (PIT): экспирации, див-окно, праздники.
QA: PIT, hard-cut ≤ VAL_END, `n_test = 0`, манифест SHA256. Абляции: ΔIC каждой группы (purged WFCV 8,
парный bootstrap). Цель суммарно IC ≥ 0.10. `tests/test_surge_data.py`.

**P2 (GPU ≤6 ч; T-20261224-84).** `src/nn_robot/models/surge_model.py`: GBDT L2-rank (tuned depth/lr/λ,
early stop на внутренних фолдах) + MLP; вложенный выбор эпох/lr/dropout; слот-равные веса; 5 сидов;
детерминизм (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `use_deterministic_algorithms(True)`, fp32 для сравнений)
или same-day paired control; `run.json`; контроли n1 и rank-CE; аблации групп P1. Цель **G1: IC ≥ 0.10**
(парный CI ∌0 к n1). Выход: `reports/surge-p2-*`, EXP, VER 2/2.

**P3 (GPU ≤4 ч; T-20261224-85).** `src/nn_robot/models/surge_seq.py`: xLSTM и Mamba 120×8 на новых каналах +
cross-sectional attention (MASTER/HIST-стиль); абляция «120→агрегаты». Цель **G2: IC ≥ 0.135**.
Выход: `reports/surge-p3-*`, EXP, VER 2/2.

**P4 (CPU ≤1 д; T-20261224-86).** `src/nn_robot/signal/surge_policy.py`: сборка книги с ATR-стопами, vt,
k ∈ {8, 20}, гардами; OOF-книги (n1-контроль, ATR, ATR+vt, +модель, k=8/20) + отчёт T-20261217-54 полностью
(placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag ≤ 0.30 %, missed ≤ 1 %, тариф 10 бп).
Выход: `reports/surge-p4-*`, EXP, VER 2/2.

**P5 (≤0.5 д; T-20261224-87).** freeze + один `test` (ADR-0044) при PASS по T-20261217-54 + model card.

## 4. Что финансируется, что условно, что вырезано

| идея | статус | число-опора |
|---|---|---|
| judge v4: ATR-стопы `SL=max(2 %,k_sl·ATR20)`, TP 8 % | **финансируется (P0, ADR-0049)** | книга k=8: mean 1.645→2.321, p5 −3.11, worst −4.18, maxDD −11.38 |
| vol-targeting `w ∝ √(v_med/v_t)`, clip 0.4–1 | **финансируется (P0, ADR-0051)** | IC 0.098 k=20: mean 3.04, worst −2.13, maxDD −5.54 |
| k=8 / k=20 (пол f_i 0.25 %→0.10 % для k=20) | **финансируется (P0, ADR-0050)** | оракул k=5 worst −3.35 → k=8 +1.83; vt-точки k=20 |
| признаки 1m/кросс-актив/календарь | **финансируется (P1)** | цель IC ≥ 0.10 (G1) |
| GBDT L2-rank + MLP + constrained-стек | **финансируется (P2)** | G1: IC ≥ 0.10 → mean 3.04 (k=20) |
| xLSTM/Mamba 120×8 + cross-sec attention | **финансируется (P3)** | G2: IC ≥ 0.135 → mean 4.58 |
| hour-маска (h10–14, nested), порог абстенции, пол | условно (P4) | mean 2.146 / 2.184 на n1 |
| событийный лонг; 15m-сетка; k<5; k>5 на n1; risk-off по market-vol; hazard/quantile; masked pretrain; TRA/DoubleAdapt | **снято / условно** | §0.1; R1/R2/R3 |

## 5. Git и сохранение прогресса (обязательно)

- После каждой волны: пре-рег в TRIALS **до** кода → код + тесты → `.\\scripts\\test_fast.ps1` → полный
  `pytest` на закрытии волны → `канон == RERUN ×2` → EXP, VER (reduced 2/2) → **commit + push `wip/lp-net`
  + tag `sg-P<k>-done`** → STATE/NEXT/journal/TRIALS. WIP-коммит ≤60 мин; `main` — только после 6 PASS/DoD.
- Никогда не коммитить `.env`, `.venv`, токены, `data/raw/*`, `data/processed/datasets/*` (только манифесты),
  `artifacts/*`, сырые `logs/*`. Неудачная волна = коммит FAIL-отчёта с числами.
- **Прогресс по волнам сохраняется в git обязательно.** В STATE сохранять ссылки `PLAN-20261221u-bigmove-1h.md`,
  `PROMPT-20261221u-short.md`, `ADR-0047-…` (гард) и не превышать бюджет 30 КБ.

## 6. Бюджет и стоп-условия

- Время: P0 ≤1 д; P1 ≤2 д; P2 ≤0.5 д; P3 ≤0.5 д; P4 ≤1 д; P5 ≤0.5 д; всего **≤6 дней**. GPU **≤12 ч**
  (P2 ≤6, P3 ≤4, P5 ≤2). CPU-джобы > 5 мин — только I/O (сборка `df-c1`), кэш в `.tmp/`.
- Стоп-условия: только нарушение инвариантов или физическая недоступность данных. Ни один вариант не
  останавливает план: непрошедший заменяется следующим из §0.4. Терминал «план исчерпан» не применяется
  (ADR-0042). Минимум плана — P0 закрыт (judge v4 + канон + vt nested) и P1/P2 закрыты с числами по IC.

## 7. Что считается выполнением плана

1. P0: judge v4 + parity + канон R1/R2/R3 + vt nested; EXP, VER 2/2.
2. P1: ≥1 группа признаков с ΔIC ≥ +0.01; суммарно IC ≥ 0.10 (или все группы сняты числами).
3. P2: модель v3 обучена на GPU; IC и парный Δ к n1; G1 (IC ≥ 0.10) или следующий вариант P1.
4. P3: xLSTM/Mamba 120×8; G2 (IC ≥ 0.135) или сняты числами.
5. P4: OOF-книга с ATR+vt+k; отчёт T-20261217-54 (placebo ≥100, FDR, PBO/CPCV, by-year).
6. P5: один `test` (только при цели) + model card; commit + push + теги `sg-P<k>-done`.

## 8. Исследования-ориентиры (проверено 2026-12-24)

- **Volatility targeting / risk scaling** — измерено в R3 (`w ∝ √(v_med/v_t)`); **ATR-стопы** — R3 (+0.68 пп
  mean в книге).
- **MASTER** (arXiv:2312.15235); **iTransformer** (arXiv:2310.06625); **HIST** (arXiv:2110.13716);
  **TRA** (arXiv:2106.12950); **DoubleAdapt** (arXiv:2306.09862); **PatchTST** (arXiv:2211.14730);
  **xLSTM** (arXiv:2405.04517); **Mamba** (arXiv:2312.00752); **TimeMixer** (arXiv:2405.14616);
  **TimesFM** (arXiv:2310.10688); **KAN** (arXiv:2404.19756); **Deep Learning Statistical Arbitrage**
  (arXiv:2106.04028).
- **López de Prado (2018)**; **Bailey и др.** (PBO/CPCV); **Angelopoulos & Bates (2021)** (conformal);
  **Lakshminarayanan и др. (2017)** (deep ensembles).
- **Снято числами:** SPO+ (arXiv:1710.08005), differentiable top-k (arXiv:2002.08871) — B6; M1 — B4; M2 — B5;
  событийный лонг — R1; пол как лечение хвоста — R2.

## 9. Ссылки

- [STATE](../STATE.md) · [NEXT](../NEXT.md) · [TRIALS](../experiments/TRIALS.md)
- [ADR-0049](../decisions/ADR-0049-surge-event-trigger-scaled-barriers.md) ·
  [ADR-0050](../decisions/ADR-0050-portfolio-capacity-k8.md) ·
  [ADR-0051](../decisions/ADR-0051-voltarget-weight-scaling.md) ·
  [ADR-0048](../decisions/ADR-0048-hard-monthly-floor.md) ·
  [ADR-0047](../decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md) ·
  [ADR-0045](../decisions/ADR-0045-horizon-exit-harness-judge-v2.md) ·
  [ADR-0042](../decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) ·
  [ADR-0044](../decisions/ADR-0044-test-only-on-goal-achieved.md)
- [reports/surge-r3-vt-20261224](../../reports/surge-r3-vt-20261224.md) ·
  [reports/surge-r2-v4-books-20261224](../../reports/surge-r2-v4-books-20261224.md) ·
  [reports/surge-r1-recheck-20261224](../../reports/surge-r1-recheck-20261224.md) ·
  [reports/surge-p0-20261224](../../reports/surge-p0-20261224.md) ·
  [PLAN-20261221u](PLAN-20261221u-bigmove-1h.md) · [PROMPT-20261224v-short](PROMPT-20261224v-short.md)



