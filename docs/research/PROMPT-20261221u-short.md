# Короткий промпт для модели (BIGMOVE-1H, ревизия 2; PLAN-20261221u, 2026-12-21)

План: `docs/research/PLAN-20261221u-bigmove-1h.md`. Решения: `docs/decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md`
(принято), `docs/decisions/ADR-0048-hard-monthly-floor.md` (принято), `ADR-0045` (judge v2 не меняется),
`ADR-0042`, `ADR-0044`, `ADR-0046`. Пре-рег: T-20261221-73…80 (`docs/experiments/TRIALS.md`, AMEND-1).
Основания: `reports/bm-p0-20261221.md` (payload `0b767360…`) и `reports/bm-p1-20261221.md` (`a717fb9e…`),
оба канон==RERUN ×2, `test` не читался.

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261221u-bigmove-1h.md (ревизия 2; ADR-0047 и ADR-0048 приняты, ADR-0045/0042/0044/0046 в силе).
Начинай с волны B0, затем B1 (judge v3 — жёсткий месячный пол) ДО любых GPU-волн.
Цель — 3.0 %/мес; единственный числовой порог — T-20261217-54 (не менять): mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧
worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB > 0 ∧ placebo. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) /
test ≥2025-04-24; test не читать до B7; frozen read-only (judge v2 не трогать — judge v3 отдельным модулем);
data/raw/forward не использовать; живая торговля запрещена; субагентов ≤2.
МОСТ: R_мес ≈ nw_free × (EV_gross − 14.5 бп)/100 + lift(floor, σ), nw_free = (сделок/мес)/5.
База OOF: n1 H24/c48/SL2/TP2 EVg 30.0 бп (nw 6.96); n1 H24/c48/SL2/TP4 EVg 41.4 (nw 6.11, mean +1.65 %/мес,
p5 −4.77, worst −7.80); b1 H24/TP4 29.3; оракул H8/TP2 178.4 и H24/TP4 315.6.
ХВОСТ: worst ≥ −3 невыполним без пола (даже оракул: worst −4.76 %; β книги к EW-рынку −0.021, R² 0.0005;
EV_net/SD(r) 0.064 против нужных 0.24). ЖЁСТКИЙ МЕСЯЧНЫЙ ПОЛ (ADR-0048): при mtd ≤ −floor закрыть всё по close
слота и запретить входы до конца месяца; floor ∈ {2.0 %, 2.5 %, 3.0 %} — на внутренних фолдах train.
Замер BM-P1 (clip месячных, идеализация): n1 H24/TP4 mean 1.65 → 2.01 (пол −2.5 %), worst −7.80 → −2.50;
train 0.79 → 1.14, val 4.03 → 4.44.
ТРЕБУЕМЫЙ EV с полом −2.5 %: EV_gross ≥ 57.9 бп при nw 6.11 / 52.4 при nw 6.96 / 47.6 при nw 8.0
(без пола было 63.6). Остаток до цели: +11…+17 бп EV_gross.
ВЕРИФИЦИРОВАНО (не повторять как «идеи»): геометрия — nested-гиперпараметр (H=24, wall_cap=48, SL=2 %,
tp_mult ∈ {2,3,4} на внутренних фолдах; train→val +13.7 бп, TP4 — свойство val-окна); rv_1m-гейт НЕ рычаг
(41.4 → 26.8 при rv≥0.7) — контрольный бейзлайн; рыночно-нейтральная конструкция НЕ рычаг (β≈0).
ВОЛНЫ: B0 (CPU) канон зондов BM-P0+P1 + tests/test_bm_probe.py + placebo n≥100 + FDR → B1 (CPU) judge v3
(пол) + tests/test_bm_floor.py + замер пола вкл/выкл + ADR-0048 числа; KILL: mean ниже clip >0.25 пп, или
worst < −3.0, или maxDD < −10 → стоп, GPU не тратить → B2 (CPU/I-O) df-b1: 32 hourly × 62 фичи, 5m/15m за
2–3 ч, кросс-секция, таргеты под геометрию (barrier SL2/TP4 H16/H24, big_2/4/6/8pct, mfe/mae, rank_pct_h16/h24,
ret_net_h16/h24, dir_h16/h24) + опция u247 (205 имён с ≥1000 дней) → B3 (GPU ≤6 ч) M1 кросс-секционный
Transformer (per-name GRU/TCN L=32 → inter-stock attention + market token; головы magnitude/barrier/direction/ev;
kill: не бьёт n1 на +3 бп с CI) → B4 (GPU ≤6 ч) M2 multi-resolution 1m + M3 GBDT (контроль) → B5 (GPU ≤4 ч)
обучение: decision-focused EV-loss (soft top-k − cost), CVaR₀.₀₅, event-веса, MoE по rv/dispersion;
pretraining только при train-OOF ≥ 1.5× val-OOF → B6 (CPU) ансамбль + политика (пол, δ-гейт, cooldown,
кластеры, conformal, сайзинг, опции side/hour и 15m) + OOF-книга + отчёт T-20261217-54 (4 строки: пол вкл/выкл ×
геометрия) + placebo n≥100 + FDR + PBO + by-year → B7 freeze + один test (только при цели).
ПРАВИЛО ВКЛАДА: до кода волна объявляет Δ (EVg бп, nw_free, %/мес, p5/worst/maxDD); идея с Δ=0 снимается.
NESTED: геометрия/пол/пороги/веса — на внутренних фолдах train, подтверждение на val.
ВЫРЕЗАНО: rv-гейт как рычаг, трейлинг как выход (δ=2 % → 20.9 < 41.4), MSE-доходность, повтор H2,
календарный MoE, отчёт «сигнала нет», снижение риска как способ пройти хвост.
ЗАПРЕЩЕНО: производные абсолютные пороги; терминал «план исчерпан»; судить по средней IC/long-only;
MSE как основной протокол; дивиденды без PIT; вывод «сигнала нет» без чисел.
Тесты: .\scripts\test_fast.ps1 после каждой правки (≤60 с); полный pytest на закрытии волны; волна ≤12
новых тестов; тяжёлые — skipif и не в быстром гейте.
GPU: bf16, cuda_guard fail-fast, VRAM/время в run.json; CPU-джобы >5 мин — только I/O с обоснованием.
GIT (обязательно): пре-рег в TRIALS ДО кода; после волны — код+тесты, канон==RERUN ×2, EXP/VER reduced 2/2,
commit + push wip/lp-net + tag bm-B<k>-done, STATE/NEXT/journal/TRIALS; WIP-коммит ≤60 мин;
не коммитить .env/.venv/токены/data/raw/artifacts/сырые logs.
Бюджет ≤10 рабочих дней, ≤24 GPU-ч. Отчёт волны: пути+SHA256, числа (EVg, nw_free, trades/мес, mean/p5/
worst/maxDD/σ, EV_net, cost drag), 5 строк статуса, «B<k> → следующий шаг».
```

## Якоря для сверки (если отчёт с ними не сходится — сначала баг, потом выводы)

- `n1 H8/c16/SL2/TP2`: EVg 17.4 бп, nw_free 10.12, mean +0.28 %/мес, worst −10.45.
- `n1 H24/c48/SL2/TP2`: EVg 30.0, nw 6.96, mean +1.06, σ 3.55, worst −6.49.
- `n1 H24/c48/SL2/TP4`: EVg 41.4, nw 6.11, mean +1.65, σ 5.35, p5 −4.77, worst −7.80, maxDD −17.8.
- `oracle H8/c16/SL2/TP2`: EVg 178.4, nw 8.37, mean +14.31, worst −4.76.
- Пол −2.5 % (clip): n1 H24/TP4 mean 2.01, worst −2.50; n1 H24/TP2 1.29; n1 H8/TP2 0.69.
- Nested (train → val): n1 H24/TP2 val EV 29.0 (nw×EV 0.981) против базы val 15.3 (0.065).

## Порядок первых действий

1. `docs/STATE.md` → `PLAN-20261221u` §0.2–§0.4.
2. B0: закоммитить BM-P0/BM-P1 в канон, `tests/test_bm_probe.py`, placebo n ≥ 100.
3. B1: judge v3 (пол) — от него зависят требуемый EV и допуск хвоста; без него GPU-волны не стартуют.
