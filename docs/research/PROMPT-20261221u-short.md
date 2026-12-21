# Короткий промпт для модели (BIGMOVE-1H; PLAN-20261221u, 2026-12-21)

План: `docs/research/PLAN-20261221u-bigmove-1h.md`. Решение: `docs/decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md`.
Правила: `docs/RULES.md` §7.5 + ADR-0043 (тесты), ADR-0042 (без производных порогов), ADR-0044 (`test` только при цели),
ADR-0046 (dtype из манифеста). Пре-рег: T-20261221-73…79 (`docs/experiments/TRIALS.md`).
Числа-основание: `reports/bm-p0-20261221.md` (канон payload `0b767360b5be5789…`, канон==RERUN ×2).
Предыдущий план: `docs/research/PLAN-20261220t-hourly-harvester.md` (H0–H2 закрыты, остаток ≠ 0).

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261221u-bigmove-1h.md (ADR-0047 предлагается, ADR-0045/0042/0044/0046 в силе).
Начинай с волны B0. Цель — 3.0 %/мес; единственный числовой порог — T-20261217-54 (не менять):
mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB > 0 ∧ placebo. Сплит
train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) / test ≥2025-04-24; test не читать до B6 (ADR-0044);
frozen read-only; data/raw/forward не использовать; живая торговля запрещена; субагентов ≤2.
МОСТ К ЦЕЛИ (docs/research/PLAN-20261221u-bigmove-1h.md §0.4): R_мес ≈ nw_free × (EV_gross − 14.5 бп)/100,
nw_free = (сделок/мес)/5 (масштабно-инвариантный; старый Σw/мес врёт при компаундировании).
База OOF (reports/bm-p0-20261221.md): b1 H8/TP2 EVg 16.1 бп, nw 8.53; n1 H8/TP2 EVg 17.4, nw 10.12;
n1 H16/TP2 EVg 26.8; n1 H24/c48/SL2/TP4 EVg 41.4, nw 6.11, mean +1.65 %/мес, p5 −4.77, worst −7.80,
maxDD −17.8, положителен во все 7 лет. Нужно EVg 63.6 бп при nw 6.1 (или 50 бп при nw 8) ⇒ остаток
≈ +22 бп = ×1.5 к n1. Оракул H24/TP4 315.6 бп.
ОПОРА (числа BM-P0): |gross ret_h8| 164 бп (train)/149 (val), ≥4 % у 8.1 %/6.8 % строк, 3.9–4.3 имени/слот;
Spearman(rv_1m,|ret_h8|)=+0.355/+0.346 (дециль rv: |r| 99→385 бп); Spearman(ret_1h,ret_h8)≈0 и знак
нестабилен; EV модели при |move|≥4 % = 116 бп против 11 бп при <4 % (precision@5 ≥4 % 13 %, оракул 40 %);
MFE: 32 % сделок видят ≥6 % за 24 бара.
ВОЛНЫ: B0 (CPU) канон BM-P0 + tests/test_bm_probe.py + nested-выбор геометрии на train-OOF → val +
placebo n≥100 + FDR по сетке + ADR-0047 → B1 (CPU) датасет df-b1: последовательности 32 hourly × 62 фичи,
5m/15m из 1m-лейка, кросс-секция, таргеты под геометрию (barrier SL2/TP4 H16/H24, big_2/4/6/8pct,
mfe/mae, rank_pct_h16/h24) → B2 (GPU ≤6 ч) M1: кросс-секционный Transformer (per-name GRU/TCN + inter-stock
attention + market token, головы magnitude/barrier/direction/ev) → B3 (GPU ≤6 ч) M2 multi-resolution 1m-TCN
+ M3 GBDT-bigmove (контроль) → B4 (GPU ≤4 ч) обучение: decision-focused EV-loss (soft top-k веса − cost),
CVaR-штраф по месяцам, event-взвешивание (1+α|ret|), MoE-гейт по rv/dispersion; pretraining — только при
train-OOF ≥ 1.5× val-OOF → B5 (CPU) ансамбль (constrained stacking), политика (δ-гейт, cooldown, кластеры,
conformal-абстенция, сайзинг по магнитуде), OOF-книга train+val, отчёт T-20261217-54 на выбранной точке
+ базовая H8/c16/SL2/TP2 рядом, placebo n≥100, FDR, PBO → B6 freeze + один test (только при цели).
ПРАВИЛО ВКЛАДА: до кода волна объявляет Δ (EVg бп, nw_free, %/мес, p5/worst/maxDD); идея с Δ=0
(CI включает 0) снимается. NESTED: геометрия/порог/веса выбираются на train-OOF и подтверждаются на val.
ВЫРЕЗАНО: трейлинг как основной выход (δ=2 % даёт 20.9 бп < TP4/H24 41.4), повтор H2, MSE-доходность,
календарный MoE, отчёт «сигнала нет».
ЗАПРЕЩЕНО: производные абсолютные пороги; терминал «план исчерпан»; судить модель по средней IC и
long-only top-k; MSE как основной протокол; дивиденды без PIT; вывод «сигнала нет» без чисел.
Тесты: .\scripts\test_fast.ps1 после каждой правки (≤60 с); полный pytest на закрытии волны; волна ≤12
новых тестов; тяжёлые — skipif и не в быстром гейте.
GPU: bf16, cuda_guard fail-fast, VRAM/время/пик в run.json; CPU-джобы >5 мин — только I/O с обоснованием.
GIT (обязательно): пре-рег в TRIALS ДО кода; после волны — код+тесты, канон==RERUN ×2, EXP/VER reduced 2/2,
commit + push wip/lp-net + tag bm-B<k>-done, STATE/NEXT/journal/TRIALS; WIP-коммит не реже ±60 мин;
никогда не коммитить .env/.venv/токены/data/raw/artifacts/сырые logs (только reports/*.md|json).
Бюджет ≤9 рабочих дней, ≤24 GPU-ч. После каждой волны отчёт: пути+SHA256, числа (EVg бп, nw_free,
trades/мес, mean/p5/worst/maxDD, EV_net, cost drag), 5 строк статуса, «B<k> → следующий шаг».
```

## Порядок первых действий (если контекст ограничен)

1. `docs/STATE.md` → §0, затем `PLAN-20261221u` §0–§3.
2. `reports/bm-p0-20261221.md` — откуда взяты числа; команда: `.\scripts\run.ps1 scripts/diag/bm_p0_probe_20261221.py --placebo 10`.
3. B0: закоммитить зонд + `tests/test_bm_probe.py`, затем nested-выбор геометрии (train-OOF → val) и placebo n≥100;
   ADR-0047 — решение владельца (подтвердить/отклонить).
4. B1: `df-b1` — первая GPU-независимая волна; без неё B2/B3 не стартуют.

## Числа-«якоря» для сверки (если отчёт с ними не сходится — сначала баг, потом выводы)

- `b1 H8/c16/SL2/TP2`: EVg 16.1 бп, se 5.1, nw_free 8.53, 3071 сделка, EV по годам −19 −2 +13 +14 +15 +40 +51.
- `n1 H8/c16/SL2/TP2`: EVg 17.4 бп, nw_free 10.12, 3645 сделок.
- `n1 H24/c48/SL2/TP4`: EVg 41.4 бп, nw_free 6.11, mean +1.65 %/мес, maxDD −17.8.
- `oracle rank8 H8/c16/SL2/TP2`: EVg 178.4 бп, nw_free 8.37, mean +14.31 %/мес.
- `placebo (10 перм)`: b1 base p = 0.091, b1 H24/TP3 p = 0.091.
