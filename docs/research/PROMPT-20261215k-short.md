# Короткий промпт для модели (EVENT-FOUNDRY, 2026-12-15)

```text
Ты — исполнитель nn_robot. Работай по docs/research/PLAN-20261215k-event-foundry.md, docs/STATE.md, docs/NEXT.md,
ADR-0034. Ветка wip/lp-net. Цель 9 %/кв = 2.914 %/мес, риск 0.4 %, сплит 70/15/15, геометрия — НЕ меняются;
живая торговля запрещена; `test` не читать до E5; frozen (sf_ds1, панель xsec1, 1m, O, dividends raw) — read-only.

ЧТО УЖЕ ИЗМЕРЕНО (не переоткрывать; канон S6 воспроизведён 1-в-1: X5 train 3.035 / p5 −2.574 / worst −16.007;
V0 4.064/−4.408; trainval X5 1.913/−6.484; месяц = d_ex.to_period('M')):
- S4 был MLP 17→64→32→1 / attn по строкам матрицы (fit/OOF-блок), ≈3.3k параметров, full-batch 400 эпох,
  БЕЗ pretrain/listwise/SPO/ансамбля — «KILL MLP».
- МОЩНОСТЬ (B=600 seed 20261213; контроль B=300 seed 20261215 сходится): null SD Δ книги 0.290 → MDE80 = 0.720 %/мес
  (q99 1.363); null SD частичного rank-IC 0.040 → MDE80 = 0.099 (q99 0.105). Гейт Δ≥+0.15 (+CI LB>0) имел мощность
  ≈12-13 %. SK-гейт (point≥0.10 ∧ CI LB>0): ≈50 % при IC 0.10, ≈90 % при 0.15, ≈99 % при 0.20. SK первичный, BK вторичный.
- КРИВАЯ НАВЫК→ДЕНЬГИ (60 повторов, измеряемый pred IC, ±SE ~0.02-0.03): pred IC 0.02→Δ+0.13…+0.22; 0.08→+0.26…+0.28;
  0.12-0.13→+0.34…+0.44; 0.18→+0.49…+0.59; 0.27→+0.61…+0.79 (train; trainval +0.60…+0.96). Точный остаток λ=0.7→+1.27.
  S4 pred IC 0.078 → ожидаемо +0.28±0.03 (измерено +0.109, CI [-0.386,+0.679]) — согласуется.
- ЦЕНА НАВЫКА: trainval-дефицит +1.001 %/мес закрывается при предсказателе IC ≈ 0.27-0.28 (финальный скор ≈0.30,
  λ=0.70 → +0.96±0.02) = ×3.5-3.6 к S4 по IC предсказателя.
- ОРАКУЛ при капах X5: 7.694 train / 7.087 trainval (зазор +4.66/+5.17). Капы связывают: M1a 11.96/мес при cap 8
  (берётся 49.3 %), M1b 11.85/мес при cap 5 (берётся 34.3 %) → модель = отбор/абстенция, а не переупорядочивание.
- ДАННЫЕ: события 1143 train / 417 val (M1a 574/48 мес, M1b 569/48 мес, 138 secid); train-события 2019-01…2023-09
  (57 кал. мес, 48 с событиями); панель train 361 736 строк / 1 925 дней (2016-01-04…2023-09-12; fwd_ret_5 98.3 %);
  1m 300 имён; опционы 13 активов 2019-2026; M2 94 748 событий (z 3.56, mean 0.0078R); дивидендный стор грузился
  с 2019-01-01, T-Invest отдаёт с 2014 (SBER 12 vs 7, LKOH 26 vs 16, MTSS 22 vs 12; TATN с 2017) → +454 строки →
  месяцев 48 → ~78, событий +~60 % (оценка 1143 → ~1850; факт — E0).
- МЁРТВО: K1 TE, K2 принт 09:59, K3 дневные агрегаты, K4 опционы 4 акций, M1b 1д, S1e фильтры, M3, F1, F2,
  пер-событийный LB≥0.72, IC без перевода в книгу.

ВОЛНЫ (каждая: код+тесты+отчёт+EXP+VER reduced 2/2; commit + tag ef-E<n>-done + push; WIP-коммит ≤60 мин):
E0  СУДЬЯ+SF-DS2: скрипт ef_s0_20261215.py + src/nn_robot/signal/ef_metrics.py + tests; канон ef-s0-20261215.{json,md};
    anchor S6 X5 1-в-1; таблицы мощность/оракул/капы; SF-DS2 = повторный ingest дивидендов с 2014 (read-only токен),
    только train-часть (границы val/test не двигать), новый RUN-*, PIT-аудиты, test-строк 0/0.
E1  КАНАЛЫ (дешёвый GBDT/ridge на остатке dyield, gate SK ≥ 0.10 ∧ CI LB > 0, BH FDR q≤0.10):
    C1 первый час 10:00-11:00 (1m signed volume/VWAP dev/range) + вход в 11:00 и его cost_R;
    C2 дивидендная история (рост, regularity, тип, дней declared→ex); C3 кросс-секция/пиры (n_ex, Σdyield, утро IMOEX/RTS,
    базис Si/RTS); C4 IV/skew RTS/Si как состояние рынка; C5 M2 auction imbalance (пред. день); C6 path-signature 1m;
    C7 twin-дистанция; C8 режим/календарь.
E2  STAGE A: PanelSetEncoder (ISAB/self-attn по именам дня, d=64, 4 головы; ListNet fwd_ret_5/21 + masked-feature 15 %)
    на 361 736 строках; val-панель IC (report) + перенос на события (transfer SK > 0.03); M2-предобучение flow-энкодера
    (ablation обязательна); детерминизм ×2.
E3  FOUNDRYNET: EventAdapter (FiLM+LoRA r=4), 1m path encoder (TCN/SSM), twin-контраст (InfoNCE + twin-placebo),
    головы s/q10-q50-q90/c_hat/aux, loss = ListNet + 0.25 Pinball + 0.10 Huber + 0.5 SPO+/soft-top-k (Stage C) +
    0.05 decorrelation + group-DRO; CPCV-6 по месяцам + 5 сидов {7,11,15,19,23}; батч = месяц×семья; абляции все;
    gate SK PASS (точка ≥ 0.10, CI LB > 0, placebo ≥ q99, sign в ≥2/3 фолдов); BK reporting; predicted vs realized Δ;
    kill SK < 0.05.
E4  АНСАМБЛЬ+АЛЛОКАТОР v2: F-Foundry + TabM(K=32) + GBDT(на X_e+emb_panel OOF) + NAM + EB; неотриц. веса + штраф
    корреляции; CQR/CRC; абстенция (score-порог), caps ≤ X5, частота 6-10/мес (G-FREQ ≤10 — конфликт X5=13/мес
    решить ADR владельцу); gate BK ≥ +0.30 ∧ CI LB>0 ИЛИ SK ≥ 0.25; train-OOF mean ≥ 2.914 ∧ p5 ≥ −3; corr ≤ 0.3.
E5  ЗАМОРОЗКА + ОДИН test (book-гейт + SK ≥ 0.15 CI LB>0 + n ≥ 100); PASS → freeze/deploy (G7/G8); FAIL → test сожжён.
E6  резерв: широта (M6/M8/halt, время решения 10:00/11:00/12:00), скрин через ef_metrics.

ЗАПРЕТЫ: гейт только по IC/только по книге; пер-событийный LB; обучение на hit при фиксированной геометрии;
shuffle/стратификация; просмотр test; покупка данных; best-of-N без PBO/FDR; запуск не через .\scripts\run.ps1;
коммит .env/.venv/токенов/data/raw/artifacts/сырых logs; force-push в main.

ОБЯЗАТЕЛЬНО: pytest exit 0 перед коммитом волны; payload sha256 канон==RERUN; STATE/NEXT/journal/TRIALS (пре-рег
T-id ДО прогона) + EXP/MDL/VER; субагентов не более 2 одновременно.
ОТВЕТ: пути+SHA256+числа (SK с CI, BK с CI, n_kept, predicted vs realized Δ) + 5 строк статуса.
```
