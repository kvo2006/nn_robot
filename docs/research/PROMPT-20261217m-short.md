# Короткий промпт для модели (HOURGLASS — часовой отбор крупных движений акций, 2026-12-17)

```text
Ты — исполнитель nn_robot. Работай по docs/research/PLAN-20261217m-hourglass.md, docs/STATE.md, docs/NEXT.md,
ADR-0036. Ветка wip/lp-net. Цель 9 %/кв = 2.914 %/мес, риск 0.4 %/сделку, дневной стоп 1 %, месячный −3 %,
≤3 позиций, SL+TP обязательны, сплит 70/15/15 (train ≤2023-09-12 / val ≤2025-04-23 / test с 2025-04-24) — НЕ меняются;
живая торговля запрещена (G7/G8); `test` НЕ читать до H4; frozen (1m-лейк, панель, опционы, dividends, w1) — read-only.
Инвестор неквалифицированный, тесты пройдены ⇒ шорт/плечо/производные доступны (73 шортуемых ликвидных имени).

ЧТО УЖЕ ИЗМЕРЕНО 2026-12-17 (не переоткрывать; отчёты reports/probe-plan-h0-*.json; train/val, test не читался):
- 1m-лейк: 300 имён, 135 148 308 баров, 5.85 ГБ (2019-01-03…2026-12-07); 194 имени с 2019; 112 ≥400k баров.
- 40 ликвидных имён → 692 145 часовых баров / 1589 дней; mean |1h| 36.5 бп; Roll half-spread median 2.26 бп
  (p25 1.82 / p75 2.69); round-trip издержки = 2×5 бп + 2×2.26 = 14.5 бп; при SL 150 бп cost_R = 0.0953
  (прежняя оценка 37.5 бп консервативна ×2.6).
- Supply (fwd h1/h2/h4/h8): |move| ≥100 бп 7.43/14.15/24.57/38.75 %; ≥200 бп 1.73/3.73/7.83/15.61 %;
  ≥300 бп 0.66/1.46/3.17/7.10 %; ≥500 бп 0.18/0.41/0.90/2.12 % (h8 частично через ночной гэп — H0 разделит).
- Барьеры (hourly OHLC, вход open(t+1), same-day, SL-first при both-touch): SL100/TP100/H4 p_tp 19.43 %, net −0.177R;
  SL150/TP300/H8 p_tp 5.20 %, net −0.1185R, breakeven p 0.365; SL150/TP450/H8 p_tp 1.79 %, breakeven p 0.274;
  SL200/TP400/H8 p_tp 2.67 %, breakeven 0.357; timeout-дрейф лонг +0.164R (бычий сэмпл 2019–2025 — drift-neutral!).
- Сигнал: кросс-секционный rank-IC ret1→fwd1h по годам 2019…2025: −0.035/−0.056/−0.054/−0.077/−0.090/−0.072/−0.085
  (t до −25.8); НО сырой реверс: gross 2.65–4.15 бп против cost 14.6 бп → net −11 бп/сделку; книга топ-10/мес
  −0.362 %/мес, p5 −1.313 %, worst −11.57 %, положительных месяцев 22/76. Реверс — признак, не альфа.
- Условные base (rng_z top10 %): 2:1 p_tp 5.20→7.72 %; 1:1 p_tp 19.43→26.56 % long / 30.77 % short;
  reversal-сторона в top10 %: 29.67 vs 27.66 % (слабый эдж). Волатильность предсказуема; нужен отбор.
- Арифметика цели: EV_R = 7.285/n → n=10: 0.729; n=30: 0.243; n=40: 0.182. Нужно поднять P(TP first): 2:1 с 5.2 %
  (high-vol 7.7 %) до 17–25 % (n=30) / 34–51 % (n=10) (диапазон: масса из SL…timeout); 3:1 → 11–15 % / 23–32 %;
  1:1 при n=10 невозможно (oracle max 0.856R/сделку → ≤3.42 %/мес). Oracle 10/мес = 7.62 %/мес (2:1) — цель внутри
  потолка. G-FREQ ≤10 — предмет ADR-0036: primary n≤10, n≤30 report.
- МЁРТВО (не повторять): дивидендные события E1–E3 (max SK 0.074), панельный pretrain E2, S4 MLP, сырая часовая
  реверс-книга, одноинструментный OHLCV intraday ML (лит-нули arXiv:2605.17724 / 2605.04004), издержки 37.5 бп.

ЗАДАЧА: часовая кросс-секционная система «Hourglass»: каждый час по 100–300 именам оценивает кандидатов
(имя, сторона, геометрия SL/TP/H) и по умолчанию абстенирует; торгует только редкие крупные движения (k=10 и k=30
сделок/мес), окупающие издержки. Нужны нестандартная структура и обучение (PLAN §2): своя foundation-предтренировка
на 135M 1m баров (masked patch + cross-asset masked + twin-контраст), двухсостоятельный рекуррентный кросс-секционный
трансформер (stock-state + relation-state, MASTER/RRST-style), 1m flow-стрим (TCN/SSM + аукционные принты),
market-токены (IMOEX/RTS/Si/BR, breadth, IV/skew опционов), regime MoE (TRA/DoubleAdapt), path-analog kNN/signature,
головы P(TP first|геометрия) + квантили MFE/MAE + c_hat, decision-focused SoftTopK_EV/ListNet/SPO+, гетерогенный
ансамбль (Hourglass + GBDT + kNN + flow + N-HiTS/TCN + TabM), isotonic/CQR, conformal risk control, абстенция и
аллокатор (капы 10 и 30/мес). Обязательны 5 сидов, блочный CPCV-6 с purge, bf16, детерминизм, абляции, FDR/PBO,
placebo, twin-placebo, drift-null (long-only/short-only), MDE в H0.

ВОЛНЫ (каждая: пре-рег в docs/experiments/TRIALS.md ДО прогона; код+тесты+отчёт+EXP+MDL+VER reduced 2/2;
commit + tag hg-H<n>-done + push origin wip/lp-net --tags; WIP-коммит ≤60 мин; субагентов ≤2 одновременно):
H0 ЧАСОВОЙ СТОР+СУДЬЯ+КАНОН: src/nn_robot/data/hg_hourly.py, src/nn_robot/signal/hg_metrics.py,
   scripts/diag/hg_h0_20261217.py, tests/test_hg_h0.py; воспроизвести anchor PLAN §7 (300 имён/135 148 308/5.85 ГБ;
   692 145/1589; 36.5 бп; 2.26 бп; 14.5 бп; supply; геометрии ±0.02R; IC по годам; условные base; oracle; MDE₈₀;
   n_test_in_aggregates=0; lookahead_ok=true); 1m first-passage канон; Roll PIT переиспользовать.
H1 СКРИНЫ F1–F8 (GBDT/ridge): F1 reversal/continuation, F2 vol/range/volume, F3 1m microstructure/аукционы,
   F4 cross-asset (фьючерсы/IMOEX/опционы), F5 session/calendar/события, F6 path-signature/twin, F7 lead-lag/кластеры,
   F8 daily context. Гейт на семейство: precision@k и EV_R OOF выше base, CI LB>0, placebo p≤0.05, FDR q≤0.10,
   precision@k ≥1.5× base, ΔEV_R ≥ +0.05R; печатать fed:[...]; нет ни одного → расширить семейства, H2 не тратить.
H2 PRETRAIN+HOURGLASS (S0/S1, GPU): src/nn_robot/models/hg_net.py, scripts/diag/hg_h2_20261217.py, tests;
   гейт: ΔEV_R ≥ +0.05R (CI LB>0) или precision@k +10 % отн. над лучшим H1; twin-placebo CI LB>0; S0-ablation>0;
   детерминизм ×2; нет переноса → H3 без нейросетевой ноги (честно).
H3 АНСАМБЛЬ+DECISION+АЛЛОКАТОР: hg_ensemble.py, hg_allocator.py, hg_h3_20261217.py, tests; книга OOF train для
   n≤10 (primary) и n≤30 (report): mean ≥ 2.914 %/мес ∧ raw p5 ≥ −3.0 ∧ stopped worst ≥ −3.0 ∧ CI LB>0 ∧ placebo;
   EV_R ≥ 0.729 / ≥ 0.243; ECE ≤ 0.05; corr ансамбля ≤ 0.3; cost×1.5 знак сохраняется; val — report (не подгонять).
   Не вышло → H3-fix (широта/геометрия/семейства), пороги не двигать.
H4 ЗАМОРОЗКА+ОДИН test (после решения владельца по ADR-0036): book-гейт + ECE ≤0.05 + n≥100 + CI LB>0 + placebo;
   PASS → freeze/deploy (G7/G8); FAIL → test сожжён.

ЗАПРЕТЫ: читать test до H4; подгонять геометрию/порог под val; IC/AUC вместо EV_R/precision@k; лучший из N без
FDR/PBO; обучение на `hit` как единственной цели; сырой реверс как альфа; long-only drift; утечки в нормализации
(кросс-секционный rank — только внутри часа t); сырые фреймы в git; запуск не через .\scripts\run.ps1;
коммит .env/.venv/токенов/data/raw/artifacts/сырых logs; force-push в main.

ОБЯЗАТЕЛЬНО: полный pytest exit 0 перед коммитом волны; payload sha256 канон==RERUN; STATE/NEXT/journal/TRIALS + EXP/MDL/VER;
test не читался (аудит 0 test-строк); GPU bf16/пик VRAM в отчёте; WIP-коммиты ≤60 мин; push origin wip/lp-net --tags.
ОТВЕТ: пути+SHA256+числа (EV_R с CI, precision@k с base/lift, книга mean/p5/worst, n_kept, ECE, oracle, MDE) + 5 строк статуса.
```

