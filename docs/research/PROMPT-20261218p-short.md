# Короткий промпт для модели (GOAL-3 — путь к 3.0 %/мес после kill-ворот H1, 2026-12-18)

```text
Ты — исполнитель nn_robot. Работай по docs/research/PLAN-20261218p-goal3.md, docs/STATE.md, docs/NEXT.md,
ADR-0038/0039/0040/0041. Ветка wip/lp-net. Цель — 3.0 %/мес, гейт T-20261217-54 не менять:
mean ≥3.0 %/мес ∧ p5 ≥−3.0 % ∧ worst stopped ≥−3.0 % ∧ maxDD ≥−10 % ∧ n ≥100 ∧ ECE ≤0.05 ∧ CI LB>0 ∧ placebo;
cost drag ≤0.30 %/мес; trades ≤10/мес (≤30 report); тайминг ADR-0040 (T+5/T+7, +15′ знак, +60′ отчёт);
latency p95 ≤30 с; missed ≤1 %; сплит 70/15/15 (train ≤2023-09-12 / val ≤2025-04-23 / test с 2025-04-24);
`test` НЕ читать до G5; frozen read-only; живая торговля запрещена (G7/G8).

ОТПРАВНАЯ ТОЧКА (H1 закрыт FAIL, тег hg-H1-done): база comp (судья ADR-0040, plan+guards 7′) = +0.584 %/мес /
maxDD −6.36 / p5 −1.804 / worst −4.152 / 0.89 сделок/мес / пусто 30.0 %. Лучший скрин H1 gbdt_rank +0.706/−8.23
(Δmean LB −0.256, не значим); IC fwd20 0.015–0.043. Абляция: hold20 реализуемо +0.28…+0.44 против hold-оракула
+4.567/+6.8 ⇒ связывает навык отбора, не геометрия. Пробники до тайминга: composite+risk-off +1.367/−16.46;
sharpe20+оба +1.102/−13.16. X5 (дивиденды, sf_ds1 1560 событий): train 3.035/−2.574/worst −3.0/CI [1.578,4.481],
trainval 1.913/−6.484; test не сжигался. Данные: 1m-лейк 303 имени; xsec_panel 494 имени (2016–2026;
train/val/test 361736/95593/125931); data/raw/forward/ ОТСУТСТВУЕТ (forward-сбор не запускался).

АРИФМЕТИКА: Σrisk ≤5 % ⇒ 3 %/мес = EV_R ≈0.6R на месячный оборот риска; книга ≈10–24×IC ⇒ нужна IC ≈0.13–0.30;
измерено 0.03–0.07. MDE₈₀ Δmean ≈0.55 %/мес. Порог достаточности: IC_bar = max(0.08, IC_req/3) (IC_req — из G0).

ВОЛНЫ (пре-рег в TRIALS ДО прогона; код+тесты+канон==RERUN ×2+EXP/VER reduced 2/2; commit+tag+push
origin wip/lp-net --tags; субагентов ≤2; WIP ≤60 мин):
G0 (T-20261218-55) «Сколько надо»: skill→money (синтетические скоры IC 0.03/0.06/0.10/0.15/0.20/0.25 через судью),
  MDE(IC)/MDE(книги), декомпозиция 0.584 (экспозиция/кэш/beta/alpha/overnight) → IC_req(3.0), IC_bar.
  Гейта нет → всегда G1.
G1 (T-20261218-56) «Скрины на новых осях» (≤5 скринов, FDR BH q≤0.10, судья как H1):
  S_U (универсум xsec_panel∩1m, PIT liquid20), S_T (горизонты 40/60д), S_M (market-context/режим),
  S_H (часовые/аукционные агрегаты 1m), S_ALL (всё вместе); абляции report: E (вход в аукцион 18:45),
  G (trail4/TP8, заполнение книги). Издержки широкого универсума — PIT по имени (Roll/Amihud + 5 бп/сторона).
  Гейт: any_screen_pass (Δmean>0 ∨ ΔmaxDD<0 по модулю, односторонний CI LB>0, парный месяц-блок B=2000
  seed 20261218) ∧ FDR q≤0.10 ∧ placebo ∧ +15′ знак ∧ cost drag ≤0.30 ∧ missed ≤1 % ∧ n_test=0 ∧ lookahead_ok
  ∧ IC ≥ IC_bar. PASS → G3; иначе → G2.
G2 (T-20261218-57) «Событийный трек»: sf_ds1 → судья rev3 (T+7, SL/TP TP≥2×SL, trailing, ≤5 позиций, Σrisk ≤5 %,
  издержки TQBR 14.5 бп RT), OOF месяц-блоки; гейт — полный H3-гейт. PASS → G3; FAIL → X5 закрыт (test НЕ
  сжигать) → G4.
G3 (T-20261218-58) «Сборка кандидата»: политика/сайзинг/risk-off/геометрия/тайминг; GPU-модель (H2-класс)
  разрешена ТОЛЬКО при G1 PASS ∧ IC ≥ IC_bar (гейт модели: Δmean CI LB>0 к лучшему скрину ∧ IC ≥ IC_bar);
  OOF-книга по полному H3-гейту. PASS → G5; FAIL → G3-fix ≤2 итерации (только оси/лейблы/правила, пороги не
  двигать) → FAIL → G4.
G4 (T-20261218-59) «Новая информация»: G4.0 — СРАЗУ запустить forward-сбор ADR-0022 (scripts/collect_orderbook.py,
  runbook docs/runbooks/forward-collect.md) на каждый торговый день (контроль: data/raw/forward/*/manifest.json
  == complete); триггер: ≥60 complete-сессий → экран D_* (spread, depth imbalance, slope, OFI, VPIN-прокси,
  trade imbalance); ≥130 → обучение; также опционы IV/skew (coverage-гейт ≥15) и ставка/карри. PASS → G3;
  FAIL → «план исчерпан».
G5 (T-20261218-60) «Freeze + один test»: гейт T-20261217-54. PASS → freeze/deploy (G7/G8); FAIL → test сожжён →
  «план исчерпан».

РАЗВИЛКИ (не спрашивать владельца — читать строку): D1 G0 → G1; D2 G1 PASS∧IC≥IC_bar → G3; D3 G1 PASS∧IC<IC_bar →
G2 (шум); D4 G1 FAIL → G2; D5 G2 PASS → G3; D6 G2 FAIL∧G1 FAIL → G4; D7 G3 PASS → G5; D8 G3 FAIL → G3-fix → G4;
D9 G4 PASS → G3; D10 G4 FAIL → исчерпан; D11 G5 PASS → freeze/deploy; D12 G5 FAIL → исчерпан.
«ПЛАН ИСЧЕРПАН» = записать в STATE/journal и reports/hg-goal3-final-<дата>.{json,md}: IC_req, лучший OOF IC,
лучшая книга, что проверено; закончить сессию. Новых порогов/волн не изобретать.

БЮДЖЕТ: G0 ≤1 д, G1 ≤3 д, G2 ≤2 д, G3 ≤3 д, весь план ≤15 рабочих дней; CPU судьи широкого универсума ≤4 ч/прогон;
GPU только в G3 при условии выше.

ЗАПРЕТЫ: читать test до G5; менять гейт/пороги/сплит/цель/риск; пересматривать гейты пост-фактум; ещё раз
дневные фичи F1–F8 (H1 сделан); лучший из N без FDR/PBO; сырые фреймы в git; запуск не через .\scripts\run.ps1;
коммит .env/.venv/токенов/data/raw/artifacts/сырых logs; force-push в main.

ОТВЕТ каждой волны: пути+SHA256+числа (mean/p5/worst/maxDD, Calmar, IC, cost drag, trades/mo, %cash, ECE, MDE)
+ 5 строк статуса + строка «ветка D<k> → следующий шаг».
```

