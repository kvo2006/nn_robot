# Короткий промпт для модели (SURGE-1H, ревизия 3; PLAN-20261224v, 2026-12-24)

План: `docs/research/PLAN-20261224v-surge-1h.md` (ревизия 3). Основания:
`reports/surge-r1-recheck-20261224.md` (`fde205c8…`) и `reports/surge-r2-v4-books-20261224.md` (книги judge v4,
фронтир IC→EV k=8/10/20, пол). Решения: ADR-0049 — **отклонено** (ATR-стопы не дают Δ в книге);
ADR-0050 (k=8) — предложено; ADR-0048 (пол) — хвост не лечит. В силе: ADR-0042/0044/0045/0046/0047.

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261224v-surge-1h.md (ревизия 3).
Цель 3.0 %/мес; единственный порог — T-20261217-54: mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10
∧ CI LB>0 ∧ placebo. Сплит train ≤2023-09-12 / val ≤2025-04-23 / test ≥2025-04-24; test НЕ читать до P5;
judge v2/v3 read-only; data/raw/forward не использовать; живая торговля запрещена; субагентов ≤2.

ЧТО ДОКАЗАНО (R1+R2; не переоткрывать):
- База n1: EVg 41.4 бп, nw 6.11, mean 1.645, σ 5.353, p5 −4.77, worst −7.80, maxDD −17.78; IC(n1) 0.0599.
- Оракул rank_pct_h8: k=5 worst −3.35/maxDD −11.85 (гейт невыполним даже оракулом); k=8 worst +1.83/maxDD −6.21.
- ATR-стопы: per-trade на фиксированном списке 2200 сделок EV 41.5→67.9–74.1, НО в книге judge v4 EV 36.0–41.0,
  mean 1.0–1.55 (длинный холд + `if col in pos: continue` → входы в глубокие ранги) ⇒ снято.
- Пол −2.5 % хвост не лечит (IC 0.171: k=8 worst −6.49→−6.70; k=20 −3.69→−5.19).
- Снято: событийный лонг (2024 −36), 15m-сетка (nw_free инвариант), risk-off по market-vol, k<5 (кэш),
  k>5 на n1, hour-гейт main (1.26).
- ФРОНТИР (judge v2, k=8 / k=20): IC 0.060 → mean 0.91/0.73; 0.098 → 2.71/1.39; 0.135 → 3.74/2.62;
  0.171 → 5.13 (p5 −2.30, maxDD −8.77, worst −6.49) / 4.21 (worst −3.69);
  0.204 → 5.94/5.65; 0.350 → —/10.84 (p5 0.0, worst 0.0, maxDD −8.09).
⇒ ЕДИНСТВЕННЫЙ рычаг mean — IC скора; полный гейт требует IC ≈ 0.35 (≈78 % оракула); при IC 0.171 закрыты
mean/p5/maxDD при k=8, блокер — worst ≥ −3 (один худший месяц).

ВОЛНЫ: P0 (CPU ≤1 д) judge v4 `src/nn_robot/signal/surge_judge_v4.py` (механика judge v2 без изменений +
per-trade SL_i/TP_i + Σrisk≤5 %-гейт; код-основа .tmp/make_v4.py, .tmp/run_v4.py; parity fixed ≡ v2) + канон
R1/R2 (книги ATR, фронтир k=8/10/20, пол) + tests/test_surge_judge.py → P1 (CPU/I-O ≤2 д) новые признаки из
1m-лейка 153 имён и кросс-актива: OFI/tick-rule, VPIN, realized skew/kurt (5/15/60м), jump-статистика, POC/value
area, аукционный дисбаланс, индекс/фьючерсы/сектор/lead-lag, календарь PIT; каждая группа — абляция rank-IC
(purged-CV, парный CI); критерий ΔIC ≥ +0.01/группа, суммарно IC ≥ 0.10 → P2 (GPU ≤6 ч) GBDT L2-rank (tuned
depth/lr/λ, early stop на внутренних фолдах) + MLP + constrained-стек (только при PBO<0.5); ≤300 признаков;
purged WFCV 8; 5 сидов; контроли n1 и rank-CE; аблации P1; критерий IC ≥ 0.12 (парный CI к n1) →
P3 (GPU ≤6 ч) xLSTM и Mamba 120×8 + cross-sectional attention (MASTER/HIST-стиль); абляция «120→агрегаты»;
критерий IC ≥ 0.17 → P4 (CPU ≤1 д) k ∈ {8,20}, риск-сайзинг f_i(σ_hat), dd21-стоп, пол, nested hour-маска,
порог абстенции; OOF-книга + отчёт T-20261217-54 (placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag,
missed, тариф 10 бп); PASS или честный FAIL с числом требуемого IC (≈0.35) → P5 freeze + один test (при цели).
ПРАВИЛО ВКЛАДА: до кода объявить Δ; Δ с CI∋0 снимается; непрошедший вариант — следующий из §0.4; терминал
«план исчерпан» НЕ применяется (ADR-0042). NESTED: гиперпараметры/порог/маска/k — на train-фолдах.
ЗАПРЕЩЕНО: per-trade эффект считать доказанным без книги (урок R2); производные пороги; MSE как основной
протокол; дивиденды без PIT; test до P5; тихий CPU; правки judge v2/v3.
GIT: пре-рег T-20261224-82…87 в TRIALS до кода → код+тесты → .\scripts\test_fast.ps1 → полный pytest на
закрытии → канон==RERUN ×2 → EXP/VER (reduced 2/2) → commit + push wip/lp-net + tag sg-P<k>-done →
STATE/NEXT/journal/TRIALS. Прогресс в git обязателен; WIP ≤60 мин; в STATE сохранить ссылки PLAN-20261221u /
PROMPT-20261221u / ADR-0047 (гард) и ≤30 КБ.
```

## Проверить до старта

- `reports/surge-r2-v4-books-20261224.md` — книги judge v4 и фронтир (§1–§2); `reports/surge-r1-recheck-20261224.md` (`fde205c8…`).
- `docs/STATE.md` — B0–B7 FAIL, `test` не сжигался (ADR-0044).
- Пре-рег T-20261224-82…87 в TRIALS — до кода P0.
