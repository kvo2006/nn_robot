# ADR-0076 — N4: ни таргеты (N4a, 0/12), ни set-transformer NN (N4b, снят числом) не превзошли GBDT — идём в N5 с GBDT `trend_ret_8:xgb_md6_lr03_n800`

**Статус: принято 2026-12-31.**

## Контекст

[PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3 (мягкий формат). После N0/N1
([ADR-0073](ADR-0073-n1-edge-persists-ceiling-33-73b.md): потолок g5 = 33.73 бп/k=4 и 67.8 бп/top-1 на 2024–25),
N2 ([ADR-0074](ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md): 1m гейт 0/4) и N3
([ADR-0075](ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md): кросс-актив гейт 0/10) шаг **N4** должен найти
модель, способную взять `r_w ≥ 50 бп` на гейте 50 бп: (N4a) риск-нормализованные/квантильные таргеты на GBDT,
(N4b) set-transformer NN с market-токеном на последовательностях. **Ориентир N4 (не ворота, ADR-0071/0074-75):
NN ≥ GBDT + CI на OOF и на 2024–2025; если нет — «NN снят числом», работаем на GBDT и идём в N5; N4 не блокирует
книгу.**

## Артефакты (N4, 2026-12-30..31)

- **N4a — риск-норм./квантильные таргеты, GBDT (детали — ADR/journal-2026-12-30, `reports/g8-n4a-20261230.*`)**
  — 12 таргетов (ret_net_h4/8/24, ret_sigma_h4/8/24, quantile q10/50/90) на g8 (payload `fc35670f…`): **0 из 12
  превзошли GBDT-контроль** (0.927/36.41, бит-в-бит N1); best q90 n800 mean 0.395 / r_w 26.44; ret_net_h24 IC24
  0.0261 / r_w 5.17; ret_sigma_h4 0.066/15.93; coverage q10/50/90 0.119/0.512/0.901. Verified 2/2 (A1 16 скоров,
  A2 4/4).
- **N4b — set-transformer NN (детали — journal-2026-12-30, `reports/g8-n4b-20261230.json,md`).** Препроцессор
  raw-последовательностей `.tmp/n4b_seq/X.dat` (20087×153×T=96×6 каналов, float16, PIT as-of close слота,
  n_test=0, git `14e744c`); харнесс `g8_n4b_train_eval_20261230.py` (git `43a6260`): TCN→токен имени +
  **market-токен** (EW-mean по имёнам, в наборе) + set-attention (2 слоя, 4 головы, без позиции) + head
  point/q10/q50/q90, d_emb=64; лосс rank(softplus adjacent-by-y)+pinball+λ_t turnover; cvext folds fit/stop/eval,
  ES по stop; 5 сидов × 7 фолдов; судья v6; контроль GBDT same-day.
  **Инструмент-ремонт (RULES §4):** прогон-1 аннулирован — `loss_batch` `(lq*fm).sum()` по IEEE `NaN*0=NaN`
  (NaN-таргеты) → loss=NaN → ES мёртв (`best_stop_loss=Inf`, всегда 30-я эпоха). Фикс `c1ea77b`
  (`torch.where(fm,lq,0)`) + регресс-тест `tests/test_g8_n4b_loss_nonan.py`; аннулирование в TRIALS/journal.
  **Итог (пересчёт-2, git `9074bbf`, resume `--skip-existing`):** NN mean **−0.424±0.308 %/мес**, r_w
  **4.43±7.84 бп** (95% LB **−3.04**), r_w24–25 **−1.59±10.2 бп**; per-seed r_w 13.39/2.15/3.57/11.63/−8.57 —
  все 5 сидов ниже GBDT, 4/5 mean < 0. GBDT-контроль: mean 0.927, r_w **36.41**, r_w24–25 **33.73** (control
  PASS, допуск 2 %). `beat_gbdt_mean_all=false`, `beat_gbdt_ci=false`. GPU фактический ≈ 9549 с (пересчёт,
  resume) + прерванный прогон-2 (4 ч) + аннулированный прогон-1 (2.5 ч) — записано.

## Решение

- **N4 закрыт: NN снят числом.** Set-transformer NN (последовательности + market-токен + set-attention) на
  доступных данных не превзошёл GBDT `trend_ret_8` ни по OOF, ни по 2024–25 (все 5 сидов слабее контроля с
  запасом > 4σ от LB95) → ориентир N4 нарушен.
- **Идём в N5 с GBDT `trend_ret_8:xgb_md6_lr03_n800`** (N1: mean **0.927 %/мес**, r_w **36.41 бп**, r_w24–25
  **33.73 бп**, n 1350, T 4.276 об/мес; потолок 33.73 бп на 2024–25). N5 — книга судьи v6 (rank_gate, k=4,
  H=24, dec 0.65, floor −2 %, guards, TP=4×SL=ATR, risk_cap_nav=True) на этом скоре; приёмка
  mean ≥ 3.0 %/мес ∧ p5 ≥ −3 ∧ worst ≥ −3 ∧ maxDD ≥ −10 ∧ CI LB > 0 при T ≤ 6.9 (cost ≤ 1.0 %/мес), OOF
  2019–2025 ≥ 100 сделок/год в ≥ 5 лет; placebo/DSR/PBO/FDR/стресс-слиппедж +20 бп — отчётность. Не сошлось —
  следующий рычаг меню L1–L12 (план §3), без остановки.
- `test`/буфер не читались (n_test=0); живая торговля запрещена; цель/риск/геометрия не менялись.
