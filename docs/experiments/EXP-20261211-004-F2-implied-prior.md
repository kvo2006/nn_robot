# EXP-20261211-004 — F2 forced-flow: implied-prior из опционной поверхности (PLAN-20261211i §6-F2)

- **Статус:** **KILL** (честный, fail-closed) — implied-нога НЕ добавляется; ΔEV −0.233 ≪ +0.10,
  R²-бит формально ≥0.20, но на n=8 двух имён это не-информативный артефакт (ниже §5); волна закрыта
  по pre-registered гейту T-20261211-22; `test` не тратился
- **Автор/оркестратор:** opencode
- **Дата:** 2026-12-11 (пре-рег) … 2026-12-12 (фикс измерения + канон)
- **Git SHA:** HEAD канона `9b727b2`; вся волна (код/конфиг/тесты/отчёты) — untracked до коммита волны;
  тег `ff-F2-done` — после
- **Конфиг:** `configs/ff_f2.yaml` (`r: 0.1`, `min_both_strikes 3`, `spot_moneyness_lo 0.25`,
  `spot_moneyness_hi 4.0`, **`max_abs_yield: 1.0`** (фикс измерения, §3), `q_diff_quantile 0.75`,
  `gate_delta_ev 0.1`, `gate_r2_dhat_gap 0.2`, `kill_delta_ev 0.05`, `bootstrap_seed 20261211`, `B 2000`)
- **Модуль/CLI/тесты:** `src/nn_robot/data/options_implied.py` (parity, band, yield-cap, surface,
  `consensus_mask`, `gate_metrics`), `src/nn_robot/backtest/implied_prior.py` (`Ff2Config`,
  `attach_implied`, `f2_verdict` fail-closed), `scripts/ff_f2.py`, `tests/test_options_implied.py`
  (**22 теста**; полный pytest **1875 passed exit 0**)
- **Отчёт (проверяемый):** `reports/ff-f2-RUN-20261212-010940-9b727b2.{json,md}` (payload_sha256
  `8b1aa42dedc2e918…`) + **RERUN `RUN-20261212-012235-9b727b2` — payload байт-идентичен
  (детерминизм ×2)**; фреймы (gitignored)
  `data/processed/ff_f2/RUN-20261212-010940-9b727b2/{ev.parquet (784, sha `5fe5b02d…`),
  options_subset.parquet (8, sha `6e567cd6…`)}` + `manifest.json`
- **История измерения (промежуточные, не коммитятся как канон):** до фикса band `232139…232841`
  (D̂ −46k..−62k на LKOH; 13 событий, R² 0.051), band-only `003156` (13 событий, NO_PASS:
  ΔEV +0.26 CI ∋9 0, R² 0.051, LKOH-мусор живёт внутри band) — superseded фиксом yield-cap, удалены
  (журнал 2026-12-12); канон = 010940+c RERUN
- **Данные (frozen, только чтение):** события M1 — `configs/events.yaml` (784 train/val, маска test 293);
  панель `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (spot = `pre` close @ d_lb);
  1m-лейк акций `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/` (реверсные half-цены);
  опционы `data/raw/options_history/RUN-20261204-142502-dbebb05` + identity
  `data/processed/options_identity/RUN-20261204-IDENT-ALL/option_identity.parquet`; дивиденды PIT
  (declared ≤ d_lb). **test 293 прочитан только маской, 0 в агрегатах**
- **GPU:** — (F2 — CPU numpy/pandas ~3–4 мин; опционные surface-хвосты report-only)
- **Связанные ADR:** ADR-0032 (портфель механизмов, план FORCED-FLOW); TRiALS T-20261211-22

## 1. Гипотеза (до просмотра test)

F2 — «чужая модель» как **мера**: из опционной поверхности (CPS-parity на front-экспирации,
пересекающей d_ex) извлекается **implied dividend D̂**; consensus-фильтр «торговать, если
`sign(impl_yield)==sign(fund_yield)` ∧ `|impl_yield − fund_yield| ≤ q75` (OOF на train-подмножестве)»
должен улучшить M1-книгу: **ΔEV ≥ +0.10R** на опционном подмножестве **∧** **R²(implied D̂ → гэп) ≥ 0.20**.
Kill: **Δ < +0.05** → implied-нога выключена (fail-closed). Pre-reg: T-20261211-22 (TRIALS.md).

Формулы (letter-faithful, из пре-рега):
`F = K + e^{rT}(C−P)`; `D̂ = S − F·e^{−rT} = S − K·e^{−rT} − (C−P)` (медиана по обеим сторонам);
`S = pre` (close @ d_lb, PIT); `r = 0.10`; `T` — до `LASTDELDATE > d_ex` (straddling expiry).
Гэп — относительный `gap = open(d_ex)/pre − 1` (R²-бит на **абсолютном** `impl_D → gap`; варианты
`impl_yield → gap`, `impl_D → gap·pre`, `impl_yield → fund_yield` — report-only).

## 2. Метод и артефакты

- `options_implied.py`: `d_hat/forward_discount/strike_pairs`, `select_straddle_expiry` (ближайшая
  экспирация с 2+ обеими сторонами после d_ex), `as_of_day_rows` (PIT ≤ d_lb), `event_implied`
  (band + yield-cap → медиана), `surface_for_event` (BL-mixture на том же expiry, report-only),
  `consensus_mask`, `gate_metrics`, `_day_block_ci` (B=2000 seed 20261211 — единственный RNG).
- `implied_prior.py`: `compute_implied` (E0-reconcile PASS guard → footprint → `attach_prices`
  (spot=pre) → `attach_halves` (реверсные half-цены, 20д) → `attach_costs` (2·0.0005 +
  2·Roll-h_frac) → `attach_implied` → `gate_metrics` → `f2_verdict`), `audit_bits`
  (test read NEVER aggregated).

## 3. Фикс измерения (pre-canon, guard) и его эффект

Проблема: в лейке опционов на **одном** expiry смешаны per-share и legacy ×100/×10 серии (котировки
в руб./единицу с разным multiplier до/после сплита LKOH/SBER).

1. **Guard-1 (band):** `k ∈ [0.25·S, 4.0·S]` — отделяет per-share от ×100-серии (SBRF 2024 →
   D̂ +33.84 vs dividend_net 33.3 ✓). Но **не** отделяет ×10-масштаб LKOH: legacy-страйки 5000–27000
   перекрывают genuine 5600–8200 в moneyness (per-strike D̂ −46k..−62k = −8.5·S — тот же знак в
   каждом страйке). Band = strike-scale guard, не premium-scale guard.
2. **Guard-2 (yield-cap, `max_abs_yield=1.0`):** по-страйковый предел `|D̂/S| ≤ 1.0` (дивиденд
   на акцию не может превышать цену акции). Обязательное правило: per-strike `d_hat` с
   `|D̂/S| > 1.0` отбрасывается; если после отбрасывания осталось < `min_keep` страйков — событие
   честно воздерживается (`ok=False`). Принципиально: это dividend-yield bound, а не пик по числу.
3. **Эффект:** 5 LKOH 2019–2021 событий (все legacy) честно воздержались (subset 13 → 8);
   mixed 2023-12 → median ≈ +393 (фундаментальный 447). Все 8 per-event D̂ теперь sane
   (ни одного −46k..−62k). Band+cap применяются и к отбору экспирации (`select_straddle_expiry`
   теперь threads `r` и `max_abs_yield`, требует ≥min_strikes sane) и к медиане (`event_implied`)
   и к surface (`surface_for_event`/`_event_usable_strikes`) — селекция == измерение (без skew).

Регрессии (pre-canon, задокументировано в коде): dual-scale band+cap → +33; wide-band+cap → +33
(cap один разделяет ×100); wide-band+cap=1000 → мусор >1000; LKOH-форма (перекрытие ×10 в band):
cap+band → +400, без cap → <−1000 (23 теста F2-файла).

## 4. Числа (канон `RUN-20261212-010940`, HEAD `9b727b2`)

- **Footprint:** n_trainval_masked **784** (train 574 / val 210); событий по опционным активам
  (SBER/LKOH/AFLT/GAZP-маппинг) **21**; **n_options_subset 8**; **coverage 1.02 %** — опционная
  поверхность покрывает ~1 % вселенной M1 (2 имени, 2022–2024) ⇒ структурно не может быть
  якорем книги.
- **Гейт (fail-closed):** `delta_ev` **−0.23289** (ev_base −0.2727 → ev_leg −0.5056;
  n_traded 7 / n_abstain 1; q75=|impl−fund| ≤ 0.098444, порог на train-подмножестве OOF) —
  **< kill 0.05 → kill_bit=True, pass_bit=False, verdict KILL**. Day-block CI95(Δ) **[−1.661, +1.362] ∋ 0**
  — статистически неотличим от 0, точечно отрицателен → консервативный kill.
  Consensus-фильтр на опционном подмножестве **ухудшает** книгу (−0.506 vs −0.273 на тех же событиях).
- **R²-варианты (report-only, n=8):** `r2_dhat_gap` **0.413** (slope −1e-4), `r2_yield_gap` **0.913**
  (slope −0.93), `r2_dhat_gap_abs` **0.953** (slope −0.91), **`r2_dhat_fund` = 0.028** (impl_yield vs
  fund_yield). ⇒ «почти идеальная» impl→gap — НЕ dividend-информация: после нормировки на spot
  implied не содержит фундаментального дивиденда вовсе (ниже §5).
- **by_name:** LKOH n 6 (mean net_R +0.129, mean gap −3.00 %); SBER n 2 (mean net_R −1.478,
  mean gap −3.82 %).
- **Audit:** test `n_read_never_used` **293**, `in_aggregates` **0** (только маска). E0-reconcile
  PASS перед измерением.
- **Determinism:** RERUN `RUN-20261212-012235` — payload_sha256 `8b1aa42dedc2e918…` байт-идентичен;
  повторы консольных факт-чеков 1-в-1.
- **Полный pytest 1875 passed exit 0.**

Per-event (8): SBRF 2024-07 D̂ **+33.84** (fund 33.3, gap −8.4 %); SBER 2023-05 +4.79 (fund 25.0 —
  см. §5, gap +0.8); LKOH 2024-12 **+553.7** (fund 514); LKOH 2024-05 **+535.2** (fund 498);
  LKOH 2023-12 **+393.3** (fund 447); LKOH 2023-06 +9.07 (fund 438, gap +0.3 — рынок не заложил
  падение); LKOH 2022-12 ×2 +20.27 (fund 537/256, gap +0.2 — то же).

## 5. Честная интерпретация R² (защита от ложного PASS)

| Проверка | Значение | Чтение |
|---|---|---|
| n независимых | 8 строк = **7 уникальных событий** (LKOH 2022-12-21 ×2 — co-clearing, E0), 2 имени, 3 года | статистически мизерно |
| `r2_dhat_fund` (impl_yield→fund_yield) | **0.028** | implied НЕ отслеживает фундаментальный дивиденд |
| `r2_yield_gap` / `r2_dhat_gap_abs` | 0.913 / 0.953 | «имитация прогноза» за счёт общего spot-масштаба (`pre` в обеих переменных) |
| LOO gate-R² (`impl_D→gap`) | **[0.331, 0.925]** | висит на единичных точках (SBER 2024 / LKOH 2023-06) |
| экономика | ΔEV −0.233, CI ∋ 0 | фильтр теряет деньги (fail-closed kill) |

Дополнительно: R²-шкала «8→7 событий», 3 из которых (SBER 2023, LKOH 2022-12, LKOH 2023-06)
имеют **положительный гэп при фундаментальном дивиденде 11–13 %** — это унаследованный факт
frozen M1-леджера (панельный `pre/o` не показывает падение; опционы с ним согласны — D̂ ~ 5–20).
Расхождение фундаментального рекорда T-Invest и рыночного поведения на этих событиях — вне scope
F2 (M1 frozen; E0/E1 уже сверены), но объясняет `r2_dhat_fund ≈ 0`.

**Вывод:** R²-бит формально 0.413 ≥ 0.20, но неинформативен (маленькое n, общий масштаб, LOO,
r2_dhat_fund≈0); первичный экономический гейт **ΔEV ≥ +0.10** глубоко провален (−0.233 < kill 0.05)
→ **KILL по pre-reg, fail-closed**. implied-нога в портфель не добавляется.

## 6. Вердикт и дерево §8

Дерево §8 (TRIALS): `F2 Δ < +0.05 → implied-нога выключена`. **KILL** — опционная дневная
ISS-поверхность не даёт ранжирующей прибавки для M1 (кумулятивно с O_*-блоком, q_rn-мерой W3,
P1-b risk-reversal: 4 независимых измерения «опционы-дневные → ноль информации»). F2-путь закрыт
честно числом; бюджет продолжается в **F3 (структурная модель, GPU)** → F4 (аллокатор/DD) → F5
(один test). M1 в книге остаётся в непрерывной форме E1 (Q5 net R 0.558); M2-нога (PASS, F6) —
кандидат портфеля.

test не читался/не сжигался (293/0); frozen (events/panel/лейки/1m/опционы/E1 costs) не тронуты;
цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).

## 7. Воспроизведение

```text
.\scripts\run.ps1 -m pytest tests\test_options_implied.py -q        # 22 passed
.\scripts\run.ps1 -m pytest -q                                     # 1875 passed exit 0
.\scripts\run.ps1 scripts\ff_f2.py                                 # canon RUN-..-010940 (KILL)
.\scripts\run.ps1 scripts\ff_f2.py                                 # RERUN RUN-..-012235 (payload = 8b1aa42dedc2e918…)
```

Проверка фактов: `.tmp/diag_f2_cap.py` (per-event D̂ sane), `.tmp/diag_f2_r2.py` (LOO/шкала/дубли),
`.tmp/diag_f2_lkoh.py` (гэпы LKOH в frozen-леджере). Все — read-only, gitignored.
