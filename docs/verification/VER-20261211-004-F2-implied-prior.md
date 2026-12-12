# VER-20261211-004 — F2 forced-flow: implied-prior из опционной поверхности (тег `ff-F2-done`)

- **Артефакт:** код (`src/nn_robot/data/options_implied.py`, `src/nn_robot/backtest/implied_prior.py`,
  `scripts/ff_f2.py`, `configs/ff_f2.yaml`, `tests/test_options_implied.py`, **22 теста**) + вывод (канон
  `reports/ff-f2-RUN-20261212-010940-9b727b2.{json,md}`) + метрики (ниже) — материальный.
- **Git SHA:** HEAD канона `9b727b2`; вся волна F2 — untracked до коммита волны; тег `ff-F2-done` — после.
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта до волны).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/research/PLAN-20261211i-forced-flow.md` §6-F2 и pre-reg
  `docs/experiments/TRIALS.md` T-20261211-22 (коммит `7a29b6d`): `ΔEV ≥ +0.10R` на опционном подмножестве
  ∧ `R²(impl_D → gap) ≥ 0.20`; **kill `Δ < 0.05`** (fail-closed).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (заполнено после прогонов, 2026-12-12)

- **Канон:** `RUN-20261212-010940-9b727b2` — payload_sha256
  `8b1aa42dedc2e91861fa072b7bb9c8fdb16fcf8a220e8451308e3fa721399d6d`; **RERUN**
  `RUN-20261212-012235-9b727b2` — payload_sha256 **идентичен**, фреймы:
  `ev.parquet` `5fe5b02d32fd9d6540cf6e664764bb9b686b7e390dbdd0887ad28510bbb83fd3` (784 строки),
  `options_subset.parquet` `6e567cd621eefceb20694c30f89e3b5564239492c220a4868953c9325136127f` (8 строк);
  фреймы gitignored `data/processed/ff_f2/RUN-20261212-010940-9b727b2/` + manifest.
- **Footprint:** n_masked **784** (train 574 / val 210) → опционные активы (SBER/LKOH/AFLT/GAZP-маппинг)
  **21** → **n_options_subset 8**; **coverage 1.02 %** (ожидание 15–25 %) — опционная поверхность покрывает
  ~1 % вселенной M1 (2 имени, 2022–2024).
- **Вердикт: `KILL`** (fail-closed; pre-reg T-20261211-22).
  - `delta_ev` **−0.23289** (ev_base −0.272682 → ev_leg −0.505571; n_traded 7 / n_abstain 1;
    q75=|impl−fund| ≤ 0.098444, порог на train-подмножестве OOF) — **< kill 0.05 → kill_bit=True,
    pass_bit=False, verdict KILL**. Day-block CI95(Δ) **[−1.661396, +1.362064] ∋ 0**.
  - `r2_dhat_gap` **0.413107** (slope −0.000101; n_r2 8) ≥ 0.20 формально; `r2_yield_gap` 0.913352,
    `r2_dhat_gap_abs` 0.952677, **`r2_dhat_fund` 0.028212** (impl_yield vs fund_yield, report-only).
- **by_name:** LKOH n 6 (mean net_R +0.129162, mean gap −2.9987 %); SBER n 2 (mean net_R −1.478213,
  mean gap −3.8202 %).
- **Audit:** `test_read_never_used` **293**, `test_in_aggregates` **0** (только маска; маска ДО агрегации,
  как E0/E1).
- **Фикс измерения (pre-canon guard, задокументирован):** dual price-scale (per-share vs legacy ×100/×10
  премий на одном expiry) → Guard-1 band `k∈[0.25·S, 4·S]` (strike-scale) + **Guard-2 yield-cap
  `|D̂/S| ≤ max_abs_yield=1.0`** (premium-scale; per-strike отбрасывание, абстенция если <min_keep,
  применяется и к отбору экспирации, и к медиане, и к surface). Промежуточные прогоны `232139…003156`
  (garbage `D̂ −46k..−62k`; band-only 003156 NO_PASS) — superseded, убраны в `.tmp/stale-ff-f2/` (журнал
  2026-12-12).
- **pytest:** полный **1875 passed exit 0** (1853 + 22 новых).
- **Смысл:** опционная дневная ISS-поверхность не даёт ранжирующей прибавки для M1: consensus-фильтр
  ухудшает книгу (−0.506 vs −0.273 на тех же событиях); R²-бит формально ≥0.20, но на n=8/2 именах
  неинформативен (см. EXP-20261211-004 §5): `r2_dhat_fund=0.028` — implied не содержит фундаментального
  дивиденда после нормировки на spot; «impl→gap» — общий spot-масштаб. Кумулятивно с O_*/q_rn/P1-b —
  4 независимых измерения «опционы-дневные → ноль информации».

## Пакет контекста

- **Входы (frozen, read-only):** `configs/events.yaml` + `events.compute_events` (канон E0/E1: mask
  `seg∈{train,val}` ДО агрегации, audit 293/0); панель
  `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (spot = `pre` close @ d_lb);
  1m-лейк акций `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet`
  (реверсные half-цены 20д); опционы `data/raw/options_history/RUN-20261204-142502-dbebb05` +
  `data/processed/options_identity/RUN-20261204-IDENT-ALL/option_identity.parquet`; PIT-дивиденды
  (declared ≤ d_lb). Формулы: `D̂ = S − K·e^{−rT} − (C−P)` (медиана по обеим сторонам); `S = pre`;
  `r = 0.10`; `T` — до `LASTDELDATE > d_ex`.
- **Ключевые числа канона (сверяемые):** зафиксированы в блоке «Факты канона» выше.
- **Команды:** `.\\scripts\\run.ps1 scripts\\ff_f2.py`; `.\\scripts\\run.ps1 -m pytest -q`;
  pytest-таргет: `.\\scripts\\run.ps1 -m pytest -q tests\\test_options_implied.py`.
- **Запрещено субагентам:** изменять любые файлы в репо (read-only аудит; репро пишет в новый run_id);
  читать test-данные/агрегировать test в статистики вне audit-бита; использовать `python` напрямую
  (только `.\scripts\run.ps1`); передавать секреты.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое байт-репро с нуля | **PASS** | `RUN-20261212-015002-9b727b2`: payload `8b1aa42d…` 1-в-1, фреймы байт-идентичны, 26/26 чеков |
| A2 | Слепое ревью кода/логики против спеки | **PASS** | 9/9 направлений PASS; 0 BLOCKER/0 MEDIUM; INFO-1/2 + LOW-1/2 приняты |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (не требуется, reduced-scope) | — |
| A4 | CV, калибровка, CI, множественные сравнения | — (не требуется, reduced-scope) | — |

## A1 — независимый байт-репро с нуля — **PASS** (2026-12-12)

- Свежий прогон `.\\scripts\\run.ps1 scripts\\ff_f2.py` → **`RUN-20261212-015002-9b727b2`** (HEAD `9b727b2`,
  exit 0). Автор не изменял src/test/config (только новые run-артефакты + `.tmp`/`logs` доказательства).
- **payload_sha256** пересчитан независимой реализацией стабильного хеша ==
  `8b1aa42dedc2e91861fa072b7bb9c8fdb16fcf8a220e8451308e3fa721399d6d` ✓.
- **Фреймы** (независимый `Get-FileHash`): `ev.parquet`
  `5fe5b02d32fd9d6540cf6e664764bb9b686b7e390dbdd0887ad28510bbb83fd3` (784) ✓;
  `options_subset.parquet`
  `6e567cd621eefceb20694c30f89e3b5564239492c220a4868953c9325136127f` (8) ✓. Глубокое сравнение свежего vs
  канона по всем 11 неволатильным payload-полям — идентично.
- **Факт-таблица 14/14 1-в-1:** verdict KILL; pass/kill False/True; delta_ev −0.23289; ev_base −0.272682;
  ev_leg −0.505571; r2_dhat_gap 0.413107; r2_dhat_fund 0.028212; q_diff_threshold 0.098444; n_traded 7 /
  n_abstain 1; footprint 784 (574/210); n_options_subset 8 / coverage 1.02 %; audit test 293/0; LKOH n6
  mean_net_R 0.129162; SBER n2 −1.478213.
- **pytest** `tests\\test_options_implied.py` → **22 passed in 1.05s, exit 0** ✓.
- **Sanity:** impl_D range [4.79, 553.75] — мусора −46k..−62k нет (guard'ы работают) ✓; SBER 2024-07-11
  impl_D = 33.843971 ≈ +33.84 ✓; ev.parquet seg {train 574, val 210}, **0 test-строк во фрейме**.
- Доказательства: `logs/verification/VER-20261211-004/A1/` (`A1-report.md`, `ff_f2_A1_console.log`,
  `a1_verify_ff2.log`, `pytest_options_implied.log`).

## A2 — слепое ревью — **PASS** (2026-12-12)

- Слепое ревью кода/логики против спеки (TRIALS T-20261211-22 / PLAN §4.3/§6-F2 / EXP-20261211-004),
  read-only на репо. **9/9 направлений PASS**, 0 BLOCKER / 0 MEDIUM:
  1. Формула `D̂=S−K·e^(−rT)−(C−P)`, медиана обеих сторон, S=pre, r=0.10, T до LASTDELDATE>d_ex —
     `options_implied.py:117-128,188-192,364-365`; `implied_prior.py:200,212-214`.
  2. Guard'ы band `[0.25S,4S]` + `|D̂/S|≤1.0` консистентно в `select_straddle_expiry`/`event_implied`/
     `surface_for_event` — `options_implied.py:105-110,145-149,228-245,347-358,450-464`; `tests:276,340`.
  3. PIT ≤ d_lb; dividend/half-spread/sigma PIT-shift; q-diff порог — только train OOF —
     `options_implied.py:249-271`; `events.py:215,239-241`; `event_baseline.py:140-161`; `tests:181,212,238`.
  4. Гейт fail-closed kill-wins (`ΔEV<0.05→KILL`; r2-бит не спасает) — `implied_prior.py:227-246`;
     `test:435`; канон −0.23289→KILL.
  5. Consensus `sign(impl)==sign(fund) ∧ |impl−fund|≤q75` (q75 по train-subset OOF), без y/t1/c_R —
     `options_implied.py:496-522`; `test:375`.
  6. Audit 293/0 mask-only + E0-reconcile guard до измерения — `events.py:382-395`;
     `implied_prior.py:285-289,308,326-330`.
  7. Детерминизм: payload стабилен (волатили исключены), единственный RNG — seed 20261211/B=2000 —
     `ff_f2.py:52,75-78`; `options_implied.py:525-540`.
  8. `r2_dhat_fund=R²(impl_yield,fund_yield)` — честная семантика, report-only — `options_implied.py:664-672`;
     канон 0.028212.
  9. Тесты: dual-scale recovery, LKOH overlap-cap, abstention — `tests:276,340,223`; **22 passed**;
     полный pytest **1875 passed exit 0**.
- **Выполнения:** `pytest tests\test_options_implied.py` → 22 passed; полный pytest → 1875 passed exit 0
  (логи `logs/verification/VER-20261211-004/A2/`).
- **Non-material (принято, код не менялся):** INFO-1 — consensus sign берётся из `dividend_net`, не
  `fund_yield`; знак-эквивалентно (sign(dyield)=sign(dividend_net), pre>0) — буква спеки выполняется.
  INFO-2 — gate-R² — буквальный «abs impl_D → relative gap» по пре-рег; scale-corrected варианты report-only;
  вердикт всё равно ведёт ΔEV. LOW-1/2 — q75 по train-строкам опционного подмножества (как в пре-рег);
  ближайший straddling expiry переиспользован для BL-surface.
- **Вывод:** код верен пре-reg-спецификации и fail-closed; материальных дефектов нет; KILL корректно выведен
  из ΔEV −0.23289 (CI ∋ 0). Доказательства: `logs/verification/VER-20261211-004/A2/A2-report.md` +
  `pytest_options_implied.log` + `pytest_full.log`.

## Итог

- **Резолюция: ЗАКРЫТ 2/2 PASS (reduced-scope).** A1 — независимое байт-репро с нуля
  (fresh run `015002` == канон `010940`: payload_sha256 и оба фрейма байт-в-байт, 14/14 фактов 1-в-1,
  22 теста, sanity D̂ без мусора, test 0 во фреймах). A2 — слепое ревью 9/9 PASS, 0 BLOCKER / 0 MEDIUM,
  INFO-1/2 + LOW-1/2 приняты (код после вердиктов не менялся). Детерминизм ×3 (canon `010940` == RERUN
  `012235` == A1 `015002`); полный pytest **1875 passed exit 0**.
- **Вердикт канона (подтверждён):** `KILL` — ΔEV −0.233 < 0.05 (kill-wins, fail-closed); R²-бит формально
  met, неинформативен (n=8/2 имени, `r2_dhat_fund` 0.028). Implied-нога в портфель не добавляется; бюджет →
  F3 (GPU) → F4 (аллокатор/DD) → F5 (один test). M1 в книге — непрерывная форма E1 (Q5 net R 0.558); M2-нога
  (PASS, F6) — кандидат портфеля. test не сжигался (293/0); frozen не тронуты; цель/риск/сплит не менялись.
- Коммит закрытия: VER Итог (A1+A2 PASS) + journal + STATE/NEXT + канон/RERUN/A1-repro-отчёты как
  доказательства; код/данные/канон не менялись. Тег `ff-F2-verified`.
