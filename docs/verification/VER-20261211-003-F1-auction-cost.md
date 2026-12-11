# VER-20261211-003 — F1 forced-flow: аукционная cost-модель M1 (тег `ff-F1-done`)

- **Артефакт:** код (`src/nn_robot/backtest/auction_cost.py`, `scripts/auction_cost.py`,
  `configs/auction_cost.yaml`, `tests/test_auction_cost.py`, **21 теста**) + вывод (канон
  `reports/ff-f1-RUN-20261211-203548-7a29b6d.{json,md}`) + метрики (ниже) — материальный.
- **Git SHA:** коммит волны F1 на `wip/lp-net`; generation HEAD канона `7a29b6d`; тег `ff-F1-done`.
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта до волны).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/research/PLAN-20261211i-forced-flow.md` §6-F1 (гейт `cost_R ≤ 0.08σ` на
  Q5∧capacity + `n ≥ 6/мес`; kill `mean > 0.10σ` / capacity `< 3/мес`) и §1 (закон 2.914 %/мес,
  `cost_R ≤ 0.069σ`, ёмкость `≥ 4.56·E`); pre-reg `docs/experiments/TRIALS.md` T-20261211-21 (коммит
  `7a29b6d`).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (заполнено после прогонов, 2026-12-11)

- **Канон:** `RUN-20261211-203548-7a29b6d` — payload_sha256
  `0d80c664b1774257212cd805de6bca1f6300083fa74b54484cc44e3bed7f0709`; **RERUN**
  `RUN-20261211-204049-7a29b6d` — payload_sha256 **идентичен**, фреймы байт-в-байт:
  `ev.parquet` `b852557732fa7ffa7ae86e57339ee1b12caa1c588dd31d7b9988d8538e53fcf5` (767 строк),
  `q5_capacity.parquet` `b4125e5d4faa7d2e3f6f3194ecbdb192d82934b5dcdfc588863f2e7d9bd31795` (26 строк);
  фреймы gitignored `data/processed/ff_f1/RUN-20261211-203548-7a29b6d/` + manifest.
- **Footprint:** n_raw 1157 (== E0/E1) → train/val-mask 784 → dedup `(secid,d_ex)` **767**
  (train 574 / val 210) → Q5 154 (всё совпадает с каноном E1 field-for-field).
- **Вердикт: `KILL`** (fail-closed; pre-reg T-20261211-21: kill_1 `mean(cost_R)>0.10σ`).
  - gate.cost_bit **False** — Q5∧capacity∧cost-valid **n=26** (12 месяцев): median **0.10064σ**,
    p90 **0.16732σ** (порог 0.08σ); mean **0.11182σ**.
  - gate.rate_bit **False** — **3.3714/мес** < 6 (n_pass_capacity **118**, месяцев участия **35**;
    footprint 64 месяца, календарных 76 → rate_calendar 1.5526 — report-only, M3).
  - kill: **kill_1 True** (mean 0.1118σ > 0.10σ), kill_2 False (3.37 ≥ 3).
  - economy Q5∧cap (report-only): n 26 / 12 мес, gross R **0.2584** / hit 0.5,
    net R **0.14658** / hit 0.5; n(cost_R≤0.069σ)=**5** (0.4167/мес); gate_0.08 n=7 (0.5833/мес).
  - capacity: порог ≥1 140 000 ₽ (=4.56·E); n_events 118 / 43 имени; participation
    p50 1.39 % / p90 4.17 % (≤5 %). loss_breakdown: no_print 231, auc_ok 536 (69.9 %),
    low_capacity **418**, cost_na 4 (не дизъюнктно).
- **Audit:** `n_test_events_read_but_never_used` **293**, `n_test_events_after_yield_filter` 285,
  `test_events_in_aggregates` **0** — test читался только как маска исключения.
- **Decision-tree follow-up (отчётно, не гейт-пересмотр):** §8 «σ-ярус ≥3 %» → в σ20-ярусе ≥3 %
  остаётся **n=1** (EUTR, cost_R 0.05277 — бессмысленно на n=1) ⇒ путь аукциона M1 закрыт
  и по ёмкости (rate 1/мес ≪ 6); бюджет → **M2/M3**; M1 в книге остаётся в непрерывной форме E1
  (Q5 net R 0.558 / hit 0.679 — уже измерено). Пробник `.tmp/probe_f1_sigma_tier.py`.
- **pytest:** полный **1853 passed exit 0** (1832 + 21 новых).
- **Смысл:** аукционное исполнение M1 (09:59/18:45) НЕ дешевле непрерывного на торгуемом размере:
  фильтр ёмкости оставляет из Q5 (154) только 26 событий, и на этих крупноликвидных именах
  per-event cost_R выше бюджета 0.069σ и гейта 0.08σ (Roll-PIT-спред широкий ровно там,
  где объём аукциона позволяет полный размер).

## Пакет контекста

- **Входы (frozen, read-only):** `configs/events.yaml` + `events.compute_events` (канон E0/E1:
  `seg∈{train,val}` mask ДО агрегации, footprint dedup `(secid,d_ex)`, `q` пере-назначается на
  dedup-наборе `qcut(5, duplicates='drop')`); панель
  `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` (sha `a04866cd…`, σ20 PIT shift-1,
  lookup на `d_lb`); 1m-лейк акций
  `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet` (300 имён, read-only);
  E1-схема издержек `src/nn_robot/data/event_baseline.py` (`attach_costs`: `2·0.0005 + 2·h_frac`,
  `read_pit_h_by_day` window 20/min_valid 5); минутная конвенция `ff_mechanisms.load_shares_day`
  (MSK `tz_convert("Europe/Moscow")`, вход m=599/выход m=1125).
- **Ключевые числа канона (сверяемые):** зафиксированы в блоке «Факты канона» выше.
- **Команды:** `.\\scripts\\run.ps1 scripts\\auction_cost.py`; `.\\scripts\\run.ps1 -m pytest -q`;
  pytest-таргет: `.\\scripts\\run.ps1 -m pytest -q tests\\test_auction_cost.py`.
- **Запрещено субагентам:** изменять любые файлы в репо (read-only аудит; рэпро пишет в новый
  run_id); читать test-данные/агрегировать test в статистики вне audit-бита; использовать `python`
  напрямую (только `.\scripts\run.ps1`); передавать секреты.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое байт-репро с нуля | PENDING | см. блок «A1» ниже |
| A2 | Слепое ревью кода/логики против спеки | PENDING | `file:line`, тесты, расхождения |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (не требуется, reduced-scope) | — |
| A4 | CV, калибровка, CI, множественные сравнения | — (не требуется, reduced-scope) | — |

## A1 — независимый байт-репро (TBD)

_Заполняется после канона и рэпро._

## A2 — слепое ревью (TBD)

_Заполняется после канона._

## Итог

- **Резолюция:** TBD (2/2 PASS при отсутствии BLOCKER/MEDIUM).
- Тег `ff-F1-verified`; STATE/journal обновлены.
