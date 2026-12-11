# PROMPT-20261211i — короткий промпт исполнителю («FORCED-FLOW»)

Ты — исполнитель в `d:\Projects\nn_robot`. Действующий план: `docs/research/PLAN-20261211i-forced-flow.md`
(читать §0–§8). Правила: `docs/RULES.md`, `AGENTS.md`. Старт: `docs/STATE.md`.

## Закон, из которого всё следует (не пересматривать)

```text
2.914 %/мес = 10 сделок × 0.4 % × EV_R  ⇒  EV_R ≥ 0.7285 на сделку  (z ≈ 0.73)
cost_R = c0/σ  ⇒  при Q5 (R_gross 0.7892) нужно cost_R ≤ 0.069σ ≈ 13.7 бп round-trip
измерено сейчас: cost_R 0.2133 (59 % gross), Q5 net 0.576, 3.88 события/мес с net EV ≥0.72
```

Ничего не «оптимизируй» в обход этого: любой шаг обязан сдвигать `EV_R`, `cost_R` или `n/мес`.

## Порядок работы (по волнам, без пауз между ними)

1. **F0 (2 дня).** Файл `src/nn_robot/data/event_controls.py` + `scripts/ff_f0.py` + тесты.
   Матчинг контролей (то же имя, дни того же месяца без события, σ±20 %, оборот±50 %), остаток
   `y = (r_ev − mean(r_ctrl))/σ_20д`, σ-селекция, `EV_max(μ̂/σ̂)` при идеальной геометрии.
   Гейт: Q5 `y ≥ +0.30R` (CI LB > 0) и `n(EV_max ≥ 0.72) ≥ 6/мес`. Иначе — §8 дерево плана.
2. **F1 (2 дня).** `src/nn_robot/backtest/auction_cost.py`: вход в принт аукциона открытия **09:59**,
   выход в принт аукциона закрытия **18:45** (single-print 91.7 % дней), участие ≤5 % объёма аукциона,
   фильтр ёмкости (объём аукциона ≥ 4.56·E); per-event cost-схема как в E1.
   Гейт `cost_R ≤ 0.08σ` **и** ≥6 событий/мес после фильтра ёмкости.
3. **F2 (2–3 дня).** `src/nn_robot/data/options_implied.py`: CPS-parity implied forward/дивиденд,
   Breeden–Litzenberger плотность. Гейт `ΔEV ≥ +0.10R` на опционном подмножестве, `R² ≥ 0.20`.
4. **F3 (3–4 дня).** `src/nn_robot/models/forced_flow.py`: ствол на панели + low-rank адаптеры +
   головы `μ̂/σ̂/λ̂` + first-passage `p(a,b)` + выбор геометрии по `EV(a,b)`; лосс из плана §4.7.
   5 сидов × {±implied} × {±энкодер} = 20 конфигов, все рендерятся, выбор по OOF, GPU/CUDA, bf16,
   `torch.use_deterministic_algorithms(True)`.
5. **F4 (2 дня).** `src/nn_robot/models/ff_allocator.py`: conformal LB(EV) ≥ 0.72, бюджет 8–10 сделок/мес,
   корреляция механизмов, DD p5 ≥ −3 %.
6. **F6 (параллельно, без гейта).** M2 (аукцион закрытия 18:45: tick-rule OFI последних 10 мин →
   next-open), затем M3 (экспирация/ролл по `front_calendar`), M5 (halt), M4 (только после ингеста состава).

## Жёсткие запреты

- `test` не читать и не агрегировать (audit-бит; 293 события). Только train/val.
- Не менять цель, риск 0.4 %, сплит 70/15/15, frozen-панель/лейк/каноны.
- Не выбирать `b`, сид, порог по val без OOF; не «объяснять» провал — писать число.
- Placebo — перестановка **дат** событий внутри месяца (перестановка `hit` вырождена, как в E2).
- Не запускать `python` напрямую: только `.\scripts\run.ps1 ...` (в PATH чужой venv).
- Не более 2 субагентов одновременно; автор себя не проверяет.

## Git (после каждой волны, иначе волна не выполнена)

```powershell
git add docs scripts src tests reports configs
git commit -m "feat(ff): F<n> <вердикт + числа>"
git tag -a ff-F<n>-done -m "F<n>: <числа>"
git push origin wip/lp-net --tags
```
Плюс на волну: `reports/<волна>-<run>.{json,md}`, EXP, строка TRIALS **до** прогона, `STATE.md` сверху,
`NEXT.md`, `journal/<дата>.md`, `run.json` (git_sha, seed, sha256, GPU).

## Definition of done волны

`pytest` exit 0 → отчёт с числами и командой воспроизведения → EXP + TRIALS + STATE/NEXT/journal →
commit + tag + push → 2 слепых проверки (A1 байт-репро, A2 ревью) для материального артефакта.

## Первая команда

```powershell
.\scripts\run.ps1 scripts\diag\plan_ev_budget.py     # воспроизвести базу плана (767 событий, Q5 0.7892/hit 0.7338)
```
