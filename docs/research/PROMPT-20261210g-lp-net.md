# PROMPT-20261210g — исполнителю LP-Net (копировать целиком)

Ты исполняешь [PLAN-20261210g-lp-net](PLAN-20261210g-lp-net.md) в репозитории `d:\Projects\nn_robot`
(Windows, PowerShell, `.venv`, все пути относительные, всё пишется только внутрь проекта).
Читай `docs/STATE.md` → `docs/NEXT.md` → план. Не перечитывай репозиторий целиком.

## Что уже измерено (не перепроверяй, если код воспроизводит числа)

`reports/diag-LPNET-20261210.md` + `reports/diag-LPNET-20261210-*.json`:
фейд последнего часа **вечерней** сессии предсказывает `open(D+1)→close(D+1)`:
IC **+0.0450 (t 5.80) train / +0.0601 (t 7.68) val**, положителен в каждом году 2020–2026;
VWAP-версия 0.0330/0.0464 (t 4.09/5.99); gross IR книги **0.469**; net@3 бп IR **0.281**
(train 0.166 / val 0.423); ρ(P&L) к `lowturn` **0.026**; книга 50/50 net@3 — **IR 0.287**,
σ_дн 25.1 бп, DD p5 мес −0.96 %. Дневные прокси (`close_loc`, overnight-gap) — **шум** (train t 0.27).

## Задача (по волнам; каждая завершается commit+tag+push)

- **L0** — `src/nn_robot/data/ev1.py`: frozen 1m-стор `EV1` (clock-anchored + volume-clock пути
  32×6 и 16×6, сессионные агрегаты, stale-флаг; QA: расписание сессий 2019/2020/2022, тонкие дни),
  манифест + sha256, ≥15 тестов, pytest exit 0. Гейт: `late_eve` воспроизведён 1-в-1 (±0.0005 к IC выше).
- **L1** — компонента `late_eve` (q20, h2, net@3) в леджер: паспорт канонным судьёй
  (`src/nn_robot/data/xsec_eval.py`), cost-ladder, IR по годам, корреляция к `lowturn`, MDL-карточка.
- **L2** — **LP-Net v1 на GPU** строго по §3 плана (volume-clock TCN+GRU, cross-sectional set-transformer,
  4 головы `r̂/σ̂/p̂/ĉ`, differentiable soft-top-k, loss = −IR + cost·turnover + variance + decorrelation
  + ECE + era-adversarial). purged CPCV K=6 (purge 11 / embargo 5), 5 сидов, bf16 AMP,
  `torch.use_deterministic_algorithms(True)`. Гейт: **OOF net IR ≥ 0.45** @3 бп ∧ CI LB ≥ 0.25 ∧
  Δ к линейному baseline (0.281) **≥ +0.15**; GPU util ≥70 %. Δ < +0.05 → kill NN (см. §5).
- **L3→L6** — как в §4 плана (неттинг, фьючерсная нога 2.1 бп, мета-голова ≤10 сделок/мес,
  широта до ΣIR² ≥ 0.676, затем **один** test).

## Жёсткие запреты

- `test` не читается до L6 (audit-бит `n_test_days_read_but_never_used`); цель/риск 0.4 %/сплит 70/15/15
  не меняются; frozen-панель `a04866cd…`, метки, каноны — только чтение.
- Не перезапускать закрытые ветки (фабрика 2240, per-signal гейт, буфер/EWMA, carry кривой, O_* опционы).
- Не строить модель на дневных фичах; не подбирать ничего по val (только OOF-train).
- Не писать вне `d:\Projects\nn_robot`; секреты только в env; живая торговля запрещена (G7/G8 нет).
- Два обучения одновременно не запускать (одна GPU-очередь); CPU-джоб > 5 мин — только с обоснованием.

## Отчётность (вместо вопросов в чат)

Вопросы владельцу запрещены, кроме 4 триггеров (деньги/live, frozen, секрет, цель/риск/сплит).
После каждой волны: `reports/<волна>.{json,md}` с числами и командой воспроизведения, EXP в
`docs/experiments/`, строка в `docs/experiments/TRIALS.md` (пре-рег **до** прогона), `docs/STATE.md`
(снимок сверху), `docs/NEXT.md`, `docs/journal/<дата>.md` (**провалы не удалять**), затем:

```powershell
git add <явные пути>; git commit -m "feat(lp-net): L<n> <вердикт + числа>"; git tag -a lp-net-L<n>-done; git push origin wip/lp-net --tags
```

Проверка материального артефакта — 3 волны × 2 слепых субагента (одновременно ≤2; A5 — red team
по исполнению входа на открытии D+1 и по остаточному микроструктурному риску §6 отчёта).
