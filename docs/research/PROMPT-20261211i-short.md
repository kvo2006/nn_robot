# PROMPT-20261211i-short — короткий промпт («FORCED-FLOW»)

```text
Ты исполнитель в d:\Projects\nn_robot. Читай: docs/research/PLAN-20261211i-forced-flow.md (§0–§8),
docs/STATE.md, docs/RULES.md. Ветка wip/lp-net. Только CUDA для обучения, только .\scripts\run.ps1.

ЗАКОН (не менять): 2.914 %/мес = 10 сделок × 0.4 % × EV_R ⇒ EV_R ≥ 0.7285; cost_R = c0/σ ⇒
cost_R ≤ 0.069σ (13.7 бп). Измерено: Q5 R 0.789/hit 0.734; cost 0.2133→0.05σ даёт net 0.576→0.739;
событий/мес с net ≥0.72: 3.36→3.88; blind-книга top-10 = 1.134 %/мес (нужно 2.914).

ВОЛНЫ (commit+tag после каждой):
F0 — data/event_controls.py + scripts/ff_f0.py: matched-контроли (то же имя, дни без события, σ±20 %,
  оборот±50 %), остаток y=(r_ev−mean(r_ctrl))/σ_20д, σ-селекция, EV_max при идеальной геометрии.
  ГЕЙТ: Q5 y ≥ +0.30R (CI LB>0) ∧ n(EV_max≥0.72) ≥ 6/мес.
F1 — backtest/auction_cost.py: вход принт аукциона открытия 09:59 (single-print 85.6 %), выход 18:45
  (91.7 %, 1.11 % объёма дня), участие ≤5 %, ёмкость: объём аукциона ≥ 4.56·E; per-event cost как в E1.
  ГЕЙТ: cost_R ≤ 0.08σ ∧ ≥6 событий/мес после фильтра ёмкости.
F2 — data/options_implied.py: CPS-parity implied forward/дивиденд, Breeden–Litzenberger плотность
  (актив 48 722 696 строк). ГЕЙТ: ΔEV ≥ +0.10R на опционном подмножестве, R² ≥ 0.20.
F3 — models/forced_flow.py: ствол на панели (583 260 строк) + low-rank адаптеры + головы μ̂/σ̂/λ̂ →
  first-passage p(a,b) → геометрия (a,b,H) выбирается по EV(a,b); лосс NLL+hinge(EV_LB−0.72).
  20 конфигов (5 сидов × ±implied × ±энкодер), bf16, deterministic_algorithms.
  ГЕЙТ: EV≥0.72 ∧ hit≥0.70 ∧ n≥100 ∧ CI LB>0.30 ∧ ECE≤0.05 ∧ Δ≥+0.15R ∧ placebo q99 (перестановка ДАТ).
F4 — models/ff_allocator.py: conformal LB(EV)≥0.72, 8–10 сделок/мес, DD p5 ≥ −3 %, corr ≤0.3.
F6 (параллельно) — M2 аукцион 18:45 → M3 экспирация (front_calendar) → M5 halt → M4 индекс; kill z<0.4.

ЗАПРЕТЫ: test не читать (293/0); цель/риск 0.4 %/сплит 70/15/15 не менять; frozen не трогать;
b/сид/порог не выбирать по val; не объяснять провал — писать число; ≤2 субагентов;
ПОКУПКА ДАННЫХ ИСКЛЮЧЕНА — только имеющиеся активы проекта; python в PATH чужой → только run.ps1.

GIT: git add <явные пути> → commit "feat(ff): F<n> <вердикт+числа>" → tag ff-F<n>-done →
push origin wip/lp-net --tags; плюс reports/<волна>-<run>.{json,md}, EXP, TRIALS (до прогона),
STATE сверху, NEXT, journal, run.json (git_sha/seed/sha256/GPU).

ПЕРВАЯ КОМАНДА: .\scripts\run.ps1 scripts\diag\plan_ev_budget.py
```
