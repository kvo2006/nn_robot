# EXP-20261211-005 — F3 структурная forced-flow модель (GPU)

- **Статус:** running
- **Триалы/TRIALS:** T-20261211-23 (пре-рег ДО прогонов, коммиты `1512e39`/`605ad86`; аменды A1–A10)
- **Git SHA:** пре-рег `1512e39`; realized-аменда `605ad86`; фикс-коммит `59dd039`; smoke `f50fac6`; канон HEAD — на момент прогона
- **Конфиг:** `configs/forced_flow.yaml` §`f3`
- **Входы (frozen, read-only):** `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`; `data/processed/ff_f0/RUN-20261211-112752-0adeadc/` (`ev/residual/ev_max/controls_long/tv` + manifest payload `8e654708…`); `data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet` (784: train 574 / val 210); test 293 mask-only
- **Сплит:** train/val по frozen `seg` (574/210); CPCV-6 внутри train (purge по H+lookback, embargo 5); гейт на val-held-out (210; n_val_gate — заполнить)
- **GPU:** RTX 5060 Ti 16 ГБ (CUDA), bf16 AMP ствол, NLL/passage/EV fp32 вне autocast
- **Связанные ADR:** F2 kill (implied off, §8), ADR-0020 (геометрия 1.0/1.65/H30), ADR-0025 (tier-1/2)

## 1. Гипотеза (до test)

Головы `μ̂/σ̂/λ̂` остатка к matched-контролю → аналитический конечно-горизонтный first-passage
`p_T(a,b)` (T=390, eigenfunction, валидация vs MC 1 %) → геометрия `(A,B)* = argmax EV(a,b)` при
`b ≥ c0/0.069`, `EV_R(a,b)=[p_tp·a − p_sl·b + p_to·E[x_to] − c0]/b` (c0=cost_R, без σ-скейла) →
селекция по conformal `LB(EV̂) 90 % ≥ 0.72`. Гейт на val-held-out: `EV ≥ 0.72R ∧ hit ≥ 0.70 ∧
n ≥ 100 ∧ CI LB(EV) > 0.30 ∧ ECE ≤ 0.05 ∧ Δ к A0 ≥ +0.15R ∧ placebo q99`. coverage < 0.6 → BLOCKED;
kill `Δ < +0.05R`.

## 2. Метод

- Ствол-энкодер панели (PIT-признаки ≤ D−1, без `fwd_ret_*`) + auxiliary train-only (`aux_leak=0`) +
  low-rank адаптер (rank 2–4) + головы `μ̂/σ̂/λ̂`; pooled-голова empirical-Bayes `κ_m = n_m/(n_m+τ)`.
- Супервизия: NLL по y-finite 387 (train 308 / val 79) + y-NaN 380 в σ̂-голове + контроль-псевдо
  `controls_long` 593 ≈ 980 строк.
- Лосс: `NLL + hinge(EV_LB − 0.72) + λ_σ·|σ̂/σ_real−1| + λ_jump·NLL(λ̂)`; `EV_LB` — train-only
  день-кластерный LB (B=2000, seed 20261211).
- 10 конфигов = 5 сидов {7,11,15,19,23} × {+энкодер, −энкодер}; выбор по OOF-train (CPCV-6);
  final fit train-only; гейт на val; refit 85 % — только F4/F5.
- Реализованный исход: симуляция `(a*,b*)` на d_ex OHLC frozen-панели (entry=open(d_ex), барьеры
  `a·σ_ev`/`−b·σ_ev`, timeout→close, both-touch→loss); coverage ≥ 0.6.
- A0 baseline = слепой Q5-ранг на тех же val+капы, непрерывный open→close net EV/hit.

## 3. Диагностика/валидация

| Метрика | Канон | 95% CI | Примечание |
|---|---:|---:|---|
| EV реализованный (val, R) | **NaN** | — | 0 сделок (n=0) |
| hit | NaN | — | — |
| n сделок | **0** | — | <100 ⇒ fail-closed |
| CI LB(EV) | NaN | — | не вычисляется |
| ECE / Brier | 0.1937 / 0.2560 | — | ≫ гейта 0.05 |
| Δ к A0 | **NaN** | — | 0 сделок; A0 n=32/+0.7765R/hit0.625 |
| coverage / n_no_path | **0.0** / 0 | — | 0 выбранных ⇒ BLOCKED (conformal LB≥0.72: n_eligible_val 0) |
| max EV̂ / max LB (val) | 0.3998 / −1.0088 | — | потолок модели < порога 2.13R |

## 4. Test (не запускался)

test не читался/не сжигался (audit 293/0). Один `test` — только F5 после гейта F3/F4.

## 5. Проверки

- [X] Волна 1: A1 (байт-репро с нуля) + A2 (ревью) — тикет `docs/verification/VER-20261213-001-F3-forced-flow-model.md` (reduced-scope 2/2)
- [ ] Волна 2/3 (A3–A6) — не требуется reduced-scope (решение владельца 2026-12-06)

## 6. Решение

**BLOCKED (fail-closed, 2026-12-13).** Полный 10-конфиг GPU-канон `RUN-20261213-094126-f50fac6`
(payload `c4be12da…`): CPCV-6 на полном окне непуст (n_oof=463, best seed15/enc EV_oof 0.0964R), но
conformal-селекция `LB(EV̂) 90 % ≥ 0.72` (q=1.4086) **не выбрала ни одного val-события**
(`n_eligible_val=0/210`) → realized n=0 → coverage 0.0 < 0.6 → verdict **BLOCKED**.

Причина (честно, числом): модель предсказывает per-event EV̂ с потолком **max 0.3998R** (среднее
OOF-реализ. 0.120R, смещение −0.024R ≈ несмещённая); при q=1.4086 требуемый для LB≥0.72 уровень
EV̂≥2.13R недостижим арифметически. Модель **не дегенеративна** (EV̂ различает события, min −0.067 /
max +0.400), но не поднимает ни одно событие до селекционного порога → **модельный канал M1 не даёт
ни одной торгуемой идеи**. A0-бейзлайн (слепой Q5, те же капы) n=32 / **+0.7765R** / hit 0.625 —
сигнал книги есть, но и он не проходит гейт (hit 0.625 < 0.70, n=32 < 100); Δ(model−A0) не вычисляем
(0 сделок).

**Влияние на план:** F3 как структурная модель отбора не финансирует F4/F5 через свой канал
(селективный протокол `LB(EV̂)≥0.72` даёт пустой портфель). **M1 остаётся в книге в непрерывной форме
E1** (Q5 net R 0.558/hit 0.679, измерено ранее). Это согласуется с E2 (модельный контур событий
insufficient): прирост ранжирования EV на доступных признаках недостаточен; стена — в информации фич,
не в протоколе/форма-факторе. Дальнейшее финансирование F3-направления — только с новым информационным
входом (W3 forward-сбор ADR-0022 фоном, не гейт).

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\ff_f3.py                    # канон (10 конфигов, GPU)
.\scripts\run.ps1 scripts\ff_f3.py --smoke 4          # dev cut
.\scripts\run.ps1 -m pytest -q tests\test_forced_flow.py
.\scripts\run.ps1 -m pytest -q
```

Payload_sha256 канона `<payload>`; RERUN == канон (байт-идентично); фреймы `val_selected`/`config_table`/`val_pred` 1-в-1; фреймы gitignored `data/processed/ff_f3/<run_id>/` + manifest.
