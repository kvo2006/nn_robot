# EXP-20261210-004 — E2 LP-Event-Net (GPU)

- **Статус:** running (GPU-прогон и verification после слепого pre-run-ревью)
- **Автор/оркестратор:** opencode (kvo2006 — владелец)
- **Дата:** 2026-12-10 — 2026-12-11
- **Git SHA:** заполняется после коммита волны
- **Конфиг:** `configs/event_ev.yaml`
- **Данные (манифест):** `data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet`,
  sha256 `3e72bfc4db7c3bff37a0e0f58f152f11f21b076b215547fc4e633852e687b17e` (== E2DS1);
  n_trainval 784 (574 train / 210 val), n_costed 780, audit `n_test_events_read_but_never_used=293`
- **Сплит:** 784 события train+val (хронология по `d_ex`); val_start 2025-05-14 (E0/E1-граница);
  test 293 событий — НЕ прочитан моделью (guard в `build_prep` + audit-бит датасета)
- **GPU:** RTX 5060 Ti 16 ГБ; bf16 AMP; `torch.use_deterministic_algorithms(True)`; одна GPU-очередь
- **Связанные ADR:** PLAN-20261210h «EV-FIRST» §6.3, pre-reg T-20261210-10 (TRIALS.md 1390–1435)

## 1. Гипотеза (до просмотра test)

Дивидендные экс-даты MOEX несут условную внутридневную структуру (E1: Q5 после издержек
нетто R 0.558 / hit 0.679 при gross-градиенте), которую линейный слепой шорт не извлекает.
LP-Event-Net, обучаясь на полных 1m-путях `d_lb` + PIT-таблице на событие, должен превзойти
тот же движок (слепой шорт всех costed) на **Δ ≥ +0.10R** по OOF при EV ≥ 0.72R / hit ≥ 0.70.

Пре-reg (T-10, наблюдается с T-08..T-09 и frozen-входами, ДО любых прогонов E2):
- Вход на событие: `dyield, regularity, ln(ISSUESIZE)`, ликвидность 20д (value/volume/numtrades/
  amihud/liquid20), `sigma20`, пред-рост 5/20д, `dist52`, режим рынка (`mkt_ret_20`,`mkt_vol_20`),
  `ex_month`/`ex_dow`, `eve_avail`, 1m-путь дня `d_lb` (path_day[128] + path_eve[64], маска вечера).
  `main_ret_dlb` поглощён `path_day` (документировано). Все признаки PIT ≤ `d_lb`; `gap` на
  экс-открытии — только признак входа, не таргет.
- Таргеты (per имя d_ex, first-touch по 1m): `b ∈ {1.0, 1.5}`, TP = +b·σ, SL = −1·σ (шорт), one-bar
  both → SL консервативно; нет касания → `(entry/close_d_ex −1)/σ`; `net_r_b = r_mult_b − cost_R`.
- CV/OOF: purged CPCV K=5 по `d_ex`; train-события с `d_lb >= fold_val_min_d_ex` исключены
  (`purge_days=0`, консервативно); fold 0 без train → дроп; OOF = конкатенация фолдов 1..K-1.
- Модель (b) LP-Event-Net: MLP-таблица + TCN day/eve + кросс-секционное внимание по событиям дня
  (singleton — identity) + 3 головы (R̂, p̂=sigmoid, σ̂=softplus); loss = λ_ev·hinge-EV + λ_bce·BCE +
  λ_r·MSE(R̂,net_r) + λ_sg·MSE(σ̂²,·) + λ_ece·soft-ECE; bf16 AMP; 5 сидов {7,11,15,19,23};
  early-stop по OOF-fold. Решение `EV̂ = p̂·b − (1−p̂) − ĉ > 0`, ранг `EV̂/σ̂`.
- Baseline (a): LightGBM BCE на табличных фичах, тот же решающий правило.

## 2. Метод (пре-reg, N_trials = 5×2×2 = 20 конфигов — ВСЕ рендерятся)

- 20 конфигов = 5 сидов × b{1.0,1.5} × exit{main,eve}; выбор b/exit — **по OOF max EV**, не по val.
- Один OOF-ансамбль на конфиг = mean по 5 сидам (p̂, R̂, σ̂-среднеквадр.).
- Портфель: `EV̂ = p̂·(b+1) − 1 − cost_R`; ранг `EV̂/σ̂`; dedupe (d_ex, secid); `cap_per_day=3`;
  global cap `round(10/21·n_days)`.
- Гейт (OOF train+val, выбранный портфель): hit ≥ 0.70 ∧ EV ≥ 0.72R ∧ n ≥ 100 ∧ ECE ≤ 0.05 ∧
  CI LB(EV) > 0.30 (day-block bootstrap B=2000, seed=20261210) ∧ Δ к слепому ≥ +0.10R ∧
  placebo (перестановка hit внутри дня) real ≥ q99.
  Слепой anchor — `blind_ev_same_engine`: mean net_r по ВСЕМ OOF ok-строкам того же (b,exit)
  на том же 1m-touch-движке (не E1-числа close-to-close).
- Kill: EV < 0.50R → событийный контур insufficient (ADR); 0.50–0.72 → E4 (M3/M4) + фичи, повтор E2.
- Издержки: `cost_R = (2·0.0005 + 2·h_frac)/σ` (E1-конвенция, PIT Roll 20д до d_ex); НДФЛ 13 % —
  отдельная строка, не в R.

## 3. Результаты (validation) — ожидают GPU-прогона

| Метрика | Значение | 95% CI | Комментарий |
|---|---:|---:|---|
| Hit rate (портфель) | — | — | гейт ≥ 0.70 |
| EV (net R) | — | — | гейт ≥ 0.72R; kill < 0.50R |
| n сделок (OOF) | — | — | гейт ≥ 100 |
| ECE | — | — | гейт ≤ 0.05 |
| CI LB(EV) | — | — | day-block B=2000, seed 20261210; гейт > 0.30 |
| Δ к слепому (тот же движок) | — | — | гейт ≥ +0.10R |
| placebo real ≥ q99 | — | — | внутридневная перестановка |
| 20 конфигов (EV/hit/rate) | — | — | все рендерятся; выбор max OOF EV |

## 4. Test (один раз)

Не читается в E2 (audit-бит 293/0; test тратится только на L4, T-20261210-15).

## 5. Проверка

- [ ] pre-run слепое ревью 2/2 (A1 dataset PIT/leaks; A2 decision/gate/placebo) — ДО GPU
- [ ] пост-run verification 2/2 (A1+A2) — тикет VER-20261210-003
- Ссылка: `docs/verification/VER-20261210-003-E2-lp-event-net.md`

## 6. Решение

Заполняется после гейта/kill: принято / E4-путь / kill ADR.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\train_event_ev.py dataset --run-id RUN-20261210-E2DS2   # уже выполнено
.\scripts\run.ps1 scripts\train_event_ev.py train                                 # GPU, 20 конфигов
```

Отчёт: `reports/event-ev-model-<run>.{json,md}`; pytest `tests/test_event_ev.py` (27) +
`tests/test_event_ev_dataset.py` (13); полный pytest exit 0.
