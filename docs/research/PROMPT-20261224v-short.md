# Короткий промпт для модели (SURGE-1H, ревизия 2; PLAN-20261224v, 2026-12-24)

План: `docs/research/PLAN-20261224v-surge-1h.md` (ревизия 2 — после перепроверки R1).
Решения (предложены, принять первыми действиями): `docs/decisions/ADR-0049-surge-event-trigger-scaled-barriers.md`
(per-trade ATR-масштаб SL/TP → judge v4) и `docs/decisions/ADR-0050-portfolio-capacity-k8.md` (k: 5 → 8).
В силе: ADR-0042, 0044, 0045 (judge v2 read-only), 0046, 0047, 0048.
Числа-основание: `reports/surge-r1-recheck-20261224.md` (`fde205c8fafae270…`, 2 прогона совпали, `test` не читался).
Пре-рег: T-20261224-82…87 (`docs/experiments/TRIALS.md`) — **внести до кода**.

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261224v-surge-1h.md (ревизия 2). Прими ADR-0049 (judge v4: per-trade ATR-стопы) и
ADR-0050 (k: 5→8); ADR-0042/0044/0045/0046/0047/0048 в силе.
Цель 3.0 %/мес; единственный числовой порог — T-20261217-54: mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧
maxDD ≥ −10 ∧ CI LB > 0 ∧ placebo. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) / test ≥2025-04-24;
test НЕ читать до D5; judge v2/v3 read-only (v4 — отдельным модулем); data/raw/forward не использовать;
живая торговля запрещена; субагентов ≤2.

ЧТО ДОКАЗАЛА ПЕРЕПРОВЕРКА R1 (не переоткрывать):
1) ФИКСИРОВАННЫЙ SL 2 % ВЫРОЖДЕН: на том же списке 2200 сделок n1 и той же стороне
   SL_i = max(2 %, 2×ATR20_i) поднимает EVg 41.5 → 67.9 (TP 8 %) / 74.1 (TP=max(8 %, 2·SL)) / 70.7 (TP=4·SL)
   и лечит слабые годы: 2020 12.6→59.6, 2021 12.4→70.8, 2023 20.2→76.2. Контроль симулятора ≡ судья
   (41.5 ≡ 41.4, exit-mix 1142/259/799 ≡ 1141/259/793) — обязательное parity-требование к judge v4.
2) ПОТОЛОК МЕХАНИКИ (оракул rank_pct_h8): k=5 → worst −3.35, maxDD −11.85 (гейт НЕВЫПОЛНИМ даже оракулом);
   k=6 → worst −3.71; k=8 → p5 +6.14, worst +1.83, maxDD −6.21; k=10 → +6.19/+5.19/−5.84.
   ⇒ k=8 — минимальная диверсификация; совместима с f_i≥0.25 % (w=12.5 %, SL≥2 %) и gross=100 %.
3) СНЯТО ЧИСЛАМИ: событийный лонг |ret1h|≥4 % (2019 +886 → 2024 −36, 2025 −2 бп); 15m-сетка как рычаг nw
   (nw_free = слоты/мес/hold × occ — инвариант); risk-off по ew_mkt_vol_z (режет лучшие месяцы);
   k<5 (кэш-констрейнт: k=2 держит 1 лонг); k>5 на скоре n1 (EV 24.4–31.0, mean 0.78–1.15);
   hour-гейт main 10–17 (mean 1.26 — хуже базы); rv-гейт, трейлинг, MSE, пол T1–T3, хвост T4–T7, 641-свёртки,
   стекинг весов (PBO 1.0).
4) БАЗА (воспроизведена): EVg 41.4, n=2200, nw 6.11, mean 1.645, σ 5.353, p5 −4.77, worst −7.80, maxDD −17.78;
   IC(n1) 0.0599. ФРОНТИР IC→EV: 0.060→39.8; 0.098→58.3; 0.135→82.6 (k=5); при k=20 0.135→44.5, 0.204→74.9.
   Целевая точка: k=8 + ATR-стопы + IC ≥ 0.10.

ВОЛНЫ: D0 (CPU ≤1 д) judge v4 `src/nn_robot/signal/surge_judge_v4.py` (механика = judge v2 без изменений:
кэш cash<w, гарды day_stop 2 %/day_cash 3 %/checkpoint −3 % (mtd|dd21), warmup 60, PIT-liq ≥3 млн ₽/ч, вход
T+7′, SL-first, gap-fill, own-bar time-exit, wall_cap=2H) + Σrisk≤5 %-гейт; parity fixed ≡ v2; сетка книг на
скоре n1: k∈{5,6,8}, k_sl∈{1.5,2,3}, tp_rule∈{8 %, max(8 %, 2SL), 4SL}, H∈{24,48}, сессии {all, main, h10–14};
критерий D0: OOF mean≥3.0 ∧ p5≥−3 ∧ worst≥−3 ∧ maxDD≥−10 при k=8 (если хвост не проходит — D0b: k=8 + nested
h10–14 + порог |S−μ|≥q67) → D1 (CPU ≤0.5 д) `surge_det.py`: два процесса → одинаковый sha OOF-скора
(иначе same-day paired control) + парный month-block bootstrap → D2 (GPU ≤4 ч) `surge_model.py`: таргет =
realized R под геометрией D0, головы E[R] (Huber) + P(TP before SL) (BCE) + квантили (pinball), скор
EV_hat = P(tp)·TP − (1−P(tp))·SL − c; признаки ≤80 (62 канона + bigbars_120/amihud_24/rv_z_own/ret1h_z_own/
rv1m_q/ATR20/session/hour/event-flags/mkt-state); 5 сидов; purged WFCV 8; вложенные эпохи/lr/dropout;
слот-равные веса; контроли: скор n1 и rank-CE; аблации T-голова/D-голова/без hour; критерий: парный
ΔEV ≥ +8 бп к n1 или mean ≥ 3.5 при том же хвосте → D3 (GPU ≤5 ч) `surge_seq.py`: xLSTM и Mamba по 120×8
(абляция «120→агрегаты»), Δ ≥ +5 бп → D4 (CPU ≤1 д) `surge_policy.py`: nested hour-маска, порог абстенции,
cluster, floor, сайзинг f_i; OOF-книга (4+ строки) + отчёт T-20261217-54 (placebo ≥100, FDR, PBO/CPCV,
by-year, стресс, cost drag ≤0.30 %, missed ≤1 %) → D5 freeze + один test (только при цели, ADR-0044).
ПРАВИЛО ВКЛАДА: до кода объявить Δ (EVg бп, nw_free, %/мес, p5/worst/maxDD); идея с Δ, CI∋0, снимается;
непрошедший вариант заменяется следующим; терминал «план исчерпан» НЕ применяется.
NESTED: k_sl/tp_rule/H/k/hour-маска/порог — на внутренних фолдах train, val — подтверждение.
ЗАПРЕЩЕНО: производные абсолютные пороги; судить по средней IC/long-only; MSE как основной протокол;
дивиденды без PIT; test до D5; тихий переход на CPU; правки judge v2/v3; менять w=nav/k на ручной вес
(вес только nav/k, f_i = w×SL_i).
GIT: пре-рег в TRIALS до кода → код+тесты → .\scripts\test_fast.ps1 после каждой правки → полный pytest на
закрытии волны → канон==RERUN ×2 → EXP/VER (reduced 2/2) → commit + push wip/lp-net + tag sg-D<k>-done →
STATE/NEXT/journal/TRIALS. Прогресс по волнам сохраняется в git обязательно; WIP ≤60 мин.
В STATE сохранить ссылки PLAN-20261221u/PROMPT-20261221u/ADR-0047 (гард) и не превысить бюджет 30 КБ.
```

## Проверить до старта (2 минуты)

- `.\\scripts\\run.ps1 scripts\\diag\\surge_r1_recheck_20261224.py` → payload
  `fde205c8fafae27084709d9573ac0a16732b216e8774152a67f8331b374a2f6f` (повтор должен дать тот же sha).
- `.\\scripts\\run.ps1 scripts\\diag\\surge_p0_probe_20261224.py` → payload `9572383f5c431ab0…`.
- `docs/STATE.md` — B0–B7 закрыты FAIL, `test` не сжигался (ADR-0044).
- Пре-рег T-20261224-82…87 в `docs/experiments/TRIALS.md` — **до** первой строки кода D0.
