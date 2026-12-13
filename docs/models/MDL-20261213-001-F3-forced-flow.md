# MDL-20261213-001 — F3 forced-flow структурная модель (конечно-горизонтный first-passage)

- **Назначение:** головы `μ̂/σ̂/λ̂` остатка к matched-контролю дивидендных отсечек → аналитический
  конечно-горизонтный first-passage `p_T(a,b)` → выбор геометрии `(A,B)* = argmax EV` → селекция
  по conformal `LB(EV̂) 90 % ≥ 0.72`. Единственный канал M1 в книге (непрерывный, open→close).
- **Границы применимости:** только события `RUN-20261210-E2DS2` (574 train / 210 val), опциональный
  1m-энкодер (E2DS2, `path_day = d_lb` пре-эксп, вход энкодера только); НЕ экстраполировать на
  другие события/вселенную; implied-ось выключена (kill F2).
- **Архитектура:** ствол-энкодер панели (PIT ≤ D−1, aux train-only) → low-rank адаптер → головы
  `μ̂/σ̂/λ̂` + pooled empirical-Bayes `κ`; `forced_flow.py` (`passage_finite` eigenfunction T=390,
  KAPPA_MAX=6.0 + den_safe guards), `m1_encoder.py`.
- **Данные/фичи:** frozen panel `RUN-20261208-xsec1`, ff_f0 `RUN-20261211-112752-0adeadc`,
  E2DS2 `events_e2.parquet`; PIT-признаки ≤ D−1 (без `fwd_ret_*`).
- **Артефакт:** канон `reports/ff-f3-RUN-<id>.{json,md}` (payload `<...>`); фреймы
  `data/processed/ff_f3/<run_id>/` (gitignored); RERUN == канон байт-идентично.
- **Метрики (val-held-out):** **BLOCKED** — n=0 (conformal `LB(EV̂) 90 %` при q=1.4086 не отобрал ни
  одного события из 210; max EV̂ 0.3998 ⇒ max LB −1.0088); ECE 0.1937/Brier 0.2560; Δ к A0 не вычисляем;
  placebo не вычислен. A0 (слепой Q5 на val, те же капы): n=32/+0.7765R/hit 0.625. Модель несмещена по
  уровню OOF (mean_actual 0.1201 vs mean_pred 0.0964), но её EV̂ не поднимается до селекционного
  порога — **канал отбора нерабочий; в книге M1 остаётся непрерывная форма E1 (Q5 net R 0.558)**.
- **Калибровка/селекция:** conformal LB(EV̂) 90 % (OOF-train), кандидат при LB ≥ 0.72, ранг по LB;
  капы ≤1/(d_ex,secid)/≤3/d_ex/rate 10/мес; `b ≥ c0/0.069`.
- **Риск/мониторинг:** risk 0.4 %, лимиты RULES §8; гейт fail-closed (coverage<0.6→BLOCKED);
  kill Δ(A0)<+0.05R; тест-входы read-only; живая торговля запрещена (G7/G8).
- **Авторы/проверка:** Build-субагент (код) + opencode (оркестратор); verification reduced-scope
  2/2 (A1+A2): `docs/verification/VER-20261213-001-F3-forced-flow-model.md`.
- **Deployment/rollback:** не деплоится до PASS гейта F3 (+F4 аллокатор/DD → F5 один test);
  после PASS — заморозка без дообучения; rollback — откат к A0/A1-правилу.
