# VER-20261228-017 C0 - A2 ревью кода против спецификации

## Вердикт: PASS

Реализация scripts/diag/surge_c0_ensemble_20261228.py (T-20261228-109/C0, пре-рег AMEND-C0 в docs/experiments/TRIALS.md L5048-5095) соответствует спеце. Frozen-батарея surge_cand2_accept_20261228.py / surge_a1_accept_20261227.py не тронуты (git status / git diff --stat пусто). Утечек/заглядывания в будущее/пост-хос не найдено: декорреляция строго train-only; q-гейт train-квантиль; test не читается (n_test_days==0 assert, n_test_read=0); канон==RERUN подтверждён полной payload-сверкой. Кирпич честно FAIL (mean 0.384 < 1.948, ΔCI LB -2.432, PBO 0.429, cost 0.448) - согласован с канон-отчётом и EXP-20261228-010.

## Доказательства по пунктам

1. **Компоненты (frozen, shape/finite guard) - PASS.** load_component surge_c0_ensemble_20261228.py:91-109; ключи npz B1:G / gbdt70:G / n1:n1 (:93-97); shape != (20087,153) -> ValueError (:103-104); finite != 1_117_419 -> ValueError (:105-107). Только чтение (np.load), своих матриц скрипт не создаёт; пишутся лишь обёртки .tmp/c0_components/ (:290-297). Проверено командой: B1 (key G), gbdt70 (key G), n1 (key n1) - все shape (20087,153), float64, finite 1_117_419.

2. **Направленность знак-ранг - PASS.** per_slot_rank_pct (:112-127): groupby(slot).rank(pct=True, method=average), NaN->NaN, запись только в out[rows,cols]. signed_rank_component (:130-139): r_c = sign(G) * pct-rank(|G|); знак сохраняется всегда; ноль -> +1.0 (:138); NaN->NaN (:138). Варианта «все ранги 0..1 без знака» нет. Факт: G_ens в reports/surge-c0-ensemble-20261228.S.npz - min/max = -1.0/1.0 (знаковый скор).

3. **Декорреляция train-only + MAPLE - PASS.** rank_corr_train_only (:158-177): is_train AND M_BOTH (пер-слотовые) с бродкастом [:, None] на ячейки (:165-167); только ячейки со всеми 3 конечными (:166); Spearman = pandas rank + np.corrcoef (:172-175); guard n_train_cells >= 1000 (:169-170). Факт n_train_cells 498 279. select_set/MAPLE (:180-192): обход фиксирован ORDER=(gbdt70,n1,B1) (:61); включение при |rho| <= 0.70 с каждым уже включённым; ключи пар каноничны по ORDER через _pair_key/c0pos (:146-155), не лексикографически. Факт: |rho| 0.437/0.450/0.241 <= 0.70 -> S = {gbdt70, n1, B1}.
4. **G_ens - PASS.** build_ensemble (:195-205): fin = AND(isfinite) по включённым (:199-201); G[fin] = mean r[lab][fin], иначе NaN (:202-204). Факт finite 1_117_419.

5. **Обёртки компонентов (key G, сырая матрица) - PASS (Замечание 1).** (:290-297): .tmp/c0_components/G_<lab>.npz = key G из comp[lab]; батарея на них (run_battery :208-229). Эмпирика: книга B1 mean +0.138, n=1028 - байт-в-байт каноническая книга B1 из STATE (k=5/q0.85, n=1028, mean +0.138) => обёртки действительно сырые, батарея воспроизводит канон.

6. **Батарея frozen - PASS.** run_battery (:208-229): b._shared.cache_clear() перед каждым run_experiment (:210; lru_cache по _SCORE_PATH - stale исключён); placebo_n default b.PLACEBO_N=128 (>=100; guard --placebo-n<100 -> SystemExit :260-261 и raise батареи surge_cand2_accept_20261228.py:776-777); n_test_read из rep[splits][n_test_read] (:227); книга из rep[canon][book] (:217); sl_fill=worst (default батареи, как в пре-реге).

7. **Ворота C0 - PASS.** mean_ens из book.mean_pct, max_comp из comp_refs mean_pct (:346-355). Δ CI LB: deployment_month_series (:232-246) - реконструкция штатными помощниками b.gate_threshold (:240) / b.mask_gate (:241) / b._run_judge (:242) / b.monthly_series (:245, d1=VAL_END_TS); самопроверка ci_recon.lb ~ battery.ci_lb (tol 0.01, иначе AssertionError) (:360-365); попарная разница месяц-серий (:368-369); a1.ci_bootstrap(B=2000, seed=20261228, q=0.05) (:360,370). Параметры совпадают с батареей (surge_cand2_accept_20261228.py:103-104, 843). gate_pbo/placebo_n/cost (:374-377); gate_pass = all(gate_*) (:392).

8. **test guard - PASS.** (:276-278): n_test_days=(hidx_dt>val_end).sum()==0 иначе AssertionError; двойной assert res.audit[n_test_in_aggregates]==0 в _run_judge (surge_cand2_accept_20261228.py:368) и в deployment_month_series (:243); отчёт содержит n_test_read (:227) = 0.

9. **Канон==RERUN - PASS (Замечание 3).** _SHA_SKIP (:69) = elapsed_s/generated_utc/payload_sha256/score_npz/rerun; _sha_obj рекурсивно ndarray->list (:72-82); payload_sha (:85-88). --compare (:321-334): чтение base payload; сравнение G finite-масок (:325-326); max|dG| <= 1e-9 (:327-331); батарея кормится ROOT/base_p[score_npz] (:333); сверка battery payload_sha256 (:412-417) и полного payload (:418-420). Факт (rerun-блок канона): max_dG=0.0, payload_matches=true, battery_payload_matches=true, payload_sha256 23bf93ca...

10. **Тесты - PASS.** Команда: .\.venv\Scripts\python.exe -m pytest tests\test_surge_c0_ensemble_20261228.py -q -> **14 passed in 1.08s**. Покрытие: per-slot rank, signed rank, groupby-референс, декорреляция с is_train-бродкастом, MAPLE-исключения, G_ens, воротные таблицы (tests\test_surge_c0_ensemble_20261228.py:31-220).

## Замечания (не влияют на вердикт)

1. **Представительская асимметрия ворот mean_ens > max(mean_comp):** книга ансамбля на знак-ранг-скорах (-1..1), книги компонентов - на сырых матрицах (обёртки = raw, подтверждено книгой B1). Формулировка AMEND-C0 «нормализуются в тот же интерфейс key G» (TRIALS L5071) допускает и норм.- обёртки; я выбрал буквальное чтение (чек-лист задачи: «key G из сырой компоненты»). Судья v5 sign-driven, внутрислотовый top-k инвариантен к монотонной нормировке; отличие только в train-q85 пороге гейта. Не утечка, не phantom-pass; FAIL устойчив (доп. ворота ΔCI/PBO/cost провалены независимо). Рекомендация: явно фиксировать сырость/нормированность обёрток в след. пре-регах.

2. **Δ CI: единый deploy_cfg для обеих серий** — конфиг ансамбля (k=4/q0.85) в обеих реконструкциях; для фактического max-компонента gbdt70 (k_f=4) совпадает с его own-deployment — результат не затронут.

3. **max|dG|=0.0 в RERUN декоративен при дефолтном --out:** score_npz перезаписывается (:314-316) до чтения baseG (:324); реальная байт-в-байт гарантия - сверка battery payload_sha256 (:412-417) и полного payload (:418-420); цела.

4. Тесты не покрывают M_BOTH=false-маску и знак нуля (код корректен: :165-167, :138).

5. Операционное: scripts/diag/surge_c0_ensemble_20261228.py и tests/test_surge_c0_ensemble_20261228.py на момент проверки в git status - untracked (??); финальный commit + GIT SHA проставляет оркестратор (как в VER-016).

## Согласованность фактов

Числа совпадают с каноном reports/surge-c0-ensemble-20261228.json (L5-339) и EXP-20261228-010 (L36-74): selected [gbdt70,n1,B1]; rho 0.437/0.450/0.241 (n_train_cells 498 279); mean_ens 0.384; mean_max_comp 1.948 (gbdt70 1.948 / n1 -0.086 / B1 +0.138); delta_ci_lb -2.432; PBO 0.4286; cost_drag 0.448; placebo_n 128; gate_pass false; n_test_read=0; payload_sha256 23bf93ca...; rerun max_dG=0.0, payload_matches=true, battery_payload_matches=true. Обёртка B1 (mean +0.138, n=1028) воспроизводит каноническую книгу B1 из STATE — сырые обёртки + байт-воспроизводимость. ci_recon.lb == battery.ci_lb (B=2000, seed=20261228, q=0.05 — как в батарее surge_cand2_accept_20261228.py:103-104,843). FAIL надёжен: 4/5 ворот C0 провалены независимо; test не читался (ADR-0044).
