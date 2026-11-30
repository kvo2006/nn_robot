# VER-20261130-006 — event-driven backtest engine (шаг 7)

- **Артефакт:** код бэктеста `src/nn_robot/backtest/{engine,broker_sim,fills,metrics,stress,reports,baselines}.py` + CLI `scripts/backtest.py` + тесты; результат прогона на эталоне меток.
- **Git SHA:** `39ab1fe` (ветка `wip/phase2-backtest`, запушена); спека/ADR/конфиги — `29190b9`.
- **Автор (не проверяет):** субагенты T-7a/T-7b (слепые), интеграция — оркестратор.
- **Оркестратор:** opencode (kvo2006).
- **Критерии приёмки:** спека `docs/architecture/backtest-engine.md` (§3–§10) + ADR-0011 + конфиги `backtest.yaml`/`contracts.yaml`; pytest зелёный; golden-арифметика §9 воспроизводится; CLI-прогон на эталоне проходит с компактными skip-категориями; метрики согласованы (Wilson, PF, DD, сегменты).

## Ключевые факты для проверки (уже зафиксированы оркестратором)

- `393 passed, 1 warning`, exit 0 (полный pytest).
- Golden-кросс-чек (независимый probe): `cash_round=73.64`, `c_R_cash=0.089233566` (SL 1%), net_R A/B/C = +1.610766/−1.089234/−0.089234, net_rub = +1329.285/−898.890/−73.64, PF_net=1.3668, exp_R=0.1441, hit=1/3, `wilson(70,100)=0.6041`, `wilson(0,0)=None`.
- Реальный прогон `scripts/backtest.py --run-id RUN-20261128-211210-3fe426b --side long` (выход 0):
  - always_long: n_cand=3779 (labels 2 575 146 → daily 3779), n_trades=468, hit=1.28% (0.0128), wilson_lb=0.0059, PF_net=0.962, exp_R=−0.0148, purged=4; skips {risk_budget_below_one_contract:738, cluster_occupied:1339, position_on_contract:1004, cost_rule_ok:226} — 4 категории.
  - momentum: n_trades=280, hit=1.07%, PF_net=1.116, exp_R=+0.0106.
  - random seeds 0–4: n_trades 99–128, PF_net 0.650–1.080, exp_R в основном отрицательный.
  - `max_monthly_dd_pct` заполнен (always_long: overall −1.72%, train −0.03%, val −2.51%, test −0.31%).
- Отчёты: `reports/backtest/RUN-20261128-211210-3fe426b/long/*.json|.md` (6 отчётов + manifest).
- Причины пропуска нормализованы до стабильных кодов (движок режет строку по `:`); hit-rate бейзлайнов ~1% ожидаем (y-rate меток ~1%, это честный контроль, не цель шага 7).

## MED-фиксы волны 1 (после A2 FAIL)

- **reports.py**: `build_report_json` дополнен по спеке §8: `run.seed`, компактный `trades` (trade-book), `versions` (SHA256 исходников модулей), `sha.labels` получает manifest-хэш меток (передаётся CLI); timestamps сериализуются в ISO-строки (не `repr` pd.Timestamp). `render_markdown` выводит seed/trade-book/versions.
- **CLI** `scripts/backtest.py`: передаёт `seed`, `labels_sha`, `module_versions` в отчёт.
- **broker_sim.py/engine.py**: флаг `one_position_per_contract` реально передаётся в `block_reasons` (был мёртвым).
- **test_metrics.py**: убрана тавтология `hit_rate == hit_rate` → проверка empirical-доли winning labels.
- **Спека §7**: задокументировано, что `cash_multiplier` движка и `cost_sensitivity` не комбинируются.
- Итог: **393 passed exit 0**; CLI-числа идентичны до/после фиксов (468 сделок, те же skip-категории).

## Пакет контекста для субагентов

- СПЕКА (истина): `docs/architecture/backtest-engine.md` целиком; ADR-0011; `configs/backtest.yaml`; `configs/contracts.yaml`.
- Код: `src/nn_robot/backtest/{fills,broker_sim,engine,metrics,stress,reports,baselines}.py` + `__init__.py`; CLI `scripts/backtest.py`.
- Существующие примитивы: `src/nn_robot/backtest/{costs,sizing}.py` (шаг 6, merged), `src/nn_robot/data/split.py` (`chrono_split`).
- Данные (только чтение, не менять): `data/processed/labels/RUN-20261128-211210-3fe426b/long/*.parquet` (эталон 2 575 146), `configs/contracts.yaml` (money_per_point/BUYSELLFEE/GO), `reports/universe-RUN-20261128-211210-3fe426b.csv`.
- Запрещено субагентам: сеть, токены, коммиты, изменение файлов вне своей роли; работать слепо (не читать вердикты других).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (pytest + CLI + golden probe на эталоне) | **PASS** | 391→393 passed; golden §9 полное совпадение; always_long 468/hit 0.0128/PF 0.962/exp −0.0148; детерминизм SHA256 `CF7AC03B…`; инварианты (n=Σ, stress монотонно), без секретов |
| A2 | Ревью кода/логики движка против спеки §3–§5/§9 | **FAIL → PASS** | MED §8 (seed/trade-book/versions/sha.labels) — фикс `213e71c`; LOW-флаг/тавтология закрыты; экономика/метрики корректны; **A2-R PASS**: чек-лист §8 закрыт, sha.labels == manifest `2bae64e4`, 49+393 passed |
| A1-R | Пере-воспроизведение после фикса | **PASS** | 393 passed; CLI числа идентичны; trades 472 == overall 468 + purged 4; seed 0/None; ISO t0/t1; versions 7 ключей; детерминизм `15a6e768…` |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, сегментная атрибуция, purge, no-lookahead | **PASS** | engine читает только свою строку + книгу ранее открытых (нет iloc[i+1..]/групповых статистик); momentum НЕ читает close(D) (шок не меняет маску, probe 3 дня ручным пересчётом); masks на всех 2 575 146 кандидатах (train_end 2026-04-20, val_end 2026-09-05); purge t1>boundary→None; overall 468=339+78+51, purged=4 байт-в-байт; DF не мутируется; pytest 393 passed |
| A4 | Метрики, Wilson, PF, CV/сегменты, множественные сравнения, стресс | **PASS** | Wilson формула верна (0.60415/0.0/0.963005/0.00588856); golden §9 все цифры; real-отчёты пересчёт tol 1e-9 (PF 0.962074, sharpe −0.2395, tpm 9.0, mdd −1.718/−2.513/−0.306); stress 0.9554>0.8851>0.8199 точно; два PF 1.0 (472 vs 468) — легально (purged); bootstrap P(max5≥1.080)≈0.60, momentum p≈0.045>0.0083 → НЕ значимо; power test=51<100 |

Замечания волны 2 (LOE/non-material): в отчёте не указан знаменатель stress-PF (472 trade-book) vs metrics (468 non-purged). Косметика — пояснение в markdown-рендере.

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: издержки ×1.5/×2, ликвидность/ГО, лимитные границы, edge-кейсы движка | ⏳ | сценарии, результаты |
| A6 | Приёмка: CLI повторяемый, отчёты полные, документация, DoD | ⏳ | чек-лист, ссылки |

## Итог

- Все 6 PASS: **нет (в работе)**
- Блокирующие замечания: —
- Что исправлено и какие волны перезапущены: —
- Решение оркестратора: —
- Подпись/дата: —
