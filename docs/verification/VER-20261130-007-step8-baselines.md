# VER-20261130-007 — feature/dataset + baseline-модели (шаг 8)

- **Артефакт:** `src/nn_robot/data/{features,dataset}.py`, `src/nn_robot/models/{__init__,baselines}.py`, `scripts/{features,train_baseline,backtest_model}.py`, `scripts/backtest.py` (парсинг), F1/v1 dataset + артефакты logit/xgb v1, отчёты `reports/backtest-model/...` и `reports/baselines-...md`.
- **Git SHA:** `59693486` (база); фиксы сессии — коммит `06d2fd5` на `wip/phase2-baselines`.
- **Автор (не проверяет):** субагенты T-8a/T-8b (слепые) + оркестратор (интеграция/фиксы).
- **Оркестратор:** opencode (kvo2006).
- **Критерии приёмки:** спека `docs/architecture/features.md` (§3–§15) + ADR-0012/0013; pytest зелёный; dataset детерминирован (parquet SHA256 повторяется); порог/калибровка только на train/val (test `test_touched=false`); бейзлайны сравнены с шагом 7 на val после издержек; NO_GO задокументирован честно; все дропы/пропуски учтены.

## Ключевые факты для проверки (зафиксированы оркестратором)

- Полный pytest: **447 passed, 1 warning** (после фиксов; было 442 на старте ревизии).
- Dataset F1/v1: 2 575 146 → 2 495 422 (drop 3.10%: gate 21 201, purge 59 030); parquet SHA256 байт-в-байт при регенерации (`SiZ6 ebcec30c…`, `SRZ6 77a09b38…`, `GZZ6 d057b8f0…`, `IMOEXF bf1f8bac…`, `CNYRUBF 70390b70…`, `USDRUBF 1d0f4409…`).
- `manifest.segment_stats`: train 1 778 354/31 570 y=1; val 356 149/3 430; **test 360 919/0**; excluded 59 030/0 (pre-gate; post-gate совпадает по нулям).
- Модели: logit `status=NO_GO` (precision 1.6%, 1/61), xgb `NO_GO` (1.8%, 1/56); канал `daily`, 584 val-кандидата, 6 месяцев; WFCV PR-AUC logit 0.0084±0.0056, xgb 0.0869±0.0320 (2 фолда; OOF coverage 13.3%).
- Движок (train+val, test исключён 449 строк): logit 77 сделок/hit 3.9%/PF 0.775/exp −0.079; xgb 50/8.0%/1.893/+0.146; val-only: 14/0.0/0.135 и 16/0.0/0.868.
- Независимая проверка барьеров на свечах (SiZ6/IMOEXF/USDRUBF, test): 0 касаний TP; ATR IMOEXF≈2.09% → TP≈7.1% за H=3 — test без событий (ADR-0013).
- MOEX ISS `value=0` для 1m-фьючерсов (проверено запросом 2026-11-30); `vwap_dev_d0` исключён из logit (all-NaN), XGB игнорирует.
- CLI: `--models logit,xgb` и `--baselines a,b` принимают запятую/пробел/`;` (PowerShell-совместимость).

## Пакет контекста для субагентов

- СПЕКА: `docs/architecture/features.md`; ADR-0012/0013; `configs/features.yaml`.
- Код: `src/nn_robot/data/{features,dataset}.py`, `src/nn_robot/models/baselines.py`, `scripts/{features,train_baseline,backtest_model}.py`; движок шага 7 (`src/nn_robot/backtest/*`).
- Данные (read-only): `data/processed/labels/RUN-20261128-211210-3fe426b/long/*`, `data/raw/moex_iss/{candles,daily}/RUN-.../*`, `data/processed/datasets/F1/v1/*`.
- Запрещено: сеть/токены/коммиты; использовать test для выбора; править замороженные метки/parquet.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение (features → dataset → logit/xgb → backtest_model; SHA256) | PENDING | — |
| A2 | Ревью кода против спеки §3–§10 (PIT, гейт, порог, калибровка, интеграция) | PENDING | — |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки/PIT/no-lookahead, гейт, сегменты, test не тронут | PENDING | — |
| A4 | CV/purge/калибровка/ECE/порог/множественные сравнения, Wilson | PENDING | — |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: NaN/импутация, all-NaN колонки, дубли ключей, пустые сегменты, GO/ликвидность, PowerShell CLI | PENDING | — |
| A6 | Приёмка: DoD, отчёты, документация, model cards, воспроизводимость, секреты | PENDING | — |

## Итог

- Все 6 PASS: **нет — тикет открыт (PENDING)**
- Блокирующие замечания: ожидаются по результатам волн.
- Решение оркестратора: merge только после 6 PASS; текущий статус — WIP-ветка.
- Подпись/дата: оркестратор, 2026-11-30
