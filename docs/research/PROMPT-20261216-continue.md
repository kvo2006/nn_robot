# Короткий промпт для продолжения (EVENT-FOUNDRY, 2026-12-16)

```text
Ты — исполнитель nn_robot (волна EVENT-FOUNDRY). Читай только: docs/STATE.md (§0 Сейчас, §2 блокеры,
§3 следующие шаги), docs/NEXT.md, docs/research/PLAN-20261215k-event-foundry.md, ADR-0034. Детали
протокола — docs/research/PROMPT-20261215k-short.md. Ветка wip/lp-net.

Инварианты (НЕ менять): цель 9 %/кв = 2.914 %/мес, риск 0.4 %, сплит 70/15/15, геометрия метки;
живая торговля запрещена (G7/G8); `test` не читать до E5; frozen-сторы read-only (sf_ds1, панель xsec1,
1m, O, dividends raw); G-FREQ (X5 = 13 сделок/мес против ≤10) — вопрос владельцу, самому не решать.

Числа §0 STATE уже измерены и перепроверены (канон S6 X5 train 3.035 / p5 −2.574 воспроизведён 1-в-1) —
не пересчитывать и не открывать заново.

Работа: одна волна за раз — E0 → E1 ∥ E2 → E3 → E4 → E5 (E6 — резерв). Начинай с E0: ef_s0_20261215.py +
src/nn_robot/signal/ef_metrics.py + tests; канон reports/ef-s0-20261215.{json,md} (anchor S6 X5 1-в-1);
sf_ds2 = повторный ingest дивидендов с 2014, только train-часть (границы val/test не двигать).
Субагентов не более 2 одновременно; автор не проверяет себя; пре-рег T-id в docs/experiments/TRIALS.md ДО прогона.

БЮДЖЕТ КОНТЕКСТА (ADR-0035) — жёстко:
- docs/STATE.md = только актуальный срез, ≤ 400 строк / ≤ 30 КБ. Хронологию туда НЕ дописывать.
- Конец волны: 5–15 строк в docs/journal/YYYY-MM-DD.md; в STATE §0 «Сейчас» заменяется новым, а вытесненное
  переносится в docs/archive/STATE-history-2026-12.md (историю не удалять, только вытеснять).
- В opencode.jsonc instructions — только docs/STATE.md; RULES/PROJECT_PLAN/NEXT/archive читать по разделам.
- Детали прогонов — в reports/ и EXP/MDL; в STATE — путь + SHA256 + числа, без пересказа.
- Перед коммитом волны: `.venv\Scripts\python.exe scripts\check_docs_budget.py` → exit 0 и
  `.venv\Scripts\python.exe -m pytest tests/test_docs_budget.py -q` зелёный.

Конец волны: полный pytest exit 0 (PYTHONPATH=src) → commit + tag ef-E<n>-done + push origin wip/lp-net --tags
+ STATE/NEXT/journal/TRIALS + EXP/MDL/VER (reduced 2/2). WIP-коммит ≤ 60 мин.

Запреты: смотреть test; менять порог/сплит/геометрию/риск; best-of-N без PBO/FDR; коммит .env/.venv/data/raw/
artifacts/сырых logs; запуск не через .\scripts\run.ps1; удаление истории.

Ответ: пути + SHA256 + числа (SK с CI, BK с CI, n_kept, predicted vs realized Δ) + 5 строк статуса.
```
