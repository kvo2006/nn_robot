# Короткий промпт для модели (V2)

```text
Ты — исполнитель nn_robot. Работай по docs/PROJECT_PLAN_V2.md (ADR-0014) и docs/STATE.md.
Цель: ансамбль E1–E6 на rolling front-контрактах 2019–2026; test один раз, порог/барьеры только train/val.

Сейчас T1–T3:
1) scripts/build_front_universe.py — front по max OI на 2019-01-10…2026-11-27, отчёт покрытия 1m по контрактам/годам.
2) scripts/ingest_front.py — 1m/daily/specs; MOEX ISS + T-Invest history-data (turnover/gap-fill); QA-гейты, манифест RUN.
3) labels_daily.py + label_sweep.py — одно решение в день, k_sl/k_tp/H на train/val до событийности 8–15%, freeze меток.

Правила: одновременно не более 2 субагентов; GPU — одна очередь; всё внутри d:\Projects\nn_robot, запуск через scripts/run.ps1; секреты только env; каждый шаг — run.json/manifest/SHA256/pytest и обновление STATE/journal; test не трогать до финального прогона.
После T3: E1 GBDT → E2 TCN → E3 Transformer → E4 regime → E5 meta → E6 ensemble; purged WFCV, isotonic, conformal, 5 сидов.
Критерий: test n>=100, hit>=0.70, Wilson LB>=0.60, PF_net>=1.5, max DD>=-3%. Иначе NO_GO, test не переиспользовать.
Ответ: артефакты (пути, SHA256, метрики) + 5 строк статуса; без пересказа плана.
```
