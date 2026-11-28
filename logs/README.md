# logs — логи проекта

Все логи пишутся **только сюда** (или в подкаталоги), не в `%TEMP%` и не в домашние каталоги.

```text
logs/
  env/<timestamp>/            # check_env отчёты
  runs/<run_id>/              # events.jsonl, metrics.jsonl, stderr.log, run.json
  verification/<VER-id>/      # сырые логи 6 проверок
  execution/<date>/           # запросы/ответы брокера, reconcile, инциденты
  incidents/                  # инциденты и kill-switch
```

Правила:

- Структурированный JSONL; без токенов и персональных данных (redaction).
- Ротация по размеру/дате; старые архивы сжимаются, но не удаляются без записи в journal.
- В git — только README и краткие сводки; сырые логи gitignored.
- Каждая строка содержит `run_id`, `timestamp`, `level`, `event`, `payload`.
