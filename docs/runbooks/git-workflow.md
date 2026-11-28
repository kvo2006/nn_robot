# Runbook: Git commit/push

## После каждой задачи/вехи

```powershell
git status --short --branch
git diff --cached
git add -A
git reset -- .env .venv .tmp logs data/raw artifacts
git diff --cached --name-only
git commit -m "type(scope): summary"
git push origin main
git status --short --branch
git log --oneline -3
git ls-remote --heads origin
```

## WIP

- Незавершённый материальный артефакт: `git switch -c wip/<topic>`, commit/push.
- После 6 PASS/DoD: merge/rebase в `main`, push.

## Запреты

- Не коммитить `.env`, `.venv`, токены, `data/raw/*`, `artifacts/*`, сырые `logs/*`.
- Не force-push в `main`.
- При утечке секрета — отозвать токен, вычистить историю, записать инцидент.
