"""Бюджет контекста документации (ADR-0035).

Считает, сколько символов документации реально попадает в контекст агента за сессию:
`AGENTS.md` (opencode читает его автоматически) + файлы из `instructions` в `opencode.jsonc`.
Проверяет лимиты на размер `docs/STATE.md` и запрещает возврат истории обновлений в STATE
(история живёт в `docs/journal/` и `docs/archive/`).

CLI: `.venv\\Scripts\\python.exe scripts/check_docs_budget.py` -> exit 0/1.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
OPENCODE_CONFIG = "opencode.jsonc"
AGENTS_FILE = "AGENTS.md"


@dataclass(frozen=True)
class Budget:
    path: str
    max_chars: int
    max_lines: int
    note: str


BUDGETS: tuple[Budget, ...] = (
    Budget("docs/STATE.md", 30_000, 400, "актуальный срез; история — journal/ + archive/"),
    Budget("AGENTS.md", 15_000, 200, "авто-read opencode, сжатые правила"),
    Budget("docs/RULES.md", 30_000, 600, "полные правила, читать по разделам"),
    Budget("docs/NEXT.md", 80_000, 900, "очередь задач, читать по разделам"),
)
# Суммарный лимит того, что грузится в сессию автоматически (instructions + AGENTS.md).
AUTOLOAD_MAX_CHARS = 45_000
STATE_PATH = "docs/STATE.md"
HISTORY_BULLET = re.compile(r"^\s*-\s*\*\*Дата:\*\*", re.MULTILINE)
MD_LINK = re.compile(r"\]\(([^)\s]+)\)")


def strip_jsonc(text: str) -> str:
    """Убирает // и /* */ комментарии, не ломая строковые литералы (в них бывает 'https://')."""
    out: list[str] = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def load_instructions(root: pathlib.Path) -> list[str]:
    """Список файлов из `instructions` в opencode.jsonc (пути относительно корня проекта)."""
    raw = (root / OPENCODE_CONFIG).read_text(encoding="utf-8")
    cfg = json.loads(strip_jsonc(raw))
    return [str(p) for p in cfg.get("instructions", [])]


def autoload_files(root: pathlib.Path) -> list[str]:
    """Что попадает в контекст сессии автоматически: AGENTS.md + instructions."""
    return list(dict.fromkeys([AGENTS_FILE] + load_instructions(root)))



def _is_external(target: str) -> bool:
    return target.startswith(("http://", "https://", "mailto:", "tel:", "#"))


def broken_relative_links(md_path: pathlib.Path) -> list[str]:
    """Относительные markdown-ссылки, которые не разрешаются в файл/каталог."""
    text = md_path.read_text(encoding="utf-8")
    missing: list[str] = []
    for target in MD_LINK.findall(text):
        if _is_external(target):
            continue
        rel = target.split("#", 1)[0].split("?", 1)[0].strip()
        if not rel or "://" in rel:
            continue
        if not (md_path.parent / rel).exists():
            missing.append(target)
    return missing


def budget_rows(root: pathlib.Path) -> list[dict[str, object]]:
    """Метрики по каждому файлу из BUDGETS (chars/lines + превышение лимитов)."""
    rows: list[dict[str, object]] = []
    for budget in BUDGETS:
        path = root / budget.path
        if not path.exists():
            rows.append({"path": budget.path, "exists": False, "chars": 0, "lines": 0, "fail": ["missing"]})
            continue
        text = path.read_text(encoding="utf-8")
        fails: list[str] = []
        if len(text) > budget.max_chars:
            fails.append(f"chars>{budget.max_chars}")
        if len(text.splitlines()) > budget.max_lines:
            fails.append(f"lines>{budget.max_lines}")
        rows.append(
            {
                "path": budget.path,
                "exists": True,
                "chars": len(text),
                "lines": len(text.splitlines()),
                "max_chars": budget.max_chars,
                "max_lines": budget.max_lines,
                "fail": fails,
            }
        )
    return rows


def audit(root: pathlib.Path = ROOT) -> dict[str, object]:
    """Полный отчёт: бюджет файлов, авто-загрузка, история в STATE, битые ссылки."""
    rows = budget_rows(root)
    problems: list[str] = []
    for row in rows:
        for fail in row["fail"]:  # type: ignore[index]
            problems.append(f"{row['path']}: {fail}")

    auto_detail: list[dict[str, object]] = []
    auto_chars = 0
    for rel in autoload_files(root):
        path = root / rel
        if not path.exists():
            problems.append(f"autoload: {rel} missing")
            continue
        chars = len(path.read_text(encoding="utf-8"))
        auto_chars += chars
        auto_detail.append({"path": rel, "chars": chars})
    if auto_chars > AUTOLOAD_MAX_CHARS:
        problems.append(f"autoload: {auto_chars} chars > {AUTOLOAD_MAX_CHARS}")

    state = root / STATE_PATH
    history_bullets = 0
    links_missing: list[str] = []
    if state.exists():
        history_bullets = len(HISTORY_BULLET.findall(state.read_text(encoding="utf-8")))
        links_missing = broken_relative_links(state)
    if history_bullets:
        problems.append(f"{STATE_PATH}: {history_bullets} history bullets — переносить в journal/archive")
    for target in links_missing:
        problems.append(f"{STATE_PATH}: broken link {target}")

    return {
        "rows": rows,
        "autoload": {"files": auto_detail, "chars": auto_chars, "max_chars": AUTOLOAD_MAX_CHARS},
        "state_history_bullets": history_bullets,
        "state_broken_links": links_missing,
        "problems": problems,
        "ok": not problems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка бюджета контекста документации (ADR-0035)")
    parser.add_argument("--root", default=str(ROOT), help="корень проекта")
    args = parser.parse_args(argv)
    report = audit(pathlib.Path(args.root))

    rows = report["rows"]
    auto = report["autoload"]
    print(f"{'file':<22}{'chars':>9}{'lines':>7}   limit")
    for row in rows:  # type: ignore[union-attr]
        limits = f"{row.get('max_chars', '-')}/{row.get('max_lines', '-')}"
        print(f"{row['path']:<22}{row['chars']:>9}{row['lines']:>7}   {limits}  {','.join(row['fail']) or 'ok'}")
    print(f"\nautoload: {auto['chars']} / {auto['max_chars']} chars")  # type: ignore[index]
    for item in auto["files"]:  # type: ignore[index]
        print(f"  {item['path']:<22}{item['chars']:>9}")
    print(f"\nstate_history_bullets={report['state_history_bullets']} "
          f"state_broken_links={len(report['state_broken_links'])}")  # type: ignore[arg-type]
    if report["problems"]:
        print("\nVIOLATIONS:")
        for problem in report["problems"]:  # type: ignore[union-attr]
            print(f"  - {problem}")
        return 1
    print("\nOK: контекст-бюджет соблюдён")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
