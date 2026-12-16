"""Гард бюджета контекста документации (ADR-0035) — CPU, без сети/GPU.

Что проверяем:
- `scripts/check_docs_budget.py` парсит `opencode.jsonc` с комментариями (в т.ч. 'https://' в строке);
- `docs/STATE.md` — компактный актуальный срез (лимиты chars/lines), без истории `- **Дата:**`;
- все относительные ссылки STATE разрешаются (архив/ADR/план/журнал на месте);
- суммарный автозагружаемый объём (AGENTS.md + instructions) в пределах лимита;
- helper'ы ведут себя правильно на синтетике (tmp_path): превышение лимита, битая ссылка,
  возврат истории в STATE.
"""
from __future__ import annotations

import pathlib

import scripts.check_docs_budget as cb

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_strip_jsonc_keeps_urls_inside_strings() -> None:
    raw = '{\n  // comment\n  "$schema": "https://opencode.ai/config.json",\n  /* block */\n  "instructions": ["docs/STATE.md"]\n}\n'
    parsed = cb.strip_jsonc(raw)
    assert "https://opencode.ai/config.json" in parsed
    assert "comment" not in parsed and "block" not in parsed
    import json

    assert json.loads(parsed)["instructions"] == ["docs/STATE.md"]


def test_instructions_load_contains_only_state() -> None:
    instr = cb.load_instructions(ROOT)
    assert instr == ["docs/STATE.md"], f"instructions={instr} (ADR-0035: только STATE, RULES — по требованию)"
    assert cb.autoload_files(ROOT) == ["AGENTS.md", "docs/STATE.md"]


def test_state_budget_and_no_history_inline() -> None:
    rows = {row["path"]: row for row in cb.budget_rows(ROOT)}
    state = rows["docs/STATE.md"]
    assert state["exists"] and not state["fail"], state
    assert state["chars"] <= 30_000
    text = (ROOT / "docs" / "STATE.md").read_text(encoding="utf-8")
    assert not cb.HISTORY_BULLET.findall(text), "история '- **Дата:**' должна жить в journal/archive"
    assert (ROOT / "docs" / "archive" / "STATE-history-2026-12.md").exists()


def test_state_links_resolve() -> None:
    missing = cb.broken_relative_links(ROOT / "docs" / "STATE.md")
    assert not missing, f"битые ссылки в STATE.md: {missing}"


def test_autoload_within_budget() -> None:
    report = cb.audit(ROOT)
    autoload = report["autoload"]
    assert autoload["chars"] <= autoload["max_chars"], autoload
    assert report["ok"], report["problems"]


def test_audit_flags_oversized_and_broken(tmp_path: pathlib.Path) -> None:
    """Синтетический проект: раздутый STATE + битая ссылка + история -> violations."""
    (tmp_path / "opencode.jsonc").write_text(
        '{\n  // c\n  "instructions": ["docs/STATE.md"]\n}\n', encoding="utf-8"
    )
    (tmp_path / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "STATE.md").write_text(
        "- **Дата:** 2026-01-01\n" + "- filler\n" * 5_000 + "[x](missing.md)\n", encoding="utf-8"
    )
    (docs / "RULES.md").write_text("# rules\n", encoding="utf-8")
    (docs / "NEXT.md").write_text("# next\n", encoding="utf-8")

    report = cb.audit(tmp_path)
    problems = report["problems"]
    assert not report["ok"]
    assert any("docs/STATE.md: chars>" in p for p in problems)
    assert any("docs/STATE.md: lines>" in p for p in problems)
    assert any("history bullets" in p for p in problems)
    assert any("broken link missing.md" in p for p in problems)
    assert report["state_history_bullets"] == 1


def test_main_exit_codes(tmp_path: pathlib.Path) -> None:
    assert cb.main(["--root", str(ROOT)]) == 0
    (tmp_path / "opencode.jsonc").write_text('{"instructions": ["docs/STATE.md"]}\n', encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    for name in ("STATE.md", "RULES.md", "NEXT.md"):
        (tmp_path / "docs" / name).write_text("# ok\n", encoding="utf-8")
    assert cb.main(["--root", str(tmp_path)]) == 0
    (tmp_path / "docs" / "STATE.md").write_text("# ok\n- **Дата:** 2026-01-01\n", encoding="utf-8")
    assert cb.main(["--root", str(tmp_path)]) == 1
