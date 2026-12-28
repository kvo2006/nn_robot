"""Гард автономии: у сессии всегда есть названный шаг, пока план не выполнен (ADR-0066).

Проверяем по авточитаемому контексту (`AGENTS.md` + `docs/STATE.md`, ADR-0035):
- в `docs/STATE.md` §0 есть блок `НЕ ОСТАНАВЛИВАТЬСЯ` и ровно одна метка состояния: `**СЛЕДУЮЩИЙ ШАГ: <id>**`
  либо терминал `ПЛАН ВЫПОЛНЕН`;
- в указателе шага, в `STATE.md` §3 («Следующие шаги») и в шапке `docs/NEXT.md` нет стоп-указателей
  («решение владельца», «открыто владельцу»);
- если указатель ссылается на план `docs/research/PLAN-….md`, план существует и у него есть очередь шагов
  (гард читает план из указателя, поэтому покрывает любой будущий план без правки теста);
- правило закреплено в `AGENTS.md`, `RULES.md` и ADR-0066, а сам гард входит в быстрый гейт.
"""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "STATE.md"
NEXT = ROOT / "docs" / "NEXT.md"
RULES = ROOT / "docs" / "RULES.md"
AGENTS = ROOT / "AGENTS.md"
ADR = ROOT / "docs" / "decisions" / "ADR-0066-active-plan-always.md"
FAST_GATE = ROOT / "scripts" / "test_fast.ps1"

STEP_RE = re.compile(r"\*\*СЛЕДУЮЩИЙ ШАГ\s*[:—–-]?\s*([A-Za-zА-Яа-я]{0,3}\d+)\*\*")
PLAN_LINK_RE = re.compile(r"\((research/PLAN-[^)\s]+\.md)\)")
TERMINAL_RE = re.compile(r"\*\*ПЛАН ВЫПОЛНЕН\*\*")
STOP_POINTERS = ("решение владельца", "открыто владельцу", "— владельцу", "– владельцу")


def _state_text() -> str:
    return STATE.read_text(encoding="utf-8")


def _pointer_lines() -> list[str]:
    text = _state_text()
    lines = text.splitlines()
    idx = [i for i, ln in enumerate(lines) if "СЛЕДУЮЩИЙ ШАГ" in ln or "НЕ ОСТАНАВЛИВАТЬСЯ" in ln]
    assert idx, "в docs/STATE.md нет блока НЕ ОСТАНАВЛИВАТЬСЯ / строки СЛЕДУЮЩИЙ ШАГ (ADR-0066)"
    lo, hi = min(idx), max(idx)
    return lines[lo : hi + 1]


def test_state_has_single_state_marker() -> None:
    text = _state_text()
    has_step = bool(STEP_RE.search(text))
    has_terminal = bool(TERMINAL_RE.search(text))
    assert has_step or has_terminal, (
        "в docs/STATE.md нет ни '**СЛЕДУЮЩИЙ ШАГ: <id>**', ни '**ПЛАН ВЫПОЛНЕН**' — сессия осталась бы без шага (ADR-0066)"
    )
    assert not (has_step and has_terminal), "в STATE.md одновременно и шаг, и терминал **ПЛАН ВЫПОЛНЕН**"
    assert "НЕ ОСТАНАВЛИВАТЬСЯ" in text, "в STATE.md нет блока НЕ ОСТАНАВЛИВАТЬСЯ (ADR-0066)"


def test_pointer_and_queue_have_no_stop_pointers() -> None:
    block = "\n".join(_pointer_lines()).lower()
    for needle in STOP_POINTERS:
        assert needle not in block, f"в указателе шага стоп-указатель '{needle}' (ADR-0066)"
    text = _state_text()
    section3 = text[text.index("## 3."): text.index("## 4.")].lower()
    for needle in STOP_POINTERS:
        assert needle not in section3, f"в STATE §3 стоп-указатель '{needle}': очередь должна быть исполнимой"
    next_head = "\n".join(NEXT.read_text(encoding="utf-8").splitlines()[:60]).lower()
    for needle in STOP_POINTERS:
        assert needle not in next_head, f"в шапке docs/NEXT.md стоп-указатель '{needle}' (ADR-0066)"
    assert "следующий шаг" in next_head or "план выполнен" in next_head, (
        "шапка docs/NEXT.md не указывает на следующий шаг из STATE.md"
    )


def test_referenced_plan_exists_and_has_queue() -> None:
    block = "\n".join(_pointer_lines())
    m = PLAN_LINK_RE.search(block)
    if not m:
        return  # указатель задаёт шаг инлайном — проверять нечего
    plan = ROOT / "docs" / m.group(1)
    assert plan.exists(), f"указатель шага ссылается на несуществующий план: {plan}"
    text = plan.read_text(encoding="utf-8")
    assert "очередь" in text.lower(), f"в плане {plan.name} нет очереди шагов"
    steps = sorted(set(re.findall(r"\*\*([A-ZА-Я]\d+)\*\*", text)))
    assert len(steps) >= 3, f"в очереди плана {plan.name} меньше трёх шагов: {steps}"


def test_rule_fixed_in_agents_rules_adr_and_fast_gate() -> None:
    assert ADR.exists(), f"ADR-0066 не найден: {ADR}"
    assert "принято" in ADR.read_text(encoding="utf-8").lower()
    agents = AGENTS.read_text(encoding="utf-8")
    assert "СЛЕДУЮЩИЙ ШАГ" in agents, "AGENTS.md не несёт правило указателя шага (ADR-0066)"
    assert "test_autonomy_guard.py" in agents
    rules = RULES.read_text(encoding="utf-8")
    assert "## 12. Автономия" in rules and "ADR-0066" in rules
    assert "test_autonomy_guard.py" in rules
    fast = FAST_GATE.read_text(encoding="utf-8")
    assert "test_autonomy_guard.py" in fast, "гард не входит в быстрый гейт scripts/test_fast.ps1"
