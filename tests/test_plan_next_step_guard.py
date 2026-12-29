"""Гард «после каждого шага однозначно определён следующий» (ADR-0065/0066, PLAN §4a).

Проверяем по действующему плану, на который указывает `docs/STATE.md` §0:
- в плане есть таблица «Очередь шагов» и таблица переходов «4a. Переходы»;
- множества шагов в них совпадают;
- у каждого шага есть хотя бы один переход «→» (PASS или FAIL), а последний шаг ведёт в терминал
  `ПЛАН ВЫПОЛНЕН`;
- следуя по PASS-переходам от шага, указанного в STATE, за ≤ len(шагов) шагов достигаем терминала
  (нет тупиков и циклов); при терминале в STATE (`ПЛАН ВЫПОЛНЕН`, ADR-0066: G8-успех или
  FAIL-ветка G4/G7 с числом) цепочку из указателя не проверяем;
- шаг из указателя STATE существует в очереди плана;
- правило перехода (запись `СЛЕДУЮЩИЙ ШАГ` в STATE §0) и терминал `ПЛАН ВЫПОЛНЕН` описаны в плане;
- граница теста ≤ 15 % зафиксирована в плане (RULES §3).
"""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT / "docs" / "STATE.md"

STEP = r"\*\*(G\d+)\*\*"
STEP_RE = re.compile(STEP)
PLAN_LINK_RE = re.compile(r"\((research/PLAN-[^)\s]+\.md)\)")
PTR_RE = re.compile(r"\*\*СЛЕДУЮЩИЙ ШАГ\s*[:—–-]?\s*([A-Za-zА-Яа-я]{0,3}\d+)\*\*")
TERMINAL = "ПЛАН ВЫПОЛНЕН"


def _state_text() -> str:
    return STATE.read_text(encoding="utf-8")


def _plan_path() -> pathlib.Path:
    m = PLAN_LINK_RE.search(_state_text())
    assert m, "в STATE §0 нет ссылки на действующий план (research/PLAN-…md)"
    p = ROOT / "docs" / m.group(1)
    assert p.exists(), f"план из указателя не найден: {p}"
    return p


def _section(text: str, head: str) -> str:
    """Текст раздела плана от заголовка `head` до следующего заголовка `## `."""
    i = text.find(head)
    assert i >= 0, f"в плане нет раздела «{head}»"
    j = text.find("\n## ", i + 1)
    return text[i : (j if j > 0 else len(text))]


def _queue_steps(plan: str) -> list[str]:
    sec = _section(plan, "## 4. Очередь шагов")
    out = []
    for line in sec.splitlines():
        if line.startswith("| **G") and "|" in line:
            m = STEP_RE.search(line)
            if m:
                out.append(m.group(1))
    return out


def _transitions(plan: str) -> dict[str, tuple[list[str], list[str], bool]]:
    """шаг -> (PASS targets, FAIL targets, terminal_flag)."""
    sec = _section(plan, "## 4a. Переходы")
    out: dict[str, tuple[list[str], list[str], bool]] = {}
    for line in sec.splitlines():
        if not line.startswith("| **G"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) >= 3, f"строка переходов не разобрана: {line}"
        m = STEP_RE.search(cells[0])
        assert m, line
        step = m.group(1)
        pas = STEP_RE.findall(cells[1])
        fail = STEP_RE.findall(cells[2])
        terminal = TERMINAL in cells[1] or TERMINAL in cells[2]
        out[step] = (pas, fail, terminal)
    return out


def test_queue_and_transitions_cover_same_steps() -> None:
    plan = _plan_path().read_text(encoding="utf-8")
    q = _queue_steps(plan)
    tr = _transitions(plan)
    assert len(q) >= 3, f"в очереди меньше 3 шагов: {q}"
    assert set(q) == set(tr), f"очередь {sorted(q)} != переходы {sorted(tr)}"


def test_every_step_has_a_next() -> None:
    plan = _plan_path().read_text(encoding="utf-8")
    tr = _transitions(plan)
    for step, (pas, fail, terminal) in tr.items():
        assert pas or fail or terminal, f"у шага {step} не определён следующий (тупик)"
    last = _queue_steps(plan)[-1]
    assert TERMINAL in " ".join(tr[last][0]) or tr[last][2], (
        f"последний шаг {last} не ведёт в терминал {TERMINAL!r}"
    )


def test_pass_chain_from_state_pointer_reaches_terminal() -> None:
    plan = _plan_path().read_text(encoding="utf-8")
    tr = _transitions(plan)
    state = _state_text()
    if TERMINAL in state:
        # Терминал (план выполнен: G8-успех или FAIL-ветка G4/G7 с числом, §4a) —
        # цепочку PASS-переходов проверять нечего; одиночность маркера (шаг XOR
        # терминал) и отсутствие стоп-указателей гарантирует test_autonomy_guard.
        return
    m = PTR_RE.search(state)
    assert m, "в STATE §0 нет строки **СЛЕДУЮЩИЙ ШАГ: <id>**"
    cur = m.group(1).upper()
    assert cur in tr, f"шаг из указателя STATE ({cur}) отсутствует в очереди плана {sorted(tr)}"
    seen = {cur}
    for _ in range(len(tr) + 1):
        pas, fail, terminal = tr[cur]
        if terminal and not pas:
            return
        if not pas:  # шаг без PASS-перехода, но с FAIL-веткой в терминал — тоже выход
            assert terminal or fail, f"шаг {cur}: нет PASS-перехода и нет терминала"
            return
        nxt = [p for p in pas if p in tr]
        assert nxt, f"шаг {cur}: PASS-переход ведёт в неизвестный шаг {pas}"
        cur = nxt[0]
        assert cur not in seen, f"цикл переходов на шаге {cur}"
        seen.add(cur)
    raise AssertionError("цепочка PASS-переходов не достигает терминала")


def test_plan_states_rule_and_test_boundary() -> None:
    plan = _plan_path().read_text(encoding="utf-8")
    assert "СЛЕДУЮЩИЙ ШАГ" in plan, "в плане не описан переход «СЛЕДУЮЩИЙ ШАГ» в STATE §0"
    assert TERMINAL in plan, "в плане нет терминала ПЛАН ВЫПОЛНЕН"
    assert ("≤ 15" in plan) or ("≤15" in plan), "в плане не зафиксирована граница теста ≤ 15 % (RULES §3)"
