"""Гард выполнимости плана (ADR-0042) — CPU, без сети/GPU.

Проверяем:
- действующий план `PLAN-20261219s` существует и содержит волны D0–D5 и финальный гейт T-20261217-54;
- в плане нет активных производных абсолютных порогов (`IC ≥ IC_bar`, определения `IC_bar = …`, `IC_req = …`,
  порога `≥ 0.4145`) — гейт «недостижим по построению» не может вернуться;
- границы сплита в плане совпадают с кодом (`VAL_END` = 2025-04-23, train ≤2023-09-12, test ≥2025-04-24);
- ADR-0042 и промпт существуют, промпт ссылается на файл плана (модель находит план).
"""
from __future__ import annotations

import pathlib
import re

from nn_robot.data.hg_hourly import VAL_END

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "research" / "PLAN-20261219s-data-first-gpu-nn.md"
PROMPT = ROOT / "docs" / "research" / "PROMPT-20261219s-short.md"
ADR = ROOT / "docs" / "decisions" / "ADR-0042-data-first-gpu-nn-ban-derived-gates.md"

FORBIDDEN_ACTIVE_GATES = (
    re.compile(r"IC\s*(?:≥|>=|>)\s*IC_bar"),
    re.compile(r"IC_bar\s*="),
    re.compile(r"IC_req\s*="),
    re.compile(r"≥\s*0\.4145"),
)


def test_plan_exists_and_declares_waves() -> None:
    assert PLAN.exists(), f"план не найден: {PLAN}"
    text = PLAN.read_text(encoding="utf-8")
    for marker in ("D0", "D1", "D2", "D3", "D4", "D5", "T-20261217-54", "ADR-0042"):
        assert marker in text, f"в плане нет маркера {marker}"
    assert "единственный числовой порог" in text.lower()
    assert "обязательно" in text.lower() and "gpu" in text.lower()


def test_plan_has_no_derived_absolute_gates() -> None:
    text = PLAN.read_text(encoding="utf-8")
    for rx in FORBIDDEN_ACTIVE_GATES:
        assert not rx.search(text), f"запрещённый производный порог в плане: {rx.pattern}"


def test_plan_split_boundaries_match_code() -> None:
    text = PLAN.read_text(encoding="utf-8")
    assert VAL_END.isoformat() in text, f"VAL_END {VAL_END} не упомянут в плане"
    assert "2023-09-12" in text
    assert "2025-04-24" in text


def test_adr_and_prompt_exist_and_link_plan() -> None:
    assert ADR.exists(), f"ADR не найден: {ADR}"
    assert PROMPT.exists(), f"промпт не найден: {PROMPT}"
    adr_text = ADR.read_text(encoding="utf-8")
    assert "T-20261217-54" in adr_text
    assert "PLAN-20261219s-data-first-gpu-nn.md" in adr_text
    prompt_text = PROMPT.read_text(encoding="utf-8")
    assert "docs/research/PLAN-20261219s-data-first-gpu-nn.md" in prompt_text
    # Discoverability: модель обязана находить план из STATE, NEXT и индекса research/ADR.
    for rel in ("docs/STATE.md", "docs/NEXT.md", "docs/research/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "PLAN-20261219s-data-first-gpu-nn.md" in text, f"план не указан в {rel}"
    assert "ADR-0042-data-first-gpu-nn-ban-derived-gates.md" in (
        ROOT / "docs" / "STATE.md").read_text(encoding="utf-8")
