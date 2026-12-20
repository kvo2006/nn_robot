"""Гард плана PLAN-20261220t «HARVESTER-1H» (ADR-0045) — CPU, без сети/GPU.

Проверяет: план/промпт/ADR/пре-рег/зонд существуют и связаны; в плане нет запрещённых производных
абсолютных порогов (ADR-0042) и терминала «план исчерпан»; границы сплита совпадают с кодом;
план находится из STATE/NEXT/research README; в плане есть git-дисциплина и волны H0–H5.
"""
from __future__ import annotations

import pathlib
import re

from nn_robot.data.hg_hourly import VAL_END

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "research" / "PLAN-20261220t-hourly-harvester.md"
PROMPT = ROOT / "docs" / "research" / "PROMPT-20261220t-short.md"
ADR = ROOT / "docs" / "decisions" / "ADR-0045-horizon-exit-harness-judge-v2.md"
PROBE = ROOT / "reports" / "hh-p0-20261220.md"
VERIFY_SCRIPT = ROOT / "scripts" / "diag" / "hh_p0_verify.py"
TRIALS = ROOT / "docs" / "experiments" / "TRIALS.md"

FORBIDDEN_ACTIVE_GATES = (
    re.compile(r"IC\s*(?:≥|>=|>)\s*IC_bar"),
    re.compile(r"IC_bar\s*="),
    re.compile(r"IC_req\s*="),
    re.compile(r"≥\s*0\.4145"),
)


def test_plan_declares_waves_and_single_threshold() -> None:
    assert PLAN.exists(), f"план не найден: {PLAN}"
    text = PLAN.read_text(encoding="utf-8")
    for marker in ("H0", "H1", "H2", "H3", "H4", "H5", "T-20261217-54", "ADR-0045", "ADR-0042",
                   "ADR-0044", "PLAN-20261219s"):
        assert marker in text, f"в плане нет маркера {marker}"
    assert "единственный числовой порог" in text.lower()
    assert "gpu" in text.lower()


def test_plan_has_no_derived_absolute_gates_or_terminal() -> None:
    text = PLAN.read_text(encoding="utf-8")
    for rx in FORBIDDEN_ACTIVE_GATES:
        assert not rx.search(text), f"запрещённый производный порог в плане: {rx.pattern}"
    flat = " ".join(text.lower().split())
    assert "терминал «план исчерпан» не применяется" in flat


def test_plan_split_boundaries_match_code() -> None:
    text = PLAN.read_text(encoding="utf-8")
    assert VAL_END.isoformat() in text, f"VAL_END {VAL_END} не упомянут в плане"
    assert "2023-09-12" in text
    assert "2025-04-24" in text


def test_plan_has_git_discipline() -> None:
    text = PLAN.read_text(encoding="utf-8")
    low = text.lower()
    assert "commit + push" in low
    assert "wip/lp-net" in low
    for tag in ("hh-H<k>-done",):
        assert tag in text


def test_adr_prompt_trials_probe_exist_and_link() -> None:
    assert ADR.exists(), f"ADR не найден: {ADR}"
    adr_text = ADR.read_text(encoding="utf-8")
    assert "T-20261217-54" in adr_text
    assert "PLAN-20261220t-hourly-harvester.md" in adr_text
    assert PROMPT.exists(), f"промпт не найден: {PROMPT}"
    prompt_text = PROMPT.read_text(encoding="utf-8")
    assert "docs/research/PLAN-20261220t-hourly-harvester.md" in prompt_text
    assert "ADR-0045-horizon-exit-harness-judge-v2.md" in prompt_text
    assert PROBE.exists(), f"отчёт зонда не найден: {PROBE}"
    probe_text = PROBE.read_text(encoding="utf-8")
    for marker in ("+1.778", "+8.917", "+37.3", "17 260", "hh_p0_judge_oracle.py"):
        assert marker in probe_text, f"в отчёте зонда нет маркера {marker}"
    trials_text = TRIALS.read_text(encoding="utf-8")
    for t in ("T-20261220-67", "T-20261220-68", "T-20261220-69", "T-20261220-70", "T-20261220-71",
              "T-20261220-72"):
        assert t in trials_text, f"в TRIALS нет пре-рега {t}"


def test_plan_has_bridge_and_contribution_rule_and_cut_list() -> None:
    text = PLAN.read_text(encoding="utf-8")
    low = text.lower()
    assert "мост к цели" in low, "в плане нет раздела «Мост к цели»"
    for marker in ("комиссии", "p5", "37.5 бп", "правило вклада", "вырезано"):
        assert marker.lower() in low, f"в плане нет маркера моста: {marker}"
    # вырезанные блоки не должны быть «финансируемыми» ступенями (проверяем только §3 «Волны»)
    waves = text[text.index("## 3. Волны"):text.index("## 4.")].lower()
    for gone in ("n2 per-name", "n3 cross-sectional transformer:", "n4 mixture-of-experts по режиму",
                 "b2 catboost/ridge", "n2 tcn"):
        assert gone not in waves, f"вырезанный блок остался в волнах плана: {gone}"
    assert "≤10 GPU-ч" in text and "≤7" in text
    # план выведен из тождества цели (§0.2): факторы nw/cost/EV/хвост и правило закрытия
    for marker in ("nw × (ev_gross − cost)", "рабочая точка", "правило закрытия", "65–75 бп",
                   "оборот исчерпан"):
        assert marker in low, f"в плане нет маркера тождества цели: {marker}"


def test_adr_accepted_after_verification_and_report_has_v_section() -> None:
    adr_text = ADR.read_text(encoding="utf-8")
    assert "принято" in adr_text.lower(), "ADR-0045 должен фиксировать решение владельца"
    assert "верификация 2026-12-20" in adr_text.lower()
    for marker in ("gap-fill", "wall_cap", "exit/entry", "PIT-фильтр ликвидности"):
        assert marker.lower() in adr_text.lower(), f"ADR-0045 не фиксирует требование {marker}"
    probe_text = PROBE.read_text(encoding="utf-8")
    assert "V. Верификация зонда" in probe_text
    for marker in ("gap-fill", "+10.936", "+18.393", "−16.1", "hh_p0_verify.py"):
        assert marker in probe_text, f"в отчёте нет маркера верификации {marker}"
    assert VERIFY_SCRIPT.exists(), f"скрипт верификации не найден: {VERIFY_SCRIPT}"
    trials_text = TRIALS.read_text(encoding="utf-8")
    assert "Верификация V" in trials_text


def test_plan_discoverable_from_state_next_readme() -> None:
    for rel in ("docs/STATE.md", "docs/NEXT.md", "docs/research/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "PLAN-20261220t-hourly-harvester.md" in text, f"план не указан в {rel}"
    state = (ROOT / "docs" / "STATE.md").read_text(encoding="utf-8")
    assert "ADR-0045-horizon-exit-harness-judge-v2.md" in state
    assert "PROMPT-20261220t-short.md" in state
