"""Гард плана PLAN-20261221u «BIGMOVE-1H» (ADR-0047) — CPU, без сети/GPU.

Проверяет: план/промпт/ADR/пре-рег/зонд существуют и связаны; в плане нет запрещённых производных
абсолютных порогов (ADR-0042) и терминала «план исчерпан»; границы сплита совпадают с кодом;
план находится из STATE/NEXT/research README; в плане есть git-дисциплина и волны B0–B6;
метрика моста `nw_free` и геометрия H24/TP4 объявлены; в зонде есть числа-опоры.
"""
from __future__ import annotations

import pathlib
import re

from nn_robot.data.hg_hourly import VAL_END

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "research" / "PLAN-20261221u-bigmove-1h.md"
PROMPT = ROOT / "docs" / "research" / "PROMPT-20261221u-short.md"
ADR = ROOT / "docs" / "decisions" / "ADR-0047-bigmove-geometry-sequence-ensemble.md"
ADR_FLOOR = ROOT / "docs" / "decisions" / "ADR-0048-hard-monthly-floor.md"
PROBE_MD = ROOT / "reports" / "bm-p0-20261221.md"
PROBE_JSON = ROOT / "reports" / "bm-p0-20261221.json"
PROBE_SCRIPT = ROOT / "scripts" / "diag" / "bm_p0_probe_20261221.py"
PROBE_P1_MD = ROOT / "reports" / "bm-p1-20261221.md"
PROBE_P1_JSON = ROOT / "reports" / "bm-p1-20261221.json"
PROBE_P1_SCRIPT = ROOT / "scripts" / "diag" / "bm_p1_verify_20261221.py"
PROBE_P2_MD = ROOT / "reports" / "bm-p2-20261221.md"
PROBE_P2_JSON = ROOT / "reports" / "bm-p2-20261221.json"
PROBE_P2_SCRIPT = ROOT / "scripts" / "diag" / "bm_p2_audit_20261221.py"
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
    for marker in ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "T-20261217-54", "ADR-0047",
                   "ADR-0048", "ADR-0045", "ADR-0042", "ADR-0044", "PLAN-20261220t",
                   "жёсткий месячный пол", "judge v3", "очередь рычагов", "GPU-волны", "M0", "M4"):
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
    assert "bm-B<k>-done" in text
    assert "прогресс по волнам сохраняется в git" in low


def test_plan_has_bridge_and_contribution_rule() -> None:
    text = PLAN.read_text(encoding="utf-8")
    low = text.lower()
    assert "мост к цели" in low
    for marker in ("nw_free", "правило вклада", "вырезано", "рабочая точка", "правило закрытия",
                   "h24/c48/sl2/tp4", "nw_free × (ev_gross − 14.5"):
        assert marker in low, f"в плане нет маркера моста: {marker}"
    for marker in ("комиссии", "p5"):
        assert marker in low


def test_adr_prompt_trials_probe_exist_and_link() -> None:
    assert ADR.exists(), f"ADR не найден: {ADR}"
    adr = ADR.read_text(encoding="utf-8")
    assert "T-20261217-54" in adr
    assert "PLAN-20261221u-bigmove-1h.md" in adr
    assert "nw_free" in adr
    assert PROMPT.exists(), f"промпт не найден: {PROMPT}"
    prompt = PROMPT.read_text(encoding="utf-8")
    assert "docs/research/PLAN-20261221u-bigmove-1h.md" in prompt
    assert "ADR-0047-bigmove-geometry-sequence-ensemble.md" in prompt
    assert PROBE_MD.exists() and PROBE_JSON.exists(), "отчёт/данные зонда BM-P0 не найдены"
    assert PROBE_SCRIPT.exists(), "скрипт зонда BM-P0 не найден"
    probe = PROBE_MD.read_text(encoding="utf-8")
    for marker in ("41.4", "17.4", "178.4", "nw_free", "0.1281",
                   "bm_p0_probe_20261221.py"):
        assert marker in probe, f"в отчёте зонда нет маркера {marker}"
    assert ADR_FLOOR.exists(), f"ADR-0048 не найден: {ADR_FLOOR}"
    floor = ADR_FLOOR.read_text(encoding="utf-8")
    assert "T-20261217-54" in floor and "принято" in floor.lower()
    assert "PLAN-20261221u-bigmove-1h.md" in floor
    assert PROBE_P1_MD.exists() and PROBE_P1_JSON.exists(), "отчёт/данные BM-P1 не найдены"
    assert PROBE_P1_SCRIPT.exists(), "скрипт BM-P1 не найден"
    p1 = PROBE_P1_MD.read_text(encoding="utf-8")
    for marker in ("29.0", "0.981", "2.01", "-2.5", "0.0005", "bm_p1_verify_20261221.py"):
        assert marker in p1, f"в отчёте BM-P1 нет маркера {marker}"
    assert PROBE_P2_MD.exists() and PROBE_P2_JSON.exists(), "отчёт/данные BM-P2 не найдены"
    assert PROBE_P2_SCRIPT.exists(), "скрипт BM-P2 не найден"
    p2 = PROBE_P2_MD.read_text(encoding="utf-8")
    for marker in ("1.08", "1.48", "1.17", "3.68", "57.6", "-16.2", "bm_p2_audit_20261221.py"):
        assert marker in p2, f"в отчёте BM-P2 нет маркера {marker}"
    trials = TRIALS.read_text(encoding="utf-8")
    for t in ("T-20261221-73", "T-20261221-74", "T-20261221-75", "T-20261221-76",
              "T-20261221-77", "T-20261221-78", "T-20261221-79", "T-20261221-80",
              "T-20261221-81", "AMEND-1", "AMEND-2", "AMEND-3"):
        assert t in trials, f"в TRIALS нет пре-рега/поправки {t}"


def test_plan_discoverable_from_state_next_readme() -> None:
    for rel in ("docs/STATE.md", "docs/NEXT.md", "docs/research/README.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "PLAN-20261221u-bigmove-1h.md" in text, f"план не указан в {rel}"
    state = (ROOT / "docs" / "STATE.md").read_text(encoding="utf-8")
    assert "ADR-0047-bigmove-geometry-sequence-ensemble.md" in state
    assert "PROMPT-20261221u-short.md" in state
