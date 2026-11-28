"""Contract tests for the user-mandated chronological 70/15/15 split."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "validation.yaml"


def load_split() -> dict:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "validation.yaml must contain a mapping"
    split = data.get("split")
    assert isinstance(split, dict), "validation.yaml must contain split:"
    return split


def test_fractions_sum_to_one() -> None:
    split = load_split()
    total = (
        float(split["train_fraction"])
        + float(split["validation_fraction"])
        + float(split["test_fraction"])
    )
    assert abs(total - 1.0) <= 1e-9


def test_validation_and_test_are_at_most_15_percent() -> None:
    split = load_split()
    assert float(split["train_fraction"]) >= 0.70
    assert float(split["validation_fraction"]) <= 0.15
    assert float(split["test_fraction"]) <= 0.15
    assert float(split["max_validation_fraction"]) <= 0.15
    assert float(split["max_test_fraction"]) <= 0.15


def test_split_is_chronological_with_tail_test() -> None:
    split = load_split()
    assert split["scheme"] == "chronological"
    assert split["test_position"] == "tail"
    assert split["test_integrity"]["forbid_test_tuning"] is True
    assert split["test_integrity"]["burn_test_after_failure"] is True
    assert split["test_integrity"]["allow_test_fraction_increase"] is False


def test_test_is_used_once_and_artifact_is_frozen() -> None:
    split = load_split()
    final = split["final_model"]
    assert int(final["test_evaluations_max"]) == 1
    assert final["freeze_after_pass"] is True
    # Final artifact is trained on the 85% before test; test stays untouched.
    assert final["fit_on"] == "train_plus_validation"
    assert final["early_stopping_on"] == "train_cv"
    assert split["acceptance"]["min_test_trades"] >= 100
    # 100 trades at p=0.70 give 95% Wilson LB ~0.604; 0.65 requires ~350.
    assert split["acceptance"]["min_wilson_lb"] == 0.60
    # 9% per quarter at 30 trades and 0.4% risk requires 0.75R expectancy.
    assert split["acceptance"]["min_expectancy_r"] == 0.75
    assert split["acceptance"]["min_quarter_return_pct"] == 9.0


def test_configs_have_no_absolute_windows_paths() -> None:
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert "D:\\" not in text, f"absolute path in {path.name}"
        assert "C:\\" not in text, f"absolute path in {path.name}"
