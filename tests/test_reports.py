"""Tests for ``nn_robot.backtest.reports`` (backtest-engine.md §8).

The builders are pure functions; the CLI writes files. Calls use a fake
engine result (duck-typed) built from the golden fixture.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from nn_robot.backtest import reports as rp
from nn_robot.backtest.metrics import compute_metrics, segment_metrics
from nn_robot.backtest.stress import cost_sensitivity

START = datetime(2026, 1, 5, tzinfo=timezone.utc)


@dataclass
class Tr:
    t0: datetime = field(default_factory=lambda: START)
    t1: datetime = field(default_factory=lambda: START)
    y: int = 0
    r_multiple: float = 0.0
    sl_distance_rub: float = 825.25
    contracts: int = 1
    total_cash_round_rub: float = 73.64
    net_R: float = 0.0
    net_rub: float = 0.0
    segment: str | None = None


def fake_trades(n: int = 30) -> list[Tr]:
    """One trade per candidate day; a couple of them become losers."""
    out = []
    for i in range(n):
        t0 = START + timedelta(days=i)
        t1 = t0 + timedelta(hours=1)
        win = i % 3 != 0
        out.append(
            Tr(
                t0=t0,
                t1=t1,
                y=1 if win else 0,
                r_multiple=1.2 if win else -1.0,
                net_R=1.2 if win else -1.0,
                net_rub=100.0 if win else -80.0,
            )
        )
    return out


def fake_result() -> SimpleNamespace:
    trades = fake_trades()
    cands = [t.t0 for t in trades]
    overall, by_seg, purged = segment_metrics(trades, cands)
    skips = [
        (cands[0], "SiZ6", "contracts_zero"),
        (cands[1], "SRZ6", "rule_ok_false"),
        (cands[1], "SRZ6", "rule_ok_false"),  # duplicates are counted
    ]
    return SimpleNamespace(
        trades=trades,
        skips=skips,
        config={"backtest": {"equity_rub": 250_000, "baselines": ["always_long"]}},
        n_candidates=len(cands),
        sha={"labels": "abc123", "counts": 2_575_146},
        _overall=overall,
        _by_seg=by_seg,
        _stress=cost_sensitivity(trades),
    )


def build() -> tuple[dict, SimpleNamespace]:
    res = fake_result()
    report = rp.build_report_json(
        res,
        "always_long",
        res._overall,
        res._by_seg,
        res._stress,
        config_sha="cfgsha9f",
        git_sha="1234abc",
        seed=7,
        labels_sha="labsha_abc",
        module_versions={"nn_robot.backtest": "0.2.0",
                         "nn_robot.backtest.engine": "e" * 64},
    )
    return report, res


def test_json_schema_all_keys() -> None:
    """Machine report has the mandatory sections and every segment/sha field."""
    report, res = build()
    assert set(report) == {"run", "config", "counts", "trades",
                           "metrics_overall", "metrics_by_segment",
                           "stress", "sha", "versions"}
    assert report["run"]["baseline"] == "always_long"
    assert report["run"]["seed"] == 7
    assert set(report["counts"]) == {"n_candidates", "n_trades",
                                     "n_skips_by_reason", "purged"}
    # counts: candidates >= trades; skips grouped by reason; purged from .segment.
    assert report["counts"]["n_candidates"] == res.n_candidates
    assert report["counts"]["n_trades"] == len(res.trades)
    assert report["counts"]["n_skips_by_reason"] == {
        "contracts_zero": 1, "rule_ok_false": 2
    }
    assert set(report["metrics_by_segment"]) == {"train", "val", "test"}
    # compact trade-book mirrors the executed trades (one row each).
    assert len(report["trades"]) == len(res.trades)
    assert set(report["trades"][0]) >= {
        "secid", "cluster", "t0", "side", "contracts", "net_R", "net_rub",
    }
    assert report["sha"]["config_sha"] == "cfgsha9f"
    assert report["sha"]["git_sha"] == "1234abc"
    assert report["sha"]["labels"] == "labsha_abc"
    assert report["versions"]["nn_robot.backtest"] == "0.2.0"
    # Fully JSON-serialisable (round-trips without a schema warning).
    assert json.loads(json.dumps(report)) == report


def test_metrics_are_not_units_scrambled() -> None:
    """Overall metrics dict is passed through untouched (same values)."""
    report, res = build()
    mo = report["metrics_overall"]
    assert mo["n_trades"] == res._overall["n_trades"]
    assert abs(mo["hit_rate"] - res._overall["hit_rate"]) < 1e-15


def test_validation_asserts() -> None:
    res = fake_result()
    with pytest.raises(AssertionError):
        rp.build_report_json(res, "", res._overall, res._by_seg,
                             res._stress, config_sha="x", git_sha="y")
    with pytest.raises(AssertionError):
        rp.build_report_json(res, "bl", {}, res._by_seg, res._stress,
                             config_sha="x", git_sha="y")
    with pytest.raises(AssertionError):
        rp.build_report_json(res, "bl", res._overall, res._by_seg, res._stress,
                             config_sha="", git_sha="y")
    bad = SimpleNamespace(
        trades=res.trades,
        skips=res.skips,
        config=res.config,
        n_candidates=1,   # < n_trades -> assert
        sha=res.sha,
    )
    with pytest.raises(AssertionError):
        rp.build_report_json(bad, "bl", res._overall, res._by_seg,
                             res._stress, config_sha="x", git_sha="y")


def test_markdown_contains_segments_skips_and_stress() -> None:
    """Human digest renders every segment, skip reason and stress row."""
    report, _ = build()
    md = rp.render_markdown(report)
    assert md.startswith("# Backtest report: always_long")
    for seg in ("train", "val", "test"):
        assert f"| {seg} |" in md
    for reason, count in report["counts"]["n_skips_by_reason"].items():
        assert reason in md
        assert f"| {reason} | {count} |" in md
    for m in ("1.0", "1.5", "2.0"):
        assert f"| {m} |" in md
    assert "n_candidates" in md
    assert "sha" in md.lower()


def test_markdown_empty_segments_and_skips() -> None:
    """Empty segments render as 0 and no-skips as an explicit note."""
    res = fake_result()
    by_seg = {"train": res._by_seg["train"], "val": res._by_seg["val"],
              "test": res._by_seg["test"]}
    res2 = SimpleNamespace(
        trades=[],
        skips=[],
        config=res.config,
        n_candidates=res.n_candidates,
        sha=res.sha,
    )
    report = rp.build_report_json(
        res2, "empty", compute_metrics([]), {k: compute_metrics([]) for k in by_seg},
        {1.0: {"pf_net": float("inf"), "gross_profit": 0.0, "gross_loss": 0.0,
                "n_negative": 0}},
        config_sha="c", git_sha="g",
    )
    md = rp.render_markdown(report)
    assert "_(no skips)_" in md
    for seg in ("train", "val", "test"):
        assert f"| {seg} | 0 |" in md


def test_timestamps_serialize_as_iso() -> None:
    """Trade-book timestamps must be ISO strings, not pd.Timestamp reprs."""
    import pandas as pd

    res = fake_result()
    res.trades[0] = Tr(
        t0=pd.Timestamp("2026-01-05 15:55:00+00:00"),
        t1=pd.Timestamp("2026-01-05 17:00:00+00:00"),
    )
    report = rp.build_report_json(
        res, "p", res._overall, res._by_seg, res._stress,
        config_sha="c", git_sha="g",
    )
    row = report["trades"][0]
    assert row["t0"] == "2026-01-05T15:55:00+00:00"
    assert row["t1"] == "2026-01-05T17:00:00+00:00"
    # And the whole report still round-trips through JSON.
    assert json.loads(json.dumps(report)) == report


def test_no_secrets_in_report_or_markdown() -> None:
    """Report must not carry token-like secret material (builders are I/O-free)."""
    report, _ = build()
    payload = json.dumps(report) + rp.render_markdown(report)
    for secret_marker in ("tinkoff-public-api-key", "access_token", "Bearer",
                          "ACCOUNT_ACCESS", "password", "api_key="):
        assert secret_marker not in payload
