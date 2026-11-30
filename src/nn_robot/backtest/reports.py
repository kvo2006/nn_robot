"""Backtest reports (phase 2, step 7) -- machine JSON + human markdown.

Spec: docs/architecture/backtest-engine.md section 8. Both builders are pure
functions returning ::class:`dict` / ``str``; files are written by the CLI
(orchestrator), never by this module. No secrets, no absolute paths, no I/O in
the builders themselves.

``build_report_json`` consumes the engine's ``result`` object (duck-typed:
``trades``, ``skips`` (list of ``(t0, secid, reason)``), ``config``,
``n_candidates``, ``sha``) plus the metrics/stress produced by the metrics /
stress layers and the config/git SHA fingerprints.
"""
from __future__ import annotations

import math
from dataclasses import is_dataclass
from typing import Any, Mapping, Sequence


def _dump(value: Any) -> Any:
    """Best-effort JSON-serialisable conversion (dicts, lists, numbers, strs).

    Timestamps/datetimes become ISO-8601 strings (pandas Timestamp is the
    engine's time type); pydantic models and dataclasses are unwrapped.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    # pandas.Timestamp / datetime-like -> ISO string (JSON-safe, sorted).
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return _dump(value.isoformat())
        except Exception:
            pass
    if hasattr(value, "model_dump"):  # pydantic BaseModel
        try:
            return _dump(value.model_dump())
        except Exception:
            pass
    if isinstance(value, Mapping):
        return {str(k): _dump(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dump(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _dump(getattr(value, "__dict__", None))
    if isinstance(value, Sequence):
        return [_dump(v) for v in value]
    return repr(value)


def _count_skips_by_reason(skips: Sequence[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in skips:
        # item is (t0, secid, reason); reasons are the economic skip codes.
        reason = item[2] if isinstance(item, (tuple, list)) and len(item) >= 3 else str(item)
        reason = str(reason)
        out[reason] = out.get(reason, 0) + 1
    return out


_FLOAT_METRICS = (
    "hit_rate",
    "wilson_lb_95",
    "profit_factor_net",
    "expectancy_r",
    "expectancy_r_raw",
    "pf_raw",
    "trades_per_month",
    "max_monthly_dd_pct",
    "sharpe_annual",
    "sortino_annual",
)


def _fmt(value: Any) -> str:
    """Compact human formatting: floats to 4 decimals, inf/None rendered."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        if value == 0.0:
            return "0.0000"
        return f"{value:.4f}"
    return str(value)


def build_report_json(
    result: Any,
    basename: str,
    metrics_overall: Mapping[str, Any],
    metrics_by_segment: Mapping[str, Mapping[str, Any]],
    stress: Mapping[float, Mapping[str, Any]],
    *,
    config_sha: str,
    git_sha: str,
    seed: int | None = None,
    labels_sha: str | None = None,
    module_versions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the machine-readable report dict (backtest-engine.md §8).

    Structure (spec §8): ``{run, config, counts, trades, metrics_overall,
    metrics_by_segment, stress, sha, versions}``. ``trades`` is the compact
    trade-book (one row per executed trade); ``sha.labels`` carries the frozen
    labels manifest hash (when provided); ``seed`` is the RNG seed of the
    random-entry control (``None`` otherwise); ``module_versions`` records
    source-code versions for reproducibility.
    """
    trades = getattr(result, "trades", None)
    skips = getattr(result, "skips", [])
    n_candidates = getattr(result, "n_candidates", None)
    result_sha = getattr(result, "sha", None)

    assert isinstance(basename, str) and len(basename) > 0, "basename required"
    assert trades is not None, "result.trades required"
    assert isinstance(metrics_overall, Mapping) and "n_trades" in metrics_overall, (
        "metrics_overall must be a compute_metrics dict"
    )
    assert isinstance(metrics_by_segment, Mapping), "metrics_by_segment must be a mapping"
    assert isinstance(stress, Mapping), "stress must be a mapping"
    assert isinstance(config_sha, str) and len(config_sha) > 0, "config_sha required"
    assert isinstance(git_sha, str) and len(git_sha) > 0, "git_sha required"

    n_trades = len(list(trades))
    purged = sum(1 for t in trades if getattr(t, "segment", None) is None)
    if n_candidates is not None:
        assert int(n_candidates) >= n_trades, (
            f"n_candidates {int(n_candidates)} < n_trades {n_trades}"
        )

    # Compact trade-book (spec section 8): money/risk-relevant columns only.
    trade_book = [_compact_trade(t) for t in trades]

    report: dict[str, Any] = {
        "run": {
            "baseline": basename,
            "n_trades": n_trades,
            "seed": seed,
        },
        "config": _dump(getattr(result, "config", None)),
        "counts": {
            "n_candidates": None if n_candidates is None else int(n_candidates),
            "n_trades": n_trades,
            "n_skips_by_reason": _count_skips_by_reason(list(skips)),
            "purged": purged,
        },
        "trades": trade_book,
        "metrics_overall": _dump(dict(metrics_overall)),
        "metrics_by_segment": _dump(dict(metrics_by_segment)),
        "stress": {str(m): _dump(v) for m, v in dict(stress).items()},
        "sha": {
            "config_sha": config_sha,
            "git_sha": git_sha,
            "labels": labels_sha if labels_sha is not None else (
                result_sha if result_sha is not None else None
            ),
        },
        "versions": _dump(dict(module_versions or {})),
    }
    return report


# Trade-book columns kept compact (per-trade money/risk facts); the full
# label row (entry/sl/tp/barrier metadata) lives in the frozen labels.
_TRADE_COLUMNS = (
    "secid",
    "cluster",
    "t0",
    "t1",
    "side",
    "y",
    "contracts",
    "entry",
    "sl",
    "tp",
    "fill_price",
    "r_multiple",
    "sl_distance_rub",
    "c_R_cash",
    "net_R",
    "net_rub",
    "segment",
)


def _compact_trade(t: Any) -> dict[str, Any]:
    """One JSON-safe row of the compact trade-book (spec section 8)."""
    row: dict[str, Any] = {}
    for col in _TRADE_COLUMNS:
        try:
            row[col] = _dump(getattr(t, col))
        except AttributeError:
            row[col] = None
    return row


def render_markdown(report: Mapping[str, Any]) -> str:
    """Human-readable Markdown tables for the machine report dict (backtest.md).

    Every metric and every segment (including empty ones) is rendered so the
    digest can never hide a segment or silently drop skip reasons.
    """
    lines: list[str] = []
    run = report.get("run", {})
    lines.append(f"# Backtest report: {run.get('baseline', '?')}")
    lines.append("")

    counts = report.get("counts", {})
    lines.append("## Counts")
    lines.append("")
    lines.append("| key | value |")
    lines.append("|---|---|")
    lines.append(f"| n_candidates | {_fmt(counts.get('n_candidates'))} |")
    lines.append(f"| n_trades | {_fmt(counts.get('n_trades'))} |")
    lines.append(f"| purged (attribution) | {_fmt(counts.get('purged'))} |")
    lines.append("")

    mo = report.get("metrics_overall", {})
    lines.append("## Metrics (overall)")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    for key in (
        "n_trades",
        "hit_rate",
        "wilson_lb_95",
        "gross_profit_net",
        "gross_loss_net",
        "profit_factor_net",
        "expectancy_r",
        "expectancy_r_raw",
        "pf_raw",
        "trades_per_month",
        "max_monthly_dd_pct",
        "sharpe_annual",
        "sortino_annual",
    ):
        if key in mo:
            lines.append(f"| {key} | {_fmt(mo[key])} |")
    lines.append("")

    by_seg = report.get("metrics_by_segment", {})
    if isinstance(by_seg, Mapping):
        lines.append("## Metrics by segment")
        lines.append("")
        lines.append("| segment | n_trades | hit_rate | wilson_lb_95 | PF_net | expectancy_R |")
        lines.append("|---|---|---|---|---|---|")
        for seg in ("train", "val", "test"):
            m = by_seg.get(seg, {})
            lines.append(
                f"| {seg} | {_fmt(m.get('n_trades'))} "
                f"| {_fmt(m.get('hit_rate'))} "
                f"| {_fmt(m.get('wilson_lb_95'))} "
                f"| {_fmt(m.get('profit_factor_net'))} "
                f"| {_fmt(m.get('expectancy_r'))} |"
            )
    lines.append("")

    stress = report.get("stress", {})
    lines.append("## Cost stress (PF_net by cash multiplier)")
    lines.append("")
    lines.append("_PF_net over the engine trade-book (n "
                 f"= {_fmt(counts.get('n_trades'))} "
                 "incl. purged attribution); ``metrics_overall`` excludes purged._")
    lines.append("")
    lines.append("| multiplier | PF_net | gross_profit | gross_loss | n_negative |")
    lines.append("|---|---|---|---|---|")
    for m, v in dict(stress).items():
        lines.append(
            f"| {m} | {_fmt(v.get('pf_net'))} | {_fmt(v.get('gross_profit'))} "
            f"| {_fmt(v.get('gross_loss'))} | {_fmt(v.get('n_negative'))} |"
        )
    lines.append("")

    skips = counts.get("n_skips_by_reason", {})
    lines.append("## Skip reasons")
    lines.append("")
    if isinstance(skips, Mapping) and skips:
        lines.append("| reason | count |")
        lines.append("|---|---|")
        for reason in sorted(dict(skips)):
            lines.append(f"| {reason} | {_fmt(dict(skips)[reason])} |")
    else:
        lines.append("_(no skips)_")
    lines.append("")

    trades_book = report.get("trades")
    if isinstance(trades_book, list):
        lines.append("## Trade book (compact)")
        lines.append("")
        lines.append(f"_{len(trades_book)} trades in machine report_")
        if trades_book:
            first = trades_book[0]
            if isinstance(first, Mapping):
                lines.append(f"columns: {', '.join(str(k) for k in first)}")
        lines.append("")

    sha = report.get("sha", {})
    lines.append("## SHA")
    lines.append("")
    lines.append(f"- config: `{sha.get('config_sha', 'n/a')}`")
    lines.append(f"- git   : `{sha.get('git_sha', 'n/a')}`")
    lines.append(f"- labels: `{sha.get('labels', 'n/a')}`")
    if run.get("seed") is not None:
        lines.append(f"- seed  : `{run.get('seed')}`")
    versions = report.get("versions")
    if isinstance(versions, Mapping) and versions:
        lines.append("")
        lines.append("- versions:")
        for name in sorted(versions):
            lines.append(f"  - `{name}`: `{versions[name]}`")
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "build_report_json",
    "render_markdown",
]
