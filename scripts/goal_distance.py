"""Goal-distance dossier (PLAN-20261205-target-recovery W0.1).

Pure functions only (no IO in the math). The CLI reads a touch-grid economy
map (``reports/touch-grid-*econ.json``) and renders the "distance to target"
dossier with byte-determinism (two runs with the same ``--run-id`` produce
identical ``.json``/``.md``).

Economics (PLAN 0.1, source of truth):

    EV_R = p * (1 + b_net) - 1          per-trade expected R
    quarterly_pct = 0.4% * 3N * EV_R    (N = trades / month)
    p* = (1 + 7.5 / N) / (1 + b_net)    required precision for >= 9% / quarter
    required_lift = p* / base_cost_ok
    dd_sigma_pct = 1.03 * 0.4% * sqrt(N)   analytic monthly risk (iid)

Acceptance (PROMPT W0.1): frozen cell (1.0, 1.65, 30) -> required lift 1.851;
min over the 278 gate_ok cells -> 1.782 (cap 10) / 1.388 (no cap);
max observed returns_quarter_pct = -0.126 (0 cells positive); pytest green.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

RISK_PER_TRADE = 0.004          # 0.4% of equity per trade (RULES 8.2)
QUARTER_TARGET_PCT = 9.0        # target: >= 9% / quarter (PLAN, unchanged)
DD_SD_MULT = 1.03              # sd = 1.03 * 0.4% * sqrt(N) (PLAN 0.1)

# acceptance anchor (rounded to 3 dp as documented)
FROZEN_KSL, FROZEN_KTP, FROZEN_H = 1.0, 1.65, 30
ACCEPT_FROZEN_LIFT = 1.851
ACCEPT_MIN_CAP10 = 1.782
ACCEPT_MIN_NOCAP = 1.388
ACCEPT_MAX_QUARTER = -0.126
ACCEPT_N_GATE_OK = 278
_TOL = 1e-3

# ---------------------------------------------------------------------------
# Pure math (no IO)
# ---------------------------------------------------------------------------


def required_precision(base: float, b_net: float, trades_per_month: float) -> float:
    """Required hit rate ``p* = (1 + 7.5/N) / (1 + b_net)`` (PLAN 0.1).

    ``base`` is the observed base (kept for the documented signature); ``p*``
    is independent of it. ``trades_per_month`` N >= 1.
    """
    N = float(trades_per_month)
    if not math.isfinite(N) or N < 1.0:
        raise ValueError(f"trades_per_month must be >= 1, got {trades_per_month!r}")
    return (1.0 + 7.5 / N) / (1.0 + float(b_net))


def required_lift(p_star: float, base: float) -> float | None:
    """Required lift ``p* / base_cost_ok`` (None when base is not > 0)."""
    b = float(base)
    if not math.isfinite(b) or b <= 0.0:
        return None
    return float(p_star) / b


def quarterly_return_pct(trades_per_month: float, ev: float) -> float:
    """Projected quarter return in %: ``100 * 0.4% * 3N * EV``."""
    return 100.0 * RISK_PER_TRADE * 3.0 * float(trades_per_month) * float(ev)


def dd_sigma_pct(trades_per_month: float) -> float:
    """Analytic monthly vol of returns in %: ``1.03 * 0.4% * sqrt(N)`` (iid)."""
    N = float(trades_per_month)
    if not math.isfinite(N) or N < 1.0:
        raise ValueError(f"trades_per_month must be >= 1, got {trades_per_month!r}")
    return DD_SD_MULT * RISK_PER_TRADE * math.sqrt(N)


def ev_measured_p(base_cost_ok: float, b_net: float) -> float:
    """Expected R at the observed base: ``base * (1 + b_net) - 1``."""
    return float(base_cost_ok) * (1.0 + float(b_net)) - 1.0


def _required_lift_safe(p_star: float, base: float) -> float:
    rl = required_lift(p_star, base)
    if rl is None:
        raise ValueError(f"required_lift undefined for base_cost_ok={base!r}")
    return rl


def cell_distance(cell: dict[str, Any], trades_cap: float) -> dict[str, Any]:
    """Distance-to-target for one grid cell.

    ``N_cap = min(trades_cap, throughput)`` (current protocol cap);
    ``N_nocap = throughput`` (S2: cap removed). Pure.
    """
    thr = float(cell["throughput"])
    base = float(cell["base_cost_ok"])
    b_net = float(cell["b_net"])
    n_cap = min(float(trades_cap), thr)
    p_cap = required_precision(base, b_net, n_cap)
    p_nocap = required_precision(base, b_net, max(1.0, thr))
    ev_msrd = ev_measured_p(base, b_net)
    return {
        "k_sl": cell["k_sl"], "k_tp": cell["k_tp"], "h": cell["h"],
        "ratio": cell.get("ratio"),
        "n_cost_ok": cell.get("n_cost_ok"),
        "base_cost_ok": base,
        "b_net": b_net,
        "throughput": thr,
        "hold": cell.get("hold"),
        "ev_at_measured_p": cell.get(
            "ev_at_measured_p", ev_msrd) if "ev_at_measured_p" in cell
            else ev_msrd,
        "ev_measured_p_recomputed": ev_msrd,
        "returns_quarter_pct": (
            float(cell["returns_quarter_pct"])
            if cell.get("returns_quarter_pct") is not None else
            quarterly_return_pct(thr, ev_msrd)),
        "p_star_cap": p_cap,
        "p_star_nocap": p_nocap,
        "required_lift_cap": _required_lift_safe(p_cap, base),
        "required_lift_nocap": _required_lift_safe(p_nocap, base),
        "required_lift_to_070_raw": (
            (0.70 / base) if base > 0.0 else None),
        "dd_sigma_pct_cap": dd_sigma_pct(n_cap),
        "dd_sigma_pct_nocap": dd_sigma_pct(max(1.0, thr)),
        "gate_ok": cell.get("gate_ok"),
    }


def build_dossier(
    cells: list[dict[str, Any]],
    control_cell: dict[str, Any],
    trades_cap: float = 10.0,
) -> dict[str, Any]:
    """Aggregate the dossier over all cells (deterministic, pure).

    ``control_cell`` is the frozen-geometry cell (1.0/1.65/30) used as the
    cross-check anchor (PLAN 0.1: 1.851). ``cells`` may include the control
    cell; only ``gate_ok`` rows enter the min/max.
    """
    gate_ok = [c for c in cells if bool(c.get("gate_ok"))]
    rows = sorted(
        (cell_distance(c, trades_cap) for c in gate_ok),
        key=lambda r: (r["k_sl"], r["k_tp"], r["h"]),
    )
    min_cap = min(rows, key=lambda r: r["required_lift_cap"])
    min_nocap = min(rows, key=lambda r: r["required_lift_nocap"])
    max_quarter = max(rows, key=lambda r: r["returns_quarter_pct"])
    ctrl = cell_distance(control_cell, trades_cap)
    return {
        "trades_cap_per_month": float(trades_cap),
        "n_cells_total": int(len(cells)),
        "n_gate_ok": int(len(gate_ok)),
        "control_cell": ctrl,
        "min_over_gate_ok": {
            "cap": min_cap["required_lift_cap"],
            "cap_cell": {"k_sl": min_cap["k_sl"], "k_tp": min_cap["k_tp"],
                         "h": min_cap["h"]},
            "no_cap": min_nocap["required_lift_nocap"],
            "no_cap_cell": {"k_sl": min_nocap["k_sl"], "k_tp": min_nocap["k_tp"],
                            "h": min_nocap["h"]},
        },
        "max_observed_quarter_pct": max_quarter["returns_quarter_pct"],
        "max_quarter_cell": {"k_sl": max_quarter["k_sl"], "k_tp": max_quarter["k_tp"],
                             "h": max_quarter["h"]},
        "cells": rows,
    }


def _round_cell(cell: dict[str, Any]) -> dict[str, Any]:
    """Round floats for the markdown table (never used in the json)."""
    out: dict[str, Any] = {}
    for k, v in cell.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
        else:
            out[k] = v
    return out


def render_markdown(d: dict[str, Any]) -> str:
    c = d["control_cell"]
    m = d["min_over_gate_ok"]
    lines = [
        "# Goal distance — dossier (W0.1)",
        "",
        f"- n cells: {d['n_cells_total']} · gate_ok: {d['n_gate_ok']} ·",
        f"  trades cap: {d['trades_cap_per_month']}/month",
        "",
        "## Control cell (frozen 1.0/1.65/30)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| base_cost_ok | {c['base_cost_ok']:.6f} |",
        f"| b_net | {c['b_net']:.6f} |",
        f"| throughput (trades/month) | {c['throughput']:.6f} |",
        f"| EV @ measured base (R) | {c['ev_measured_p_recomputed']:.6f} |",
        f"| returns_quarter_pct (observed) | {c['returns_quarter_pct']:.6f} |",
        f"| p* (cap) | {c['p_star_cap']:.6f} |",
        f"| **required lift (cap)** | **{c['required_lift_cap']:.6f}** |",
        f"| required lift (no cap) | {c['required_lift_nocap']:.6f} |",
        f"| raw 0.70/base | {c['required_lift_to_070_raw']:.6f} |",
        f"| dd_sigma_pct (cap) | {c['dd_sigma_pct_cap']:.4f} |",
        "",
        "## Minimum over gate_ok cells",
        "",
        "| scenario | required lift | cell |",
        "|---|---|---|",
        f"| cap ≤ 10/month | **{m['cap']:.3f}** | "
        f"{m['cap_cell']['k_sl']}/{m['cap_cell']['k_tp']}/H{m['cap_cell']['h']} |",
        f"| no cap (N=throughput) | **{m['no_cap']:.3f}** | "
        f"{m['no_cap_cell']['k_sl']}/{m['no_cap_cell']['k_tp']}/H{m['no_cap_cell']['h']} |",
        "",
        f"Max observed quarter over gate_ok: "
        f"**{d['max_observed_quarter_pct']:.4f} %** "
        f"(cell {d['max_quarter_cell']['k_sl']}/{d['max_quarter_cell']['k_tp']}/"
        f"H{d['max_quarter_cell']['h']})",
        "",
        "## Per-cell distance (gate_ok)",
        "",
        "| k_sl | k_tp | H | base | b_net | thr/mo | p* (cap) | lift (cap) | "
        "lift (no-cap) | quarter% (observed) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in d["cells"]:
        rc = _round_cell(r)
        lines.append(
            f"| {rc['k_sl']} | {rc['k_tp']} | {rc['h']} | "
            f"{rc['base_cost_ok']} | {rc['b_net']} | {rc['throughput']} | "
            f"{rc['p_star_cap']} | {rc['required_lift_cap']} | "
            f"{rc['required_lift_nocap']} | {rc['returns_quarter_pct']} |")
    # acceptance footer (recorded, not a hard gate in the function itself)
    a_frozen = abs(d["control_cell"]["required_lift_cap"] - ACCEPT_FROZEN_LIFT) < _TOL
    a_cap = abs(d["min_over_gate_ok"]["cap"] - ACCEPT_MIN_CAP10) < _TOL
    a_nocap = abs(d["min_over_gate_ok"]["no_cap"] - ACCEPT_MIN_NOCAP) < _TOL
    a_quarter = d["max_observed_quarter_pct"] < 0.0 and \
        abs(d["max_observed_quarter_pct"] - ACCEPT_MAX_QUARTER) < 0.01
    a_ngate = d["n_gate_ok"] == ACCEPT_N_GATE_OK
    lines += [
        "",
        "## Acceptance check",
        "",
        f"- control 1.851: {'OK' if a_frozen else 'FAIL'} "
        f"({d['control_cell']['required_lift_cap']:.4f})",
        f"- min cap 1.782: {'OK' if a_cap else 'FAIL'} "
        f"({d['min_over_gate_ok']['cap']:.4f})",
        f"- min no-cap 1.388: {'OK' if a_nocap else 'FAIL'} "
        f"({d['min_over_gate_ok']['no_cap']:.4f})",
        f"- n gate_ok 278: {'OK' if a_ngate else 'FAIL'} ({d['n_gate_ok']})",
        f"- max quarter < 0 (-0.126): {'OK' if a_quarter else 'FAIL'} "
        f"({d['max_observed_quarter_pct']:.4f})",
        "",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--econ-json", required=True, type=Path,
                   help="touch-grid economy map JSON "
                        "(reports/touch-grid-*econ.json)")
    p.add_argument("--trades-cap", default=10.0, type=float,
                   help="frequency cap (trades/month) for the 'cap' scenario")
    p.add_argument("--run-id", required=True,
                   help="run id used in output file names (deterministic)")
    p.add_argument("--out-dir", default="reports", type=Path)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.econ_json.is_file():
        raise SystemExit(f"econ json not found: {args.econ_json}")
    raw = json.loads(args.econ_json.read_text(encoding="utf-8"))
    cells = raw.get("cells")
    control_raw = raw.get("control_cell_train_val")
    if not isinstance(cells, list) or not isinstance(control_raw, dict):
        raise SystemExit(
            f"{args.econ_json}: need 'cells' (list) and "
            f"'control_cell_train_val' (dict)")
    # the map nests the frozen-geometry cell under ``rows``
    if isinstance(control_raw.get("rows"), list) and control_raw["rows"]:
        control = control_raw["rows"][0]
    else:
        control = control_raw
    if not isinstance(control, dict) or "base_cost_ok" not in control:
        raise SystemExit(f"{args.econ_json}: cannot locate the control cell")

    d = build_dossier(cells, control, trades_cap=args.trades_cap)

    # deterministic serialization (no timestamps/randomness)
    json_text = json.dumps(d, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    sha = hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    json_path = args.out_dir / f"goal-distance-{args.run_id}.json"
    md_path = args.out_dir / f"goal-distance-{args.run_id}.md"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(
        render_markdown(d) + f"\nEOF sha256 {sha}\n", encoding="utf-8")

    print(json.dumps({
        "run_id": args.run_id,
        "n_gate_ok": d["n_gate_ok"],
        "control_lift_cap": d["control_cell"]["required_lift_cap"],
        "min_cap10": d["min_over_gate_ok"]["cap"],
        "min_nocap": d["min_over_gate_ok"]["no_cap"],
        "max_quarter_pct": d["max_observed_quarter_pct"],
        "rows_ga": len(d["cells"]),
        "sha256": sha,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
