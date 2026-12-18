"""GOAL-3 terminal compile — «план исчерпан» (PLAN-20261218p §4 D10, pre-reg T-20261218-59).

Aggregates the **frozen canonical** numbers of G0/G1/G2 (never recomputes a
model): reads ``reports/hg-g{0,1,2}-20261218.json``, verifies each
``payload_sha256`` against the registered canon hash (fail-fast on drift), and
compiles the terminal record — ``IC_req``/``MDE_80``/``IC_bar``, best achieved
OOF IC, best book, base/daily anchors, G3/G5 status, G4 forward-catalog check
(ADR-0022) and the §4 branch reading.

Deterministic: same frozen inputs -> same payload (``generated_utc`` excluded),
so canon == RERUN byte-identical.  Pure standard library; testable without data.
"""
from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------
# Frozen canon payload hashes (registered in each wave EXP/VER; any drift =
# recompute the wave, never silently re-compile).
# --------------------------------------------------------------------------
G0_PAYLOAD = "010fa78ff76babd4ee7294027945565492a0ed8455a34ddafa784174f409e3b7"
G1_PAYLOAD = "095f1a83fdab56c11884582a79d67d3b3dbb74be93282f3c10cf170d11ea1f0b"
G2_PAYLOAD = "f6b095d1ba138423f7eff783d4dab8f68766ac083fe6e223ebd9f24e4a7c19b4"

# Gate registry (G0 ic_requirements, frozen, plan §1/§3).
IC_BAR = 0.4145                # max(MDE_80(IC), IC_req(3.0)/3) -> G0
IC_REQ_3PCT = 1.2436           # extrapolated
IC_REQ_BASE_PLUS_0P5 = 0.208   # extrapolated
MDE80_IC = 0.015

# ADR-0022 forward catalog (plan §3.4).
FORWARD_DIR = "data/raw/forward"
FORWARD_TRIGGER_SESSIONS = 60  # screen D_* (spread/depth/OFI/VPIN-proxy, ...)
FORWARD_TRAIN_SESSIONS = 130   # training


def load_canon(root: Path, name: str, expected: str) -> dict:
    """Load a frozen canonical report and assert its payload hash (fail-fast)."""
    p = root / "reports" / f"{name}.json"
    if not p.is_file():
        raise FileNotFoundError(f"frozen canon missing: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    got = d.get("payload_sha256")
    if got != expected:
        raise ValueError(f"payload drift: {name}: expected {expected[:12]}..., got {got}")
    return d


def check_forward(root: Path) -> dict:
    """ADR-0022 catalog: complete sessions >= trigger => G4 screen achievable."""
    d = root / FORWARD_DIR
    if not d.is_dir():
        return {
            "exists": False, "path": FORWARD_DIR, "complete_sessions": 0,
            "trigger_sessions": FORWARD_TRIGGER_SESSIONS,
            "training_sessions": FORWARD_TRAIN_SESSIONS,
            "pass_by_trigger": False,
            "note": (f"{FORWARD_DIR} отсутствует: 0 complete-сессий < {FORWARD_TRIGGER_SESSIONS} "
                     "— экран D_*/обучение недостижимы в горизонте плана "
                     "(сбор ADR-0022 требует >=60 торговых дней, окно 18:45–18:58 MSK)."),
        }
    manifests = sorted(p for p in d.glob("*/manifest.json"))
    complete = [m for m in manifests
                if (json.loads(m.read_text(encoding="utf-8")).get("status")
                    == "complete")]
    n = len(complete)
    return {
        "exists": True, "path": FORWARD_DIR, "complete_sessions": n,
        "trigger_sessions": FORWARD_TRIGGER_SESSIONS,
        "training_sessions": FORWARD_TRAIN_SESSIONS,
        "pass_by_trigger": bool(n >= FORWARD_TRIGGER_SESSIONS),
        "note": "complete-сессий достаточно для экрана D_*" if n >= FORWARD_TRIGGER_SESSIONS
                else f"{n} complete-сессий < {FORWARD_TRIGGER_SESSIONS} (триггер) — экран недостижим.",
    }


def _pick_best(screens: dict) -> dict:
    """Best achieved OOF IC among G1 screens (ordering by score)."""
    rows = []
    for name, s in screens.items():
        oi = s.get("oof_ic") or {}
        if oi.get("mean_ic") is None:
            continue
        rows.append({
            "source": name, "screen": s.get("screen"), "model": s.get("model"),
            "H": s.get("H"), "mean_ic": oi["mean_ic"],
            "meets_ic_bar": bool(oi.get("meets_ic_bar")),
        })
    rows.sort(key=lambda r: -r["mean_ic"])
    return rows


def _pick_best_book(screens: dict, g2_books: dict) -> dict:
    """Best book mean across G1 screens and G2 event scenarios."""
    cands = []
    for name, s in screens.items():
        bk = s.get("book") or {}
        if bk.get("mean") is None:
            continue
        cands.append({"mean": bk["mean"], "maxdd": bk.get("maxdd"),
                      "p5": bk.get("p5"), "cost": bk.get("cost"),
                      "trades_pm": bk.get("trades_pm"), "source": f"G1 {name}"})
    for name, v in g2_books.items():
        bk = v.get("book") or {}
        cands.append({"mean": bk.get("mean"), "maxdd": bk.get("maxdd"),
                      "p5": bk.get("p5"), "cost": bk.get("cost"),
                      "trades_pm": bk.get("trades_pm"), "source": f"G2 {name}"})
    cands = [c for c in cands if c["mean"] is not None]
    if not cands:
        return {"mean": None, "source": None}
    best = max(cands, key=lambda c: c["mean"])
    # rejection carried only for G1 S_H1|ridge_rank|H8 (documented MS artifact)
    if best["source"] == "G1 S_H1|ridge_rank|H8":
        best["rejected_reason"] = (
            "FDR q=0.480 и OOF IC 0.0009 -> артефакт множественных сравнений; "
            "существенной навык отсутствует (Δmean LB не выживает FDR).")
    return best


def compile_terminal(root: Path) -> dict:
    """Compile the GOAL-3 terminal record from frozen canons + forward check."""
    g0 = load_canon(root, "hg-g0-20261218", G0_PAYLOAD)
    g1 = load_canon(root, "hg-g1-20261218", G1_PAYLOAD)
    g2 = load_canon(root, "hg-g2-20261218", G2_PAYLOAD)

    r0, r1, r2 = g0["results"], g1["results"], g2["results"]

    ic_req = r0["ic_requirements"]
    comp = r0["base_books"]["comp_both"]
    reversal = r0["base_books"]["reversal_both"]
    daily = r0["base_books"]["daily_reference"]

    best_ic_rows = _pick_best(r1["screens"])
    g2_books = {k: v for k, v in r2["scenarios"].items()}
    best_book = _pick_best_book(r1["screens"], g2_books)

    fwd = check_forward(root)
    g4_pass = bool(fwd["complete_sessions"] >= FORWARD_TRIGGER_SESSIONS)

    g2_gate = r2["gate"]
    g2_any_pass = bool(g2_gate["any_scenario_pass"])
    g2_fdr_n = r2["fdr_bh"]["n_tests"]

    waves = {
        "G0": {"pre_reg": "T-20261218-55", "status": "PASS",
               "detail": "инварианты часового судьи, часовые базы, skill->money, IC_bar=0.4145",
               "branch_out": "D1 -> G1", "payload": G0_PAYLOAD},
        "G1": {"pre_reg": "T-20261218-56", "status": "FAIL",
               "detail": "OOF IC всех 24 тестов в [-0.0053, +0.0114] << IC_bar; FDR 0/24; S_U не помогает",
               "branch_out": "D4 -> G2", "payload": G1_PAYLOAD},
        "G2": {"pre_reg": "T-20261218-57", "status": "FAIL",
               "detail": f"событийный трек X5: any_scenario_pass={g2_any_pass}, "
                         f"FDR 0/{g2_fdr_n} значимых, OOF IC не определён (спарс); "
                         "все книги Δmean<0 vs comp",
               "branch_out": "D6 -> X5 закрыт (test не сжигать) -> G4", "payload": G2_PAYLOAD},
        "G3": {"pre_reg": "T-20261218-58", "status": "not invoked",
               "detail": "кандидата нет (G1 FAIL ∧ IC < IC_bar); GPU не финансируется",
               "branch_out": None, "payload": None},
        "G4": {"pre_reg": "T-20261218-59", "status": "FAIL",
               "detail": f"триггер не выполнен: {fwd['complete_sessions']} forward-сессий "
                         f"< {FORWARD_TRIGGER_SESSIONS}; экран D_*/обучение недостижимы",
               "branch_out": "D10 -> «план исчерпан»", "payload": None},
        "G5": {"pre_reg": "T-20261218-60", "status": "not invoked",
               "detail": "кандидата нет; `test` никогда не читался/не сжигался",
               "branch_out": None, "payload": None},
    }

    best_ic = best_ic_rows[0] if best_ic_rows else {"source": None,
                                                    "mean_ic": None,
                                                    "meets_ic_bar": False}

    # G2 scenario surfaces (condensed, without res objects)
    g2_scen = {k: {
        "mode": v["mode"], "description": v["description"],
        "book": {kk: vv for kk, vv in v["book"].items()
                 if kk in ("mean", "p5", "worst", "maxdd", "cost", "trades_pm",
                           "empty")},
        "sparse_ic": v.get("sparse_ic", {}).get("mean_ic"),
        "h3_pass": bool((v.get("h3") or {}).get("pass")),
    } for k, v in g2_books.items()}

    comp_base = {k: comp[k] for k in
                 ("mean", "p5", "worst", "maxdd", "trades_pm", "cost", "empty")}

    gate_note = ("G4 FAIL по триггеру (0 forward-сессий) -> D10 «план исчерпан»; "
                 "новых волн/порогов в этом плане не изобретать; следующий план — снаружи")

    return {
        "frequency": "hourly",
        "terminal": {
            "state": "plan exhausted",
            "branch_reading": "D6 -> X5 закрыт (test не сжигать) -> G4 -> D10 -> «план исчерпан»",
            "reason": ("G1 FAIL (OOF IC 0.0114 << IC_bar 0.4145, FDR 0/24) ∧ "
                       "G2 FAIL (событийный трек без навыка, FDR 0/4) ∧ "
                       "G4 FAIL (ADR-0022 каталог пуст — триггер >=60 сессий недостижим)"),
            "gate_note": gate_note,
        },
        "forward": fwd,
        "ic": {
            "ic_req_3pct": ic_req["ic_req_3pct"]["ic_req"],
            "ic_req_base_plus_0p5": ic_req["ic_req_base_plus_0p5"]["ic_req"],
            "mde80_ic": ic_req["mde80_ic"],
            "ic_bar": IC_BAR,
            "formula_ic_bar": ic_req["formula_ic_bar"],
            "best_oof_ic": best_ic,
            "gap_to_bar": None if best_ic["mean_ic"] is None
                          else round(IC_BAR - best_ic["mean_ic"], 4),
        },
        "best_book": best_book,
        "base": {
            "comp": comp_base,
            "reversal": {k: reversal[k] for k in
                         ("mean", "p5", "worst", "maxdd", "trades_pm", "cost",
                          "empty")},
            "daily_anchor": {"mean": daily["mean"], "maxdd": daily["maxdd"],
                             "anchor_ok": bool(daily["anchor_ok"])},
        },
        "g2": {
            "any_scenario_pass": g2_any_pass, "fdr_n_tests": g2_fdr_n,
            "n_events_trainval": r2["events"]["n_events_trainval"],
            "n_usable": r2["events"]["n_usable"],
            "by_family": r2["events"]["by_family"],
            "scenarios": g2_scen,
        },
        "waves": waves,
        "gates_evaluated": {
            "n_test_in_aggregates_zero": bool(
                r1["universe"]["40u"]["base"]["n_test"] == 0
                and r2["base_comp"]["n_test"] == 0),
            "lookahead_ok": bool(r1["universe"]["40u"]["base"]["lookahead_ok"]
                                 and r2["audit"]["lookahead_ok"]),
            "test_burned": False,
            "live_trading": "forbidden (G7/G8)",
        },
        "verification": "reduced 2/2 (A1+A2) на каждой волне G0/G1/G2 — VER-20261218-00{2,3,4}",
    }
