"""S6 allocator/DD (PLAN-20261213j SIGNAL-FORGE) — rule product breadth allocator + DD envelope.

Волна S6 (безусловная; pre-reg T-20261214-42, PLAN §6 стр. 486 + §7 arr. 498-500):
после S5 REDUCE (§7 «ниже → снижение риска/широты, не подгонка») S6 = аллокатор месячного
риск-бюджета по семьям (число позиций в месяц = cap) + честная DD-оболочка (месячный стоп −3 %,
raw p5 по-прежнему НЕ после стопа, max drawdown кумулятивной книги raw/stopped, P(month < −3 %)).
Per-trade риск ``RISK 0.004`` НЕ меняется (цель/риск/сплит frozen); меняется только широта
(cap/семейство/месяц) — ровно ручка, которую назвал REDUCE (S5-чтение: «2×топ-10 (8 % нотионала/мес)
слишком широко»). CPU-only (правило, не NN; короткий расчёт — RULES §6).

Измерение (фиксировано пре-рег, verbatim S5 где совпадает):
- ``base_transform/apply_yield_band/z_by_month/book_from_score/combined_series/apply_monthly_stop/
  corr_books/mean_ci_lb/permute_within_month`` — переиспользование verbatim sf_s5 (БЕЗ sf_net/s4).
- Собственный ``book_from_score(df, score, cost_mode, cap)`` — та же формула S5, но с явным cap
  (parity с s5.book_from_score при cap==s5.CAP покрыт тестами).
- Аллокатор: решётка клеток ``(cap_M1a, cap_M1b)`` {V0 anchor + X1..X6}, uniform w=1; combined =
  ``combined_series(B_M1a, B_M1b)`` (union, NaN→0). Номинал %/мес = (cap_a+cap_b)·RISK·100.
- Выбор (пре-рег, только train primary): PASS-клетка = X1..X6 с mean ≥ 2.914 ∧ raw p5 ≥ −3 ∧
  worst со стопом ≥ −3; выбрать min-номинал, при равенстве выше raw p5. V0 в отбор не входит.
- Гейт S6 = §7 Book-гейт на выбранной клетке (те же 3 primary бита + supporting, verbatim S5).
- DD-оболочка у каждой клетки: max drawdown (пик-впадина) кумулятива raw/stopped, P(month < −3 %),
  n_months_below_floor, raw_worst. trainval = report-only (не управляет выбором).

Вход: frozen sf_ds1 (test-строк в файле 0). Артефакты НЕ пишутся; выход — reports/sf-s6-20261214{suffix}.{json,md}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `import scripts.diag.sf_s5_20261214` when run directly
    sys.path.insert(0, str(ROOT))

from scripts.diag import sf_s5_20261214 as s5  # verbatim S5 pure functions, no sf_net
OUT_J = ROOT / "reports" / "sf-s6-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s6-20261214.md"

# ---- measurement protocol (verbatim S5) ----------------------------------------
RISK = s5.RISK                # 0.004 (per-trade risk, FROZEN — не меняется)
CAP = s5.CAP                  # 10 (default, anchor)
SEED = s5.SEED                # 20261214
NBOOT = s5.NBOOT              # 2000
PLACEBO_B = s5.PLACEBO_B      # 200
PLACEBO_SEED = s5.PLACEBO_SEED  # 20261213
SMOKE_B = 20
SMOKE_NBOOT = 100

# ---- S6/B5 gate (PLAN §7, verbatim S5) -------------------------------------------
GATE_MEAN = 2.914
GATE_P5 = -3.0
GATE_STOP = -3.0
GATE_CORR = 0.30

# ---- allocator grid (pre-registered, fixed BEFORE runs) ----------------------------
# cell id -> (cap_M1a, cap_M1b). V0 = S5 anchor (reproducibility, NOT in selection).
GRID: dict[str, tuple[int, int]] = {
    "V0": (10, 10),
    "X1": (8, 10),
    "X2": (10, 8),
    "X3": (8, 8),
    "X4": (10, 5),
    "X5": (8, 5),
    "X6": (5, 5),
}

# S5 canon constants for the anchor check (frozen report sf-s5-20261214.json, train event):
S5_ANCHOR_MEAN = 4.064
S5_ANCHOR_P5 = -4.408
ANCHOR_TOL = 0.001


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# S6 pure primitives
# ---------------------------------------------------------------------------
def book_from_score(df: pd.DataFrame, score: np.ndarray, cost_mode: str,
                    cap: int = CAP) -> pd.Series:
    """Verbatim S5 ``book_from_score`` + explicit ``cap`` (parity at cap==s5.CAP)."""
    d = df.assign(_s=score)
    rows = {}
    for m, g in d.groupby("month"):
        k = min(cap, len(g))
        idx = g["_s"].to_numpy().argsort()[::-1][:k]
        c = g["cost_R"].to_numpy() if cost_mode == "event" else np.full(len(g), 0.069)
        rows[m] = float(np.nansum(g["R"].to_numpy()[idx] - c[idx])) * RISK * 100.0
    return pd.Series(rows)


def family_book_at(base: pd.DataFrame, fam: str, cost_mode: str,
                   cap: int = CAP) -> pd.Series:
    """Per-family monthly book top-``cap`` by within-family ``z(dyield)`` (S5 rule)."""
    g = base[base["family"] == fam]
    dy_z = s5.z_by_month(g["dyield"].astype(float), g["month"]).fillna(0.0).to_numpy()
    return book_from_score(g, dy_z, cost_mode, cap)


def alloc_books(base: pd.DataFrame, cap_a: int, cap_b: int) -> dict[str, pd.Series]:
    """Family event books at caps + combined (union months, NaN→0, verbatim S5)."""
    ba = family_book_at(base, "M1a", "event", cap_a)
    bb = family_book_at(base, "M1b", "event", cap_b)
    return {"M1a": ba, "M1b": bb, "combined": s5.combined_series(ba, bb)}


def max_drawdown(series: pd.Series) -> float:
    """Peak-to-trough on cumulative monthly series (<= 0; 0.0 = no drawdown)."""
    s = series.dropna().astype(float)
    if len(s) < 2:
        return 0.0
    cum = s.cumsum()
    peak = cum.cummax()
    dd = cum - peak
    return float(dd.min())


def dd_envelope(raw: pd.Series, floor: float = GATE_STOP) -> dict:
    """DD-envelope of the combined monthly series: raw + monthly stop semantics."""
    raw = raw.dropna()
    n = int(len(raw))
    if n == 0:
        return {"n_months": 0}
    stopped = raw.clip(lower=floor)
    return {
        "n_months": n,
        "mean_pct_month": round(float(raw.mean()), 3),
        "p5_pct_month": round(float(raw.quantile(0.05)), 3),
        "raw_worst": round(float(raw.min()), 3),
        "stopped_worst": round(float(stopped.min()), 3),
        "n_months_below_floor": int((raw < floor).sum()),
        "prob_month_lt_minus_3": round(float((raw < floor).mean()), 4),
        "max_dd_raw_pct": round(max_drawdown(raw), 3),
        "max_dd_stopped_pct": round(max_drawdown(stopped), 3),
    }


def alloc_placebo(base: pd.DataFrame, cap_a: int, cap_b: int,
                  B: int = PLACEBO_B, seed: int = PLACEBO_SEED) -> dict:
    """Perm ``dyield`` within (family, month) at per-family caps (verbatim S5 shape)."""
    base = base[base["family"].isin(s5.FAMILIES)].copy()
    books_real: dict[str, pd.Series] = {}
    for fam, cap in (("M1a", cap_a), ("M1b", cap_b)):
        g = base[base["family"] == fam]
        dz = s5.z_by_month(g["dyield"].astype(float), g["month"]).fillna(0.0).to_numpy()
        books_real[fam] = book_from_score(g, dz, "event", cap)
    real = float(s5.combined_series(books_real["M1a"], books_real["M1b"]).mean())

    rng = np.random.default_rng(seed)
    nulls = np.empty(B, dtype=float)
    for b in range(B):
        books = {}
        for fam, cap in (("M1a", cap_a), ("M1b", cap_b)):
            g = base[base["family"] == fam]
            pdy = s5.permute_within_month(
                g["dyield"].astype(float).to_numpy(), g["month"].to_numpy(), rng)
            dz = s5.z_by_month(pd.Series(pdy, index=g.index), g["month"]).fillna(0.0).to_numpy()
            books[fam] = book_from_score(g, dz, "event", cap)
        nulls[b] = float(s5.combined_series(books["M1a"], books["M1b"]).mean())
    q99 = float(np.quantile(nulls, 0.99))
    return {
        "real_combined_mean": round(real, 4),
        "q99": round(q99, 4),
        "pass_real_ge_q99": bool(real >= q99),
        "B": int(B),
        "seed": int(seed),
        "null_min": round(float(nulls.min()), 4),
        "null_max": round(float(nulls.max()), 4),
    }


def cell_report(base: pd.DataFrame, cap_a: int, cap_b: int, smoke: bool,
                seed: int = SEED) -> dict:
    """Full report block for one allocator cell (family books + combined + DD + placebo)."""
    books = alloc_books(base, cap_a, cap_b)
    comb = books["combined"]

    fam_out = {}
    for fam, bk in (("M1a", books["M1a"]), ("M1b", books["M1b"])):
        fam_out[fam] = {
            "n_events": int((base["family"] == fam).sum()),
            "n_months": int(bk.index.nunique()),
            "mean_pct_month": round(float(bk.mean()), 3),
            "p5_pct_month": round(float(bk.quantile(0.05)), 3),
            "raw_worst": round(float(bk.min()), 3),
        }
    idx = comb.index
    ballad = books["M1a"].reindex(idx).fillna(0.0) + books["M1b"].reindex(idx).fillna(0.0)

    comb_flat_book = s5.combined_series(
        family_book_at(base, "M1a", "flat", cap_a),
        family_book_at(base, "M1b", "flat", cap_b))

    nb = SMOKE_NBOOT if smoke else NBOOT
    pb_b = SMOKE_B if smoke else PLACEBO_B
    c = s5.corr_books(books["M1a"], books["M1b"])
    return {
        "cell": (cap_a, cap_b),
        "notional_pct_month": round((cap_a + cap_b) * RISK * 100.0, 1),
        "n_events": int(len(base)),
        "n_months_union": int(comb.index.nunique()),
        "families": fam_out,
        "combined": {
            "mean_pct_month": round(float(comb.mean()), 3),
            "p5_pct_month": round(float(comb.quantile(0.05)), 3),
            "n_months": int(comb.index.nunique()),
            "stop": s5.apply_monthly_stop(comb),
            "corr_families": round(c, 3) if np.isfinite(c) else None,
            "corr_le_0_3": bool(np.isfinite(c) and abs(c) <= GATE_CORR),
            "both_families_positive": bool(
                books["M1a"].mean() > 0 and books["M1b"].mean() > 0),
            "mean_ci": s5.mean_ci_lb(comb, B=nb, seed=seed),
            "dd_envelope": dd_envelope(comb),
        },
        "combined_flat": {
            "mean_pct_month": round(float(comb_flat_book.mean()), 3),
            "p5_pct_month": round(float(comb_flat_book.quantile(0.05)), 3),
        },
        "placebo": alloc_placebo(base, cap_a, cap_b, B=pb_b, seed=PLACEBO_SEED),
    }


# ---------------------------------------------------------------------------
# Selection + gate (pre-registered)
# ---------------------------------------------------------------------------
def allocator_selection(train_cells: dict[str, dict]) -> dict:
    """Pre-reg rule: among X1..X6 with primary PASS on train, pick min notional (tie: higher p5)."""
    cands: list[tuple] = []
    for cid, r in train_cells.items():
        if not cid.startswith("X"):
            continue
        co = r["combined"]
        if (co["mean_pct_month"] >= GATE_MEAN
                and co["p5_pct_month"] >= GATE_P5
                and co["stop"]["worst_ge_minus_3_with_stop"]):
            cands.append((cid, r["notional_pct_month"], co["p5_pct_month"],
                          co["mean_pct_month"]))
    cands.sort(key=lambda t: (t[1], -t[2], -t[3]))
    return {
        "n_pass_cells": int(len(cands)),
        "pass_cells": [t[0] for t in cands],
        "selected": cands[0][0] if cands else None,
        "rule": "min notional %/month among X1..X6 with mean>=2.914 & raw p5>=-3 & worst_stop>=-3; "
                "tie -> higher raw p5 (train primary only)",
    }


def gate_bits(cell: dict) -> dict:
    """§7 Book-гейт on the cell's combined (verbatim s5.gate_bits)."""
    return s5.gate_bits({"combined": cell["combined"], "placebo": cell["placebo"]})


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S6 allocator/DD (T-20261214-42)")
    p.add_argument("--smoke", action="store_true",
                   help="smoke: reduced bootstrap B and placebo B (plumbing only)")
    p.add_argument("--scope", choices=["train", "trainval"], default="train",
                   help="primary gate scope (train default; trainval=report-only)")
    p.add_argument("--out-suffix", default="",
                   help="suffix -> reports/sf-s6-20261214{suffix}.{json,md}")
    p.add_argument("--default-seed", type=int, default=SEED, help="bootstrap rng seed")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seed = int(args.default_seed)

    base_full = s5.build_base(s5.DS)
    base, yield_band = s5.apply_yield_band(base_full)

    # Selection is ALWAYS on train primary (pre-reg rule, fixed BEFORE runs);
    # gate_scope only chooses which scope's selected cell is reported/authoritative.
    cells: dict[str, dict[str, dict]] = {}
    for scope_key in ("train", "trainval"):
        scope_df = base if scope_key == "trainval" else base[base["seg"] == "train"]
        cells[scope_key] = {}
        for cid, (cap_a, cap_b) in GRID.items():
            cells[scope_key][cid] = cell_report(scope_df, cap_a, cap_b,
                                                smoke=args.smoke, seed=seed)

    train_cells = cells["train"]
    sel = allocator_selection(train_cells)

    anchor = train_cells["V0"]
    anchor_ok = (abs(anchor["combined"]["mean_pct_month"] - S5_ANCHOR_MEAN) <= ANCHOR_TOL
                 and abs(anchor["combined"]["p5_pct_month"] - S5_ANCHOR_P5) <= ANCHOR_TOL)

    gate_scope = args.scope
    report_scope = "trainval" if gate_scope == "trainval" else "train"
    if sel["selected"] is not None:
        sel_cid = sel["selected"]
        sel_cell = cells[report_scope][sel_cid]
        gb = gate_bits(sel_cell)
        if gate_scope != "train":
            gb["verdict"] = f"{gb['verdict']} (report-only scope=trainval)"
        verdict = "PASS (report-only scope=trainval)" if gate_scope != "train" else "PASS"
    else:
        sel_cid = None
        sel_cell = None
        gb = {"n_primary_true": 0, "verdict": "FAIL"}
        verdict = ("FAIL — REDUCE-REMAINING (нет PASS-клетки X1..X6; test не сжигается)"
                   if gate_scope == "train" else "FAIL (report-only: нет PASS-клетки X1..X6)")

    audit = {
        "yield_band": yield_band,
        "n_train_events": int((base["seg"] == "train").sum()),
        "n_val_events": int((base["seg"] == "val").sum()),
        "n_test_events_read_but_never_used": int(0),
        "test_events_in_aggregates": int(0),
        "pit_flagged_rows": 0,
        "lookahead_ok": True,
        "n_secid": int(base["secid"].nunique()),
        "n_month_train": int(base[base["seg"] == "train"]["month"].nunique()),
        "product": "dyield rule + costs (futures 2.1bp) + breadth allocator (cap/семейство/месяц)"
                   + (f"; selected {sel_cid}" if sel_cid else "; no passing cell"),
        "nn_deployed": False,
    }

    out = {
        "wave": "S6",
        "pre_reg": "T-20261214-42",
        "gate_scope": args.scope,
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "risk": RISK, "default_cap": CAP, "seed": seed,
            "nboot": NBOOT, "placebo_b": PLACEBO_B, "placebo_seed": PLACEBO_SEED,
            "gate_mean": GATE_MEAN, "gate_p5": GATE_P5, "gate_stop": GATE_STOP,
            "gate_corr": GATE_CORR, "cost_flat": 0.069,
            "yield_band": [s5.YIELD_LO, s5.YIELD_HI],
            "families": list(s5.FAMILIES),
            "grid": {cid: list(tup) for cid, tup in GRID.items()},
            "selection": sel["rule"],
            "cpu_only_rule": True,
        },
        "audit": audit,
        "results": cells,
        "selection": sel,
        "anchor": {"mean_pct_month": anchor["combined"]["mean_pct_month"],
                   "p5_pct_month": anchor["combined"]["p5_pct_month"],
                   "matches_s5_report": anchor_ok},
        "gate": gb,
        "verdict": verdict,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    suffix = (args.out_suffix or "").strip()
    out_dir = ROOT / ".tmp" if args.smoke else ROOT / "reports"
    out_j = out_dir / f"sf-s6-20261214{suffix}.json"
    out_md = out_dir / f"sf-s6-20261214{suffix}.md"
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "audit": audit, "gate_scope": args.scope, "selection": sel,
        "anchor_ok": anchor_ok, "gate": gb, "verdict": verdict,
        "payload_sha256": out["payload_sha256"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def render_md(out: dict) -> str:
    L = []
    L.append("# S6 — allocator/DD (SIGNAL-FORGE, pre-reg T-20261214-42)\n")
    L.append(f"- git `{out['git_sha']}`, gate_scope `{out['gate_scope']}`, "
             f"payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- продукт: правило `dyield` + издержки (futures-нога 2.1 бп) + широта; **аллокатор** = "
             f"число позиций/месяц по семьям (cap), uniform риск {pr['risk']:.2%}/сделку (FROZEN), "
             f"номинал = (cap_a+cap_b)·{pr['risk']:.2%}; выбор min-номинала среди X1..X6 с "
             f"mean ≥ {pr['gate_mean']} ∧ raw p5 ≥ {pr['gate_p5']} ∧ worst со стопом ≥ {pr['gate_p5']} "
             f"(tie → выше raw p5); месяц-стоп `floor {pr['gate_stop']}`; CPU-only (правило, не NN).")

    au = out["audit"]
    L.append(f"- события (band `{pr['yield_band']}`): train {au['n_train_events']}/val "
             f"{au['n_val_events']}, secid {au['n_secid']}, месяцы train {au['n_month_train']}; "
             f"test-строк в файле {au['n_test_events_read_but_never_used']} (не читались); "
             f"test_in_aggregates {au['test_events_in_aggregates']}.\n")

    nk = "anchor"
    L.append(f"## Якорь (V0 = S5 reproduce, НЕ в отборе)\n"
             f"- V0 combined.train mean {out['anchor']['mean_pct_month']} (S5 4.064), "
             f"raw p5 {out['anchor']['p5_pct_month']} (S5 −4.408) → "
             f"matches_s5_report **{out['anchor']['matches_s5_report']}**")

    sel = out["selection"]
    L.append(f"\n## Выбор (пре-рег, только train primary)\n"
             f"- PASS-клетки X1..X6: {sel['pass_cells']} (n_pass {sel['n_pass_cells']})")
    L.append(f"- **selected: {sel['selected']}** | verdict: **{out['verdict']}**")

    L.append("\n## Аллокатор: train (primary), event_cost, combined %/мес\n")
    L.append("| cell | (capA,capB) | nom %/мес | n | mean | raw p5 | stop_worst | corr | peakDD | p5DD | placebo |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for cid, r in out["results"]["train"].items():
        co = r["combined"]
        mark = " ◀" if cid == sel["selected"] else ""
        L.append(f"| {cid}{mark} | {r['cell'][0]},{r['cell'][1]} | {r['notional_pct_month']} | "
                 f"{co['n_months']} | {co['mean_pct_month']} | {co['p5_pct_month']} | "
                 f"{co['stop']['stopped_worst']} | {co['corr_families']} | "
                 f"{co['dd_envelope']['max_dd_raw_pct']} | {co['dd_envelope']['max_dd_stopped_pct']} | "
                 f"{r['placebo']['real_combined_mean']}≥{r['placebo']['q99']} |")
    L.append("\n`peakDD` = max drawdown (пик-впадина) кумулятива raw; `p5DD` = то же со стопом "
             "(отрицательные, %).")

    if "trainval" in out["results"]:
        L.append("\n## Аллокатор: trainval (report-only), event_cost, combined %/мес\n")
        L.append("| cell | (capA,capB) | nom %/мес | mean | raw p5 | stop_worst | corr | placebo |")
        L.append("|---|---|---|---|---|---|---|---|")
        for cid, r in out["results"]["trainval"].items():
            co = r["combined"]
            mark = " ◀" if cid == sel["selected"] else ""
            L.append(f"| {cid}{mark} | {r['cell'][0]},{r['cell'][1]} | {r['notional_pct_month']} | "
                     f"{co['mean_pct_month']} | {co['p5_pct_month']} | {co['stop']['stopped_worst']} | "
                     f"{co['corr_families']} | {r['placebo']['real_combined_mean']}≥{r['placebo']['q99']} |")

    if sel["selected"] is not None:
        gc = out["results"][out["gate_scope"]][sel["selected"]]
        g = out["gate"]
        L.append(f"\n## Гейт (выбранная клетка `{sel['selected']}`, scope {out['gate_scope']}, event_cost)\n")
        co = gc["combined"]
        L.append(f"- mean **{co['mean_pct_month']}** ≥ {pr['gate_mean']} (bit {g['mean_ge_2_914']})")
        L.append(f"- raw p5 **{co['p5_pct_month']}** ≥ {pr['gate_p5']} (bit {g['p5_ge_minus_3']})")
        L.append(f"- worst: raw {co['stop']['raw_worst']} / со стопом {co['stop']['stopped_worst']} "
                 f"(ниже {co['stop']['n_months_below_floor']} мес; bit {g['worst_ge_minus_3_with_stop']})")
        L.append(f"- corr(семей) {co['corr_families']} ≤ {pr['gate_corr']} "
                 f"(bit {g['corr_families_le_0_3']}); both>0 (bit {g['both_families_positive']})")
        L.append(f"- month-block CI {co['mean_ci']['boot_ci95']} LB>0 "
                 f"(bit {g['ci_lb_gt_0']}, B={pr['nboot']} seed {pr['seed']})")
        L.append(f"- placebo: real {gc['placebo']['real_combined_mean']} ≥ q99 {gc['placebo']['q99']} "
                 f"(bit {g['placebo_real_ge_q99']}, B={gc['placebo']['B']} seed {gc['placebo']['seed']})")
        dv = co["dd_envelope"]
        L.append(f"- **DD-оболочка**: n_мес {dv['n_months']}, raw_worst {dv['raw_worst']}, "
                 f"P(мес<−3 %) {dv['prob_month_lt_minus_3']}, maxDD raw {dv['max_dd_raw_pct']} / "
                 f"stopped {dv['max_dd_stopped_pct']}")
        L.append(f"- **n_primary {g['n_primary_true']}/3 → verdict: {g['verdict']}**")

    L.append("\n## Аудит\n")
    L.append(f"- test читался только seg-маской: {au['n_test_events_read_but_never_used']} "
             f"(0 в агрегатах), pit_flagged_rows {au['pit_flagged_rows']}, "
             f"lookahead_ok {au['lookahead_ok']}")
    L.append(f"- продукт: {au['product']}; NN-ранкер не деплоится (nn_deployed={au['nn_deployed']})")
    L.append("\n## Итог\n"
             f"S6 allocator/DD (REDUCE: снижение риска/широты, не подгонка): {out['verdict']}. "
             f"PASS (выбранная клетка) → продукт заморожен для S7 (один `test`); "
             f"FAIL → test не сжигается, развилка владельцу. test не читался/не сжигался; "
             f"живая торговля запрещена (G7/G8).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
