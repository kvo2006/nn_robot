"""A1 (wave G4): independent reproduction of M1a_s — dividend pre-ex [−5,−1] SHORT.

Verifier A1 (blind): OWN code, imports ONLY
  * panel/shared — scripts/diag/surge_cand2_accept_20261228.py ``_shared``
    (battery, sets ``_SCORE_PATH`` + ``cache_clear`` per spec);
  * mask — scripts/diag/surge_g3_canon_20261229.py (maskable_events / event_slots /
    masked_panel_copy / mask_score_events / restrict_columns);
  * metric — nn_robot.data.hg_d3_metrics.topk_ev_hit;
  * universe — data/reference/tradable_universe/RUN-20261228-g1/universe.json;
  * dividends — data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet.

M1a_s construction (spec, pre-reg T-20261229-116, fixed below code):
  per-name own trading days -> ex-day = first own day strictly after last_buy_date;
  pre-window = 5 own days [d_ex-5, d_ex-1]; yield = dividend_net / close at d_ex-6;
  z = (log10(yield) - mu)/sd over train-events only (d_ex <= TRAIN_END 2023-09-12);
  G[s,col] on each pre-window day = -abs(z) (SHORT embedded); yield<=0 -> z=0;
  score=|G|, sides=sign(G); then mask_score_events -> restrict_columns(shortable);
  measure topk_ev_hit(k=5,H=8,cost=14.5bp) on masked panel.

Does NOT read reports/g4-screen-*.{json,md} (wave answer) — verdict by orchestrator.
Sanctuary: assert max panel day <= 2025-04-23; test not read (n_test_read=0).

Run: .\\scripts\\run.ps1 scripts\\diag\\ver_a1_m1a_s_20261229.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.hg_d3_metrics import topk_ev_hit

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
G3 = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"
UNIVERSE_JSON = ROOT / "data" / "reference" / "tradable_universe" / "RUN-20261228-g1" / "universe.json"
WHITELIST_JSON = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"

WHITELIST_SHA256 = "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"
TRAIN_END = pd.Timestamp("2023-09-12")
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")
K_TOP = 5
H = 8
COST_BP_RT = 14.5
YEARS = list(range(2019, 2026))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_m1a_s(panel, div: pd.DataFrame):
    """M1a_s — pre-ex [−5,−1] SHORT, z-yield train-standardized. OWN implementation."""
    secids = list(panel.secids)
    col_of = {str(s): i for i, s in enumerate(secids)}
    slot_day = pd.DatetimeIndex([pd.Timestamp(d) for d in panel.slot_day])
    valid = np.asarray(panel.valid, dtype=bool)
    close = np.asarray(panel.close, dtype=np.float64)

    # 1) per-name own trading days (unique calendar days with close/valid)
    own = {}
    for c, s in enumerate(secids):
        own[s] = np.unique(slot_day[valid[:, c]])

    # 2..3) events: ex-day, pre-window, yield
    events = []
    div = div[div["secid"].isin([str(s) for s in secids])]
    div = div[(div["declared_date"].notna()) & (div["last_buy_date"].notna())]
    for r in div.itertuples(index=False):
        nm = str(r.secid)
        od = own.get(nm)
        if od is None or len(od) == 0:
            continue
        lb = pd.Timestamp(r.last_buy_date)
        i = int(np.searchsorted(od, lb, side="left"))
        if i + 1 >= len(od):
            continue
        d_ex = od[i + 1]
        # pre-window = 5 own days [d_ex-5, d_ex-1]
        lo = max(i + 1 - 5, 0)
        pre = tuple(od[lo : i + 1])
        # price at d_ex-6 (6th own day strictly before ex)
        ref_i = max(i + 1 - 6, 0)
        ref_day = od[ref_i]
        if not (slot_day == np.datetime64(pd.Timestamp(ref_day))).any():
            continue
        si = int(np.flatnonzero(slot_day == np.datetime64(pd.Timestamp(ref_day)))[0])
        px = close[si, col_of[nm]] if np.isfinite(close[si, col_of[nm]]) else np.nan
        dnet = float(r.dividend_net) if pd.notna(r.dividend_net) else np.nan
        dyield = (dnet / px) if (np.isfinite(px) and px > 0 and np.isfinite(dnet)) else np.nan
        if not np.isfinite(dyield) or pd.Timestamp(d_ex) > MAX_PANEL_DAY:
            continue
        events.append({"col": col_of[nm], "d_ex": pd.Timestamp(d_ex),
                       "declared": pd.Timestamp(r.declared_date), "pre": pre,
                       "dyield": float(dyield)})

    # 4) train z-yield (train events only, d_ex <= TRAIN_END)
    tr = np.array([e["dyield"] for e in events if e["d_ex"] <= TRAIN_END], dtype=np.float64)
    if tr.size >= 2:
        lp = np.log10(tr[tr > 0])
        mu = float(lp.mean())
        sd = float(lp.std(ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
    else:
        mu, sd = 0.0, 1.0

    # 5) G: -abs(z) SHORT on each pre-window day (PIT: declared_date <= day)
    G = np.full((len(slot_day), len(secids)), np.nan)
    n_placed, n_skip_pit = 0, 0
    for e in events:
        if not e["pre"]:
            continue
        dz = (np.log10(e["dyield"]) - mu) / max(sd, 1e-9) if e["dyield"] > 0 else 0.0
        for d in e["pre"]:
            day = pd.Timestamp(d)
            if day > MAX_PANEL_DAY or e["declared"] > day:
                n_skip_pit += 1
                continue
            sels = np.flatnonzero(slot_day == np.datetime64(day))
            if len(sels):
                G[sels, e["col"]] = float(-abs(dz))
                n_placed += int(len(sels))
    return G, {"n_events": len(events), "n_train_events": int(tr.size),
               "mu": round(mu, 6), "sd": round(sd, 6),
               "n_slots_days_placed": n_placed, "n_skip_pit": n_skip_pit}


def main() -> int:
    t0 = time.time()
    # whitelist sha (unaudited input)
    wl_sha = sha256_of(WHITELIST_JSON)
    assert wl_sha == WHITELIST_SHA256, f"whitelist sha mismatch {wl_sha}"
    table = json.loads(WHITELIST_JSON.read_text(encoding="utf-8"))

    # universe shortable
    uni = json.loads(UNIVERSE_JSON.read_text(encoding="utf-8"))
    shortable = [str(s) for s in uni["shortable"]]
    assert len(shortable) == uni["n_shortable"] == 73, f"shortable {len(shortable)}"

    # mask / shared imports as libraries
    g3 = load_module(G3, "surge_g3_canon_lib")
    b = load_module(BATTERY, "cand2_battery_lib")

    # shared panel (battery) — spec: set _SCORE_PATH, clear cache, then _shared()
    b._SCORE_PATH = str(GBDT70_NPZ)
    b._shared.cache_clear()
    sh = b._shared()
    panel = sh["panel"]
    secids = list(panel.secids)

    # sanctuary audit
    pmax = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day))
    assert pmax <= MAX_PANEL_DAY, f"panel beyond sanctuary: {pmax}"
    max_slot = int(np.flatnonzero(pd.Index(panel.slot_day) == pmax)[0])
    n_test_read = 0

    # mask
    m_events = g3.maskable_events(table, secids)
    eslots = g3.event_slots(secids, panel.slot_day, m_events)
    pm = g3.masked_panel_copy(panel, eslots)

    # signal M1a_s (own build)
    div = pd.read_parquet(DIV_PARQUET)
    G_raw, diag = build_m1a_s(panel, div)

    # mask + restrict
    Gm = g3.mask_score_events(G_raw, eslots)
    Gr = g3.restrict_columns(Gm, secids, shortable)

    score = np.abs(np.asarray(Gr, dtype=np.float64))
    sides = np.where(np.isfinite(Gr), np.sign(Gr), 0).astype(np.int64)
    res = topk_ev_hit(pm, score, sides, k=K_TOP, H=H, cost_bp_rt=COST_BP_RT)

    per_year = res["per_year_net_bp"]
    years_pos = sum(1 for y in YEARS
                    if per_year.get(y) is not None and per_year.get(y) > 0.0)

    print("=" * 60)
    print("A1 M1a_s (dividend pre-ex [−5,−1] SHORT) — independent reproduction")
    print(f"ev_bp_per_trade = {res['ev_bp_per_trade']}")
    print(f"n_bets          = {res['n_bets']}")
    print(f"hit             = {res['hit']}")
    print(f"precision_k     = {res['precision_k']}")
    print(f"years_positive  = {years_pos}/{len(YEARS)}")
    print(f"per_year_net_bp = {json.dumps({str(k): v for k, v in sorted(per_year.items())})}")
    print(f"diag            = {json.dumps(diag)}")
    print("-" * 60)
    print(f"panel_max_date  = {str(pmax.date())}  max_slot={max_slot}")
    print(f"n_test_read     = {n_test_read}")
    print(f"whitelist_sha256= {wl_sha}")
    print(f"mask_events     = {len(m_events)}  slots={sum(ev['n'] for ev in eslots)}")
    print(f"shortable       = {len(shortable)}")
    print(f"script_sha256   = {sha256_of(Path(__file__).resolve())}")
    print(f"elapsed_s       = {round(time.time() - t0, 1)}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
