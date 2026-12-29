"""A1 (AMEND G4-1) — independent from-scratch reproduction of the dividend-adjusted
M1 family measurement for wave G4 of PLAN-20261229-goal3.

AMEND G4-1: the raw ``g4-screen`` credited the mechanical ex-day gap to shorts
(raw close, no dividend correction).  This script re-measures the M1 family on a
**dividend-adjusted hourly panel** (add-back semantics, PIT-gated), keeping the
M1 sign/window construction identical to the raw screen.

NOT READ: ``reports/g4-m1-adjusted-20261229.{json,md}`` and
``reports/g4-screen-20261229.{json,md}`` (wave answers; orchestration does the
comparison).  All code written from scratch; only data/metric/mask/universe /
battery-panel imported as libraries per task spec.

Spec (AMEND G4-1):
- metric  : ``nn_robot.data.hg_d3_metrics.topk_ev_hit(panel, score, sides,
            k=5, H=8, cost_bp_rt=14.5)`` -> ev_bp_per_trade / n_bets / hit /
            per_year_net_bp (panel.close used for forward returns).
- panel   : battery ``_shared()`` with ``_SCORE_PATH=reports/surge-cand3-gbdt70.S.npz``
            and ``cache_clear()``; ``sh["G"]`` = gbdt70 base.  Slots <= 2025-04-23.
- mask    : surge_g3_canon functions; whitelist table.json sha256
            == 1557d99cc... (assert).  Mask panel copy (NaN OHLC on event slots).
- universe: universe.json -> shortable 73 (assert); ``restrict_columns``.
- dividends: RUN-20261215-075954-4f86c04/dividends.parquet
            (secid, declared_date, last_buy_date, dividend_net).
- add-back: per (panel secid, dnet>0, declared/last_buy present):
  ex = first PANEL trading day strictly after last_buy_date (by day_idx/unique
  panel days); if ex out of panel -> skip.  adj_close[s, col] = masked_close[s,col]
  + sum dnet over slots s with day_idx[s] >= ex_rank AND declared_date <= slot
  day (PIT gate).  NaN mask preserved.  panel_adj = masked copy, close adjusted.
- M1       : same sign/window as raw: pre [d_ex-5, d_ex-1], post [d_ex+1, d_ex+3]
  (per-name own trading days); score=|z|, z=(log10(yield)-mu)/sd with mu/sd over
  train events (d_ex <= 2023-09-12); yield = dnet / price on panel day d_ex-6
  (NaN if none).  G[s, col] on window days = sign_variant*abs(z)
  (M1a_s=-1, M1a_l=+1, M1b_l=+1, M1b_s=-1); slot only if declared <= slot day;
  window days > 2025-04-23 cut.
- measurement: Gr = restrict_columns(mask_score_events(G_var, eslots), secids,
  shortable); score=|Gr|, sides=sign(Gr); topk_ev_hit on panel_adj.  Base:
  Gr_base from sh["G"], EV_base_adj on panel_adj.
- robustness: years_pos = count of 2019..2025 with mean per-year EV > 0.
- sanctuary: assert max panel day <= 2025-04-23; test never read (n_test=0).

Run:
    .\\scripts\\run.ps1 scripts\\diag\\ver_a1b_m1_adjusted.py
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
from nn_robot.signal.hg_hourly_judge import HourlyPanel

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
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")
TRAIN_END = pd.Timestamp("2023-09-12")
K_TOP, H_HORIZON, COST_BP_RT = 5, 8, 14.5
YEARS = list(range(2019, 2026))
SEED = 20261229

TICKET = "AMEND G4-1 (A1)"


# ---------------------------------------------------------------------------
# library loaders (only data/metric/mask/universe/battery-panel per task spec)
# ---------------------------------------------------------------------------

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# add-back panel (core of AMEND G4-1) — from-scratch
# ---------------------------------------------------------------------------

def panel_unique_days(panel) -> np.ndarray:
    """Sorted unique wall-clock days of the panel (datetime64[D]), === day_idx rank."""
    return np.unique(np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day]))


def addback_close(masked_close: np.ndarray, day_idx: np.ndarray, slot_day,
                  secids, dividends: pd.DataFrame, unique_days: np.ndarray) -> tuple:
    """Dividend add-back on top of the G3-masked close (PIT-gated).

    adj_close[s, col] = masked_close[s, col] + sum dnet over events of col with
      day_idx[s] >= ex_rank  AND  declared_date <= slot_day(s).
    NaN entries of masked_close stay NaN (NaN + number = NaN).
    Returns (adj_close, applied_events) where applied_events = list of dicts of
    events actually applied (dnet>0, declared/last_buy present, ex within panel).
    """
    adj = np.array(masked_close, dtype=np.float64, copy=True)
    n_slots = int(len(day_idx))
    slot_days = np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in slot_day])
    col_of = {str(s): i for i, s in enumerate(secids)}
    applied = []
    df = dividends
    df = df[df["secid"].isin([str(s) for s in secids])]
    df = df[(df["dividend_net"] > 0) &
            (df["declared_date"].notna()) & (df["last_buy_date"].notna())]
    for r in df.itertuples(index=False):
        col = col_of.get(str(r.secid))
        if col is None:
            continue
        lb = np.datetime64(pd.Timestamp(r.last_buy_date), "D")
        ex_rank = int(np.searchsorted(unique_days, lb, side="right"))
        if ex_rank >= len(unique_days):
            continue            # ex out of panel -> skip
        dec = np.datetime64(pd.Timestamp(r.declared_date), "D")
        dnet = float(r.dividend_net)
        # slots on/after ex (day_idx >= ex_rank) AND PIT (declared <= slot day)
        m = (day_idx >= ex_rank) & (slot_days >= dec)
        mask_rows = np.flatnonzero(m)
        if mask_rows.size == 0:
            continue
        adj[mask_rows, col] = np.where(
            np.isfinite(adj[mask_rows, col]),
            adj[mask_rows, col] + dnet,
            np.nan,
        )
        applied.append({
            "secid": str(r.secid), "col": int(col),
            "last_buy": str(pd.Timestamp(lb).date()),
            "ex": str(pd.Timestamp(unique_days[min(ex_rank, len(unique_days) - 1)]).date()),
            "declared": str(pd.Timestamp(dec).date()),
            "dnet": round(dnet, 4),
            "n_slots_added": int(mask_rows.size),
        })
    return adj, applied


def make_panel_adj(panel_masked: HourlyPanel, adj_close: np.ndarray) -> HourlyPanel:
    """panel_adj: masked panel copy with adjusted close (all else identical)."""
    return HourlyPanel(
        hidx=panel_masked.hidx,
        slot_day=list(panel_masked.slot_day),
        slot_hour=np.array(panel_masked.slot_hour, copy=True),
        day_idx=np.array(panel_masked.day_idx, copy=True),
        close=adj_close,
        high=np.array(panel_masked.high, dtype=np.float64, copy=True),
        low=np.array(panel_masked.low, dtype=np.float64, copy=True),
        open=np.array(panel_masked.open, dtype=np.float64, copy=True),
        value=np.array(panel_masked.value, dtype=np.float64, copy=True),
        valid=np.array(panel_masked.valid, dtype=bool, copy=True),
        hbp=list(panel_masked.hbp),
        secids=list(panel_masked.secids),
    )


# ---------------------------------------------------------------------------
# M1 variants (same sign/window as raw screen; from-scratch implementation)
# ---------------------------------------------------------------------------

def _div_days(panel) -> dict:
    """per-name own trading days (UNIQUE slot_day where the name has a valid bar)."""
    days = np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day])
    valid = np.asarray(panel.valid, dtype=bool)
    secids = list(panel.secids)
    out = {}
    for c, s in enumerate(secids):
        out[s] = np.unique(days[valid[:, c]])
    return out


def build_m1_variants(panel, dividends: pd.DataFrame) -> dict:
    """Returns dict {variant: G (n,m) signed score}.  Mirror of raw-screen M1:
    pre [d_ex-5, d_ex-1] (M1a), post [d_ex+1, d_ex+3] (M1b); score = sign*|z|;
    z = (log10(yield) - mu)/sd, mu/sd over train events (d_ex <= 2023-09-12);
    yield = dnet/close on panel day d_ex-6 (NaN if absent); slot only if
    declared <= slot day; window days > 2025-04-23 cut."""
    div = dividends.copy()
    div = div[div["secid"].isin([str(s) for s in panel.secids])]
    div = div[(div["declared_date"].notna()) & (div["last_buy_date"].notna())]
    secids = list(panel.secids)
    col_of = {str(s): i for i, s in enumerate(secids)}
    slot_day = pd.DatetimeIndex([pd.Timestamp(d) for d in panel.slot_day])
    valid = np.asarray(panel.valid)
    close = np.asarray(panel.close, dtype=np.float64)
    own_days = _div_days(panel)

    events = []
    for r in div.itertuples(index=False):
        nm = str(r.secid)
        own = own_days.get(nm)
        if own is None or not len(own):
            continue
        col = col_of[nm]
        i = int(np.searchsorted(own, np.datetime64(pd.Timestamp(r.last_buy_date), "D"), side="left"))
        if i + 1 >= len(own):
            continue
        d_ex = own[i + 1]                                   # first own day after last_buy
        d_ex_i = int(np.searchsorted(own, d_ex, side="left"))
        ref_i = max(d_ex_i - 6, 0)
        ref_day = own[ref_i]
        si = int(np.flatnonzero(slot_day == pd.Timestamp(ref_day))[0]) \
            if (slot_day == pd.Timestamp(ref_day)).any() else None
        pre_price = close[si, col] if si is not None and np.isfinite(close[si, col]) else np.nan
        dnet = float(r.dividend_net) if pd.notna(r.dividend_net) else np.nan
        dyield = dnet / pre_price if (np.isfinite(pre_price) and pre_price > 0
                                      and np.isfinite(dnet)) else np.nan
        if not np.isfinite(dyield):
            continue
        if pd.Timestamp(d_ex) > MAX_PANEL_DAY:
            continue
        pre = own[max(d_ex_i - 5, 0):d_ex_i]                # 5 own days [-5,-1]
        post = own[d_ex_i + 1:d_ex_i + 4]                   # 3 own days [+1,+3]
        events.append({"name": nm, "col": col, "declared": pd.Timestamp(r.declared_date),
                       "d_ex": pd.Timestamp(d_ex), "pre": pre, "post": post,
                       "dyield": float(dyield)})

    tr_yields = np.array([e["dyield"] for e in events
                          if e["d_ex"] <= TRAIN_END], dtype=np.float64)
    if tr_yields.size >= 2:
        l = np.log10(tr_yields[tr_yields > 0])
        mu, sd = float(l.mean()), float(l.std(ddof=1))
        if not np.isfinite(sd) or sd <= 0.0:
            sd = 1.0
    else:
        mu, sd = 0.0, 1.0

    def _build(side_conv: float, pre: bool):
        G = np.full((panel.n, panel.m), np.nan, dtype=np.float64)
        for e in events:
            days = e["pre"] if pre else e["post"]
            if len(days) == 0:
                continue
            dz = (np.log10(e["dyield"]) - mu) / max(sd, 1e-9) if e["dyield"] > 0 else 0.0
            for d in days:
                d_ts = pd.Timestamp(d)
                if d_ts > MAX_PANEL_DAY or e["declared"] > d_ts:
                    continue
                sel = np.flatnonzero(slot_day == d_ts)
                if sel.size:
                    G[sel, e["col"]] = float(side_conv * abs(dz))
        return G

    return {
        "M1a_s": _build(-1.0, True),
        "M1a_l": _build(+1.0, True),
        "M1b_l": _build(+1.0, False),
        "M1b_s": _build(-1.0, False),
    }


# ---------------------------------------------------------------------------
# measurement (identical convention to raw: score=|G|, sides=sign(G))
# ---------------------------------------------------------------------------

def sides_from_G(G: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(G), np.sign(G), 0).astype(np.int64)


def measure(G: np.ndarray, panel_adj) -> dict:
    score = np.abs(np.asarray(G, dtype=np.float64))
    sides = sides_from_G(G)
    res = topk_ev_hit(panel_adj, score, sides, k=K_TOP, H=H_HORIZON,
                      cost_bp_rt=COST_BP_RT)
    per_year = res.get("per_year_net_bp") or {}
    years_pos = sum(1 for y in YEARS
                    if int(y) in per_year and
                    per_year.get(int(y)) is not None and per_year.get(int(y)) > 0.0)
    return {
        "n_bets": int(res["n_bets"]),
        "ev_bp_per_trade": res["ev_bp_per_trade"],
        "hit": res["hit"],
        "per_year_net_bp": {str(int(y)): round(float(v), 3) if v is not None else None
                            for y, v in per_year.items()},
        "years_pos": int(years_pos),
        "years_total": int(len(YEARS)),
        "k": int(res["k"]), "H": int(res["H"]), "cost_bp_rt": float(res["cost_bp_rt"]),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.time()
    print(f"script: {Path(__file__).resolve()}  sha256={sha256_of(Path(__file__).resolve())}")

    # battery panel (GBDT70 base) — do NOT mutate shared cache
    b = _load_module(BATTERY, "cand2_battery")
    b._SCORE_PATH = str(GBDT70_NPZ)
    b._shared.cache_clear()
    sh = b._shared()
    panel = sh["panel"]
    secids = list(panel.secids)
    G_base = np.asarray(sh["G"], dtype=np.float64)
    n, m = panel.n, panel.m

    # sanctuary: max panel day <= 2025-04-23, test never read
    unique_days_all = panel_unique_days(panel)
    panel_max_date = pd.Timestamp(unique_days_all.max()).date()
    assert panel_max_date <= MAX_PANEL_DAY.date(), f"panel > {MAX_PANEL_DAY.date()}: {panel_max_date}"
    print(f"PIT: panel_max_date={panel_max_date}  n_test_read=0  "
          f"n_slots={n}  n_names={m}  unique_days={len(unique_days_all)}")

    # universe shortable 73 (freeze G1)
    uni = json.loads(UNIVERSE_JSON.read_text(encoding="utf-8"))
    shortable = [str(s) for s in uni["shortable"]]
    assert len(shortable) == uni["n_shortable"] == 73, \
        f"shortable {len(shortable)} != 73"
    assert set(shortable) <= set(secids)
    print(f"universe shortable={len(shortable)}")

    # G3 mask (whitelist sha assert)
    g3 = _load_module(G3, "surge_g3")
    table = json.loads(WHITELIST_JSON.read_text(encoding="utf-8"))
    wl_sha = sha256_of(WHITELIST_JSON)
    assert wl_sha == WHITELIST_SHA256, f"whitelist sha {wl_sha} != {WHITELIST_SHA256}"
    m_events = g3.maskable_events(table, secids)
    eslots = g3.event_slots(secids, list(panel.slot_day), m_events)
    panel_masked = g3.masked_panel_copy(panel, eslots)
    print(f"mask: events={len(m_events)} slots_nulled={sum(ev['n'] for ev in eslots)} "
          f"whitelist_sha={wl_sha[:12]}…")

    # dividends + dividend-adjusted panel (add-back)
    div = pd.read_parquet(DIV_PARQUET)
    adj_close, applied = addback_close(
        np.asarray(panel_masked.close, dtype=np.float64),
        np.asarray(panel_masked.day_idx, dtype=np.int64),
        panel_masked.slot_day, secids, div, unique_days_all)
    panel_adj = make_panel_adj(panel_masked, adj_close)
    print(f"add-back: events applied={len(applied)} "
          f"(dnet>0 & declared/last_buy present & ex within panel)")

    # base (gbdt70) on panel_adj
    Gr_base = g3.restrict_columns(
        g3.mask_score_events(G_base, eslots), secids, shortable)
    base_row = measure(Gr_base, panel_adj)
    ev_base = base_row["ev_bp_per_trade"]
    assert ev_base is not None, "EV_base_adj = None"

    # M1 variants
    variants = build_m1_variants(panel, div)
    results = {}
    for vid, G_var in variants.items():
        Gr = g3.restrict_columns(
            g3.mask_score_events(G_var, eslots), secids, shortable)
        row = measure(Gr, panel_adj)
        results[vid] = row

    # ---- output -----------------------------------------------------------
    print("\n===== A1 (AMEND G4-1) dividend-adjusted numbers =====")
    print(f"EV_base_adj (gbdt70|shortable): ev_bp={ev_base}  "
          f"n_bets={base_row['n_bets']}  hit={base_row['hit']}  "
          f"years_pos={base_row['years_pos']}/{base_row['years_total']}")
    print(f"  per_year: {base_row['per_year_net_bp']}")
    for vid in ("M1a_s", "M1a_l", "M1b_l", "M1b_s"):
        r = results[vid]
        ev = r["ev_bp_per_trade"]
        delta = None if ev is None else round((ev - ev_base) / abs(ev_base) * 100.0, 2)
        print(f"{vid:6s}: ev_bp={ev}  n_bets={r['n_bets']}  hit={r['hit']}  "
              f"years_pos={r['years_pos']}/{r['years_total']}  "
              f"delta_vs_base={delta}%")
        print(f"       per_year={r['per_year_net_bp']}")

    out = {
        "kind": "A1 (AMEND G4-1) dividend-adjusted M1 family — from scratch",
        "ticket": TICKET, "script_sha256": sha256_of(Path(__file__).resolve()),
        "panel_max_date": str(panel_max_date), "n_test_read": 0,
        "whitelist_sha256": wl_sha, "n_addback_events": len(applied),
        "addback_events": applied,
        "universe_shortable": len(shortable),
        "EV_base_adj": base_row,
        "results": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = ROOT / ".tmp" / "ver_a1b_m1_adjusted_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                     encoding="utf-8")
    print("\nwrote", out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
