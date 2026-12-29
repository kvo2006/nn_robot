"""G4-1 (AMEND, PLAN-20261229-goal3): corrected M1 (dividend windows) on
dividend-adjusted hourly close.

Решение AMEND (TRIALS, зарегистрировано): RAW-версия M1 в G4
(`surge_g4_screen_20261229.py`) дала артефакт, потому что forward-возвраты
считались по сырому close без поправки на дивиденд: механический гэп в ex-день
(-dividend) попадал в H=8 форвард пре-эк-ставок и создавал фантомный «шорт с
дивиденда» (M1a_s raw EV +50.8 бп — артефакт, а не эдж). Здесь измерение всех
вариантов M1 (и базы gbdt70) делается на **dividend-adjusted** hourly-цене:
add-back `+dividend_net` ко всем барам от ex-дня (total-return экран), OHLC/valid
и маска G3 сохраняются.

Гипотеза/планка — как в G4, но база становится `EV_base_adj` (gbdt70 на
adjusted-цене):
`PASS = (EV ≥ EV_base_adj×1.15 И EV ≥ 30 бп) ИЛИ EV ≥ 60 бп`, И годы ≥5/7
(mean EV года > 0), И FDR BH по семейству M1 (4 варианта) ≤ 0.10.
p = доля sign-перестановок с EV ≥ факт (B=N_PERM≥100) — как в G4.

ПЕРЕИСПОЛЬЗОВАНИЕ (как G3/G4-screen):
- маска G3: `surge_g3_canon_20261229.py` (maskable_events, event_slots,
  masked_panel_copy, mask_score_events, restrict_columns, WHITELIST_SHA256
  `1557d99c…`, TRAIN_END=2023-09-12, MAX_PANEL_DAY=2025-04-23);
- панель 153: `surge_cand2_accept_20261228::_shared()["panel"]`;
- вселенная shortable 73: `RUN-20261228-g1/universe.json`;
- база: `reports/surge-cand3-gbdt70.S.npz` (ключ G);
- метрика: `nn_robot.data.hg_d3_metrics.topk_ev_hit` (k=5, H=8, cost 14.5 бп RT);
- дивиденды: `data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet`;
- «сырая» версия для сравнения: `reports/g4-screen-20261229.json`.

Порядок построения:
1. Канон-маска G3 (6 событий / 87 слотов) -> `panel_masked` (NaN на слотах
   split/consolidation сохранены).
2. `adj_close[i,col] = masked_close[i,col] + Σ(dividend_net);` события
   (secid в панели, dividend_net>0, ex-день в day_idx панели):
   `ex = следующий торговый день после last_buy_date по day_idx панели`
   (первый панельный день > last_buy_date); событие аджaстит бары с
   `day_idx >= ex_rank` И `declared_date <= слот-день` (PIT-гейт).
   У других имён (не из маски) ex-дни НЕ маскированы -> аджастятся.
3. Измерение: score=|Gr|, sides=sign(Gr), где
   `Gr = restrict(mask_score_events(G_var, eslots), secids, shortable)`
   на `panel_adj` (topk_ev_hit сам берёт panel.close).

Варианты (знак/окно зафиксированы пре-регом, те же, что RAW):
M1a_l +1 long / M1a_s −1 short (окно [−5,−1]);
M1b_l +1 long / M1b_s −1 short (окно [+1,+3]);
score = |z|(yield) с train-префиксом ≤ 2023-09-12, иначе NaN.

OOF: параметры M1 — только по train-префиксу/прошлым барам; никакой подгонки по
валидационному хвосту. `test`/заповедник (≥ 2025-04-24) не читается
(assert по max дню панели, n_test=0, ADR-0044).

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_g4_m1_adjusted_20261229.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.signal.hg_hourly_judge import HourlyPanel

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G4_SCREEN = ROOT / "scripts" / "diag" / "surge_g4_screen_20261229.py"
G3_SCRIPT = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
BATTERY_SCRIPT = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
A1_SCRIPT = ROOT / "scripts" / "diag" / "surge_a1_accept_20261227.py"

GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"
UNIVERSE_JSON = ROOT / "data" / "reference" / "tradable_universe" / "RUN-20261228-g1" / "universe.json"
WHITELIST_JSON = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"
RAW_REPORT = ROOT / "reports" / "g4-screen-20261229.json"

TICKET = "T-20261229-116"            # пре-рег G4 (screen part) + AMEND G4-1
K_TOP = 5
H_HORIZON = 8
COST_BP_RT = 14.5
N_PERM = 100
SEED = 20261229
FDR_ALPHA = 0.10

YEARS = list(range(2019, 2026))
YEARS_MIN = 5

WHITELIST_SHA256 = "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")
TRAIN_END = pd.Timestamp("2023-09-12")

# вариант -> label (те же знак/окно, что RAW)
VARIANTS = [
    ("M1a_s", "M1a pre-ex [−5,−1] short"),
    ("M1a_l", "M1a pre-ex [−5,−1] long"),
    ("M1b_l", "M1b post-ex [+1,+3] long"),
    ("M1b_s", "M1b post-ex [+1,+3] short"),
]


# ---------------------------------------------------------------------------
# чистая механика adjusted-close (unit-тестируется, без тяжёлых данных)
# ---------------------------------------------------------------------------

def _slot_days(panel):
    """(slot_day_np, day_idx) — сорт. массив дат слотов и их ранги (обе "D")."""
    slot_day_np = np.asarray(
        [np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
        dtype="datetime64[D]")
    return slot_day_np, np.asarray(panel.day_idx, dtype=np.int64)


def dividend_adjust_events(div_df: pd.DataFrame, secids, panel) -> list:
    """События add-back: (col, dnet, ex_rank, declared).

    ex = первый панельный торговый день СТРОГО ПОСЛЕ last_buy_date (по sorted
    уникальным панельным дням, т.е. по day_idx панели). Пропускаются события:
    secid вне панели, dividend_net<=0/NaN, нет declared/last_buy, ex за гранью
    панели. Возвращает стабильно отсортированный список dict."""
    col_of = {str(s): i for i, s in enumerate(secids)}
    slot_day_np, day_idx = _slot_days(panel)
    uniq_days = np.unique(slot_day_np)          # sorted уникальные торг. дни
    out: list[dict] = []
    for r in div_df.itertuples(index=False):
        nm = str(r.secid)
        col = col_of.get(nm)
        if col is None:
            continue
        dnet = float(r.dividend_net) if pd.notna(r.dividend_net) else float("nan")
        if not (np.isfinite(dnet) and dnet > 0):
            continue
        if pd.isna(r.declared_date) or pd.isna(r.last_buy_date):
            continue
        lb = np.datetime64(pd.Timestamp(r.last_buy_date), "D")
        ex_i = int(np.searchsorted(uniq_days, lb, side="right"))
        if ex_i >= len(uniq_days):
            continue                       # ex за гранью панели
        ex_day = uniq_days[ex_i]
        hit = np.flatnonzero(slot_day_np == ex_day)
        if not hit.size:
            continue
        out.append({
            "col": int(col),
            "dnet": float(dnet),
            "ex_rank": int(day_idx[hit[0]]),
            "declared": np.datetime64(pd.Timestamp(r.declared_date), "D"),
        })
    out.sort(key=lambda e: (e["col"], e["ex_rank"], e["declared"].astype("datetime64[D]")))
    return out


def compute_addback(events: list, panel, n: int, m: int) -> np.ndarray:
    """A[n,m]: сумма dividend_net по событиям, у которых ex_rank ≤ day_idx слота
    И declared_date ≤ слот-день (PIT-гейт). Без событий — нули."""
    slot_day_np, day_idx = _slot_days(panel)
    A = np.zeros((int(n), int(m)), dtype=np.float64)
    for e in events:
        mask = day_idx >= int(e["ex_rank"])
        if mask.any():
            mask &= (np.datetime64(e["declared"], "D") <= slot_day_np)
            A[mask, int(e["col"])] += float(e["dnet"])
    return A


def build_adjusted_panel(pm: HourlyPanel, secids, panel: HourlyPanel,
                         div_df: pd.DataFrame):
    """(panel_adj, audit) — копия замаскированной панели `pm` с close=adj_close.

    adj_close[i,col] = masked_close[i,col] + Σ dividend_net (события с
    ex_rank ≤ day_idx[i] и declared ≤ слот-день). NaN маски G3 сохраняются
    (NaN + a = NaN); у имён вне маски ex-дни аджастятся. OHLC/valid как в pm."""
    events = dividend_adjust_events(div_df, secids, panel)
    A = compute_addback(events, panel, panel.n, panel.m)
    C = np.array(pm.close, dtype=np.float64, copy=True)
    adj_close = np.where(np.isfinite(C), C + A, np.nan)
    panel_adj = HourlyPanel(
        hidx=pm.hidx, slot_day=list(pm.slot_day),
        slot_hour=np.array(pm.slot_hour, copy=True),
        day_idx=np.array(pm.day_idx, copy=True),
        close=adj_close,
        high=np.array(pm.high, copy=True), low=np.array(pm.low, copy=True),
        open=np.array(pm.open, copy=True),
        value=np.array(pm.value, dtype=np.float64, copy=True),
        valid=np.array(pm.valid, copy=True),
        hbp=list(pm.hbp), secids=list(pm.secids),
    )
    affected = {int(e["col"]) for e in events}
    audit = {
        "n_events_adjust": int(len(events)),
        "n_affected_names": int(len(affected)),
        "affected_names": sorted(str(secids[c]) for c in affected),
        "affected_slots": int((np.isfinite(C) & (A > 0)).sum()),
        "dnet_sum_units": round(float(np.nansum(A)), 2),
        "ex_basis": "первый панельный торг. день после last_buy_date (day_idx панели)",
        "pit_gate": "declared_date <= слот-день",
        "mask_nan_preserved": bool(np.allclose(
            np.isnan(adj_close), np.isnan(C))),
    }
    assert audit["mask_nan_preserved"], "маска G3 сломана при add-back"
    return panel_adj, audit


# ---------------------------------------------------------------------------
# загрузка shared/канон (переиспользуем G4 screen -> G3 -> батарея)
# ---------------------------------------------------------------------------

def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_g4s():
    return load_module(G4_SCREEN, "surge_g4_screen")


def load_g3():
    return load_module(G3_SCRIPT, "surge_g3")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001
        return "unknown"


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(x) for x in o]
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def main() -> int:
    ap = argparse.ArgumentParser(
        description="G4-1 (AMEND): corrected M1 screen on dividend-adjusted close")
    ap.add_argument("--out", default="reports/g4-m1-adjusted-20261229")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    args = ap.parse_args()
    n_perm = max(int(args.n_perm), 100)
    t0 = time.time()

    g4s = load_g4s()                       # переиспользуем measure/placebo/FDR/...
    g3 = load_g3()
    b = g4s.load_battery()
    g4s.load_a1()
    sh = g4s.load_shared(b)
    panel = sh["panel"]
    secids = list(panel.secids)
    n, m = panel.n, panel.m

    a = g4s.audit_panel(panel)
    shortable = g4s.load_universe_shortable()
    assert {str(s) for s in shortable} <= {str(s) for s in secids}, "shortable вне панели"

    wl_sha, m_events, eslots, n_mask_slots, pm = g4s.build_mask(g3, secids, panel)

    # --- adjusted-панель (macка G3 + add-back дивидендов) --------------------
    div = pd.read_parquet(DIV_PARQUET)
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    panel_adj, adj_audit = build_adjusted_panel(pm, secids, panel, div_panel)

    # --- база gbdt70 |shortable на adjusted-цене ------------------------------
    G_base = np.asarray(sh["G"], dtype=np.float64)
    Gr_base = g3.restrict_columns(g3.mask_score_events(G_base, eslots), secids, shortable)
    base_row = g4s.measure(Gr_base, panel_adj)
    ev_base_adj = base_row["ev_bp_per_trade"]
    assert ev_base_adj is not None, "EV_base_adj = None (нет сделок базы по top-k)"

    # --- варианты M1 (те же построение/окно, что RAW) -------------------------
    mech = g4s.build_m1(panel)
    variant_ids = [vid for vid, _ in VARIANTS]
    results = {"EV_base_adj": {
        **base_row,
        "n_finite_score_cells": int(np.isfinite(Gr_base).sum()),
        "delta_ev_rel_pct": 0.0,
        "years_pos": g4s.year_positive_count(base_row["per_year_net_bp"]),
        "years_total": len(YEARS),
        "years_ge_5_of_7": g4s.year_positive_count(base_row["per_year_net_bp"]) >= YEARS_MIN,
        "p_value": None, "fdr_sig": None, "family": None, "verdict": "BASE",
    }}
    p_values = {}
    for vid in variant_ids:
        G_mech = mech[vid]
        Gm = g3.mask_score_events(G_mech, eslots)
        Gr = g3.restrict_columns(Gm, secids, shortable)
        row = g4s.measure(Gr, panel_adj)
        ev = row["ev_bp_per_trade"]
        nf = int(np.isfinite(Gr).sum())
        pv = g4s._placebo_p(panel_adj, Gr, ev, n_perm, g4s._stable_seed(vid))
        p_values[vid] = pv
        results[vid] = {
            **row,
            "n_finite_score_cells": nf,
            "delta_ev_rel_pct": round((ev - ev_base_adj) / abs(ev_base_adj) * 100.0, 3)
                                if ev is not None else None,
            "years_pos": g4s.year_positive_count(row["per_year_net_bp"]),
            "years_total": len(YEARS),
            "years_ge_5_of_7": g4s.year_positive_count(row["per_year_net_bp"]) >= YEARS_MIN,
            "p_value": round(pv, 4),
            "n_perm": int(n_perm), "seed": int(SEED),
            "fdr_sig": None, "family": "M1",
        }

    # --- FDR BH по семейству M1 (4 варианта) ----------------------------------
    ps = [p_values[v] for v in variant_ids]
    sig_arr, n_sig, q_min = g4s.family_fdr(ps)
    for k, vid in enumerate(variant_ids):
        results[vid]["fdr_sig"] = bool(sig_arr[k])
    fdr_m1 = {
        "n": len(variant_ids),
        "n_sig": int(n_sig),
        "q_bh_min": round(q_min, 4),
        "p_values": {vid: results[vid]["p_value"] for vid in variant_ids},
        "pass_le_010": bool(n_sig > 0 and q_min <= FDR_ALPHA),
        "sig_variants": [vid for vid, sg in zip(variant_ids, sig_arr) if sg],
    }

    # --- планка + сравнение raw vs adjusted -----------------------------------
    raw = json.loads(RAW_REPORT.read_text(encoding="utf-8"))["results"]
    comparison = {}
    for vid in variant_ids:
        r = results[vid]
        ev = r["ev_bp_per_trade"]
        rw = raw.get(vid) or {}
        raw_ev = rw.get("ev_bp_per_trade")
        raw_n = int(rw.get("n_bets", 0))
        comparison[vid] = {
            "raw_ev_bp": round(float(raw_ev), 3) if raw_ev is not None else None,
            "raw_n_bets": raw_n,
            "delta_ev_bp_vs_raw": round(float(ev) - float(raw_ev), 3)
                                  if ev is not None and raw_ev is not None else None,
            "delta_ev_rel_vs_raw_pct": round((ev - float(raw_ev)) / abs(float(raw_ev)) * 100.0, 3)
                                       if ev is not None and raw_ev is not None
                                       and abs(float(raw_ev)) > 1e-9 else None,
            "note": "adjusted убирает мех. гэп ex-дня из H=8 форварда "
                    "(raw M1a_s +50.8 бп — артефакт close без поправки)",
        }
        if ev is None:
            r["verdict"] = "NOT-RUN"
            continue
        r["verdict"] = g4s.plank_verdict(float(ev), float(ev_base_adj),
                                         int(r["years_pos"]), bool(r["fdr_sig"]))
        r["bar_ev"] = round(float(max(ev_base_adj * 1.15, 30.0)), 2)

    n_pass = sum(1 for v in variant_ids if results[v]["verdict"] == "PASS")

    summary = {
        "n_variants": len(variant_ids), "n_pass": int(n_pass),
        "ev_base_adj_bp": round(float(ev_base_adj), 3),
        "plank": "PASS = (EV≥EV_base_adj*1.15 И EV≥30 бп) ИЛИ EV≥60 бп, И годы≥5/7, "
                 "И FDR BH (M1, 4) ≤0.10",
        "overall_verdict": "PASS" if n_pass >= 1 else "FAIL",
    }

    out = {
        "kind": "G4-1 AMEND: corrected M1 (dividend windows) on dividend-adjusted close "
                "(PLAN-20261229-goal3)",
        "ticket": TICKET, "universe": "shortable 73 (freeze G1)",
        "metric": f"topk_ev_hit k={K_TOP} H={H_HORIZON} cost={COST_BP_RT}bp RT "
                  f"(panel.close = dividend-adjusted)",
        "mask": "canon-mask G3 (split/consolidation whitelist) + dividend add-back",
        "audit": {
            **a,
            "whitelist_sha256": wl_sha,
            "mask_events": m_events,
            "mask_slots_total": int(n_mask_slots),
            "adjustment": adj_audit,
            "git_sha": git_rev(),
            "script_sha256": sha256_of(Path(__file__).resolve()),
            "g4_screen_sha256": sha256_of(G4_SCREEN),
            "data_sources": {
                "panel": "surge_cand2_accept_20261228::_shared (hg_hourly_300, ≤2025-04-23)",
                "score_base": str(GBDT70_NPZ.relative_to(ROOT)),
                "dividends": str(DIV_PARQUET.relative_to(ROOT)),
                "universe": str(UNIVERSE_JSON.relative_to(ROOT)),
                "whitelist": str(WHITELIST_JSON.relative_to(ROOT)),
                "raw_screen": str(RAW_REPORT.relative_to(ROOT)),
            },
        },
        "fdr_M1": _py(fdr_m1),
        "comparison_raw_vs_adjusted": _py(comparison),
        "results": _py(results),
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    payload = json.dumps({k: v for k, v in out.items()
                          if k not in ("generated_utc", "elapsed_s")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / (args.out + ".md")).write_text(
        "\n".join(_render_md(out, ev_base_adj, results, comparison, fdr_m1)) + "\n",
        encoding="utf-8")

    print(f"payload_sha256 {out['payload_sha256']}")
    print(f"EV_base_adj {ev_base_adj:.3f} bp · n_bets {base_row['n_bets']} "
          f"(raw EV_base {raw['EV_base']['ev_bp_per_trade']} bp)")
    for vid in variant_ids:
        r = results[vid]
        ev = r["ev_bp_per_trade"]
        c = comparison[vid]
        print(f"  {vid:6s} {r['verdict']:7s} n={r['n_bets']:6d} EV={ev if ev is None else round(ev,2)} bp "
              f"Δvs_raw={c['delta_ev_bp_vs_raw']} bp p={r['p_value']} yrs={r['years_pos']}/7 "
              f"fdr={r['fdr_sig']}")
    print("overall:", summary["overall_verdict"])
    return 0


def _render_md(out, ev_base_adj, results, comparison, fdr_m1) -> list:
    md = [
        "# G4-1 (AMEND) — корректный экран M1 (дивидендные окна) на dividend-adjusted цене",
        f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 "
        f"(панель ≤ 2025-04-23) · CPU {out['elapsed_s']} s · metric `topk_ev_hit` "
        f"k=5/H=8/cost 14.5 бп RT на adjusted close · universe shortable 73 · "
        f"канон-маска G3 (whitelist `{out['audit']['whitelist_sha256'][:8]}…`) + add-back дивидендов",
        "",
        f"**EV_base_adj = {ev_base_adj:.3f} бп/сделку** (gbdt70|shortable на adjusted, "
        f"n_bets={out['results']['EV_base_adj']['n_bets']}). "
        "Планка PASS: `(EV ≥ EV_base_adj×1.15 И EV ≥ 30 бп) ИЛИ EV ≥ 60 бп` И годы ≥5/7 "
        "И FDR BH (M1, 4) ≤0.10.",
        "",
        "| вариант | мех. | n_bets | EV adj бп | Δrel vs base | hit | prec@k | годы>0/7 | p | fdr.sig | вердикт |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    md.append(f"| EV_base_adj | gbdt70-база (справочно) | {out['results']['EV_base_adj']['n_bets']} | "
              f"{ev_base_adj:.3f} | 0.0 | {out['results']['EV_base_adj']['hit']} | "
              f"{out['results']['EV_base_adj']['precision_k']} | "
              f"{out['results']['EV_base_adj']['years_pos']}/7 | — | — | BASE |")
    for vid, lbl in VARIANTS:
        r = results[vid]
        ev = r.get("ev_bp_per_trade")
        evs = "—" if ev is None else f"{ev:.3f}"
        dlt = "—" if r.get("delta_ev_rel_pct") is None else f"{r['delta_ev_rel_pct']:+.1f}"
        md.append(f"| {vid} | {lbl} | {r['n_bets']} | {evs} | {dlt} | "
                  f"{r.get('hit', '—')} | {r.get('precision_k', '—')} | "
                  f"{r['years_pos']}/{r['years_total']} | {r.get('p_value', '—')} | "
                  f"{r.get('fdr_sig', '—')} | {r['verdict']} |")
    md += ["", "## RAW vs ADJUSTED (для каждого варианта)", "",
           "| вариант | n_bets | EV raw бп | EV adj бп | ΔEV adj−raw бп | Δrel % | примечание |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for vid, lbl in VARIANTS:
        c = comparison[vid]
        r = results[vid]
        ev = r.get("ev_bp_per_trade")
        evs = "—" if ev is None else f"{ev:.3f}"
        rel = "—" if c.get("delta_ev_rel_vs_raw_pct") is None \
            else f"{c['delta_ev_rel_vs_raw_pct']:+.1f}"
        d = "—" if c.get("delta_ev_bp_vs_raw") is None else f"{c['delta_ev_bp_vs_raw']:+.2f}"
        md.append(f"| {vid} | {r['n_bets']} | {c['raw_ev_bp']} | {evs} | {d} | {rel} | {c['note']} |")
    md += ["", "## FDR BH семейство M1 (α=0.10)",
           f"- n {fdr_m1['n']} · n_sig {fdr_m1['n_sig']} · q_bh_min {fdr_m1['q_bh_min']} · "
           f"pass≤0.10: {fdr_m1['pass_le_010']} · sig: {', '.join(fdr_m1['sig_variants']) or '—'}",
           "",
           "## Аудит",
           f"- n_test_read = {out['audit']['n_test_read']} · panel_max_date `{out['audit']['panel_max_date']}`",
           f"- whitelist sha256 `{out['audit']['whitelist_sha256']}`",
           f"- adjustment: {json.dumps(out['audit']['adjustment'], ensure_ascii=False)}",
           f"- script sha256 `{out['audit']['script_sha256'][:12]}…` · "
           f"g4_screen sha256 `{out['audit']['g4_screen_sha256'][:12]}…` · "
           f"git `{out['audit']['git_sha'][:8]}…`",
           "",
           "## Итог",
           f"- overall: **{out['summary']['overall_verdict']}** — "
           + (f"есть вариант M1 с ΔEV≥+15 % (к базе adj) устойчиво → G4 продолжается."
              if out["summary"]["n_pass"] >= 1
              else "ни один вариант M1 не прошёл планку на adjusted-цене → честный FAIL "
                   "с числом (kill-гейт G4 ветвь §4a); raw M1a_s был артефактом close.")]
    return md


if __name__ == "__main__":
    raise SystemExit(main())
