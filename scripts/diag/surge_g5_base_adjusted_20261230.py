"""Шаг A (PLAN-20261230 рев.4): канон-книга судьи v5 на DIVIDEND-ADJUSTED цене.

Вопрос один: чему равна база (gbdt70, judge v5 risk_cap_nav=True, k=4/dec .65/floor −2 %/q .85) на
U_shortable 73, если цены скорректированы на дивиденды (add-back `+dividend_net` ко всем барам от ex-дня,
PIT-гейт `declared_date <= слот-день`), при сохранённой маске корп. действий G3?

Корректируются ВСЕ уровни панели (open/high/low/close) И карта входа `ep` — иначе SL/TP-уровни остались бы
на сырых ценах и книга была бы несогласованной. Контроль — та же книга на сырой цене (канон G3).

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_g5_base_adjusted_20261230.py --out reports\\g5-base-adjusted-20261230
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
G3 = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
G4S = ROOT / "scripts" / "diag" / "surge_g4_screen_20261229.py"
G4M1 = ROOT / "scripts" / "diag" / "surge_g4_m1_adjusted_20261229.py"
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"
ORACLE_NPZ = ROOT / "reports" / "surge-b0-book-target-20261228-oracle.S.npz"
GBDT_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"
TRAIN_END = pd.Timestamp("2023-09-12")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_adjusted_all(pm, panel, secids, div_df, g4m1):
    """Панель и карта входа, скорректированные на дивиденды (add-back от ex-дня).

    Возвращает (panel_adj, A, audit). A[n,m] — сумма dividend_net (PIT-гейт declared <= слот-день).
    """
    from nn_robot.signal.hg_hourly_judge import HourlyPanel

    events = g4m1.dividend_adjust_events(div_df, secids, panel)
    A = g4m1.compute_addback(events, panel, panel.n, panel.m)

    def _adj(X):
        X = np.array(X, dtype=np.float64, copy=True)
        return np.where(np.isfinite(X), X + A, np.nan)

    panel_adj = HourlyPanel(
        hidx=pm.hidx, slot_day=list(pm.slot_day),
        slot_hour=np.array(pm.slot_hour, copy=True),
        day_idx=np.array(pm.day_idx, copy=True),
        close=_adj(pm.close), high=_adj(pm.high), low=_adj(pm.low), open=_adj(pm.open),
        value=np.array(pm.value, dtype=np.float64, copy=True),
        valid=np.array(pm.valid, copy=True), hbp=list(pm.hbp), secids=list(pm.secids),
    )
    affected = {int(e["col"]) for e in events}
    audit = {
        "n_events_adjust": int(len(events)),
        "n_affected_names": int(len(affected)),
        "affected_slots": int((np.isfinite(pm.close) & (A > 0)).sum()),
        "dnet_sum_units": round(float(np.nansum(A)), 2),
        "ex_basis": "первый панельный торг. день после last_buy_date (day_idx панели)",
        "pit_gate": "declared_date <= слот-день",
        "adjusted_fields": ["close", "high", "low", "open", "ep.fill"],
    }
    return panel_adj, A, audit


def adjust_entry_map(ep: dict, panel, A: np.ndarray):
    """ep_adj[(secid, day, hour)] = fill + A[slot, col] (та же карта слотов)."""
    col_of = {str(s): i for i, s in enumerate(panel.secids)}
    slot_of = {}
    for s in range(panel.n):
        key = (pd.Timestamp(panel.slot_day[s]), int(panel.slot_hour[s]))
        assert key not in slot_of, f"дубль слота {key}"
        slot_of[key] = s
    out, n_miss = {}, 0
    for (nm, day, hour), fill in ep.items():
        s = slot_of.get((pd.Timestamp(day), int(hour)))
        c = col_of.get(str(nm))
        if s is None or c is None:
            n_miss += 1
            out[(nm, day, hour)] = fill
            continue
        out[(nm, day, hour)] = float(fill) + float(A[s, c])
    return out, int(n_miss)


def main() -> int:
    ap = argparse.ArgumentParser(description="Шаг A: канон-книга на dividend-adjusted цене")
    ap.add_argument("--out", default="reports/g5-base-adjusted-20261230")
    args = ap.parse_args()
    t0 = time.time()

    g3 = load_module(G3, "surge_g3")
    g4s = load_module(G4S, "surge_g4_screen")
    g4m1 = load_module(G4M1, "surge_g4m1")
    b = g4s.load_battery()
    g4s.load_a1()
    sh = g4s.load_shared(b)                       # gbdt70 score: sh["G"]
    panel = sh["panel"]
    secids = list(panel.secids)
    g4s.audit_panel(panel)                        # fail-fast: панель <= 2025-04-23 (заповедник не тронут)
    shortable = g4s.load_universe_shortable()     # 73, assert внутри
    wl_sha, m_events, eslots, n_mask_slots, pm = g4s.build_mask(g3, secids, panel)

    div = pd.read_parquet(DIV_PARQUET)
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    panel_adj, A, adj_audit = build_adjusted_all(pm, panel, secids, div_panel, g4m1)
    ep_adj, n_miss = adjust_entry_map(sh["ep"], panel, A)
    sh_adj = dict(sh)
    sh_adj["ep"] = ep_adj
    sh_adj["panel"] = panel_adj
    # ATR — дробный TR/prev (ADR-0049/0052): на adjusted-панели он без див-гэпа на ex-дне;
    # для согласованности SL-уровней считаем ATR от той же цены, что и книга.
    sh_adj["atr"] = b._compute_atr(panel_adj)

    scores = {"gbdt70": np.asarray(sh["G"], dtype=np.float64)}
    scores["oracle_Ybook"] = np.asarray(np.load(ORACLE_NPZ)["G"], dtype=np.float64)

    res_all: dict = {}
    for name, G in scores.items():
        assert G.shape == (panel.n, panel.m), f"{name}: shape {G.shape} != {(panel.n, panel.m)}"
        thr = b.gate_threshold(sh, G, g3.CFG["q"])
        Gdep = b.mask_gate(G, thr)
        Gdep = g3.mask_score_events(Gdep, eslots)
        Gu = g3.restrict_columns(Gdep, secids, shortable)
        for tag, pnl, shx in (("raw", pm, sh), ("adjusted", panel_adj, sh_adj)):
            res = g3._judge(b, shx, pnl, g3.CFG, Gu, True)
            st = g3._book_stats(res, shx)
            st["n_test"] = int(res.audit["n_test_in_aggregates"])
            st["n_mask_entry_violations"] = len(
                g3.mask_entry_violations(res.trade_geo, shx["hidx_dt"], eslots))
            res_all[f"{name}|{tag}"] = st
            print(f"{name}|{tag}: mean {st['mean_pct']} r_w {st['r_w_bp']} T {st['turnover_T_Nav_per_month']} "
                  f"c {st['c_bp']} DD {st['maxDD']} n {st['n']}")

    def _rw(k):
        return res_all[k]["r_w_bp"]

    omega_raw = round(_rw("gbdt70|raw") / _rw("oracle_Ybook|raw") * 100.0, 2)
    omega_adj = round(_rw("gbdt70|adjusted") / _rw("oracle_Ybook|adjusted") * 100.0, 2)
    delta = {
        "mean_adj_minus_raw": round(res_all["gbdt70|adjusted"]["mean_pct"] - res_all["gbdt70|raw"]["mean_pct"], 3),
        "rw_adj_minus_raw_bp": round(res_all["gbdt70|adjusted"]["r_w_bp"] - res_all["gbdt70|raw"]["r_w_bp"], 2),
        "omega_raw": omega_raw, "omega_adj": omega_adj,
        "oracle_mean_adj_minus_raw": round(
            res_all["oracle_Ybook|adjusted"]["mean_pct"] - res_all["oracle_Ybook|raw"]["mean_pct"], 3),
    }
    out = dict(
        kind="PLAN-20261230 rev.4 step A — canon book on dividend-adjusted price (judge v5 risk_cap_nav=True)",
        cfg=g3.CFG, universe="shortable 73", whitelist_sha256=wl_sha, n_mask_slots=int(n_mask_slots),
        adj_audit=adj_audit, ep_keys_unmapped=int(n_miss), delta=delta,
        results=res_all, n_test_read=0, elapsed_s=round(time.time() - t0, 1),
        script_sha256=sha256_of(Path(__file__)), div_sha256=sha256_of(DIV_PARQUET),
    )
    payload = json.dumps(out, sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# Шаг A — канон-книга judge v5 на dividend-adjusted цене (PLAN-20261230 рев.4)", "",
          f"payload `{out['payload_sha256']}` · n_test_read=0 · CPU {out['elapsed_s']} с · "
          f"shortable 73 · whitelist `{wl_sha[:12]}…` (маска G3: {n_mask_slots} слотов)", "",
          f"Коррекция: {adj_audit['n_events_adjust']} событий / {adj_audit['n_affected_names']} имён / "
          f"{adj_audit['affected_slots']} слотов; скорректированы {', '.join(adj_audit['adjusted_fields'])}; "
          f"ep-ключей вне сетки: {n_miss}", "",
          "| скор | цена | mean %/мес | r_w бп | T | c бп | EV бп | Ω % | maxDD | n |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, st in res_all.items():
        nm, tag = key.split("|")
        om = (omega_raw if tag == "raw" else omega_adj) if nm == "gbdt70" else ""
        md.append(f"| {nm} | {tag} | {st['mean_pct']} | {st['r_w_bp']} | {st['turnover_T_Nav_per_month']} | "
                  f"{st['c_bp']} | {st['ev_bp']} | {om} | {st['maxDD']} | {st['n']} |")
    md += ["", f"Δ (adjusted − raw): mean {delta['mean_adj_minus_raw']:+.3f} %/мес · "
               f"r_w {delta['rw_adj_minus_raw_bp']:+.2f} бп · Ω {omega_raw} → {omega_adj} % · "
               f"оракул Δmean {delta['oracle_mean_adj_minus_raw']:+.3f}", ""]
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    print("delta", json.dumps(delta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
