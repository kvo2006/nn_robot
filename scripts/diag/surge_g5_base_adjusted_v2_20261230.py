"""Шаг A (v2, исправленный): канон-книга судьи v5 на dividend-adjusted цене.

Что исправлено против v1 (`surge_g5_base_adjusted_20261230.py`, отозван как артефакт):
 1. ДАТА ex-дня: `last_buy_date` = фактический ex-день до перехода MOEX на T+1 (2019-01…2023-07),
    и СЛЕДУЮЩИЙ торговый день — с 2023-08 (эмпирика: 62-64 % совпадений по гэпу до перехода, 56-62 %
    по следующему дню после). Порог `EX_SWITCH = 2023-08-01`.
 2. МУЛЬТИПЛИКАТИВНАЯ back-adjustment (total-return индекс): фактор
    f_i = (P_prev_i − D_i)/P_prev_i применяется ко ВСЕМ барам ДО ex-дня (P_prev — сырой close
    последнего бара перед ex-днем). Аддитивный add-back `P+D` искажает доходности и SL/TP-уровни
    пропорционально накопленному дивиденду (медиана 40 %, p90 71 % цены).
 3. Вместе с ценами масштабируется карта входа `ep` (fill × F[slot, col]) и пересчитывается ATR.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\surge_g5_base_adjusted_v2_20261230.py --out reports\\g5-base-adjusted-v2-20261230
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
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"
ORACLE_NPZ = ROOT / "reports" / "surge-b0-book-target-20261228-oracle.S.npz"
FX_PARQUET = ROOT / "data" / "raw" / "moex_iss" / "candles" / "RUN-20261128-211210-3fe426b" / "USDRUBF" / "1m.parquet"
EX_SWITCH = pd.Timestamp("2023-08-01")     # до: ex = last_buy_date; после: ex = след. торг. день


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dividend_events(div_df, secids, panel, fx_daily: dict | None = None):
    """События: {col, dnet, ex_rank, ex_day, rule} + статистика.

    Фиксы v2.1: (a) USD-дивиденды конвертируются в RUB по курсу ex-дня (USDRUBF, 2022-04+); без курса —
        событие пропускается (счётчик usd_skipped); (b) точные дубли (secid, last_buy_date, dnet) отбрасываются;
        (c) события до первого дня панели помечаются pre_panel и не участвуют.
    """
    col_of = {str(s): i for i, s in enumerate(secids)}
    slot_day_np = np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
                             dtype="datetime64[D]")
    day_idx = np.asarray(panel.day_idx, dtype=np.int64)
    uniq = np.unique(slot_day_np)
    out, seen = [], set()
    st = dict(dup_dropped=0, pre_panel=0, usd_converted=0, usd_skipped=0, post_panel=0)
    for r in div_df.itertuples(index=False):
        col = col_of.get(str(r.secid))
        if col is None:
            continue
        dnet = float(r.dividend_net) if pd.notna(r.dividend_net) else float("nan")
        if not (np.isfinite(dnet) and dnet > 0):
            continue
        if pd.isna(r.last_buy_date):
            continue
        key = (str(r.secid), str(r.last_buy_date), round(dnet, 6))
        if key in seen:
            st["dup_dropped"] += 1
            continue
        seen.add(key)
        lb_ts = pd.Timestamp(r.last_buy_date)
        lb = np.datetime64(lb_ts, "D")
        if lb < uniq[0]:
            st["pre_panel"] += 1
            continue
        if lb_ts < EX_SWITCH:
            i = int(np.searchsorted(uniq, lb, side="left"))      # ex = сам last_buy_date
            rule = "same_day"
        else:
            i = int(np.searchsorted(uniq, lb, side="right"))     # ex = след. торг. день
            rule = "next_day"
        if i >= len(uniq):
            st["post_panel"] += 1
            continue
        ex_day = uniq[i]
        hit = np.flatnonzero(slot_day_np == ex_day)
        if not hit.size:
            continue
        cur = str(getattr(r, "currency", "") or "").lower()
        if cur == "usd":
            rate = (fx_daily or {}).get(ex_day)
            if rate is None:
                st["usd_skipped"] += 1
                continue
            dnet = dnet * float(rate)
            st["usd_converted"] += 1
        out.append(dict(col=int(col), dnet=float(dnet), ex_rank=int(day_idx[hit[0]]),
                        ex_day=str(ex_day), rule=rule))
    out.sort(key=lambda e: (e["col"], e["ex_rank"]))
    return out, st


def load_fx_daily(path: Path) -> dict:
    """Курс USD/RUB по дням (USDRUBF 1m -> последний close дня; 2022-04-26+)."""
    d = pd.read_parquet(path, columns=["begin", "close"])
    ts = pd.to_datetime(d["begin"]).dt.tz_convert(None).dt.normalize()
    s = d.assign(day=ts.to_numpy().astype("datetime64[D]")).groupby("day")["close"].last()
    return {k: float(v) for k, v in s.items()}


def build_mult_adjusted(pm, panel, secids, div_df, fx_daily=None):
    """Back-adjustment: P_adj(t) = P(t) · Π_{ex_i > t} (1 − D_i / P_prev_i)."""
    from nn_robot.signal.hg_hourly_judge import HourlyPanel

    events, ev_stats = dividend_events(div_df, secids, panel, fx_daily)
    day_idx = np.asarray(panel.day_idx, dtype=np.int64)
    C = np.asarray(panel.close, dtype=np.float64)
    F = np.ones((panel.n, panel.m), dtype=np.float64)
    n_skipped, rules = 0, {"same_day": 0, "next_day": 0}
    for e in events:
        c, r = int(e["col"]), int(e["ex_rank"])
        pre = np.flatnonzero((day_idx < r) & np.isfinite(C[:, c]))
        if not pre.size:
            n_skipped += 1
            continue
        p_prev = float(C[pre[-1], c])                 # сырой close последнего бара до ex-дня
        if not (p_prev > e["dnet"] > 0):
            n_skipped += 1
            continue
        f = (p_prev - e["dnet"]) / p_prev
        F[day_idx < r, c] *= f
        rules[e["rule"]] += 1

    def _scale(X):
        X = np.asarray(X, dtype=np.float64)
        return np.where(np.isfinite(X), X * F, np.nan)

    panel_adj = HourlyPanel(
        hidx=pm.hidx, slot_day=list(pm.slot_day),
        slot_hour=np.array(pm.slot_hour, copy=True), day_idx=np.array(pm.day_idx, copy=True),
        close=_scale(pm.close), high=_scale(pm.high), low=_scale(pm.low), open=_scale(pm.open),
        value=np.array(pm.value, dtype=np.float64, copy=True),
        valid=np.array(pm.valid, copy=True), hbp=list(pm.hbp), secids=list(pm.secids),
    )
    audit = {
        "events_stats": ev_stats,
        "n_events": int(len(events)), "n_events_applied": int(len(events) - n_skipped),
        "n_skipped": int(n_skipped), "rules": rules, "ex_switch": str(EX_SWITCH.date()),
        "adjust": "multiplicative back-adjustment f=(P_prev−D)/P_prev для баров до ex-дня",
        "f_min": round(float(F.min()), 4), "n_names_adjusted": int(np.sum(F.min(axis=0) < 1.0 - 1e-12)),
    }
    return panel_adj, F, audit


def scale_entry_map(ep: dict, panel, F: np.ndarray):
    """ep_adj[(secid, day, hour)] = fill × F[slot, col]."""
    col_of = {str(s): i for i, s in enumerate(panel.secids)}
    slot_of = {}
    for s in range(panel.n):
        slot_of[(pd.Timestamp(panel.slot_day[s]), int(panel.slot_hour[s]))] = s
    out, n_miss = {}, 0
    for (nm, day, hour), fill in ep.items():
        s = slot_of.get((pd.Timestamp(day), int(hour)))
        c = col_of.get(str(nm))
        if s is None or c is None:
            n_miss += 1
            out[(nm, day, hour)] = fill
            continue
        out[(nm, day, hour)] = float(fill) * float(F[s, c])
    return out, int(n_miss)


def exday_gap_audit(pnl, events) -> dict:
    """Медиана кросс-секционно-очищенного гэпа на ex-дне (доля цены): до/после аджаста."""
    C = np.asarray(pnl.close, dtype=np.float64)
    O = np.asarray(pnl.open, dtype=np.float64)
    day_idx = np.asarray(pnl.day_idx, dtype=np.int64)
    uniq_d = np.unique(day_idx)
    first_of_day = {int(d): int(np.flatnonzero(day_idx == d)[0]) for d in uniq_d}
    res = []
    for e in events:
        c, r = int(e["col"]), int(e["ex_rank"])
        if r not in first_of_day:
            continue
        s_ex = first_of_day[r]
        prev = np.flatnonzero((day_idx < r) & np.isfinite(C[:, c]))
        if not prev.size or not np.isfinite(O[s_ex, c]):
            continue
        s_prev = int(prev[-1])
        d_prev = day_idx[s_prev]
        gaps = []
        for cc in np.flatnonzero(np.isfinite(C[s_prev, :])):
            nxt = np.flatnonzero((day_idx > d_prev) & np.isfinite(O[:, cc]))
            if nxt.size:
                gaps.append(O[nxt[0], cc] / C[s_prev, cc] - 1.0)
        if len(gaps) < 5:
            continue
        res.append(O[s_ex, c] / C[s_prev, c] - 1.0 - float(np.median(gaps)))
    res = np.asarray(res, dtype=float)
    return {"n": int(res.size),
            "median_gap": round(float(np.median(res)), 5) if res.size else None,
            "mean_gap": round(float(np.mean(res)), 5) if res.size else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Шаг A v2: канон-книга на dividend-adjusted (mult) цене")
    ap.add_argument("--out", default="reports/g5-base-adjusted-v2-20261230")
    args = ap.parse_args()
    t0 = time.time()

    g3 = load_module(G3, "surge_g3")
    g4s = load_module(G4S, "surge_g4_screen")
    b = g4s.load_battery()
    g4s.load_a1()
    sh = g4s.load_shared(b)
    panel = sh["panel"]
    secids = list(panel.secids)
    g4s.audit_panel(panel)
    shortable = g4s.load_universe_shortable()
    wl_sha, m_events, eslots, n_mask_slots, pm = g4s.build_mask(g3, secids, panel)

    div = pd.read_parquet(DIV_PARQUET)
    div["dividend_net"] = pd.to_numeric(div["dividend_net"], errors="coerce")
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    fx_daily = load_fx_daily(FX_PARQUET)
    panel_adj, F, adj_audit = build_mult_adjusted(pm, panel, secids, div_panel, fx_daily)
    ep_adj, n_miss = scale_entry_map(sh["ep"], panel, F)
    sh_adj = dict(sh)
    sh_adj["ep"] = ep_adj
    sh_adj["panel"] = panel_adj
    sh_adj["atr"] = b._compute_atr(panel_adj)

    ev, _ev_stats = dividend_events(div_panel, secids, panel, fx_daily)
    gap_audit = {"raw": exday_gap_audit(pm, ev), "adjusted": exday_gap_audit(panel_adj, ev)}

    scores = {"gbdt70": np.asarray(sh["G"], dtype=np.float64)}
    scores["oracle_Ybook"] = np.asarray(np.load(ORACLE_NPZ)["G"], dtype=np.float64)
    res_all: dict = {}
    for name, G in scores.items():
        thr = b.gate_threshold(sh, G, g3.CFG["q"])
        Gdep = g3.mask_score_events(b.mask_gate(G, thr), eslots)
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
    omega_raw = round(res_all["gbdt70|raw"]["r_w_bp"] / res_all["oracle_Ybook|raw"]["r_w_bp"] * 100.0, 2)
    omega_adj = round(res_all["gbdt70|adjusted"]["r_w_bp"] / res_all["oracle_Ybook|adjusted"]["r_w_bp"] * 100.0, 2)
    delta = {
        "mean_adj_minus_raw": round(res_all["gbdt70|adjusted"]["mean_pct"] - res_all["gbdt70|raw"]["mean_pct"], 3),
        "rw_adj_minus_raw_bp": round(res_all["gbdt70|adjusted"]["r_w_bp"] - res_all["gbdt70|raw"]["r_w_bp"], 2),
        "omega_raw": omega_raw, "omega_adj": omega_adj,
        "oracle_mean_adj_minus_raw": round(
            res_all["oracle_Ybook|adjusted"]["mean_pct"] - res_all["oracle_Ybook|raw"]["mean_pct"], 3),
    }
    out = dict(kind="PLAN-20261230 rev.4 step A v2 — canon book on dividend-adjusted (multiplicative) price",
               cfg=g3.CFG, universe="shortable 73", whitelist_sha256=wl_sha, n_mask_slots=int(n_mask_slots),
               adj_audit=adj_audit, exday_gap_audit=gap_audit, ep_keys_unmapped=int(n_miss), delta=delta,
               results=res_all, n_test_read=0, elapsed_s=round(time.time() - t0, 1),
               script_sha256=sha256_of(Path(__file__)), div_sha256=sha256_of(DIV_PARQUET))
    payload = json.dumps(out, sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    outp = ROOT / (args.out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# Шаг A v2 — канон-книга на dividend-adjusted (мультипликативная back-adjustment) цене", "",
          f"payload `{out['payload_sha256']}` · n_test=0 · CPU {out['elapsed_s']} с · shortable 73 · "
          f"маска G3 ({n_mask_slots} слотов)", "",
          f"Аджаст: {adj_audit['n_events_applied']} событий (правило ex: {adj_audit['rules']}), "
          f"имена с аджастом: {adj_audit['n_names_adjusted']}, f_min {adj_audit['f_min']}; гэп на ex-дне "
          f"(медиана, доля цены): raw {gap_audit['raw']['median_gap']} → adj "
          f"{gap_audit['adjusted']['median_gap']} (n {gap_audit['adjusted']['n']})", "",
          "| скор | цена | mean %/мес | r_w бп | T | c бп | EV бп | Ω % | maxDD | n |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, st in res_all.items():
        nm, tag = key.split("|")
        om = (omega_raw if tag == "raw" else omega_adj) if nm == "gbdt70" else ""
        md.append(f"| {nm} | {tag} | {st['mean_pct']} | {st['r_w_bp']} | {st['turnover_T_Nav_per_month']} | "
                  f"{st['c_bp']} | {st['ev_bp']} | {om} | {st['maxDD']} | {st['n']} |")
    md += ["", f"Δ (adjusted − raw): mean {delta['mean_adj_minus_raw']:+.3f} %/мес · "
               f"r_w {delta['rw_adj_minus_raw_bp']:+.2f} бп · Ω {omega_raw} → {omega_adj} %", ""]
    (ROOT / (args.out + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    print("delta", json.dumps(delta, ensure_ascii=False))
    print("gap_audit", json.dumps(gap_audit, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
