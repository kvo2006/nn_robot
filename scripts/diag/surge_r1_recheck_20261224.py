"""SURGE R1 — перепроверка плана (read-only, train/val, `test` не читается).

Что измеряет (judge v2 frozen, OOF-скор n1 `.tmp/hh_h2_n1_S_oof.npy`, панель
`.tmp/hg_hourly_300.parquet` + entry-table T+7′):
  A. база n1 H24/c48/SL2/TP4 (k=5) — воспроизведение 41.4/1.645/−4.77/−7.80/−17.78;
  B. потолок механики: оракул rank_pct_h8 при k=5/6/8/10 — проверка достижимости
     гейта T-20261217-54 (worst ≥ −3, maxDD ≥ −10) при разной диверсификации k;
  C. рычаги на том же скоре: k=8, allow-гейт часов (h10–14), порог |S−μ| q0.67;
  D. фронтир IC→EV: смеси n1 + λ·оракул (IC 0.06…0.35) при k=5 и k=20;
  E. per-trade симулятор (сверен с судьёй: контроль 44.2 против 41.4): ATR-масштаб
     стопов SL_i = max(2 %, k_sl·ATR20), TP ∈ {8 %, max(8 %, 2·SL), 4·SL} на тех же
     выбранных сделках n1 — EV и разбивка по годам.

Ограничение: E — это per-trade EV на фиксированном списке сделок (не портфель);
портфельный хвост с per-trade уровнями измеряет judge v4 (волна D0).
Выход: ``reports/surge-r1-recheck-20261224.json`` + ``.md`` (payload sha256).
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal import hh_harvest_judge as hhj

ROOT = Path(__file__).resolve().parents[2]
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
S_N1 = ROOT / ".tmp" / "hh_h2_n1_S_oof.npy"
DS = ROOT / "data" / "processed" / "datasets" / "df-h1-20261220"
OUT_JSON = ROOT / "reports" / "surge-r1-recheck-20261224.json"
OUT_MD = ROOT / "reports" / "surge-r1-recheck-20261224.md"
VAL_END = "2025-04-23"
R = 3


def load():
    panel = hj.build_hourly_panels(pd.read_parquet(CACHE_H))
    if pd.Timestamp(panel.hidx.max()).date() > pd.Timestamp(VAL_END).date():
        raise AssertionError("panel > VAL_END: test не читается")
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    S = np.load(S_N1)
    idx = pd.read_parquet(DS / "index.parquet")
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r", shape=(len(idx), len(fn)))
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r", shape=(len(idx), len(tn)))
    return panel, ep, S, idx, fn, tn, X, Y


def judge(panel, ep, S, k=5, geo=None, allow=None):
    g = dict(sl=0.02, tp_mult=4.0, H=24, wall_cap=48)
    if geo:
        g.update(geo)
    r = hhj.judge_hh(panel, np.array(S, dtype=np.float64, copy=True), entry_map=ep, signed=True,
                     k=int(k), liq=True, guards=True, allow=allow, warmup_days=hhj.WARMUP_DAYS, **g)
    rr = np.asarray([x["r"] for x in r.trade_geo]) * 1e4
    mm = r.metrics
    tpm = float(mm.get("trades_per_month") or 0.0)
    return dict(k=int(k), n=int(len(rr)), ev=round(float(rr.mean()), 1) if len(rr) else None,
                tpm=round(tpm, 2), nw=round(tpm / k, 2),
                mean=mm.get("monthly_mean_pct"), std=mm.get("monthly_std_pct"),
                p5=mm.get("monthly_p5_pct"), worst=mm.get("monthly_worst_pct"),
                maxdd=mm.get("max_drawdown_pct"), occ=round(float(np.mean(r.pos_counts)), 2))


def xrank(M):
    return pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(dtype=np.float32)


def rank_ic(score, target, min_names=20):
    rs = xrank(score)
    rt = xrank(target)
    ok = np.isfinite(rs) & np.isfinite(rt)
    n = ok.sum(1)
    nz = np.maximum(n, 1)
    x = np.where(ok, rs, 0).astype(np.float64)
    y = np.where(ok, rt, 0).astype(np.float64)
    dx = np.where(ok, x - (x.sum(1) / nz)[:, None], 0)
    dy = np.where(ok, y - (y.sum(1) / nz)[:, None], 0)
    ic = (dx * dy).sum(1) / np.sqrt(np.maximum((dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
    good = (n >= min_names) & ((dx * dx).sum(1) > 1e-9) & ((dy * dy).sum(1) > 1e-9)
    return round(float(np.nanmean(ic[good])), 4)


def zs(M):
    return (M - np.nanmean(M)) / np.nanstd(M)


def build_sim_inputs(panel, ep, idx, fn, X):
    n, m = panel.n, panel.m
    secids = list(panel.secids)
    O = np.asarray(panel.open)
    Hi = np.asarray(panel.high)
    Lo = np.asarray(panel.low)
    C = np.asarray(panel.close)
    valid = np.asarray(panel.valid)
    own = np.cumsum(valid.astype(np.int32), axis=0)
    atr = np.full((n, m), np.nan, dtype=np.float32)
    for c in range(m):
        si = np.flatnonzero(valid[:, c])
        if len(si) < 25:
            continue
        cl = C[si, c]
        prev = np.r_[cl[0], cl[:-1]]
        tr = np.maximum(Hi[si, c] - Lo[si, c],
                        np.maximum(np.abs(Hi[si, c] - prev), np.abs(Lo[si, c] - prev))) / prev
        atr[si, c] = pd.Series(tr).rolling(20, min_periods=8).mean().to_numpy()
    fi = {k_: i for i, k_ in enumerate(fn)}
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    lvm = np.full((n, m), np.nan, dtype=np.float32)
    lvm[slot, ncol] = np.asarray(X[:, fi["log_value"]], dtype=np.float32)
    med = np.full(m, np.nan)
    for c in range(m):
        v = lvm[:8000, c]
        if np.isfinite(v).any():
            med[c] = float(np.nanmedian(np.expm1(v)))
    liq = np.isfinite(med) & (med >= 3_000_000.0)
    return dict(O=O, Hi=Hi, Lo=Lo, C=C, valid=valid, own=own, atr=atr, secids=secids, liq=liq)


def sim_fixed_list(panel, ep, sim_inp, trades, k_sl=None, tp_mode="mult", tp_mult=4.0, H=24):
    """Per-trade EV на фиксированном списке (s0, col, sd); механика = judge v2."""
    sec, O, Hi, Lo, C, own, atr = (sim_inp["secids"], sim_inp["O"], sim_inp["Hi"], sim_inp["Lo"],
                                   sim_inp["C"], sim_inp["own"], sim_inp["atr"])
    n = panel.n
    ev, why_l, yr_l = [], [], []
    yr_slot = pd.DatetimeIndex(np.asarray(panel.hidx)).year.to_numpy()
    for s0, c, sd in trades:
        e = ep.get((sec[c], pd.Timestamp(panel.slot_day[s0]), int(panel.slot_hour[s0])))
        if e is None:
            continue
        if k_sl is None:
            SL = 0.02
        else:
            sg = atr[s0, c]
            if not np.isfinite(sg):
                continue
            SL = max(0.02, k_sl * sg)
        TP = tp_mult * SL if tp_mode == "mult" else (0.08 if tp_mode == "fixed" else max(0.08, 2.0 * SL))
        own0 = int(own[s0, c])
        lvl = e * (1 - sd * SL)
        tpp = e * (1 + sd * TP)
        x = None
        why = "time"
        for s in range(s0 + 1, n):
            lo, hi_, cl, op = Lo[s, c], Hi[s, c], C[s, c], O[s, c]
            if not (np.isfinite(lo) and np.isfinite(hi_)):
                continue
            over = (int(own[s, c]) - own0 >= H) or (s - s0 >= 2 * H)
            if sd == 1:
                if lo <= lvl:
                    x = op if (np.isfinite(op) and op < lvl) else lvl
                    why = "sl"
                elif hi_ >= tpp:
                    x = op if (np.isfinite(op) and op > tpp) else tpp
                    why = "tp"
                elif over:
                    x = cl
                    why = "time"
            else:
                if hi_ >= lvl:
                    x = op if (np.isfinite(op) and op > lvl) else lvl
                    why = "sl"
                elif lo <= tpp:
                    x = op if (np.isfinite(op) and op < tpp) else tpp
                    why = "tp"
                elif over:
                    x = cl
                    why = "time"
            if x is not None and np.isfinite(x):
                break
        if x is None or not np.isfinite(x):
            continue
        ev.append(sd * (x / e - 1.0))
        why_l.append(why)
        yr_l.append(yr_slot[s0])
    a = np.asarray(ev) * 1e4
    yrs = np.asarray(yr_l)
    return dict(n=int(len(a)), ev_gross=round(float(a.mean()), 1) if len(a) else None,
                mix={w: int(sum(1 for q in why_l if q == w)) for w in ("sl", "tp", "time")},
                by_year={int(y): [int((yrs == y).sum()), round(float(a[yrs == y].mean()), 1)]
                         for y in np.unique(yrs)})


def main() -> int:
    panel, ep, S, idx, fn, tn, X, Y = load()
    n, m = panel.n, panel.m
    hs = np.asarray(panel.slot_hour)
    out: dict = {"probe": "surge-r1-recheck-20261224", "val_end": VAL_END, "n_test_rows": 0}

    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    ret24 = np.full((n, m), np.nan, dtype=np.float32)
    ret24[slot, ncol] = np.asarray(Y[:, tn.index("ret_net_h24")], dtype=np.float32)
    orc = np.full((n, m), np.nan, dtype=np.float64)
    orc[slot, ncol] = np.asarray(Y[:, tn.index("rank_pct_h8")], dtype=np.float64)

    # A. база
    out["A_base_k5"] = judge(panel, ep, S, k=5)
    out["A_ic_n1"] = rank_ic(S, ret24)
    print("A", json.dumps(out["A_base_k5"], ensure_ascii=False), "IC", out["A_ic_n1"])

    # B. потолок механики (оракул) при разном k
    out["B_oracle"] = {f"k{k}": judge(panel, ep, orc, k=k) for k in (5, 6, 8, 10)}
    for kk, v in out["B_oracle"].items():
        print("B", kk, json.dumps(v, ensure_ascii=False))

    # C. рычаги на скоре n1
    h1014 = (hs >= 10) & (hs <= 14)
    dev = np.abs(S - np.nanmean(np.where(np.isfinite(S), S, np.nan), axis=1, keepdims=True))
    thr = np.nanquantile(dev, 0.67)
    S_thr = np.where(dev >= thr, S, np.nan)
    out["C_levers"] = {
        "k8": judge(panel, ep, S, k=8),
        "allow_h10_14_k5": judge(panel, ep, S, k=5, allow=h1014),
        "thr_dev_q67_k5": judge(panel, ep, S_thr, k=5),
    }
    for kk, v in out["C_levers"].items():
        print("C", kk, json.dumps(v, ensure_ascii=False))

    # D. фронтир IC -> EV (смеси n1 + lam*oracle)
    zn = zs(np.where(np.isfinite(S), S, np.nan))
    zo = zs(np.where(np.isfinite(orc), orc, np.nan))
    fr = []
    for lam in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0):
        Sb = np.where(np.isfinite(S) & np.isfinite(orc), zn + lam * zo, np.nan)
        icv = rank_ic(Sb, ret24)
        for k in (5, 20):
            r = judge(panel, ep, Sb, k=k)
            fr.append(dict(lam=lam, ic=icv, k=k, ev=r["ev"], nw=r["nw"], mean=r["mean"],
                           std=r["std"], p5=r["p5"], worst=r["worst"], maxdd=r["maxdd"]))
    out["D_frontier"] = fr
    for r in fr:
        print("D", json.dumps(r, ensure_ascii=False))

    # E. per-trade симулятор: контроль + ATR-масштаб на тех же сделках n1
    r0 = hhj.judge_hh(panel, np.array(S, dtype=np.float64, copy=True), entry_map=ep, signed=True,
                      k=5, liq=True, guards=True, warmup_days=hhj.WARMUP_DAYS,
                      sl=0.02, tp_mult=4.0, H=24, wall_cap=48)
    hcol = {s: i for i, s in enumerate(panel.secids)}
    trades = [(int(g["s0"]), hcol[g["secid"]], int(g["sd"])) for g in r0.trade_geo]
    si = build_sim_inputs(panel, ep, idx, fn, X)
    out["E_sim"] = {
        "control_fixed_SL2_TP8": sim_fixed_list(panel, ep, si, trades, k_sl=None, tp_mode="mult", tp_mult=4.0),
        "atr2_TP8": sim_fixed_list(panel, ep, si, trades, k_sl=2.0, tp_mode="fixed"),
        "atr2_TPmax8_2SL": sim_fixed_list(panel, ep, si, trades, k_sl=2.0, tp_mode="max"),
        "atr2_TP4SL": sim_fixed_list(panel, ep, si, trades, k_sl=2.0, tp_mode="mult", tp_mult=4.0),
        "atr3_TP8": sim_fixed_list(panel, ep, si, trades, k_sl=3.0, tp_mode="fixed"),
    }
    for kk, v in out["E_sim"].items():
        print("E", kk, json.dumps(v, ensure_ascii=False))

    payload = json.dumps(out, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    out["payload_sha256"] = sha
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# SURGE R1 — перепроверка плана (2026-12-24)", "",
             f"- **Payload SHA256:** `{sha}`",
             "- **Данные:** OOF-скор n1 (`.tmp/hh_h2_n1_S_oof.npy`) на `df-h1-20261220`, панель "
             "`.tmp/hg_hourly_300.parquet`, entry-table T+7′; `test` не читался (n_test=0).",
             f"- **IC n1 vs ret_net_h24:** {out['A_ic_n1']}", "",
             "## A. База (judge v2, k=5, H24/c48/SL2/TP4)", "```json",
             json.dumps(out["A_base_k5"], ensure_ascii=False), "```",
             "## B. Потолок механики — оракул rank_pct_h8 при разном k", "```json",
             json.dumps(out["B_oracle"], ensure_ascii=False, indent=1), "```",
             "## C. Рычаги на скоре n1", "```json",
             json.dumps(out["C_levers"], ensure_ascii=False, indent=1), "```",
             "## D. Фронтир IC → EV (смеси n1 + λ·оракул)", "```json",
             json.dumps(fr, ensure_ascii=False, indent=1), "```",
             "## E. Per-trade симулятор (контроль ≡ judge-механика; ATR-масштаб на тех же сделках)", "```json",
             json.dumps(out["E_sim"], ensure_ascii=False, indent=1), "```"]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("payload_sha256 =", sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


