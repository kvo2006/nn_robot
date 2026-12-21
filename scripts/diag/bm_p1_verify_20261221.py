"""BM-P1 — верификация выводов плана PLAN-20261221u «BIGMOVE-1H» (2026-12-21, CPU).

Проверяет четыре утверждения, на которых держится план (до траты GPU-бюджета):

A. **Nested-геометрия:** выбор геометрии judge v2 по train-части OOF (≤2023-09-12) —
   даёт ли он ΔEV на val-части (≥2023-09-13) или +24 бп были перебором 9 точек.
B. **Магнитуда ex ante:** работает ли rv_1m (PIT, кросс-секционный ранг) как гейт
   «торгуем только там, где ждём крупное движение» — ΔEV и Δnw×EV на книге.
C. **Дешёвые ex-ante гейты:** EV по часу входа и по стороне (long/short) на выбранной точке.
D. **Ёмкость вселенной:** сколько имён 1m-лейка имеют ≥ 1000 торг. дней ≤ VAL_END и
   медианный минутный оборот ≥ 3 млн ₽ (расширение 153u → 300u как рычаг nw/EV).

Детерминированно, без RNG, `test` (≥ 2025-04-24) не читается (guard по VAL_END).
Запуск: .\\scripts\\run.ps1 scripts/diag/bm_p1_verify_20261221.py
Выход: reports/bm-p1-20261221.{json,md}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.data.hg_hourly import VAL_END  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402

DS = ROOT / "data/processed/datasets/df-h1-20261220"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
S_B1 = ROOT / ".tmp" / "hh_h2_b1_S_oof.npy"
S_N1 = ROOT / ".tmp" / "hh_h2_n1_S_oof.npy"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT_JSON = ROOT / "reports" / "bm-p1-20261221.json"
OUT_MD = ROOT / "reports" / "bm-p1-20261221.md"

TRAIN_END = pd.Timestamp("2023-09-12 23:00")
COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
MIN_TRADES_SELECT = 100          # селекционный порог (объявлен до прогона)
VAL_START_TS = pd.Timestamp("2023-09-13 00:00")

GEOMS = (
    ("H8/c16/SL2/TP2", dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0)),
    ("H8/c16/SL2/TP3", dict(H=8, wall_cap=16, sl=0.02, tp_mult=3.0)),
    ("H8/c16/SL2/TP4", dict(H=8, wall_cap=16, sl=0.02, tp_mult=4.0)),
    ("H16/c32/SL2/TP2", dict(H=16, wall_cap=32, sl=0.02, tp_mult=2.0)),
    ("H16/c32/SL2/TP3", dict(H=16, wall_cap=32, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("H24/c48/SL2/TP3", dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("H8/c16/SL1/TP4", dict(H=8, wall_cap=16, sl=0.01, tp_mult=4.0)),
)
GATES = (0.50, 0.70, 0.80, 0.90)


def load_all() -> dict:
    d = {}
    man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    idx = pd.read_parquet(DS / "index.parquet")
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    fmeta = man["files"]["features.raw"]
    X = np.memmap(DS / "features.raw", dtype=np.dtype(fmeta["dtype"]), mode="r",
                  shape=tuple(fmeta["shape"]))
    h = pd.read_parquet(CACHE_H)
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    liq = hhj.train_liquidity_mask(panel)
    d.update(idx=idx, fn=fn, tn=tn, X=X, panel=panel, ep=ep, liq=liq)
    return d


def seg_book(panel, ep, S: np.ndarray, geo: dict, *, s_lo: int, s_hi: int,
             k: int = 5) -> dict:
    """Книга judge v2 на сегменте слотов [s_lo, s_hi) (скор вне сегмента = NaN)."""
    Sm = np.full(S.shape, np.nan)
    Sm[s_lo:s_hi] = S[s_lo:s_hi]
    r = hhj.judge_hh(panel, Sm, entry_map=ep, signed=True, k=k, liq=True, guards=True,
                     warmup_days=WARMUP_DAYS,
                     start=(None if s_lo == 0 else int(s_lo)), **geo)
    g = [t for t in r.trade_geo if s_lo <= int(t["s0"]) < s_hi]
    rr = np.asarray([t["r"] for t in g], dtype=float)
    n = int(len(rr))
    months = int(len(np.unique(panel.hidx[s_lo:s_hi].to_period("M").astype(str))))
    tpm = n / max(months, 1)
    nw = tpm / float(k)
    ev = float(rr.mean() * 1e4) if n else float("nan")
    ev_net = ev - COST_RT_BP
    s_eq = pd.Series(r.eq[s_lo:s_hi], index=panel.hidx[s_lo:s_hi]).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna() if len(s_eq) else pd.Series(dtype=float)
    dd = float((s_eq / s_eq.cummax() - 1.0).min()) if len(s_eq) else float("nan")
    return {
        "ev_gross_bp": round(ev, 1) if n else None,
        "se_ev_bp": round(float(pol.se_ev_bp(rr)), 2) if n else None,
        "trades": n, "months": months, "trades_per_month": round(tpm, 2),
        "nw_free": round(nw, 2),
        "nwxev_net_pct": round(nw * ev_net / 100.0, 3) if n else None,
        "mean_pct": round(float(mret.mean() * 100), 3) if len(mret) else None,
        "p5_pct": round(float(mret.quantile(0.05) * 100), 2) if len(mret) else None,
        "worst_pct": round(float(mret.min() * 100), 2) if len(mret) else None,
        "maxDD_pct": round(dd * 100, 2) if np.isfinite(dd) else None,
        "exit_mix": dict(pd.Series([t["why"] for t in g]).value_counts().to_dict()) if n else {},
        "trades_raw": g,
    }


def section_nested(panel, ep, scores, s_val: int) -> dict:
    out: dict = {"val_start_slot": int(s_val), "rows": {}}
    for name, S in scores.items():
        rows = []
        for gname, geo in GEOMS:
            tr = seg_book(panel, ep, S, geo, s_lo=0, s_hi=s_val)
            va = seg_book(panel, ep, S, geo, s_lo=s_val, s_hi=panel.n)
            tr.pop("trades_raw")
            va.pop("trades_raw")
            rows.append({"geom": gname, "train": tr, "val": va})
        sel_tr = max((r for r in rows if r["train"]["trades"] >= MIN_TRADES_SELECT),
                     key=lambda r: r["train"]["nwxev_net_pct"])
        sel_va = max((r for r in rows if r["val"]["trades"] >= MIN_TRADES_SELECT),
                     key=lambda r: r["val"]["nwxev_net_pct"])
        out["rows"][name] = {
            "grid": rows,
            "selected_on_train": sel_tr["geom"],
            "train_nwxev_of_selected": sel_tr["train"]["nwxev_net_pct"],
            "val_nwxev_of_selected": sel_tr["val"]["nwxev_net_pct"],
            "val_ev_of_selected": sel_tr["val"]["ev_gross_bp"],
            "selected_on_val": sel_va["geom"],
            "coincide": bool(sel_tr["geom"] == sel_va["geom"]),
        }
    return out


def rv_rank_matrix(panel, d) -> np.ndarray:
    """Кросс-секционный ранг-pct ``rv_1m`` по слоту (PIT, df-h1 → панель)."""
    idx, fn, X = d["idx"], d["fn"], d["X"]
    j = fn.index("rv_1m")
    rv = np.asarray(X[:, j], dtype=np.float64)
    slot = idx["slot_row"].to_numpy(dtype=np.int64)
    rk = pd.Series(rv).groupby(pd.Series(slot)).rank(pct=True).to_numpy()
    M = np.full((panel.n, panel.m), np.nan)
    M[slot, idx["name_col"].to_numpy(dtype=np.int64)] = rk
    return M


def section_gate(panel, ep, scores, M_rv, geos: dict) -> dict:
    out = {}
    for name, S in scores.items():
        for gname, geo in geos.items():
            rows = []
            base = seg_book(panel, ep, S, geo, s_lo=0, s_hi=panel.n)
            rows.append({"gate": "none", **{k: v for k, v in base.items()
                                            if k != "trades_raw"}})
            for q in GATES:
                Sg = np.where(M_rv >= q, S, np.nan)
                b = seg_book(panel, ep, Sg, geo, s_lo=0, s_hi=panel.n)
                rows.append({"gate": f"rv>={q:.2f}",
                             **{k: v for k, v in b.items() if k != "trades_raw"}})
            out[f"{name} {gname}"] = rows
    return out


def section_hour_side(panel, ep, S, geo: dict, k: int = 5) -> dict:
    b = seg_book(panel, ep, S, geo, s_lo=0, s_hi=panel.n)
    g = b.pop("trades_raw")
    df = pd.DataFrame([{"r": t["r"], "s0": int(t["s0"]), "sd": int(t["sd"])} for t in g])
    df["hour"] = [int(panel.slot_hour[int(s)]) for s in df["s0"]]
    by_hour = {int(h): {"n": int(len(x)), "ev_bp": round(float(x["r"].mean() * 1e4), 1)}
               for h, x in df.groupby("hour")}
    by_side = {("long" if int(sd) == 1 else "short"):
               {"n": int(len(x)), "ev_bp": round(float(x["r"].mean() * 1e4), 1)}
               for sd, x in df.groupby("sd")}
    return {"book": b, "by_hour": by_hour, "by_side": by_side}


def section_tail_floor(panel, ep, S, geo: dict, k: int = 5) -> dict:
    """Хвост книги и «жёсткий месячный пол» (clip месячных) + бета к EW-рынку.

    Оценка пола — clip(monthly, floor): идеализация «закрыть всё и в кэш до конца
    месяца»; точная механика — judge v3 (ADR-0048, волна B1).
    """
    b = seg_book(panel, ep, S, geo, s_lo=0, s_hi=panel.n)
    g = b.pop("trades_raw")
    r = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=k, liq=True, guards=True,
                     warmup_days=WARMUP_DAYS, **geo)
    eq = pd.Series(r.eq, index=panel.hidx).dropna()
    me = eq.resample("ME").last().dropna().pct_change().dropna()
    C = panel.close
    with np.errstate(invalid="ignore"):
        mkt = pd.Series(np.nanmean(C[1:] / C[:-1] - 1.0, axis=1), index=panel.hidx[1:])
    ret = eq.pct_change().dropna()
    mm = mkt.reindex(ret.index)
    m = ret.notna() & mm.notna()
    x, y = mm[m].to_numpy(), ret[m].to_numpy()
    beta = float(np.polyfit(x, y, 1)[0])
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    out = {"book": b, "months": int(len(me)),
           "monthly_mean": round(float(me.mean() * 100), 2),
           "monthly_sigma": round(float(me.std() * 100), 2),
           "p5": round(float(me.quantile(0.05) * 100), 2),
           "worst": round(float(me.min() * 100), 2),
           "beta_ew": round(beta, 3), "r2_ew": round(r2, 4),
           "sd_slot_pct": round(float(ret.std() * 100), 3),
           "n_months_below_-3pct": int((me < -0.03).sum()),
           "floors": {}, "segments": {}}
    for fl in (-0.02, -0.025, -0.03):
        cl = me.clip(lower=fl)
        out["floors"][f"{fl*100:.1f}%"] = {
            "mean": round(float(cl.mean() * 100), 2),
            "p5": round(float(cl.quantile(0.05) * 100), 2),
            "worst": round(float(cl.min() * 100), 2),
            "hit": int((me < fl).sum())}
    cut = pd.Timestamp("2023-09-30")
    for lab, sub in (("train", me[me.index <= cut]), ("val", me[me.index > cut])):
        cl = sub.clip(lower=-0.025)
        out["segments"][lab] = {
            "months": int(len(sub)), "mean": round(float(sub.mean() * 100), 2),
            "sigma": round(float(sub.std() * 100), 2),
            "worst": round(float(sub.min() * 100), 2),
            "mean_floor_2.5": round(float(cl.mean() * 100), 2),
            "hit_floor_2.5": int((sub < -0.025).sum())}
    return out


def section_universe(candles: Path) -> dict:
    rows = []
    for p in sorted(candles.glob("*/1m.parquet")):
        try:
            d = pd.read_parquet(p, columns=["begin", "value"])
        except Exception:
            continue
        t = pd.to_datetime(d["begin"], utc=True)
        day = t.dt.tz_convert("Europe/Moscow").dt.tz_localize(None).dt.normalize()
        m = day <= pd.Timestamp(VAL_END)
        if not m.any():
            continue
        rows.append({"secid": p.parent.name, "n_days": int(day[m].nunique()),
                     "first": str(day[m].min().date()), "last": str(day[m].max().date()),
                     "value_med": float(d["value"][m].median())})
    df = pd.DataFrame(rows)
    return {
        "n_names_1m": int(len(df)),
        "n_ge_1000d": int((df["n_days"] >= 1000).sum()),
        "n_ge_500d": int((df["n_days"] >= 500).sum()),
        "n_ge_1000d_val_ge_1m": int(((df["n_days"] >= 1000) & (df["value_med"] >= 1e6)).sum()),
        "n_ge_1000d_val_ge_3m": int(((df["n_days"] >= 1000) & (df["value_med"] >= 3e6)).sum()),
        "days_p50": int(df["n_days"].median()),
        "value_med_p50_rub": round(float(df["value_med"].median()), 0),
    }


def payload_sha(res: dict) -> str:
    core = {k: v for k, v in res.items() if k not in ("timing_s", "payload_sha256")}
    return hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True)
                          .encode("utf-8")).hexdigest()


def build_md(res: dict) -> str:
    L = ["# BM-P1 — верификация выводов BIGMOVE-1H (2026-12-21)", "",
         f"- Команда: `.\\scripts\\run.ps1 scripts/diag/bm_p1_verify_20261221.py`; "
         f"payload `{res['payload_sha256']}`; `test` не читался; время {res['timing_s']} с; "
         f"val_start_slot {res['nested']['val_start_slot']} из {res['n_slots']}.", ""]
    N = res["nested"]
    L += ["## A. Nested-выбор геометрии (выбор по train ≤2023-09-12, оценка по val ≥2023-09-13)",
          "", "| скор | геометрия | EVg train | nw×EVnet train | EVg val | nw×EVnet val | "
          "trades val | mean val | p5 | worst | maxDD |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in N["rows"].items():
        sel = r["selected_on_train"]
        for g in r["grid"]:
            mark = "**" if g["geom"] == sel else ""
            t, v = g["train"], g["val"]
            L.append(f"| {name} | {mark}{g['geom']}{mark} | {t['ev_gross_bp']} | "
                     f"{t['nwxev_net_pct']} | {v['ev_gross_bp']} | {v['nwxev_net_pct']} | "
                     f"{v['trades']} | {v['mean_pct']} | {v['p5_pct']} | {v['worst_pct']} | "
                     f"{v['maxDD_pct']} |")
        L += ["", f"- **{name}:** выбор по train → **{r['selected_on_train']}** "
                  f"(val EV {r['val_ev_of_selected']} бп, val nw×EVnet {r['val_nwxev_of_selected']} %/мес); "
                  f"выбор по val → {r['selected_on_val']}; совпал: **{r['coincide']}**.", ""]
    G = res["gate"]
    L += ["## B. Магнитуда ex ante: гейт по кросс-секционному рангу rv_1m (PIT)", "",
          "| скор+геометрия | гейт | EVg бп | nw_free | nw×EVnet %/мес | trade/мес | mean % | p5 | worst | maxDD |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, rows in G.items():
        for b in rows:
            L.append(f"| {key} | {b['gate']} | {b['ev_gross_bp']} | {b['nw_free']} | "
                     f"{b['nwxev_net_pct']} | {b['trades_per_month']} | {b['mean_pct']} | "
                     f"{b['p5_pct']} | {b['worst_pct']} | {b['maxDD_pct']} |")
    L.append("")
    H = res["hour_side"]
    L += ["## C. EV по часу входа и стороне (n1 H24/c48/SL2/TP4)", "",
          f"- книга: EVg {H['book']['ev_gross_bp']} бп, nw_free {H['book']['nw_free']}, "
          f"nw×EVnet {H['book']['nwxev_net_pct']} %/мес, сделок {H['book']['trades']};", "",
          "| час | n | EV бп |", "|---|---:|---:|"]
    for h, v in H["by_hour"].items():
        L.append(f"| {h} | {v['n']} | {v['ev_bp']} |")
    L += ["", "| сторона | n | EV бп |", "|---|---:|---:|"]
    for s_, v in H["by_side"].items():
        L.append(f"| {s_} | {v['n']} | {v['ev_bp']} |")
    U = res["universe"]
    T = res["tail_floor"]
    L += ["## E. Хвост книги, бета к EW-рынку и «жёсткий месячный пол» (clip месячных)", "",
          "| скор+геометрия | мес | mean % | sigma % | p5 | worst | beta | R2 | пол mean/p5/worst (hit) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, v in T.items():
        fl = "; ".join(f"{k}: {f['mean']}/{f['p5']}/{f['worst']} ({f['hit']})"
                       for k, f in v["floors"].items())
        L.append(f"| {key} | {v['months']} | {v['monthly_mean']} | {v['monthly_sigma']} | "
                 f"{v['p5']} | {v['worst']} | {v['beta_ew']} | {v['r2_ew']} | {fl} |")
    L += ["", "По сегментам (пол −2.5 %):"]
    for key, v in T.items():
        seg = v["segments"]
        L.append(f"- `{key}`: train {seg['train']['months']} мес — mean {seg['train']['mean']} → "
                 f"{seg['train']['mean_floor_2.5']} (hit {seg['train']['hit_floor_2.5']}), worst "
                 f"{seg['train']['worst']}; val {seg['val']['months']} мес — mean "
                 f"{seg['val']['mean']} → {seg['val']['mean_floor_2.5']} "
                 f"(hit {seg['val']['hit_floor_2.5']}), worst {seg['val']['worst']}.")
    L.append("")
    L += ["", "## D. Ёмкость вселенной (1m-лейк, ≤ VAL_END)", "",
          f"- имён в лейке: {U['n_names_1m']}; ≥1000 дней: {U['n_ge_1000d']}; ≥500 дней: {U['n_ge_500d']}; "
          f"≥1000 дн и медианный минутный оборот ≥1 млн ₽: {U['n_ge_1000d_val_ge_1m']}; "
          f"≥3 млн ₽: {U['n_ge_1000d_val_ge_3m']}; дней p50 = {U['days_p50']}; "
          f"медианный минутный оборот p50 = {U['value_med_p50_rub']} ₽.", ""]
    return "\n".join(L)


def main() -> int:
    t0 = time.time()
    d = load_all()
    panel, ep = d["panel"], d["ep"]
    scores = {}
    if S_B1.exists():
        scores["b1"] = np.load(S_B1)
    if S_N1.exists():
        scores["n1"] = np.load(S_N1)
    idx, tn = d["idx"], d["tn"]
    T = np.memmap(DS / "targets.raw", dtype=np.float32, mode="r",
                  shape=(len(idx), len(tn)))
    rk = np.asarray(T[:, tn.index("rank_pct_h8")], dtype=np.float64)
    oracle = np.full((panel.n, panel.m), np.nan)
    oracle[idx["slot_row"].to_numpy(dtype=np.int64),
           idx["name_col"].to_numpy(dtype=np.int64)] = rk
    scores["oracle_rank8"] = oracle
    s_val = int(np.searchsorted(panel.hidx.values, np.datetime64(VAL_START_TS)))
    res: dict = {"val_start_slot": s_val, "n_slots": int(panel.n)}
    res["nested"] = section_nested(panel, ep, scores, s_val)
    M_rv = rv_rank_matrix(panel, d)
    geos_sel = {"H24/c48/SL2/TP4": dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0),
                "H8/c16/SL2/TP2": dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0)}
    res["gate"] = section_gate(panel, ep, {"b1": scores["b1"], "n1": scores["n1"]},
                               M_rv, geos_sel)
    res["hour_side"] = section_hour_side(panel, ep, scores["n1"],
                                         dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0))
    res["tail_floor"] = {}
    geos_all = dict(GEOMS)
    for nm, gname in (("b1", "H24/c48/SL2/TP4"), ("n1", "H24/c48/SL2/TP4"),
                      ("n1", "H24/c48/SL2/TP2"), ("n1", "H8/c16/SL2/TP2"),
                      ("oracle_rank8", "H8/c16/SL2/TP2")):
        res["tail_floor"][f"{nm} {gname}"] = section_tail_floor(
            panel, ep, scores[nm], geos_all[gname])
    res["universe"] = section_universe(CANDLES)
    res["timing_s"] = round(time.time() - t0, 1)
    res["payload_sha256"] = payload_sha(res)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    OUT_MD.write_text(build_md(res), encoding="utf-8")
    print(f"BM-P1 done in {res['timing_s']}s | payload {res['payload_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

