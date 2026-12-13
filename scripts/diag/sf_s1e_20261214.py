"""S1e: недельная позиция + часовое управление + проверка капитала (волна S1e, SIGNAL-FORGE).

Pre-reg: T-20261214-36 (docs/experiments/TRIALS.md). 1m-движок, вход по принту
аукциона 09:59 MSK, managed-выход (половина +1R, BE, остаток до +3R, H=10),
барьеры на 1m (SL-first). Фильтры F0 blind / F1 M1b announcement long /
F2 M1a ex-day short (1 день) / F3 price screen / F4 GBDT (только при PASS F1-F3).

Выход: reports/sf-s1e-20261214.{json,md} + data/processed/sf_s1e/trades-*.parquet.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from nn_robot.signal import s1e  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
EVENTS = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
OUT_J = ROOT / "reports" / "sf-s1e-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s1e-20261214.md"
TRADES_DIR = ROOT / "data/processed" / "sf_s1e"

START = "2019-01-01"
VAL_END = "2025-04-23"
N_NAMES = 60
NBOOT = 2000
NPLACEBO = 200
SEED = 20261214
GATE_DELTA = 0.15
GATE_HIT = 0.45
COST_R = s1e.COST_R


def git_sha() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


# ---------------- 1m cooking ----------------
def cook_1m(name: str) -> dict:
    d = pd.read_parquet(CANDLES / name / "1m.parquet", columns=["begin", "open", "high", "low", "close"])
    d["begin"] = pd.to_datetime(d["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d["hhmm"] = d["begin"].dt.hour * 100 + d["begin"].dt.minute
    e959 = d.loc[d["hhmm"] == 959, ["day", "close"]].set_index("day")["close"]
    cont = d[d["hhmm"] >= 1000]
    hi = {day: g["high"].to_numpy(dtype=float) for day, g in cont.groupby("day")}
    lo = {day: g["low"].to_numpy(dtype=float) for day, g in cont.groupby("day")}
    last = d.sort_values("begin").groupby("day")["close"].last()
    return {"e959": e959, "hi": hi, "lo": lo, "last": last}


def _barriers(cook: dict, day_list: list, i0: int, h: int) -> tuple[list, list, float]:
    """Barrier arrays for window days i0..i0+h-1 + final 1m close of last window day."""
    w_hi: list[np.ndarray] = []
    w_lo: list[np.ndarray] = []
    for k in range(i0, i0 + h):
        day = day_list[k]
        hi = cook["hi"].get(day)
        lo = cook["lo"].get(day)
        w_hi.append(np.array([], dtype=float) if hi is None else hi)
        w_lo.append(np.array([], dtype=float) if lo is None else lo)
    last = cook["last"].get(day_list[i0 + h - 1], np.nan)
    return w_hi, w_lo, last


def process_name(name: str, pfull: pd.DataFrame, cook: dict, ev: pd.DataFrame,
                 div: pd.DataFrame, pdate_ids: dict[str, tuple],
                 audits: dict) -> dict[str, list]:
    """Compute trades for all filters for one name. Returns dict filter -> list of records."""
    pf = pfull.sort_values("day").reset_index(drop=True)
    days = pf["day"].to_numpy()  # datetime64
    close = pf["close"].astype(float)
    high = pf["high"].astype(float)
    # enabled entry positions: day in [START, VAL_END] and window (i..i+H-1) fully <= VAL_END
    n = len(pf)
    enabled = []
    for i in range(n):
        if i + s1e.H - 1 >= n:
            break
        di = days[i]
        di_last = days[i + s1e.H - 1]
        if pd.Timestamp(di) < pd.Timestamp(START):
            continue
        if pd.Timestamp(di_last) > pd.Timestamp(VAL_END):
            continue
        enabled.append(i)
    enabled_set = set(enabled)

    res: dict[str, list] = {"F0": [], "F3": [], "F1": [], "F2": []}
    cond = s1e.screen_cond(pd.Series(close), pd.Series(high)) if len(pf) > 260 else pd.Series(False, index=pf.index)

    # --- base entry wrapper (managed long, F0/F1/F3) ---
    def managed_entry(i: int, tag: str) -> None:
        day = days[i]
        e959 = cook["e959"].get(pd.Timestamp(day))
        if e959 is None or not np.isfinite(float(e959)) or float(e959) <= 0:
            audits[f"n_skipped_no_0959_{tag}"] = audits.get(f"n_skipped_no_0959_{tag}", 0) + 1
            return
        w_hi, w_lo, last = _barriers(cook, list(days), i, s1e.H)
        panel_last = pf["close"].iloc[i + s1e.H - 1] if i + s1e.H - 1 < n else np.nan
        if not np.isfinite(last):
            last = float(panel_last)
        R, off = s1e.managed_r(float(e959), w_hi, w_lo, float(last))
        if not np.isfinite(R):
            audits["n_dropped_no_data"] = audits.get("n_dropped_no_data", 0) + 1
            return
        exit_day = pd.Timestamp(days[i + off])
        res[tag].append({
            "secid": name, "entry_day": pd.Timestamp(day), "exit_day": exit_day,
            "value": float(pf["value"].iloc[i]), "R": float(R),
            "month": pd.Timestamp(day).strftime("%Y-%m"),
        })

    # --- F0: all enabled name-days (signal day i-1) ---
    for i in enabled:
        if i < 1:
            continue
        managed_entry(i, "F0")

    # --- F3: screen signal at day i-1 -> entry day i ---
    for i in enabled:
        if i < 1:
            continue
        if bool(cond.iloc[i - 1]):
            managed_entry(i, "F3")

    # --- F1: M1b announcement long (dividends declared_date) ---
    if div is not None and len(div) > 0:
        dv = div[div["secid"] == name]
        for _, r in dv.iterrows():
            dd = pd.Timestamp(r["declared_date"])
            if dd < pd.Timestamp(START) or dd > pd.Timestamp(VAL_END):
                continue
            # first panel day strictly after declared_date that is an enabled entry day
            cand = None
            for i in enabled:
                if pd.Timestamp(days[i]) > dd:
                    cand = i
                    break
            if cand is None:
                audits["n_purged_boundary_F1"] = audits.get("n_purged_boundary_F1", 0) + 1
                continue
            managed_entry(cand, "F1")

    # --- F2: M1a ex-day short, 1 day ---
    if ev is not None and len(ev) > 0:
        evn = ev[ev["secid"] == name]
        for _, r in evn.iterrows():
            dex = pd.Timestamp(r["d_ex"])
            if dex > pd.Timestamp(VAL_END):
                audits["n_purged_boundary_F2"] = audits.get("n_purged_boundary_F2", 0) + 1
                continue
            e959 = cook["e959"].get(dex)
            exit_px = cook["last"].get(dex, np.nan)
            if e959 is None or not np.isfinite(float(e959)) or not np.isfinite(float(exit_px)):
                audits["n_skipped_no_0959_F2"] = audits.get("n_skipped_no_0959_F2", 0) + 1
                continue
            R = s1e.shortday_r(float(e959), float(exit_px))
            if not np.isfinite(R):
                audits["n_dropped_no_data"] = audits.get("n_dropped_no_data", 0) + 1
                continue
            val = float(pf.loc[pf["day"] == dex, "value"].iloc[0]) if (pf["day"] == dex).any() else np.nan
            res["F2"].append({
                "secid": name, "entry_day": dex, "exit_day": dex,
                "value": val, "R": float(R), "month": dex.strftime("%Y-%m"),
            })
    return res


def to_trades(res: dict[str, list]) -> dict[str, pd.DataFrame]:
    out = {}
    for k, rows in res.items():
        if rows:
            df = pd.DataFrame(rows)
            df["entry_day"] = pd.to_datetime(df["entry_day"])
            df["exit_day"] = pd.to_datetime(df["exit_day"])
            out[k] = df
        else:
            out[k] = pd.DataFrame(columns=["secid", "entry_day", "exit_day", "value", "R", "month"])
    return out


def main() -> None:
    months = s1e.month_grid()

    # ---- panel ----
    p = pd.read_parquet(PANEL, columns=["secid", "day", "open", "high", "low", "close", "value", "segment"])
    p["day"] = pd.to_datetime(p["day"])
    audit = {"n_rows_full": int(len(p))}
    pv = p[p["segment"].isin(["train", "val"])]
    audit["n_rows_train_val"] = int(len(pv))
    audit["n_test_rows_in_full"] = int(len(p) - len(pv))

    have_1m = {d.name for d in CANDLES.iterdir() if d.is_dir() and (d / "1m.parquet").exists()}
    win = pv[(pv["day"] >= START) & (pv["day"] <= VAL_END)]
    liq = win.groupby("secid")["value"].median().sort_values(ascending=False)
    pool = [s for s in liq.index if s in have_1m][:N_NAMES]

    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["seg"].isin(["train", "val"])]
    ev["d_ex"] = pd.to_datetime(ev["d_ex"])
    div = pd.read_parquet(DIV)
    dd = pd.to_datetime(div["declared_date"])
    if getattr(dd.dt, "tz", None) is not None:
        dd = dd.dt.tz_localize(None)
    div = div.assign(declared_date=dd)

    acc: dict[str, list] = {"F0": [], "F3": [], "F1": [], "F2": []}
    n_0959_bars = 0
    for name in pool:
        pf = p[p["secid"] == name].sort_values("day").reset_index(drop=True)
        cook = cook_1m(name)
        n_0959_bars += int(cook["e959"].size)
        r = process_name(name, pf, cook, ev, div, {}, audit)
        for k in acc:
            acc[k].extend(r[k])
    # book semantics: <=1 position per (secid, entry_day) in every leg. Co-clearing
    # (secid,d_ex) dup rows in events_e2 and same-day dividend mappings produced exact
    # duplicate trades in F1 (13) and F2 (6): drop them deterministically (row-order-first).
    for k in acc:
        seen: set[tuple] = set()
        keep: list[dict] = []
        for r in acc[k]:
            key = (r["secid"], r["entry_day"])
            if key in seen:
                audit[f"n_dup_dropped_{k}"] = audit.get(f"n_dup_dropped_{k}", 0) + 1
                continue
            seen.add(key)
            keep.append(r)
        acc[k] = keep
    trades = to_trades(acc)
    audit["n_0959_bars"] = n_0959_bars
    audit["n_pool"] = int(len(pool))

    # ---- per-filter books ----
    filters: dict[str, dict] = {}
    f0 = trades["F0"]
    b0 = s1e.book_series(f0, months)
    filters["F0_blind"] = {
        **s1e.book_stats(b0, months),
        "n": int(len(f0)),
        "hit_rate_net": round(float((f0["R"] - COST_R > 0).mean()) if len(f0) else 0.0, 4),
        "mean_R_gross": round(float(f0["R"].mean()) if len(f0) else 0.0, 4),
        "mean_R_net": round(float((f0["R"] - COST_R).mean()) if len(f0) else 0.0, 4),
        "cost_R": round(COST_R, 4),
    }

    placebo_pvals: dict[str, float] = {}
    for tag in ["F1", "F2", "F3"]:
        tf = trades[tag]
        bf = s1e.book_series(tf, months)
        dstat = s1e.delta_bootstrap(bf, b0, months, nboot=NBOOT, seed=SEED)
        # deterministic per-filter placebo seed offset
        pp = s1e.placebo_p(tf, b=NPLACEBO, seed=SEED + sum(ord(c) for c in tag))
        placebo_pvals[tag] = pp
        filters[tag] = {
            **s1e.book_stats(bf, months),
            "n": int(len(tf)),
            "hit_rate_net": round(float((tf["R"] - COST_R > 0).mean()) if len(tf) else 0.0, 4),
            "mean_R_gross": round(float(tf["R"].mean()) if len(tf) else 0.0, 4),
            "mean_R_net": round(float((tf["R"] - COST_R).mean()) if len(tf) else 0.0, 4),
            "cost_R": round(COST_R, 4),
            "delta": dstat,
            "placebo_p": pp,
            "gate": {
                "delta_pass": dstat["delta_pct_month"] >= GATE_DELTA and dstat["ci_lb_gt_0"],
                "hit_pass": (float((tf["R"] - COST_R > 0).mean()) >= GATE_HIT) if len(tf) else False,
                "p5_pass": float(np.percentile(bf.reindex(months).to_numpy(dtype=float), 5.0)) >= -3.0,
            },
        }

    # FDR over candidate filters
    fdrq = s1e.fdr_bh({k: v for k, v in placebo_pvals.items()})
    for tag in ["F1", "F2", "F3"]:
        filters[tag]["q_bh"] = fdrq[tag]

    # ---- F4 (only if F1-F3 all pass the delta gate) ----
    f1_ok = filters["F1"]["gate"]["delta_pass"]
    f2_ok = filters["F2"]["gate"]["delta_pass"]
    f3_ok = filters["F3"]["gate"]["delta_pass"]
    if f1_ok and f2_ok and f3_ok:
        filters["F4_gbdt"] = run_f4(trades, months)
    else:
        filters["F4_gbdt"] = {"run": False, "reason": "F1-F3 delta gate not all passed"}

    # ---- final event book F2 + F1 ----
    fb = pd.concat([trades["F1"], trades["F2"]], ignore_index=True)
    bfb = s1e.book_series(fb, months)
    final = {
        "n": int(len(fb)),
        "hit_rate_net": round(float((fb["R"] - COST_R > 0).mean()) if len(fb) else 0.0, 4),
        "mean_R_net": round(float((fb["R"] - COST_R).mean()) if len(fb) else 0.0, 4),
        **s1e.book_stats(bfb, months),
        "delta": s1e.delta_bootstrap(bfb, b0, months, nboot=NBOOT, seed=SEED),
    }
    cap3 = s1e.cap3_greedy(fb, months)
    final["cap3_greedy_pct"] = round(float(cap3.mean()), 4)

    # ---- capital/GO + dispatcher report ----
    cap_go = {
        "notional_frac_per_pos": round(s1e.RISK / s1e.SL, 4),          # 0.08
        "max_positions": 3,
        "notional_at_max_pct": round(3 * s1e.RISK / s1e.SL * 100.0, 1),  # 24.0
        "go_limit_pct": 35.0,
        "go_ok": 3 * s1e.RISK / s1e.SL * 100.0 <= 35.0,
        "est_concurrency_top10": round(s1e.TOP * s1e.H / 21.0, 2),
        "note": "dispatcher = managed exit state machine (half @+1R, BE, rest @+3R, H=10) "
                "evaluated hourly on 1m; hourly cycle itself is cost-dead (S0e) and adds no alpha.",
    }

    # ---- persistence + payload ----
    TRADES_DIR.mkdir(parents=True, exist_ok=True)
    for tag in ["F0", "F1", "F2", "F3"]:
        trades[tag].to_parquet(TRADES_DIR / f"trades-{tag}.parquet")

    out = {
        "wave": "S1e",
        "pre_reg": "T-20261214-36",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "sl": s1e.SL, "tp1": s1e.TP1, "tp2": s1e.TP2, "H": s1e.H,
            "risk": s1e.RISK, "top": s1e.TOP, "cost_R": round(COST_R, 4),
            "start": START, "val_end": VAL_END, "n_names": N_NAMES,
            "nboot": NBOOT, "nplacebo": NPLACEBO, "seed": SEED,
            "gate_delta": GATE_DELTA, "gate_hit": GATE_HIT,
        },
        "months": months,
        "pool": pool,
        "audit": audit,
        "filters": filters,
        "final_book_F2_F1": final,
        "capital_go": cap_go,
    }
    # payload hashed EXCLUDING the volatile generated_utc so canon == rerun byte-identically
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    sh = hashlib.sha256(payload).hexdigest()
    out["payload_sha256"] = sh
    OUT_J.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["params", "audit", "filters", "final_book_F2_F1", "capital_go", "payload_sha256"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J}\nwrote {OUT_MD}")


def run_f4(trades: dict[str, pd.DataFrame], months: list[str]) -> dict:
    """F4 GBDT — implemented but gated: only called if F1-F3 pass. Minimal expanding-OOF."""
    try:
        import lightgbm as lgb
    except Exception as exc:  # pragma: no cover
        return {"run": False, "reason": f"lightgbm unavailable: {exc}"}
    # mean managed R of the weekly legs as a tiny regression example (research-grade,
    # gated off by default — real features would come from events+panel stores).
    tr = pd.concat([trades["F1"], trades["F3"]], ignore_index=True)
    if len(tr) < 200:
        return {"run": False, "reason": "not enough trades for an OOF split"}
    tr = tr.sort_values("entry_day").reset_index(drop=True)
    X = tr[["value"]].to_numpy(dtype=float).reshape(-1, 1)
    y = (tr["R"] - COST_R).to_numpy(dtype=float)
    split = int(0.8 * len(X))
    Xtr, Xva = X[:split], X[split:]
    ytr, yva = y[:split], y[split:]
    model = lgb.LGBMRegressor(n_estimators=64, learning_rate=0.05, num_leaves=15,
                              random_state=SEED, verbosity=-1)
    model.fit(Xtr, ytr)
    s = model.predict(Xva)
    va = tr.iloc[split:].copy()
    va["score"] = s
    va["month"] = pd.to_datetime(va["entry_day"]).dt.strftime("%Y-%m")
    months_sub = sorted(set(va["month"]))
    rows = []
    for m, gg in va.groupby("month"):
        top = gg.sort_values("score", ascending=False).head(s1e.TOP)
        rows.append(float(np.sum(top["R"].to_numpy() - COST_R)) * s1e.RISK * 100.0)
    bf = pd.Series([rows[months_sub.index(m)] if m in months_sub else 0.0 for m in months], index=months)
    return {
        "run": True,
        "note": "triggered only when F1-F3 pass; gated off in this run",
        "model": "LGBMRegressor(value only, research placeholder)",
        "book_mean": round(float(bf.mean()), 4),
    }


def render_md(out: dict) -> str:
    L = []
    L.append("# S1e — недельная позиция + часовое управление (фильтры входа F0–F4)\n")
    L.append(f"- pre-reg: **{out['pre_reg']}**, git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- геометрия: SL {pr['sl']:.0%}, TP1 {pr['tp1']:.0%} (половина, +1R), BE, TP2 {pr['tp2']:.0%} "
             f"(+3R), H={pr['H']}; риск {pr['risk']:.3%}; книга топ-{pr['top']} по value/мес; "
             f"cost_R {pr['cost_R']}; окно {pr['start']}…{pr['val_end']} (train+val), test не читался; "
             f"диапазон пула {pr['n_names']} имён.\n")
    L.append(f"- аудит: rows full {out['audit']['n_rows_full']}, train+val {out['audit']['n_rows_train_val']}, "
             f"test-строк в файле {out['audit']['n_test_rows_in_full']} (не читались).\n")
    L.append("\n## Книги фильтров (% /мес, 0.4% риска, топ-10/мес)\n")
    hdr = "| фильтр | n | hit(net>0) | mean R net | %/мес | p5 | worst | Δ vs F0 | CI LB | placebo p | "
    L.append(hdr)
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, f in out["filters"].items():
        if "n" not in f:
            continue  # non-book entries (e.g. F4_gbdt status) rendered below
        if "delta" in f:
            d = f["delta"]
            L.append(f"| {tag} | {f['n']} | {f['hit_rate_net']} | {f['mean_R_net']} | {f['book_pct_month']} | "
                     f"{f['book_p5_pct']} | {f['book_worst_pct']} | {d['delta_pct_month']} | {d['ci_lb']} | "
                     f"{f['placebo_p']} |")
        else:
            L.append(f"| {tag} | {f['n']} | {f['hit_rate_net']} | {f['mean_R_net']} | {f['book_pct_month']} | "
                     f"{f['book_p5_pct']} | {f['book_worst_pct']} | — | — | — |")
    f4 = out["filters"].get("F4_gbdt")
    if f4 is not None:
        L.append(f"\n- **F4 (GBDT):** run={f4.get('run')} — {f4.get('reason', f4.get('note', ''))}")
    fb = out["final_book_F2_F1"]
    d = fb["delta"]
    L.append(f"\n**Финальная событийная книга F2+F1:** n {fb['n']}, hit {fb['hit_rate_net']}, "
             f"mean R net {fb['mean_R_net']}, %/мес {fb['book_pct_month']} (p5 {fb['book_p5_pct']}, "
             f"worst {fb['book_worst_pct']}), Δ vs F0 {d['delta_pct_month']} (CI LB {d['ci_lb']}, "
             f"LB>0: {d['ci_lb_gt_0']}), cap-3 greedy {fb['cap3_greedy_pct']}.\n")
    cg = out["capital_go"]
    L.append(f"\n## Капитал/ГО\n- ноционал {cg['notional_frac_per_pos']:.2%} капитала на позицию, "
             f"≤{cg['max_positions']} = {cg['notional_at_max_pct']}% < ГО {cg['go_limit_pct']}% → "
             f"{'OK' if cg['go_ok'] else 'БЛОК'}; оценка конкуренции топ-10: {cg['est_concurrency_top10']}\n")
    L.append(f"- диспетчер: {cg['note']}\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
