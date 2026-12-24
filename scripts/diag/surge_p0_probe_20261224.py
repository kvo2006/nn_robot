"""SURGE P0 — зонд оснований плана «SURGE-1H» (PLAN-20261224v). Read-only, CPU.

Что считает (только train/val, панель df-h1/df-b1 <= VAL_END 2025-04-23,
``test`` >= 2025-04-24 не читается — hard-cut по датасетам):

  1. структура слотов (12.64/день, имена/слот, часы) и |ret_h24| по часу входа;
  2. per-slot rank-IC признаков с |ret_net_h24| и signed ret_net_h24 (train/val),
     в т.ч. условный direction-IC по часу (main 10–17 / h18 / eve 19–23) и по
     rv-квинтилю; новые long-lookback кандидаты (comp, rv-ratio, mom, bigbars);
  3. барьерные исходы `barrier_outcome_24` (0=SL, 1=TP, 2=timeout; SL2/TP4/H24,
     long-only, вход delay-7) по событийным корзинам |ret_1h|, по rv-квантилям,
     по часу и по годам — PIT-ликвидность (медианный часовой оборот train >= 3 млн ₽);
  4. MFE/MAE (df-b1 `mfe_h24`/`mae_h24`) по событийным корзинам — масштаб
     стопов/целей ex ante.

Выход: ``reports/surge-p0-20261224.json`` (payload sha256) + ``.md``.
Детерминизм: без RNG; payload sha256 по канонизированному JSON (округление).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS_H1 = ROOT / "data" / "processed" / "datasets" / "df-h1-20261220"
DS_B1 = ROOT / "data" / "processed" / "datasets" / "df-b1-20261221"
OUT_JSON = ROOT / "reports" / "surge-p0-20261224.json"
OUT_MD = ROOT / "reports" / "surge-p0-20261224.md"
VAL_END = "2025-04-23"          # hard-cut: test >= 2025-04-24 не читается
MIN_LIQ_RUB = 3_000_000.0
MIN_NAMES_SLOT = 20
R = 4                            # знаков после запятой в payload


def _load():
    idx = pd.read_parquet(DS_H1 / "index.parquet")
    fnames = json.loads((DS_H1 / "feature_names.json").read_text(encoding="utf-8"))
    tnames = json.loads((DS_H1 / "target_names.json").read_text(encoding="utf-8"))
    tb1 = json.loads((DS_B1 / "target_names.json").read_text(encoding="utf-8"))
    if (pd.to_datetime(idx["day"]) > pd.Timestamp(VAL_END)).any():
        raise AssertionError("hard-cut violated: test rows in index")
    n = len(idx)
    x = np.memmap(DS_H1 / "features.raw", dtype="float32", mode="r", shape=(n, len(fnames)))
    y = np.memmap(DS_H1 / "targets.raw", dtype="float32", mode="r", shape=(n, len(tnames)))
    yb = np.memmap(DS_B1 / "targets.raw", dtype="float32", mode="r", shape=(n, len(tb1)))
    return idx, fnames, tnames, tb1, x, y, yb


def _xrank(m: np.ndarray, min_names: int = 5) -> np.ndarray:
    cnt = np.isfinite(m).sum(1)
    r = pd.DataFrame(m).rank(axis=1, pct=True).to_numpy(dtype=np.float32).copy()
    r[cnt < min_names, :] = np.nan
    return r


def _slot_ic(rx: np.ndarray, ry: np.ndarray, min_names: int = MIN_NAMES_SLOT):
    ok = np.isfinite(rx) & np.isfinite(ry)
    n = ok.sum(1)
    nz = np.maximum(n, 1).astype(np.float64)
    x = np.where(ok, rx, 0.0).astype(np.float64)
    y = np.where(ok, ry, 0.0).astype(np.float64)
    dx = np.where(ok, x - (x.sum(1) / nz)[:, None], 0.0)
    dy = np.where(ok, y - (y.sum(1) / nz)[:, None], 0.0)
    den = np.sqrt(np.maximum((dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
    ic = (dx * dy).sum(1) / den
    good = (n >= min_names) & ((dx * dx).sum(1) > 1e-9) & ((dy * dy).sum(1) > 1e-9)
    return ic, good


def _grp(vals: np.ndarray, mask: np.ndarray):
    v = vals[mask]
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), R),
            "se": round(float(v.std(ddof=1) / np.sqrt(len(v))), R) if len(v) > 1 else 0.0}


def main() -> int:
    idx, fnames, tnames, tb1, X, Y, YB = _load()
    fi = {n: i for i, n in enumerate(fnames)}
    ti = {n: i for i, n in enumerate(tnames)}
    b1i = {n: i for i, n in enumerate(tb1)}
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    n_slots = int(slot.max()) + 1
    m = int(ncol.max()) + 1
    agg = idx.groupby("slot_row").agg(hour=("hour", "first"), day=("day", "first"),
                                      split=("split", "first"))
    hour_s = agg["hour"].to_numpy()
    split_s = agg["split"].to_numpy()
    day_s = agg["day"].to_numpy()
    tr_s = split_s == "train"
    va_s = split_s == "val"

    def col(name):
        a = np.asarray(X[:, fi[name]], dtype=np.float32)
        M = np.full((n_slots, m), np.nan, dtype=np.float32)
        M[slot, ncol] = a
        return M

    def tcol(name):
        a = np.asarray(Y[:, ti[name]], dtype=np.float32)
        M = np.full((n_slots, m), np.nan, dtype=np.float32)
        M[slot, ncol] = a
        return M

    out: dict = {"probe": "surge-p0-20261224", "datasets": ["df-h1-20261220", "df-b1-20261221"],
                 "val_end": VAL_END, "n_test_rows": 0}

    # ---- 1. структура слотов ------------------------------------------------
    ret24 = tcol("ret_net_h24")
    abs_bp = np.where(np.isfinite(ret24), np.abs(ret24) * 1e4, np.nan)
    hours_count = {int(k): int(v) for k, v in
                   pd.Series(hour_s).value_counts().sort_index().items()}
    by_h = {}
    for h in sorted(hours_count):
        sel = hour_s == h
        a = abs_bp[sel]
        r = ret24[sel]
        by_h[str(h)] = {
            "slots": hours_count[h],
            "mean_abs_bp": round(float(np.nanmean(a)), 1),
            "p_big4": round(float(np.nanmean(a >= 400)), 4),
            "mean_signed_bp": round(float(np.nanmean(r) * 1e4), 2),
        }
    out["structure"] = {
        "n_slots": n_slots, "n_days": int(len(pd.unique(day_s))),
        "slots_per_day": round(n_slots / len(pd.unique(day_s)), 2),
        "names_per_slot_mean": round(float(np.isfinite(ret24).sum(1).mean()), 1),
        "abs_ret24_bp_mean": round(float(np.nanmean(abs_bp)), 1),
        "abs_ret24_bp_median": round(float(np.nanmedian(abs_bp)), 1),
        "abs_ret24_bp_p90": round(float(np.nanpercentile(abs_bp, 90)), 1),
        "p_big4": round(float(np.nanmean(abs_bp >= 400)), 4),
        "by_hour": by_h,
    }
    print("[1] structure done")

    # ---- 2. rank-IC ---------------------------------------------------------
    rabs = _xrank(abs_bp)
    rret = _xrank(ret24)
    rv = col("rv_1m")
    dR = pd.DataFrame(col("ret_1h"))
    dRV = pd.DataFrame(rv)
    absR = dR.abs()
    rvp = _xrank(rv)
    edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    b_rv = np.clip(np.digitize(rvp, edges[1:-1]), 0, 4)
    new = {
        "comp_24_120": absR.rolling(24, min_periods=16).mean() / absR.rolling(120, min_periods=60).mean(),
        "rv24_120": dRV.rolling(24, min_periods=16).mean() / dRV.rolling(120, min_periods=60).mean(),
        "mom_120": dR.rolling(120, min_periods=60).sum(),
        "bigbars_120": (dR.abs() >= 0.03).astype(float).rolling(120, min_periods=60).sum(),
        "amihud_24": pd.DataFrame(col("amihud")).rolling(24, min_periods=16).mean(),
        "rangepos_24": (dR.fillna(0.0).cumsum() - dR.fillna(0.0).cumsum().rolling(24, min_periods=16).min()) /
                       (dR.fillna(0.0).cumsum().rolling(24, min_periods=16).max() -
                        dR.fillna(0.0).cumsum().rolling(24, min_periods=16).min()).replace(0, np.nan),
    }
    feat_mats = {k: v.to_numpy(dtype=np.float32) for k, v in new.items()}

    def ic_pair(rx, ry):
        ic, good = _slot_ic(rx, ry)
        return {"train": _grp(ic, good & tr_s), "val": _grp(ic, good & va_s)}

    mag_feats = ["rv_1m", "jump_max_1m", "amihud", "log_value", "active_min_density",
                 "sector_cov", "div_decl_yield"]
    dir_feats = ["vwap_dev", "ret_1h", "ret_tod_z", "ret_intraday", "range_pos",
                 "vol_z", "auc_open_ret", "ret_xs_sector", "ret_overnight",
                 "div_days_since_decl", "bvc_signed_vol"]
    out["rank_ic_magnitude"] = {k: ic_pair(_xrank(col(k)), rabs) for k in mag_feats}
    out["rank_ic_magnitude"].update(
        {k: ic_pair(_xrank(M), rabs) for k, M in feat_mats.items()})
    out["rank_ic_direction"] = {k: ic_pair(_xrank(col(k)), rret) for k in dir_feats}

    def slot_ic_mask(rx, ry, mask, min_names=12):
        ok = np.isfinite(rx) & np.isfinite(ry) & mask
        n = ok.sum(1)
        nz = np.maximum(n, 1).astype(np.float64)
        x = np.where(ok, rx, 0.0).astype(np.float64)
        y = np.where(ok, ry, 0.0).astype(np.float64)
        dx = np.where(ok, x - (x.sum(1) / nz)[:, None], 0.0)
        dy = np.where(ok, y - (y.sum(1) / nz)[:, None], 0.0)
        den = np.sqrt(np.maximum((dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
        ic = (dx * dy).sum(1) / den
        good = (n >= min_names) & ((dx * dx).sum(1) > 1e-9) & ((dy * dy).sum(1) > 1e-9)
        return ic, good

    hour_dir = {}
    for k in ("vwap_dev", "ret_1h", "ret_tod_z", "ret_intraday", "range_pos",
              "auc_open_ret", "ret_xs_sector"):
        rx = _xrank(col(k))
        ic, good = _slot_ic(rx, rret)
        row = {}
        for lab, hm in (("main", (hour_s >= 10) & (hour_s <= 17)), ("h18", hour_s == 18),
                        ("eve", hour_s >= 19)):
            gm = good & hm
            row[lab] = {"train": _grp(ic, gm & tr_s), "val": _grp(ic, gm & va_s)}
        hour_dir[k] = row
    out["direction_ic_by_hour"] = hour_dir
    q_dir = {}
    for k in ("vwap_dev", "ret_1h", "ret_tod_z", "ret_intraday", "range_pos", "auc_open_ret", "vol_z"):
        rx = _xrank(col(k))
        row = {}
        for q in (0, 4):
            ic, good = slot_ic_mask(rx, rret, b_rv == q)
            row[f"q{q}"] = {"train": _grp(ic, good & tr_s), "val": _grp(ic, good & va_s)}
        q_dir[k] = row
    out["direction_ic_by_rv_quintile"] = q_dir
    print("[2] rank-IC done")

    # ---- 3-4. barrier_outcome_24 (0=SL, 1=TP, 2=timeout) + MFE/MAE ----------
    r1 = np.asarray(X[:, fi["ret_1h"]], dtype=np.float32)
    vwd = np.asarray(X[:, fi["vwap_dev"]], dtype=np.float32)
    lv = np.asarray(X[:, fi["log_value"]], dtype=np.float32)
    r24 = np.asarray(Y[:, ti["ret_net_h24"]], dtype=np.float32)
    bar = np.asarray(Y[:, ti["barrier_outcome_24"]], dtype=np.float32)
    mfe = np.asarray(YB[:, b1i["mfe_h24"]], dtype=np.float32)
    mae = np.asarray(YB[:, b1i["mae_h24"]], dtype=np.float32)
    sp_row = idx["split"].to_numpy()
    hr_row = idx["hour"].to_numpy()
    nc_row = idx["name_col"].to_numpy()
    yr_row = pd.to_datetime(idx["day"]).dt.year.to_numpy()
    tr_row = sp_row == "train"
    val_rub = np.expm1(lv)
    med = np.full(m, np.nan)
    for c in range(m):
        v = val_rub[tr_row & (nc_row == c)]
        if len(v):
            med[c] = float(np.nanmedian(v))
    liq = np.isfinite(med) & (med >= MIN_LIQ_RUB)
    lr = liq[nc_row]
    main_r = (hr_row >= 10) & (hr_row <= 17)

    def bstat(sel):
        ok = sel & lr & np.isfinite(bar) & np.isfinite(r24)
        n = int(ok.sum())
        if n < 100:
            return {"n": n}
        p_tp = float(np.mean(bar[ok] == 1))
        p_sl = float(np.mean(bar[ok] == 0))
        p_to = float(np.mean(bar[ok] == 2))
        to_r = float(np.mean(r24[ok][bar[ok] == 2])) if p_to > 0 else 0.0
        ev = p_tp * 0.04 - p_sl * 0.02 + p_to * to_r
        return {"n": n, "p_tp": round(p_tp, 4), "p_sl": round(p_sl, 4), "p_timeout": round(p_to, 4),
                "ev_bar_bp": round(ev * 1e4, 1), "mean_r24_bp": round(float(np.mean(r24[ok]) * 1e4), 1)}

    def mstat(sel):
        ok = sel & lr & main_r & np.isfinite(mfe) & np.isfinite(mae)
        n = int(ok.sum())
        if n < 100:
            return {"n": n}
        f = mfe[ok]
        a = mae[ok]
        return {"n": n, "mfe_med_pct": round(float(np.median(f)) * 100, 1),
                "mfe_p75_pct": round(float(np.percentile(f, 75)) * 100, 1),
                "mae_med_abs_pct": round(float(-np.median(a)) * 100, 1),
                "p_mfe_ge_8pct": round(float(np.mean(f >= 0.08)), 3),
                "p_mae_le_2pct": round(float(np.mean(a <= -0.02)), 3),
                "p_mae_le_4pct": round(float(np.mean(a <= -0.04)), 3),
                "p_mae_le_6pct": round(float(np.mean(a <= -0.06)), 3)}

    buckets = {
        "base": np.ones_like(r1, bool),
        "r1_le_m4pct": r1 <= -0.04,
        "r1_m4_m2pct": (r1 > -0.04) & (r1 <= -0.02),
        "r1_2_4pct": (r1 >= 0.02) & (r1 < 0.04),
        "r1_ge_p4pct": r1 >= 0.04,
        "abs_r1_ge_4pct": np.abs(r1) >= 0.04,
        "abs_r1_ge_2pct": np.abs(r1) >= 0.02,
    }
    out["barrier24_by_event_main"] = {
        lab: {"train_main": bstat(tr_row & main_r & cond),
              "val_main": bstat((~tr_row) & main_r & cond)}
        for lab, cond in buckets.items()}
    out["barrier24_by_hour"] = {
        tag: {lab: bstat(sm & hm) for lab, hm in
              (("main10_17", main_r), ("h18", hr_row == 18), ("eve19_23", hr_row >= 19))}
        for tag, sm in (("train", tr_row), ("val", ~tr_row))}
    slq = pd.Series(np.asarray(X[:, fi["rv_1m"]], dtype=np.float32)) \
        .groupby(slot).rank(pct=True).to_numpy()
    out["barrier24_by_rv_quintile"] = {
        tag: {"rv_top20": bstat(sm & (slq >= 0.8)), "rv_bot20": bstat(sm & (slq <= 0.2))}
        for tag, sm in (("train", tr_row), ("val", ~tr_row))}
    out["barrier24_by_year_abs_r1_ge_4pct_main"] = {
        str(y): bstat((yr_row == y) & main_r & (np.abs(r1) >= 0.04)) for y in range(2019, 2026)}
    out["mfe_mae_by_event_main"] = {
        lab: {"train": mstat(tr_row & cond), "val": mstat((~tr_row) & cond)}
        for lab, cond in (("base", np.ones_like(r1, bool)),
                          ("abs_r1_ge_4pct", np.abs(r1) >= 0.04),
                          ("abs_r1_ge_2pct", np.abs(r1) >= 0.02),
                          ("r1_le_m4pct", r1 <= -0.04), ("r1_ge_p4pct", r1 >= 0.04),
                          ("rv_top20", slq >= 0.8),
                          ("vwd_le_m2pct", vwd <= -0.02), ("vwd_ge_p2pct", vwd >= 0.02))}
    print("[3-4] barrier/MFE done")
    payload = json.dumps(out, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    out["payload_sha256"] = sha
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True),
                        encoding="utf-8")

    def fmt_ic(d):
        t = d["train"]; v = d["val"]
        return (f"{t.get('mean', float('nan')):+.4f} / {v.get('mean', float('nan')):+.4f} "
                f"(n_slots {t.get('n', 0)})")

    lines = [
        "# SURGE-P0 — зонд оснований плана «SURGE-1H» (PLAN-20261224v, 2026-12-24)",
        "",
        f"- **Payload SHA256:** `{sha}`",
        "- **Данные:** `df-h1-20261220` + `df-b1-20261221` (153u, 1 197 785 строк, 20 087 слотов, "
        "1 589 дн, ≤ 2025-04-23); `test` ≥ 2025-04-24 не читался (n_test=0).",
        "- **Read-only зонд, не артефакт приёмки** (основание плана; канонизация — волна C0).",
        "- **Команда:** `.\\scripts\\run.ps1 scripts\\diag\\surge_p0_probe_20261224.py`",
        "",
        "## 1. Структура слотов и час входа",
        f"- слотов/день **{out['structure']['slots_per_day']}**, имён/слот "
        f"**{out['structure']['names_per_slot_mean']}**; |ret_h24| mean **{out['structure']['abs_ret24_bp_mean']} бп** "
        f"/ med {out['structure']['abs_ret24_bp_median']} / p90 {out['structure']['abs_ret24_bp_p90']}; "
        f"P(|ret_h24| ≥ 4 %) = **{out['structure']['p_big4']}**.",
        "",
        "| час | слотов | mean \\|ret24\\| бп | P(≥4 %) | signed ret24 бп |",
        "|---:|---:|---:|---:|---:|",
    ]
    for h, v in by_h.items():
        lines.append(f"| {h} | {v['slots']} | {v['mean_abs_bp']} | {v['p_big4']} | {v['mean_signed_bp']} |")
    lines += ["", "## 2. Per-slot rank-IC (train / val)", "",
              "| признак | с \\|ret24\\| | с signed ret24 |", "|---|---|---|"]
    for k, v in out["rank_ic_magnitude"].items():
        lines.append(f"| {k} | {fmt_ic(v)} | — |")
    for k, v in out["rank_ic_direction"].items():
        lines.append(f"| {k} | — | {fmt_ic(v)} |")
    lines += ["", "### Direction-IC по часу (train / val)", "",
              "| признак | main 10–17 | h18 | eve 19–23 |", "|---|---|---|---|"]
    for k, row in out["direction_ic_by_hour"].items():
        lines.append(f"| {k} | {fmt_ic(row['main'])} | {fmt_ic(row['h18'])} | {fmt_ic(row['eve'])} |")
    lines += ["", "### Direction-IC по rv-квантилю (train / val)", "",
              "| признак | q0 (низкий rv) | q4 (топ-20 % rv) |", "|---|---|---|"]
    for k, row in out["direction_ic_by_rv_quintile"].items():
        lines.append(f"| {k} | {fmt_ic(row['q0'])} | {fmt_ic(row['q4'])} |")
    lines += ["", "## 3. barrier_outcome_24 (0=SL, 1=TP, 2=timeout; SL2/TP4/H24, long-only, PIT-liquid)",
              "", "| корзина (main) | tr n | p_tp | p_sl | p_to | EVbar бп | mean r24 бп | va n | p_tp | p_sl | EVbar бп |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for lab, row in out["barrier24_by_event_main"].items():
        t, v = row["train_main"], row["val_main"]
        lines.append(
            f"| {lab} | {t['n']} | {t.get('p_tp','—')} | {t.get('p_sl','—')} | {t.get('p_timeout','—')} | "
            f"{t.get('ev_bar_bp','—')} | {t.get('mean_r24_bp','—')} | {v['n']} | {v.get('p_tp','—')} | "
            f"{v.get('p_sl','—')} | {v.get('ev_bar_bp','—')} |")
    lines += ["", "### По часам и rv-квантилю", "",
              "| срез | tr n | p_tp | p_sl | EVbar бп | va n | p_tp | p_sl | EVbar бп |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [("main10-17", out["barrier24_by_hour"]["train"]["main10_17"],
             out["barrier24_by_hour"]["val"]["main10_17"]),
            ("h18", out["barrier24_by_hour"]["train"]["h18"], out["barrier24_by_hour"]["val"]["h18"]),
            ("eve19-23", out["barrier24_by_hour"]["train"]["eve19_23"],
             out["barrier24_by_hour"]["val"]["eve19_23"]),
            ("rv_top20", out["barrier24_by_rv_quintile"]["train"]["rv_top20"],
             out["barrier24_by_rv_quintile"]["val"]["rv_top20"]),
            ("rv_bot20", out["barrier24_by_rv_quintile"]["train"]["rv_bot20"],
             out["barrier24_by_rv_quintile"]["val"]["rv_bot20"])]
    for lab, t, v in rows:
        lines.append(f"| {lab} | {t['n']} | {t.get('p_tp','—')} | {t.get('p_sl','—')} | {t.get('ev_bar_bp','—')} | "
                     f"{v['n']} | {v.get('p_tp','—')} | {v.get('p_sl','—')} | {v.get('ev_bar_bp','—')} |")
    lines += ["", "### По годам: |ret_1h| ≥ 4 % (main, liquid)",
              "", "| год | n | p_tp | p_sl | EVbar бп | mean r24 бп |", "|---|---:|---:|---:|---:|---:|"]
    for y, v in out["barrier24_by_year_abs_r1_ge_4pct_main"].items():
        lines.append(f"| {y} | {v['n']} | {v.get('p_tp','—')} | {v.get('p_sl','—')} | "
                     f"{v.get('ev_bar_bp','—')} | {v.get('mean_r24_bp','—')} |")
    lines += ["", "## 4. MFE/MAE (H24, main, PIT-liquid) — масштаб стопов ex ante", "",
              "| корзина | split | n | MFE med % | MFE p75 % | \\|MAE\\| med % | P(MFE≥8 %) | "
              "P(MAE≤−2 %) | P(MAE≤−4 %) | P(MAE≤−6 %) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for lab, row in out["mfe_mae_by_event_main"].items():
        for sp in ("train", "val"):
            v = row[sp]
            if "mfe_med_pct" not in v:
                continue
            lines.append(f"| {lab} | {sp} | {v['n']} | {v['mfe_med_pct']} | {v['mfe_p75_pct']} | "
                         f"{v['mae_med_abs_pct']} | {v['p_mfe_ge_8pct']} | {v['p_mae_le_2pct']} | "
                         f"{v['p_mae_le_4pct']} | {v['p_mae_le_6pct']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"payload_sha256 = {sha}")
    print(f"written: {OUT_JSON.relative_to(ROOT)}, {OUT_MD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



