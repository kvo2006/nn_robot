"""План-20261226w: числовой зонд-основание (df-c1, train+val; test НЕ читается).

Считает и пишет ``reports/probe-plan-20261226.{json,md}``: геометрия датасета/сплита,
хвосты ret_net_h24; шкала IC (сырой per-slot rank IC канона P0 против blend-метрики);
EV@k-прокси судьи; by-year IC/EV; per-slot IC признаков; статистика гейта вола/неликвидности;
точность знака на гейте (одиночные признаки + OLS); согласованность barrier_outcome_24.

Запуск:  $env:PYTHONPATH="src;scripts"; .\\scripts\\run.ps1 scripts/diag/probe_plan_20261226.py
Детерминированно; GPU не нужен; только чтение датасета.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(all="ignore")

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/datasets/df-c1-20261225"
P2_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
MIN_NAMES = 20
COST = 0.0  # ret_net_h24 УЖЕ net 14.5 бп: повторный вычет убран (рев.2); D@k — ЭКРАН, не ворота


def xrank(M: np.ndarray) -> np.ndarray:
    return pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(dtype=np.float64)


def ric(S: np.ndarray, T: np.ndarray, min_names: int = MIN_NAMES) -> float:
    """Канон P0 ``_rank_ic_raw``: per-slot ранговый Pearson, mean по слотам."""
    rs, rt = xrank(S), xrank(T)
    ok = np.isfinite(rs) & np.isfinite(rt)
    k = ok.sum(1)
    kz = np.maximum(k, 1)
    x = np.where(ok, rs, 0.0)
    y = np.where(ok, rt, 0.0)
    dx = np.where(ok, x - (x.sum(1) / kz)[:, None], 0.0)
    dy = np.where(ok, y - (y.sum(1) / kz)[:, None], 0.0)
    v = (dx * dy).sum(1) / np.sqrt(np.maximum((dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
    g = (k >= min_names) & ((dx * dx).sum(1) > 1e-9) & ((dy * dy).sum(1) > 1e-9)
    return float(np.nanmean(v[g]))


def zs(M: np.ndarray) -> np.ndarray:
    return (M - np.nanmean(M)) / np.nanstd(M)


def evk(S, Y24, slot_year, k=20, year=None):
    """ЭКРАН D@k (не ворота): средний signed ret_net_h24 выбранных top-k по |s−mean|; знак=знак(s−mean)."""
    mu = np.nanmean(S, axis=1, keepdims=True)
    dev = np.abs(S - mu)
    out = []
    for i in range(S.shape[0]):
        if year is not None and int(slot_year[i]) != int(year):
            continue
        ok = np.isfinite(dev[i]) & np.isfinite(Y24[i])
        idx = np.flatnonzero(ok)
        if idx.size < MIN_NAMES:
            continue
        top = idx[np.argsort(-dev[i, idx], kind="stable")[:k]]
        sgn = np.sign(S[i, top] - mu[i, 0])
        out.append(float(np.mean(sgn * Y24[i, top]) - COST))
    o = np.asarray(out)
    return (float(o.mean()) if o.size else float("nan")), int(o.size)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/probe-plan-20261226"))
    a = ap.parse_args(argv)
    t0 = time.time()
    index = pd.read_parquet(DS / "index.parquet")
    fnames = json.loads((DS / "feature_names.json").read_text())
    tnames = json.loads((DS / "target_names.json").read_text())
    man = json.loads((DS / "manifest.json").read_text())
    N, F = man["shape"]["features"]
    X = np.memmap(DS / "features.raw", dtype=np.float32, mode="r", shape=(N, F))
    Y = np.memmap(DS / "targets.raw", dtype=np.float32, mode="r", shape=(N, len(tnames)))
    slot = index["slot_row"].to_numpy()
    nm = index["name_col"].to_numpy()
    ns, nn = int(slot.max()) + 1, int(nm.max()) + 1
    is_val = (index["split"] == "val").to_numpy()

    def mat(vec):
        A = np.full((ns, nn), np.nan)
        A[slot, nm] = vec
        return A

    Y24 = mat(np.asarray(Y[:, tnames.index("ret_net_h24")], dtype=np.float64))
    Y8 = mat(np.asarray(Y[:, tnames.index("ret_net_h8")], dtype=np.float64))
    ORC = mat(np.asarray(Y[:, tnames.index("rank_pct_h8")], dtype=np.float64))
    sy = np.zeros(ns, dtype=np.int32)
    sy[slot] = index["day"].dt.year.to_numpy()

    R: dict = {"generated_by": "scripts/diag/probe_plan_20261226.py",
               "dataset": "df-c1-20261225", "n_test_read": 0, "cost_rt": COST}
    sizes = np.bincount(slot[~is_val])
    sizes = sizes[sizes > 0]
    R["dataset"] = {
        "rows": int(N), "features": int(F), "train_rows": int((~is_val).sum()),
        "val_rows": int(is_val.sum()), "train_frac": round(float((~is_val).mean()), 4),
        "names": int(index["secid"].nunique()), "slots": int(ns),
        "names_per_slot_p10_p50_p90": [int(np.percentile(sizes, p)) for p in (10, 50, 90)],
        "slots_ge20_share": round(float((sizes >= 20).mean()), 4),
        "index_sha256_12": hashlib.sha256((DS / "index.parquet").read_bytes()).hexdigest()[:12],
    }
    y24 = np.asarray(Y[:, tnames.index("ret_net_h24")], dtype=np.float64)
    fin = np.isfinite(y24)
    R["target_ret_net_h24"] = {
        "n": int(fin.sum()), "mean": round(float(y24[fin].mean()), 5),
        "sd": round(float(y24[fin].std()), 5),
        "q01_q05_q50_q95_q99": [round(float(v), 4) for v in np.percentile(y24[fin], [1, 5, 50, 95, 99])],
        "share_abs_ge_4pct": round(float(np.mean(np.abs(y24[fin]) >= 0.04)), 5),
        "share_abs_ge_8pct": round(float(np.mean(np.abs(y24[fin]) >= 0.08)), 5),
    }
    cnt = np.isfinite(Y24).sum(1)
    g = cnt >= 20
    R["cross_section"] = {
        "slot_sd_h24_p25_p50_p75": [round(float(v), 4) for v in np.nanpercentile(np.nanstd(Y24, axis=1)[g], [25, 50, 75])],
        "slot_abs_mean_h24_p50_p95": [round(float(v), 4) for v in np.nanpercentile(np.abs(np.nanmean(Y24, axis=1))[g], [50, 95])],
    }
    print("dataset:", json.dumps(R["dataset"], ensure_ascii=False))
    print("target:", json.dumps(R["target_ret_net_h24"], ensure_ascii=False))

    S = {k: v.astype(np.float64) for k, v in np.load(P2_S).items()}
    S["orc"] = ORC
    S["mix0.1"] = zs(S["n1"]) + 0.10 * zs(ORC)
    S["rv_1m"] = mat(np.asarray(X[:, fnames.index("rv_1m")], dtype=np.float64))
    S["log_value"] = mat(np.asarray(X[:, fnames.index("log_value")], dtype=np.float64))
    rows = {}
    for k in ("n1", "gbdt70", "mlp70", "gbdt62", "stack70", "m0b70", "orc",
              "mix0.1", "rv_1m", "log_value"):
        ev20, n20 = evk(S[k], Y24, sy, 20)
        ev8, _ = evk(S[k], Y24, sy, 8)
        rows[k] = {"ic_raw_h8": round(ric(S[k], Y8), 4),
                   "ic_raw_h24": round(ric(S[k], Y24), 4),
                   "dsel20_bp": round(ev20 * 1e4, 1), "dsel8_bp": round(ev8 * 1e4, 1),
                   "n_slots_dsel20": n20}
    R["ic_and_ev"] = rows
    print("ic_and_ev:", json.dumps(rows, ensure_ascii=False))
    lad = []
    for lam in (0.05, 0.075, 0.10, 0.15, 0.20, 0.30):
        Mx = zs(S["n1"]) + lam * zs(ORC)
        ev20, _ = evk(Mx, Y24, sy, 20)
        lad.append({"lambda": lam, "ic_raw_h24": round(ric(Mx, Y24), 4),
                    "dsel20_bp": round(ev20 * 1e4, 1)})
    R["oracle_ladder"] = lad
    print("ladder:", json.dumps(lad, ensure_ascii=False))
    years = [int(y) for y in sorted(set(sy.tolist())) if y > 0]
    by = {}
    for k in ("n1", "gbdt70", "stack70", "m0b70", "rv_1m", "mix0.1", "orc"):
        by[k] = {str(y): round(evk(S[k], Y24, sy, 20, year=y)[0] * 1e4, 1) for y in years}
    R["by_year_dsel20_bp"] = by
    print("by_year:", json.dumps(by, ensure_ascii=False))
    byic = {}
    for k in ("n1", "gbdt70", "stack70", "rv_1m", "mix0.1"):
        byic[k] = {str(y): round(ric(np.where(sy[:, None] == y, S[k], np.nan),
                                     np.where(sy[:, None] == y, Y24, np.nan)), 4)
                   for y in years}
    R["by_year_ic_h24"] = byic
    print("by_year_ic:", json.dumps(byic, ensure_ascii=False))
    feats = ["rv_1m", "jump_max_1m", "amihud", "log_value", "active_min_density",
             "va_share_prev", "ret_1h", "ret_intraday", "ret_tod_z", "range_pos",
             "vwap_dev", "rank_ret_1h", "ret_overnight", "bvc_signed_vol", "vpin_proxy",
             "auc_open_ret", "auc_close_ret", "ret_xs_sector", "rskew_60", "rkurt_60",
             "vol_z", "val_z", "hour_int"]
    fic = {}
    for f in feats:
        if f not in fnames:
            continue
        Fm = mat(np.asarray(X[:, fnames.index(f)], dtype=np.float64))
        fic[f] = {"ic_raw_h8": round(ric(Fm, Y8), 4), "ic_raw_h24": round(ric(Fm, Y24), 4)}
    R["feature_ic"] = fic
    print("feature_ic:", json.dumps(fic, ensure_ascii=False))
    rk = {}
    for f in ("rv_1m", "amihud", "ret_1h", "range_pos", "ret_tod_z", "vwap_dev",
              "log_value", "active_min_density", "jump_max_1m", "va_share_prev",
              "bvc_signed_vol", "vol_z", "val_z", "hour_int", "rkurt_60", "ret_overnight"):
        if f in fnames:
            rk[f] = pd.Series(X[:, fnames.index(f)]).groupby(
                pd.Series(slot)).rank(pct=True).to_numpy()
    gate = (rk["rv_1m"] >= 0.8) | (rk["amihud"] >= 0.8)
    okr = fin

    def stats(m):
        r = y24[m]
        return {"n": int(r.size), "mean_bp": round(float(r.mean() * 1e4), 1),
                "p_pos": round(float(np.mean(r > 0)), 3),
                "p_ge_4pct": round(float(np.mean(r >= 0.04)), 3),
                "p_le_m4pct": round(float(np.mean(r <= -0.04)), 3),
                "e_r_ge4pct": round(float(r[r >= 0.04].mean()), 4),
                "e_r_le_m4pct": round(float(r[r <= -0.04].mean()), 4)}

    R["gate_stats"] = {"share": round(float(gate[okr].mean()), 3),
                       "ALL": stats(okr), "GATE": stats(okr & gate),
                       "NOT_GATE": stats(okr & ~gate)}
    print("gate:", json.dumps(R["gate_stats"], ensure_ascii=False))
    big = okr & (np.abs(y24) >= 0.04)
    sg = {}
    for f in ("ret_1h", "ret_tod_z", "range_pos", "vwap_dev", "ret_overnight",
              "bvc_signed_vol", "vol_z", "val_z", "rkurt_60", "hour_int", "rv_1m",
              "log_value", "active_min_density", "jump_max_1m"):
        s = rk[f] - 0.5
        nz = np.abs(s) > 1e-12
        tr, va = big & gate & ~is_val & nz, big & gate & is_val & nz

        def acc(mask, sgn):
            if mask.sum() == 0:
                return None
            return round(float(np.mean(np.sign(sgn * s[mask]) == np.sign(y24[mask]))), 3)

        sg[f] = {"tr_plus": acc(tr, 1), "va_plus": acc(va, 1),
                 "tr_minus": acc(tr, -1), "va_minus": acc(va, -1),
                 "n_tr": int(tr.sum()), "n_va": int(va.sum()),
                 "zero_share": round(float(1.0 - nz.mean()), 3)}
    R["sign_acc_single"] = sg
    print("sign_single:", json.dumps(sg, ensure_ascii=False))
    use = [f for f in ("ret_1h", "ret_tod_z", "range_pos", "vwap_dev", "ret_overnight",
                       "bvc_signed_vol", "rkurt_60", "vol_z", "val_z", "log_value",
                       "active_min_density", "va_share_prev", "jump_max_1m", "rv_1m",
                       "amihud", "hour_int") if f in rk]
    Z = np.nan_to_num(np.column_stack([rk[f] - 0.5 for f in use]), nan=0.0)
    ysg = np.where(np.isfinite(np.sign(y24)), np.sign(y24), 0.0)
    ols = {}
    for scope, mfit in (("all_rows", okr & ~is_val), ("gated_only", okr & gate & ~is_val)):
        w, *_ = np.linalg.lstsq(Z[mfit], ysg[mfit], rcond=None)
        s = Z @ w
        evr = okr & is_val
        for nm_, sub in (("val_gate_big", evr & gate & (np.abs(y24) >= 0.04)),
                         ("val_gate", evr & gate), ("val_all", evr)):
            ols[f"{scope}__{nm_}"] = {
                "n": int(sub.sum()),
                "acc": round(float(np.mean(np.sign(s[sub]) == np.sign(y24[sub]))), 4),
                "corr": round(float(np.corrcoef(s[sub], y24[sub])[0, 1]), 4)}
    R["sign_acc_ols"] = ols
    print("sign_ols:", json.dumps(ols, ensure_ascii=False))
    bo = np.asarray(Y[:, tnames.index("barrier_outcome_24")], dtype=np.float64)
    okb = np.isfinite(bo) & okr
    br = {}
    for tag, m in (("train", okb & ~is_val), ("val", okb & is_val)):
        up, dn, mid = m & (y24 >= 0.04), m & (y24 <= -0.04), m & (np.abs(y24) < 0.02)
        hit = m & (bo != 2)
        br[tag] = {
            "n": int(m.sum()),
            "shares": {str(int(k)): round(float(v), 3) for k, v in
                       zip(*np.unique(bo[m], return_counts=True))},
            "up4_sl_first": round(float(np.mean(bo[up] == 0)), 3),
            "up4_tp_first": round(float(np.mean(bo[up] == 1)), 3),
            "up4_timeout": round(float(np.mean(bo[up] == 2)), 3),
            "dn4_sl_first": round(float(np.mean(bo[dn] == 0)), 3),
            "dn4_tp_first": round(float(np.mean(bo[dn] == 1)), 3),
            "dn4_timeout": round(float(np.mean(bo[dn] == 2)), 3),
            "mid_sl_first": round(float(np.mean(bo[mid] == 0)), 3),
            "mid_tp_first": round(float(np.mean(bo[mid] == 1)), 3),
            "mid_timeout": round(float(np.mean(bo[mid] == 2)), 3),
            "sign_agree_hit": round(float(np.mean(np.sign(bo[hit]) == np.sign(y24[hit]) + 1)), 3),
            "hit_share": round(float(hit.sum() / max(m.sum(), 1)), 3),
        }
    R["barrier_alignment"] = br
    print("barrier:", json.dumps(br, ensure_ascii=False))
    R["elapsed_s"] = round(time.time() - t0, 1)
    payload = hashlib.sha256(json.dumps(R, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    R["payload_sha256"] = payload
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# probe-plan-20261226 — числовые основания PLAN-20261226w", "",
             f"- payload_sha256: `{payload}`", f"- elapsed_s: {R['elapsed_s']}", ""]
    for sec in ("dataset", "target_ret_net_h24", "cross_section", "ic_and_ev", "oracle_ladder",
                "by_year_dsel20_bp", "by_year_ic_h24", "feature_ic", "gate_stats",
                "sign_acc_single", "sign_acc_ols", "barrier_alignment"):
        lines += [f"## {sec}", "", "```json",
                  json.dumps(R[sec], indent=1, ensure_ascii=False), "```", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("payload_sha256:", payload)
    print("wrote:", out.with_suffix(".json"), out.with_suffix(".md"))
    return 0



if __name__ == "__main__":
    raise SystemExit(main())

