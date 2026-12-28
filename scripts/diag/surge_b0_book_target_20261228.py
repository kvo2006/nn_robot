"""T-20261228-109 / AMEND-B0 — CPU-фаза Stage B: book-осознанное целевое + судья-мера + oracle.

B0 (DIAG, non-material; пре-рег AMEND в TRIALS ДО кода):
  1. build Y_book — реализованная net-доходность ДЛИННОЙ позиции по геометрии судьи v5
     на (slot, name) изолированно (вход delay-7, sl_i=max(2 %, 2·ATR20), tp_i=4·sl_i,
     H=24 own-bar + wall 48, gap-fill, r_net = (x/e·(1−c))/(1+c) − 1, c=7.25 бп/сторона).
  2. D_book@k — судья-совместимая мера (де-центрированный top-|G|-signed) на val,
     sanity на frozen gbdt70/mlp70 (B0-K1/K2/K3 ворота пре-рега).
  3. ORACLE (B0-K4): полная frozen-батарея run_experiment со скором G=Y_book —
     верхняя граница, насколько книга может вырасти при идеальном book-предикторе.

test не читается (панель ≤ VAL_END), frozen не меняется, GPU 0. Канон==RERUN.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0              # noqa: E402
import surge_cand2_accept_20261228 as b     # noqa: E402

DS = ROOT / "data/processed/datasets/df-c1-20261225"
P2_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"

# --- book-геометрия судьи v5 (frozen) ---------------------------------------
SL_FLOOR = 0.02          # s0.SL_ATR
K_SL = 2.0               # s0.K_SL_ATR
TP_MULT = 4.0            # '4sl'
H_CANON, WALL_CANON = 24, 48
COST_BP = 7.25           # COST_BP_PER_SIDE (RT 14.5 бп)
KS = (4, 5, 8)
K_CI = 8
B_BOOT = 2000
SEED = 20261228


def payload_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def build_y_book(sh: dict) -> np.ndarray:
    """(n, m) r_net длинной позиции по геометрии судьи v5 (изолированный forward-окно)."""
    panel = sh["panel"]
    C, H, L, Op = panel.close, panel.high, panel.low, panel.open
    atr = sh["atr"]
    ep = sh["ep"]
    n, m = C.shape
    cost = COST_BP / 1e4
    oc = np.full((n, m), np.nan)
    days = panel.slot_day
    hours = panel.slot_hour
    for j in range(m):
        skey = str(panel.secids[j])
        own = np.flatnonzero(np.isfinite(C[:, j]))
        if len(own) < 8:
            continue
        # позиция 'own' в own-массиве для скорости поиска
        hi_a = H[own, j]
        lo_a = L[own, j]
        cl_a = C[own, j]
        op_a = Op[own, j]
        # entry open (delay-7) per own-бар (ключ как build_entry_map: str/ts/int)
        ep_a = np.full(len(own), np.nan)
        for idx, s in enumerate(own):
            v = ep.get((skey, pd.Timestamp(days[s]), int(hours[s])))
            if v is not None:
                ep_a[idx] = float(v)
        atr_a = atr[own, j]
        n_own = len(own)
        for idx in range(n_own):
            e = float(ep_a[idx])
            if not np.isfinite(e):
                continue
            a = float(atr_a[idx])
            if not np.isfinite(a):
                continue
            s = int(own[idx])
            sl = max(SL_FLOOR, K_SL * a)
            tp = TP_MULT * sl
            slev = e * (1.0 - sl)
            tlev = e * (1.0 + tp)
            hi_win = hi_a[idx + 1:idx + 1 + H_CANON]
            lo_win = lo_a[idx + 1:idx + 1 + H_CANON]
            cl_win = cl_a[idx + 1:idx + 1 + H_CANON]
            op_win = op_a[idx + 1:idx + 1 + H_CANON]
            # wall (по слотам) может обрезать раньше, чем 24 own-бара
            slots = own[idx + 1:idx + 1 + H_CANON]
            wall = slots <= s + WALL_CANON
            if not wall.any():
                continue
            hi_w = hi_win[wall]
            lo_w = lo_win[wall]
            cl_w = cl_win[wall]
            op_w = op_win[wall]
            slh = np.flatnonzero(lo_w <= slev)
            tph = np.flatnonzero(hi_w >= tlev)
            if slh.size and tph.size:
                k = int(min(slh[0], tph[0]))
                barr = slev if slh[0] <= tph[0] else tlev
                x = float(op_w[k]) if (op_w[k] < slev if slh[0] <= tph[0]
                                       else op_w[k] > tlev) else barr
            elif slh.size:
                k = int(slh[0])
                x = float(op_w[k]) if op_w[k] < slev else slev
            elif tph.size:
                k = int(tph[0])
                x = float(op_w[k]) if op_w[k] > tlev else tlev
            else:
                x = float(cl_w[-1])
            r_net = (x / e * (1.0 - cost)) / (1.0 + cost) - 1.0
            oc[s, j] = r_net
    return oc


def per_slot_d(dels: list, G, Y, ms: np.ndarray, k: int) -> None:
    """Appends per-slot D_book дельты (mean(sd·Y|top-k) − mean(sd·Y|all)) к ``dels``.
    ``ms`` — per-slot (n,) bool-маска (M_BOTH & val-сегмент). Итерируем СЛОТЫ,
    top-k — среди имён внутри слота (канонический per-slot D@8, прецедент T-106)."""
    for s in range(G.shape[0]):
        ok = ms[s] & np.isfinite(G[s, :]) & np.isfinite(Y[s, :])
        if int(ok.sum()) < k:
            continue
        g = G[s, ok]
        y = Y[s, ok]
        mu = float(np.mean(g))
        sd = np.sign(g - mu)
        base = float(np.mean(sd * y))
        order = np.argsort(-np.abs(g - mu), kind="stable")
        top = sd[order[:k]] * y[order[:k]]
        dels.append(float(np.mean(top)) - base)


def d_book(G, Y, ms: np.ndarray, k: int) -> dict:
    dels: list = []
    per_slot_d(dels, G, Y, ms, k)
    n = len(dels)
    if n == 0:
        return {"k": int(k), "d_book_bp": None, "raw_top_bp": None, "n_slots": 0}
    d = np.asarray(dels)
    rng = np.random.default_rng(SEED)
    diffs = np.empty(B_BOOT)
    for i in range(B_BOOT):
        diffs[i] = d[rng.integers(0, n, n)].mean()
    return {
        "k": int(k),
        "d_book_bp": round(float(d.mean()) * 1e4, 2),
        "raw_top_bp": None,
        "ci_lo": round(float(np.quantile(diffs, 0.025)) * 1e4, 2),
        "ci_hi": round(float(np.quantile(diffs, 0.975)) * 1e4, 2),
        "n_slots": int(n),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "reports/surge-b0-book-target-20261228"))
    ap.add_argument("--oracle", action="store_true",
                    help="прогнать frozen-батарею со скором G=Y_book (B0-K4)")
    ap.add_argument("--placebo-n", type=int, default=b.PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    a = ap.parse_args(argv)

    t0 = time.time()
    b._SCORE_PATH = str(ROOT / "reports/surge-cand4-mlp70.S.npz")
    b._FIXTURE = None
    sh = b._shared()
    if not (sh["val_end"] == pd.Timestamp(s0.VAL_END)):
        raise AssertionError(f"val_end {sh['val_end']} != frozen {s0.VAL_END}")
    Y = build_y_book(sh)
    hidx_dt = sh["hidx_dt"]
    is_tr = hidx_dt <= sh["train_end"]
    row_val = (hidx_dt > sh["train_end"]) & (hidx_dt <= sh["val_end"])
    ms_val = sh["M_BOTH"] & row_val
    tr_mask = sh["M_BOTH"][:, None] & is_tr[:, None]
    va_mask = sh["M_BOTH"][:, None] & row_val[:, None]

    # frozen scores (gbdt70/mlp70) — для sanity D_book
    fz = np.load(P2_NPZ)
    gbdt70 = np.asarray(fz["gbdt70"], dtype=np.float64)
    mlp70 = np.asarray(fz["mlp70"], dtype=np.float64)

    cov_all = np.isfinite(Y)
    cov_tr = cov_all & tr_mask
    cov_va = cov_all & va_mask
    n_val_slots = int(np.unique(np.flatnonzero(ms_val)).size)
    slots_ge_k = 0
    slots_tot = 0
    val_slot_idx = np.flatnonzero(ms_val)
    for s in val_slot_idx:
        slots_tot += 1
        if int(np.isfinite(Y[s, :]).sum()) >= K_CI:
            slots_ge_k += 1
    cov_stats = {
        "y_finite": int(cov_all.sum()),
        "tr_share": round(float(cov_tr.sum() / max(1, int(tr_mask.sum()))), 4),
        "va_share": round(float(cov_va.sum() / max(1, int(va_mask.sum()))), 4),
        "val_slots_ge_k_share": round(slots_ge_k / max(1, slots_tot), 4),
    }

    # D_book sanity на frozen скорах (B0-K2)
    d_rows = []
    for name, G in (("gbdt70", gbdt70), ("mlp70", mlp70)):
        for k in KS:
            d_rows.append({"score": name, **d_book(G, Y, ms_val, k)})

    gates = {
        "B0_K1_coverage": (cov_stats["tr_share"] >= 0.01 and cov_stats["va_share"] >= 0.01
                           and cov_stats["val_slots_ge_k_share"] >= 0.30),
        "B0_K2_gbdt70_pos_and_order": bool(
            d_rows[0]["d_book_bp"] is not None and d_rows[0]["d_book_bp"] > 0
            and d_rows[0]["d_book_bp"] >= d_rows[3]["d_book_bp"]),
        "B0_K3_n_test": int((hidx_dt > sh["val_end"]).sum()) == 0,
    }

    report = {
        "kind": "T-20261228-109/AMEND-B0 Stage B CPU phase (DIAG, non-material; NOT a candidate)",
        "measure": "Y_book = judge-v5 long net per-unit r_net; D_book@k = de-centered "
                   "mean(sd·Y|top-k) - mean(sd·Y|all-slot), val",
        "geometry": {"sl_floor": SL_FLOOR, "k_sl": K_SL, "tp_mult": TP_MULT,
                     "H": H_CANON, "wall": WALL_CANON, "cost_bp_side": COST_BP},
        "val_seg": f"[{s0.FIRST_VAL_DAY}, {s0.VAL_END}]",
        "cov_stats": cov_stats,
        "d_book": d_rows,
        "gates": gates,
        "seed": SEED, "B_boot": B_BOOT,
    }

    oracle_summary = None
    if a.oracle:
        npz_path = ROOT / "reports/surge-b0-book-target-20261228-oracle.S.npz"
        prov = {"kind": "Y_book oracle score (DIAG, non-material)",
                "ticket": "T-20261228-109/B0", "key": "G", "oracle": True,
                "shape": list(Y.shape), "geometry": report["geometry"]}
        np.savez(npz_path, G=np.asarray(Y, dtype=np.float64),
                 provenance=json.dumps(prov, ensure_ascii=False))
        # _shared() lru_cache накоплен с _SCORE_PATH=cand4 — сбросить, чтобы
        # run_experiment(+его _shared) реально прочитал G=Y_book из oracle.npz
        b._shared.cache_clear()
        rep = b.run_experiment(score_path=npz_path, n_workers=a.n_workers,
                               use_pool=True, placebo_n=a.placebo_n)
        rep["payload_sha256"] = b.a1._payload_sha(rep)
        oracle_summary = {
            "payload_sha256": rep["payload_sha256"],
            "deployment": b.a1._py(rep["deployment"]),
            "book": b.a1._py(rep["canon"]["book"]),
            "segments": b.a1._py(rep["canon"]["segments"]),
            "ci_lb": rep["canon"]["ci"]["lb"],
            "placebo_p": rep["placebo"]["p_deployment"],
            "by_year": b.a1._py({kk: v["mean"] for kk, v in
                                 rep["canon"]["by_year"].items()}),
            "verdict": rep["verdict"],
            "audit": b.a1._py(rep["audit"]),
        }
        report["oracle"] = oracle_summary
        report["oracle_decision"] = (
            "CONTINUE_StageB" if oracle_summary["book"]["mean_pct"] >= 3.0
            else "KILL_StageB_move_far_queue")

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["payload_sha256"] = payload_sha(
        {k: v for k, v in report.items() if k not in ("elapsed_s", "payload_sha256")})
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps({k: v for k, v in report.items() if k != "oracle"},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# T-20261228-109/AMEND-B0 — book-осознанное целевое (Y_book) + судья-мера D_book + oracle",
          f"payload `{report['payload_sha256'][:8]}…` | val {report['val_seg']} | geom "
          f"{json.dumps(report['geometry'], ensure_ascii=False)}",
          "",
          "## Coverage (B0-K1)",
          f"- `{json.dumps(cov_stats, ensure_ascii=False)}` · gates `{json.dumps(gates, ensure_ascii=False)}`",
          "",
          "## D_book@k (val, сanity frozen) → бп",
          "| score | k | D_book | CI | n_slots |", "|---|---|---|---|---|"]
    for r in d_rows:
        md.append(f"| {r['score']} | {r['k']} | {r['d_book_bp']} | "
                  f"{r['ci_lo']}…{r['ci_hi']} | {r['n_slots']} |")
    if oracle_summary is not None:
        md.append("")
        md.append("## Oracle (G=Y_book, frozen battery) — B0-K4")
        md.append(f"- payload `{oracle_summary['payload_sha256']}` · deployment "
                  f"`{json.dumps(oracle_summary['deployment'], ensure_ascii=False)}`")
        md.append(f"- book `{json.dumps(oracle_summary['book'], ensure_ascii=False)}`")
        md.append(f"- segments `{json.dumps(oracle_summary['segments'], ensure_ascii=False)}` · "
                  f"CI LB {oracle_summary['ci_lb']} · placebo p {oracle_summary['placebo_p']}")
        md.append(f"- by_year `{json.dumps(oracle_summary['by_year'], ensure_ascii=False)}` · "
                  f"verdict {oracle_summary['verdict']} · решение {report['oracle_decision']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({"payload_sha256": report["payload_sha256"],
                      "cov": cov_stats, "gates": gates,
                      "d_book": d_rows,
                      "oracle": oracle_summary,
                      "elapsed_s": report["elapsed_s"]}, ensure_ascii=False))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
