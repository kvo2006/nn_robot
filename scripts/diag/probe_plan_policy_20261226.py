"""План-20261226w (рев.3): политика книги judge v5 — сайзинг по уверенности + месячный пол.

Патч-копия judge v4 (frozen-оригинал не трогается): ``W_RANK`` (веса по рангу |s−mu|),
``FLOOR_MTD`` (жёсткий месячный пол, ADR-0048). Parity при ``W_RANK=None, FLOOR_MTD=None``
обязателен. Пишет ``reports/probe-plan-policy-20261226.{json,md}``: parity, профиль EV по
рангу пика, таблица (k, маска, decay, пол) — mean/p5/worst/maxDD/σ + train/val.

df-h1 (read-only, ≤ VAL_END, n_test=0). CPU ~2 мин.
Запуск:  $env:PYTHONPATH="src;scripts"; .\\scripts\\run.ps1 scripts/diag/probe_plan_policy_20261226.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diag"))
import surge_d0_20261224 as s0  # noqa: E402

SRC = ROOT / "src/nn_robot/signal/surge_judge_v4.py"
PATCHED = ROOT / ".tmp/_judge_v5_policy.py"
VAL_END = pd.Timestamp("2025-04-23")


def build_patched() -> None:
    t = SRC.read_text(encoding="utf-8")
    t = t.replace("import numpy as np", "import numpy as np\nW_RANK = None\nFLOOR_MTD = None", 1)
    t = t.replace("            for col_idx in order:",
                  "            for _rank, col_idx in enumerate(order, start=1):", 1)
    t = t.replace("                w = nav / k",
                  "                w = nav * ((W_RANK[min(_rank, len(W_RANK)) - 1] if W_RANK else 1.0 / k))", 1)
    t = t.replace("    defensive = False\n", "    defensive = False\n    month_floor = False\n", 1)
    t = t.replace("            cur_month = mk\n",
                  "            cur_month = mk\n            month_floor = False\n", 1)
    t = t.replace("            trig = bool((mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT))",
                  "            if FLOOR_MTD is not None and mtd <= FLOOR_MTD:\n"
                  "                month_floor = True\n"
                  "            trig = bool((mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT))", 1)
    t = t.replace("            if day_cash and pos:", "            if (day_cash or month_floor) and pos:", 1)
    t = t.replace("        allowed = risk_on and (not defensive) and (not day_stop) and (not day_cash)",
                  "        allowed = (risk_on and (not defensive) and (not day_stop) and (not day_cash)\n"
                  "                   and (not month_floor))", 1)
    for needle in ("W_RANK", "FLOOR_MTD", "month_floor"):
        assert t.count(needle) >= 2, needle
    PATCHED.write_text(t, encoding="utf-8")


def load_js():
    build_patched()
    spec = importlib.util.spec_from_file_location("judge_v5_policy", PATCHED)
    js = importlib.util.module_from_spec(spec)
    sys.modules["judge_v5_policy"] = js
    spec.loader.exec_module(js)
    return js


def prof(k: int, dec: float) -> list:
    w = np.array([dec ** i for i in range(k)])
    return list(w / w.sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/probe-plan-policy-20261226"))
    a = ap.parse_args(argv)
    t0 = time.time()
    js = load_js()
    panel, ep, S_n1, idx_p, fn_p, tn_p, fi_p, ti_p, X_p, Y_p, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(
        ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}
    hidx = list(panel.hidx)
    hidx_ts = pd.to_datetime(np.asarray(hidx))
    hour = np.asarray(panel.slot_hour)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90 = float(np.nanquantile(v[hidx_ts <= s0.TRAIN_END], 0.90))
    masks = {"none": np.ones(panel.n, bool),
             "h11": np.where(np.isfinite(v), hour >= 11, True),
             "both90": np.where(np.isfinite(v), (hour >= 11) & (v <= q90), True)}
    seg_tr = (hidx_ts.min(), pd.Timestamp(s0.TRAIN_END))
    seg_va = (pd.Timestamp(s0.FIRST_VAL_DAY), VAL_END)

    def run(Sm, k, mtag, w_rank, floor):
        js.W_RANK = w_rank
        js.FLOOR_MTD = floor
        r = js.judge_hh_v4(panel, np.array(Sm, dtype=np.float64, copy=True), entry_map=ep,
                           signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                           tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                           sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=masks[mtag])
        b = s0._book(r, k)
        eq = np.asarray(r.eq, dtype=float)
        m = pd.Series(eq, index=hidx).dropna().resample("ME").last().pct_change() * 100
        m = m[m.index <= VAL_END]
        tr = s0._month_metrics_in(eq, hidx, seg_tr[0], seg_tr[1])
        va = s0._month_metrics_in(eq, hidx, seg_va[0], seg_va[1])
        o = {"n": b["n"], "evg_bp": b["ev_gross_bp"], "mean": b["mean_pct"], "p5": b["p5_pct"],
             "worst": b["worst_pct"], "dd": b["maxdd_pct"], "sd": round(float(m.std()), 2),
             "cost_drag": b["cost_drag_pct"], "train": tr, "val": va}
        o["PASS"] = bool(o["mean"] >= 3 and o["p5"] >= -3 and o["worst"] >= -3 and o["dd"] >= -10)
        return o

    R: dict = {"generated_by": "scripts/diag/probe_plan_policy_20261226.py",
               "dataset": "df-h1-20261220", "n_test_read": 0, "val_end": str(VAL_END.date()),
               "vol_q90_train": round(q90, 6)}
    par = run(S["gbdt70"], 8, "none", None, None)
    R["parity_v4_k8_none"] = {k_: par[k_] for k_ in ("n", "evg_bp", "mean", "p5", "worst", "dd")}
    R["parity_expected"] = {"n": 3115, "evg_bp": 64.4, "mean": 2.376, "p5": -3.69,
                            "worst": -4.19, "dd": -11.21}
    R["parity_ok"] = all(abs(par[k_] - R["parity_expected"][k_]) < 1e-9
                         for k_ in ("n", "evg_bp", "mean", "p5", "worst", "dd"))
    print("parity:", R["parity_ok"], R["parity_v4_k8_none"])

    M = S["gbdt70"]          # профиль EV по рангу пика — для gbdt70 (val)
    acc = np.zeros(8)
    cnt = 0
    for i in range(int(np.argmax(hidx_ts >= seg_va[0])), panel.n):
        row = M[i]
        ok = np.flatnonzero(np.isfinite(row) & np.isfinite(ret24m[i]))
        if ok.size < 20:
            continue
        mu = float(np.mean(row[ok]))
        order = ok[np.argsort(-np.abs(row[ok] - mu), kind="stable")[:8]]
        acc += np.sign(row[order] - mu) * ret24m[i, order]
        cnt += 1
    R["pick_rank_profile_val_bp"] = [round(float(x), 1) for x in (acc / max(cnt, 1) * 1e4)]
    print("profile:", R["pick_rank_profile_val_bp"])

    R["policy"] = {}
    for k in (5, 8):
        for mtag in ("none", "both90"):
            for dec in (0.55, 0.65, 0.70):
                for floor in (None, -0.020, -0.025):
                    o = run(S["gbdt70"], k, mtag, prof(k, dec), floor)
                    key = f"k{k}_{mtag}_d{dec}_f{floor}"
                    R["policy"][key] = {kk: o[kk] for kk in ("n", "evg_bp", "mean", "p5",
                                                             "worst", "dd", "sd", "cost_drag", "PASS")}
                    R["policy"][key]["train_mean"] = o["train"]["mean_pct"]
                    R["policy"][key]["train_worst"] = o["train"]["worst_pct"]
                    R["policy"][key]["val_mean"] = o["val"]["mean_pct"]
                    R["policy"][key]["val_worst"] = o["val"]["worst_pct"]
                    print(key, json.dumps(R["policy"][key], ensure_ascii=False),
                          f"[{time.time()-t0:.0f}s]")
    R["elapsed_s"] = round(time.time() - t0, 1)
    payload = hashlib.sha256(json.dumps(R, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    R["payload_sha256"] = payload
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    lines = ["# probe-plan-policy-20261226 — политика книги judge v5 (сайзинг + месячный пол)", "",
             f"- payload_sha256: `{payload}` · elapsed_s: {R['elapsed_s']} · n_test_read: 0", "",
             f"- parity v5(None,None) == v4: **{R['parity_ok']}** {R['parity_v4_k8_none']}", "",
             f"- профиль EV по рангу пика (val, бп): {R['pick_rank_profile_val_bp']}", "",
             "## policy", "", "```json",
             json.dumps(R["policy"], indent=1, ensure_ascii=False, default=str), "```", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("payload_sha256:", payload)
    print("wrote", out.with_suffix(".json"), out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

