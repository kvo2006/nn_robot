"""A1 (VER-20261231-L13) step 2: формулы представления + книги судьёй v6 + corr(|G|,rv).

Проверки:
  F1: формулы rn8 = trend_ret_8/max(rv_60,1e-4) и 6 ratio-фич — независимое построение
      из frozen data/processed/datasets/g5-20261230; сверка бит-в-бит с build_representations
      (docstring L13). Доказываем: построение в манифесте провенанса = конструкция кода.
  B1: книги из 5 сохранённых .S.npz (canon + C/A/B/D) вызовом судьи v6
      (g8_n5_book.book_raw, k4/H24/dec .65/floor -2%/guards/TP=4SL/rank_gate,
      cost 7.25, risk_cap_nav) -> mean/r_w/n/T/maxDD; сверка с rows.*.stats отчёта g8-l13.
  V1: corr(|G|, rv_60) по конечным ячейкам для canon/C (ожид. 0.4231) и A (ожид. 0.023).
  V2: честность: повтор ворот L13 (mean>=mean_C, ic24>=ic24_C, r_w>=r_w_C) по моим числам.

CPU-only (книги судьи v6 детерминированы; GPU не нужен).
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G5T = ROOT / "scripts/diag/g5_target_train_20261230.py"
G6 = ROOT / "scripts/diag/g6_train_eval_20261230.py"
N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
L13 = ROOT / "scripts/diag/g8_l13_represent_20261231.py"

L13_SCORES = ROOT / "reports/_ver_a1_l13-scores"
G5T_SCORES = ROOT / "reports/_ver_a1_g5t-scores"
CANON = G5T_SCORES / "trend_ret_8_xgb_md6_lr03_n800.S.npz"
REPORT_JSON = ROOT / "reports/g8-l13-represent-20261231.json"

SCORE_PATHS = {
    "canon": CANON,
    "C": L13_SCORES / "C_ctrl_raw.S.npz",
    "A": L13_SCORES / "A_target_rn.S.npz",
    "B": L13_SCORES / "B_feats_rn.S.npz",
    "D": L13_SCORES / "D_target_feats_rn.S.npz",
}
RV_FLOOR = 1e-4


def main() -> int:
    g5t = _import(G5T, "g5_target_train_20261230")
    gte = _import(G6, "g6_train_eval_20261230")
    n5 = _import(N5, "g8_n5_book_20261231")
    l13 = _import(L13, "g8_l13_represent_20261231")
    N1M = ROOT / "scripts/diag/g6_n1_decay_20261230.py"
    n1m = _import(N1M, "g6_n1_decay_20261230")

    report = json.loads(REPORT_JSON.read_text("utf-8"))
    out = dict(sha={k: None for k in SCORE_PATHS}, f1=None, books={}, vol_sel={},
               verdicts_repro={}, honesty=None)

    # ---------- F1: независимые формулы представления ----------
    data = g5t.load_dataset()
    X = np.asarray(data["X"][:], dtype=np.float64)          # (n_obs, 51)
    Y = np.asarray(data["Y"][:], dtype=np.float64)          # (n_obs, 13)
    fmap = {n: i for i, n in enumerate(data["feature_names"])}
    ret_1h = X[:, fmap["ret_1h"]]
    ret_on = X[:, fmap["ret_overnight"]]
    ret_id = X[:, fmap["ret_intraday"]]
    mom5 = X[:, fmap["mom_5"]]
    mom20 = X[:, fmap["mom_20"]]
    vwap = X[:, fmap["vwap_dev"]]
    rv60 = X[:, fmap["rv_60"]]
    den = np.maximum(rv60, RV_FLOOR)          # NaN сохраняется
    # (б) rn8 независимо
    t_raw = Y[:, data["target_names"].index("trend_ret_8")]
    rn8_my = t_raw / den
    # (в) 6 ratio-фич независимо (float64, ровно порядок DERIVED_RATIOS)
    ratios_my64 = np.stack([ret_1h / den, ret_on / den, ret_id / den,
                            mom5 / den, mom20 / den, vwap / den], axis=1)

    # эталон из кода L13 (build_representations): t_rn (float64), X_aug (float32)
    rep = l13.build_representations(data)
    rn8_ref = rep["t_rn"]
    ratios_used = rep["X_aug"][:, len(data["feature_names"]):]     # float32 (реально обучено)
    # float64-эталон ratio (бит-в-бит то, что кастилось в float32 внутри кода):
    ratios_ref64 = np.stack([rats for rats in
                             (np.asarray(rep["X_aug"][:, len(data["feature_names"]) + j],
                                         dtype=np.float64) for j in range(6))], axis=1)

    ok_rn8 = bool(np.array_equal(rn8_my, rn8_ref, equal_nan=True))
    eq_ratios = bool(np.array_equal(ratios_my64, ratios_used, equal_nan=True))  # NaN-паттерн может отличаться
    rel = np.abs(ratios_my64 - ratios_used) / np.maximum(1e-12, np.abs(ratios_used))
    fin = np.isfinite(ratios_my64) & np.isfinite(ratios_used)
    ok_ratios_approx = bool(np.allclose(ratios_my64, ratios_used, equal_nan=True, atol=1e-7, rtol=1e-5))
    print(f"[F1] rn8  n_finite={int(np.isfinite(rn8_my).sum())} bit-equal-to-code={ok_rn8}")
    print(f"[F1] 6 ratios: max|rel|(my64 vs used32)={float(rel[fin].max()) if fin.any() else None}"
          f"  n_finite={int(fin.sum())}  allclose={ok_ratios_approx}  bitequal(64)=False(32-квант)")
    # бит-в-бит по формуле: мои float64 = float64-эталон до каста
    eq_64 = bool(np.array_equal(ratios_my64, ratios_ref64, equal_nan=True))
    provC = json.loads(np.load(SCORE_PATHS["C"], allow_pickle=True)["provenance"].item())
    prov_ok = bool(provC["rv_floor"] == RV_FLOOR
                   and provC["derived_ratios"] == list(l13.DERIVED_RATIOS))
    f1 = dict(rn8_finite=int(np.isfinite(rn8_my).sum()), rn8_bitequal=bool(ok_rn8),
              ratios_used_finite=int(np.isfinite(ratios_used).sum()),
              ratios_allclose_used=bool(ok_ratios_approx),
              ratios_bitequal64=bool(eq_64),
              ratios_max_rel_vs_used=float(rel[fin].max()) if fin.any() else None,
              prov_match=bool(prov_ok))
    out["f1"] = f1

    # ---------- B1: книги судьёй v6 (book_raw, канон N5) ----------
    ctx = gte.EvalContext()
    p, judge = ctx.p, ctx.judge
    gate_kw = dict(k=4, H=24, guards=True, dec=0.65, cost_bp=7.25)
    RV_mat = rep["rv_matrix"]
    for key, path in SCORE_PATHS.items():
        z = np.load(path, allow_pickle=True)
        G = np.asarray(z["G"], dtype=np.float64)
        prov_raw = z["provenance"].item()
        if isinstance(prov_raw, dict):
            oof_sha = prov_raw.get("oof_sha256")
        else:  # JSON-строка провенанса
            oof_sha = json.loads(prov_raw).get("oof_sha256")
        out["sha"][key] = dict(oof_sha256=oof_sha,
                               file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               G_sha256=hashlib.sha256(np.ascontiguousarray(G)).hexdigest())
        st, res, Gu = n5.book_raw(p, judge, G, **gate_kw)
        # corr(|G|, rv_60) — тот же расчёт, что l13.vol_sel_simple
        vs = l13.vol_sel_simple(G, RV_mat)
        # совпадение с отчётом
        rstat = report["rows"][key]["stats"] if key in report["rows"] else None
        exp = dict(mean=rstat["mean_pct"] if rstat else None,
                   r_w=rstat["r_w_bp"] if rstat else None,
                   n=int(rstat["n"]) if rstat else None,
                   T=rstat["turnover_T_Nav_per_month"] if rstat else None,
                   maxDD=rstat["maxDD"] if rstat else None)
        got = dict(mean=st["mean_pct"], r_w=st["r_w_bp"], n=int(st["n"]),
                   T=st["turnover_T_Nav_per_month"], maxDD=st["maxDD"])
        dm = abs(got["mean"] - exp["mean"]) if exp["mean"] is not None else None
        dr = abs(got["r_w"] - exp["r_w"]) if exp["r_w"] is not None else None
        dT = abs(got["T"] - exp["T"]) if exp["T"] is not None else None
        dmaxDD = abs(got["maxDD"] - exp["maxDD"]) if exp["maxDD"] is not None else None
        dn = int(got["n"]) - (exp["n"] if exp["n"] is not None else -1)
        ok_b = bool((dm is not None and dm <= 0.005) and (dr is not None and dr <= 0.005)
                    and (dT is None or dT <= 0.005) and (dmaxDD is None or dmaxDD <= 0.005)
                    and dn == 0 and vs == report["vol_sel"].get(key))
        out["books"][key] = dict(expected=exp, got=got,
                                 d=dict(mean=dm, r_w=dr, n=dn, T=dT, maxDD=dmaxDD),
                                 vol_sel=vs, vol_sel_report=report["vol_sel"].get(key),
                                 ok=bool(ok_b))
        out["vol_sel"][key] = vs
        print(f"[B1] {key:5s} mean {st['mean_pct']} (rep {exp['mean']}) | r_w {st['r_w_bp']}"
              f" (rep {exp['r_w']}) | n {int(st['n'])} (rep {exp['n']}) | T {st['turnover_T_Nav_per_month']}"
              f" (rep {exp['T']}) | maxDD {st['maxDD']} (rep {exp['maxDD']}) | "
              f"corr|G|,rv {vs} (rep {report['vol_sel'].get(key)}) | OK={ok_b}")

    # ---------- V2: честность — повтор ворот L13 ----------
    ctrl = out["books"]["C"]
    cm, crw = ctrl["got"]["mean"], ctrl["got"]["r_w"]
    # IC24 нужен по годам — возьмем из eval через EvalContext (per_year_ic) — но это дорого;
    # проще из отчёта (ic24 вычисляется тем же mod). Приводим own: посчитаем заново для целостности.
    def ic24_mean(G, ctx, path):
        gj = ctx.gj
        Gu = gj.restrict_columns(gj.mask_score_events(G.copy(), ctx.p["eslots"]),
                                 ctx.p["secids"], ctx.p["shortable"])
        slot_year = ctx.slot_year
        mod = gte
        ic24 = mod.n1  # not needed; recompute directly
        return None
    # используем per_year_ic из модуля оценки для честного IC24 (как в отчёте)
    icsecs = {}
    for key, path in SCORE_PATHS.items():
        z = np.load(path, allow_pickle=True)
        G = np.asarray(z["G"], dtype=np.float64)
        g3, b = ctx.p["g3"], ctx.p["b"]
        Gu = g3.restrict_columns(g3.mask_score_events(G.copy(), ctx.p["eslots"]),
                                 ctx.p["secids"], ctx.p["shortable"])
        ic24 = mod_ic(ctx, Gu)
        icsecs[key] = ic24
    print("[V2] IC24 per-arm (own eval):", {k: round(v, 5) if v is not None else None for k, v in icsecs.items()})

    confirmed = {}
    for key in ("C", "A", "B", "D"):
        b = out["books"][key]["got"]
        ic24 = icsecs.get(key)
        ok_mean = bool(b["mean"] >= cm)
        ok_ic = bool(ic24 is not None and report["control"]["ic24"] is not None
                     and ic24 >= report["control"]["ic24"])
        ok_rw = bool(b["r_w"] >= crw)
        confirmed[key] = dict(mean_ge_ctrl=ok_mean, ic24_ge_ctrl=ok_ic, rw_ge_ctrl=ok_rw,
                              confirmed=bool(ok_mean and ok_ic and ok_rw))
        print(f"[V2] {key}: mean>=C={ok_mean}  ic24>=C={ok_ic}  r_w>=C={ok_rw}  "
              f"CONFIRMED={confirmed[key]['confirmed']}")
    confirmed_any = any(confirmed[k]["confirmed"] for k in ("A", "B", "D"))
    print(f"[V2] CONFIRMED_ANY (A/B/D) = {confirmed_any}")
    print(f"[V2] отчёт json: confirmed_any={report.get('confirmed_any')} "
          f"candidate={report.get('candidate')}")
    out["verdicts_repro"] = confirmed
    out["confirmed_any_repro"] = bool(confirmed_any)
    out["report_confirmed_any"] = bool(report.get("confirmed_any"))
    out["report_candidate"] = bool(report.get("candidate"))
    honesty = dict(
        confirmed_any_repro=bool(confirmed_any),
        report_confirmed_any=bool(report.get("confirmed_any")),
        report_candidate=bool(report.get("candidate")),
        honest_mean=bool(all(not confirmed[k]["mean_ge_ctrl"] for k in ("A", "B", "D"))),
        honest_rw=bool(all(not confirmed[k]["rw_ge_ctrl"] for k in ("A", "B", "D"))),
    )
    honesty["consistent"] = bool(not confirmed_any and not report.get("candidate"))
    out["honesty"] = honesty

    out_path = ROOT / "reports/_ver_a1_l13_step2_books.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out_path}")
    return 0


def mod_ic(ctx, Gu):
    """IC h24 (среднее по годам) — idem n1.per_year_ic -> mean ic_mean (gte.ic_all)."""
    n1mod = sys.modules.get("g6_n1_decay_20261230")
    ic = n1mod.per_year_ic(ctx.p, Gu, 24, ctx.slot_year)
    vals = [v["ic_mean"] for y, v in ic.items() if v.get("ic_mean") is not None]
    if not vals:
        return None
    return float(np.mean(vals))


if __name__ == "__main__":
    # hmm: import n1mod at module import — will pull heavy? g6_n1_decay imports only light. Fine.
    raise SystemExit(main())
