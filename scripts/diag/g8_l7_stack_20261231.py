r"""L7 — ансамбль/стек/мета-модель на frozen-скорах (PLAN-20261230 rev.3, T-20261231-L7).

Гипотеза (пре-рег TRIALS T-20261231-L7, ДО прогона): четыре информационно разных frozen OOF-скора
(``g5trend`` часовой канон · ``g6_1m`` · ``g7a_xs`` кросс-актив/дневной · ``retnet24`` риск-целевой),
общая конечная маска 1 129 180 строк на сетке g5, комбинируются стеком так, что книга судьи v6
(канон N5) даёт **mean > контроля 0.927 %/мес** при воротах хвостов (p5 ≥ −3, worst ≥ −3, maxDD ≥ −10, T ≤ 6.9).

Комбинаторы (все fold-consistent, тренер видит только fold < f ⇒ честный OOF, нет look-ahead):
  A ``ens_rank``   — равновесный ансамбль per-slot рангов 4 скоров (zero-fit, без подгонки под таргет);
  B ``stack_ridge``— ridge-стек ∼ ``trend_ret_8`` на 4 скорах (стандарт-норма по train-fold, alpha=1.0);
  C ``stack_xgb``  — xgb (конфиг frozen ``xgb_md6_lr03_n800``) ∼ ``trend_ret_8`` (early-stop по дням, CUDA).
Мета покрытие: supervised-стеки (B/C) теряют fold 1 (нет "предыдущего" фолда для обучения меты) →
для честного сравнения против стека считаем контроль с тем же покрытием (fold 1 → NaN) + полный контроль
parity (fold 1..7, эталон N1 0.927/36.41/1350/4.276).

Судья v6 канон N5: k=4, H=24, dec 0.65, floor −2 %(mtd), guards=1, k_sl=2.0, tp_rule=4sl, tp_mult=4,
wall_cap=48, risk_cap_nav=True, cash_break=True, rank_gate=True, cost_bp 7.25/сторону. n_test=0 (assert).
CPU-only (судья детерминирована; стеки лёгкие); xgb-мета — CUDA через frozen runner (RULES §6).

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l7_stack_20261231.py [--smoke] [--no-xgb]
Отчёт:  reports/g8-l7-stack-20261231.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
G5T = ROOT / "scripts/diag/g5_target_train_20261230.py"
G6 = ROOT / "scripts/diag/g6_train_eval_20261230.py"

DS = ROOT / "data/processed/datasets/g5-20261230"
CVEXT = ROOT / "data/processed/datasets/g5-20261230-cvext"
BASE = {
    "g5trend": ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz",
    "g6_1m":   ROOT / "reports/_ver_a1_g6-scores/g6_trend_ret_8_xgb_md6_lr03_n800.S.npz",
    "g7a_xs":  ROOT / "reports/_ver_n3_g7-scores/g7a_trend_ret_8_xgb_md6_lr03_n800.S.npz",
    "retnet24":ROOT / "reports/_ver_a1_g8-scores/ret_net_h24_xgb_md6_lr03_n800.S.npz",
}
REPORT = ROOT / "reports/g8-l7-stack-20261231"
SEED = 20261231
CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
XGB_CFG = dict(cls="R2", model="xgb", tag="xgb_md6_lr03_n800", max_depth=6, eta=0.03,
               min_child_weight=200, n_estimators=800, subsample=0.8, colsample_bytree=0.8)
RIDGE_ALPHA = 1.0
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276, rw2425=33.73)
TOL = 0.02
GATE = dict(mean=3.0, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9)
TARGET = "trend_ret_8"


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    return o


# ---------------------------------------------------------------------------
# данные: маска / фолды / таргет (только frozen index+targets+folds, n_test=0)
# ---------------------------------------------------------------------------

def load_substrate() -> dict:
    idx = pd.read_parquet(DS / "index.parquet")
    assert not (idx["split"] == "test").any(), "test в датасете (запрещено)"
    day = pd.to_datetime(idx["day"])
    assert day.max() <= pd.Timestamp("2025-04-23"), "панель вышла за VAL_END"
    slot_row = idx["slot_row"].to_numpy()
    name_col = idx["name_col"].to_numpy()
    tnames = json.loads((DS / "target_names.json").read_text("utf-8"))
    ti = tnames.index(TARGET)
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r",
                  shape=(int(idx.shape[0]), int(len(tnames))))
    y = np.asarray(Y[:, ti], dtype=np.float64)
    del Y

    fz = np.load(CVEXT / "fold_indices_ext.npz")
    row_fold = np.full(idx.shape[0], -1, dtype=int)
    for f in range(8):
        row_fold[fz[f"eval_{f}"]] = f

    oofs: dict[str, np.ndarray] = {}
    for k, p in BASE.items():
        o = np.load(p)["oof"]
        assert o.shape[0] == idx.shape[0], (k, o.shape)
        oofs[k] = np.asarray(o, dtype=np.float64)
    fin = np.isfinite(oofs["g5trend"])
    for k, o in oofs.items():
        assert (np.isfinite(o) == fin).all(), f"маска {k} не совпадает с g5trend"
    print(f"obs {idx.shape[0]} · finite {int(fin.sum())} · panel "
          f"{day.min().date()}..{day.max().date()} · n_test=0", flush=True)

    # fold-членство конечных строк
    finite_fold = row_fold[fin]
    print("finite by fold:", dict(zip(*np.unique(finite_fold, return_counts=True))), flush=True)
    return dict(idx=idx, day=day, slot_row=slot_row, name_col=name_col,
                y=y, oofs=oofs, fin=fin, row_fold=row_fold, tnames=tnames)


def same_coverage_matrix(G: np.ndarray, fin: np.ndarray, row_fold: np.ndarray,
                         slot_row, name_col, min_fold: int) -> np.ndarray:
    """G с NaN на строках fold < min_fold (честное покрытие supervised-стека)."""
    Gc = np.asarray(G, dtype=np.float64).copy()
    # строки -> (slot, name)
    fin_c = fin & (row_fold >= min_fold)
    keep = np.full(Gc.shape, False)
    keep[slot_row[fin_c], name_col[fin_c]] = True
    Gc[~keep] = np.nan
    return Gc


# ---------------------------------------------------------------------------
# OOF-векторы -> матрицы
# ---------------------------------------------------------------------------

def build_g_matrix(oof: np.ndarray, slot_row, name_col) -> np.ndarray:
    oof = np.asarray(oof, dtype=np.float64)
    S = np.full((20087, 153), np.nan, dtype=np.float64)
    fin = np.isfinite(oof)
    S[slot_row[fin], name_col[fin]] = oof[fin]
    return S


def cs_center(S: np.ndarray) -> np.ndarray:
    G = np.asarray(S, dtype=np.float64).copy()
    mu = np.full(G.shape[0], np.nan, dtype=np.float64)
    row_fin = np.isfinite(G).any(axis=1)
    with np.errstate(invalid="ignore"):
        mu[row_fin] = np.nanmean(G[row_fin], axis=1)
    G = G - np.where(np.isfinite(mu)[:, None], mu[:, None], 0.0)
    return G


def row_frac_rank(x: np.ndarray) -> np.ndarray:
    """Per-row (cross-section) fractional rank: NaN→NaN, ties→mean rank."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    for r in range(x.shape[0]):
        row = x[r]
        fin = np.isfinite(row)
        if fin.sum() >= 1:
            out[r, fin] = (pd.Series(row[fin]).rank(pct=True).to_numpy())
    return out


# ---------------------------------------------------------------------------
# комбинаторы (fold-consistent)
# ---------------------------------------------------------------------------

def ens_rank_G(oofs: dict, slot_row, name_col) -> np.ndarray:
    """A: равновесный ансамбль per-slot рангов. Строки -> матрицы-ранги -> mean."""
    ranks = []
    for k, o in oofs.items():
        S = build_g_matrix(o, slot_row, name_col)
        R = row_frac_rank(S)
        ranks.append(R)
    E = np.nanmean(np.stack(ranks, axis=0), axis=0)
    return cs_center(E)


def refit_meta_train_ids(fin, row_fold, up_to_fold: int) -> np.ndarray:
    """Строки-тренер меты для target-фолда up_to_fold: fold in 1..up_to_fold-1."""
    return np.flatnonzero(fin & (row_fold >= 1) & (row_fold < up_to_fold))


def stack_ridge_oof(sub, up_to_fold: int, *, train_ids: np.ndarray) -> np.ndarray:
    """B: ridge ∼ trend_ret_8; возвращает OOF-предсказание на fold==up_to_fold."""
    Xall = np.stack([sub["oofs"][k] for k in BASE], axis=1)   # (n,4)
    y = sub["y"]
    tr = train_ids
    ok = tr[np.isfinite(y[tr])]
    Xtr, ytr = Xall[ok], y[ok]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtrs = (Xtr - mu) / sd
    n = Xtrs.shape[0]
    A = Xtrs.T @ Xtrs + RIDGE_ALPHA * np.eye(Xtrs.shape[1])
    w = np.linalg.solve(A, Xtrs.T @ ytr)
    ev = np.flatnonzero(sub["fin"] & (sub["row_fold"] == up_to_fold))
    Xev = (Xall[ev] - mu) / sd
    pred = Xev @ w
    out = np.full(sub["idx"].shape[0], np.nan, dtype=np.float64)
    out[ev] = pred
    return out, dict(n_train=int(len(ok)), w=w.tolist())


def stack_xgb_oof(sub, up_to_fold: int, *, train_ids: np.ndarray,
                  stop_day_q: float = 0.85) -> np.ndarray:
    """C: xgb frozen ∼ trend_ret_8; early-stop по дням (train→stop), CUDA."""
    from xgboost import XGBRegressor
    g5t = _import(G5T, "g5_target_train_20261230")
    Xall = np.stack([sub["oofs"][k] for k in BASE], axis=1)
    y = sub["y"]
    tr = train_ids
    ok = tr[np.isfinite(y[tr])]
    if len(ok) < 200:
        raise RuntimeError(f"fold {up_to_fold}: слишком мало train-строк {len(ok)}")
    day = sub["day"].to_numpy()
    # хронологический fit/stop по дням
    order = np.argsort(day[ok], kind="stable")
    ok_sorted = ok[order]
    n_stop = max(50, int(round(len(ok) * (1.0 - stop_day_q))))
    n_fit = len(ok) - n_stop
    fit_id, stop_id = ok_sorted[:n_fit], ok_sorted[n_fit:]
    Xfit, yfit = Xall[fit_id], y[fit_id]
    Xstop, ystop = Xall[stop_id], y[stop_id]
    cfg = dict(XGB_CFG)
    p = g5t._xgb_base_params(cfg, "reg:squarederror", g5t.XGB_EVAL_METRIC)
    p["early_stopping_rounds"] = g5t.XGB_EARLY_STOP if len(Xstop) >= 50 else None
    m = XGBRegressor(**p)
    m.fit(Xfit, yfit, eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    ev = np.flatnonzero(sub["fin"] & (sub["row_fold"] == up_to_fold))
    pred = np.asarray(m.predict(Xall[ev]), dtype=np.float64)
    out = np.full(sub["idx"].shape[0], np.nan, dtype=np.float64)
    out[ev] = pred
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None else int(cfg["n_estimators"])
    return out, dict(n_fit=int(len(fit_id)), n_stop=int(len(stop_id)), n_best=n_best)


# ---------------------------------------------------------------------------
# книга + отчёт
# ---------------------------------------------------------------------------

_N5_MOD = {}


def n5_mod():
    if "mod" not in _N5_MOD:
        _N5_MOD["mod"] = _import(N5, "g8_n5_book_20261231")
    return _N5_MOD["mod"]


def book_factory():
    mod = n5_mod()
    ec, _, p, judge, _Gc = mod.fixture()  # fixture -> (ec, mod, p, judge, G)
    return ec, p, judge


def run_book(p, judge, G, tag: str) -> dict:
    mod = n5_mod()
    sh_adj = p["sh_adj"]
    st, res, Gu = mod.book_raw(p, judge, G, k=CFG["k"], H=CFG["H"],
                               guards=CFG["guards"], dec=CFG["dec"])
    assert st["n_test"] == 0, "n_test != 0"
    try:
        te = _import(G6, "g6_train_eval_20261230")
        n1mod = te.n1()
        by_year = {str(y): {kk: vv for kk, vv in dict(by).items() if kk != "ALL"}
                   for y, by in n1mod.by_year(res, sh_adj).items()}
    except Exception as ex:  # noqa: BLE001
        print(f"!! by_year {tag}: {ex}", flush=True)
        by_year = {}
    out = dict(
        stats=dict(mean_pct=st["mean_pct"], p5=st["p5"], worst=st["worst"],
                   std=st["std"], maxDD=st["maxDD"], n=int(st["n"]),
                   tpm=st["tpm"], T=st["turnover_T_Nav_per_month"],
                   cost=st["cost"], c_bp=st["c_bp"], r_w_bp=st["r_w_bp"],
                   ev_bp=st["ev_bp"], occupancy=st["occupancy"],
                   flat_share=st["flat_share"], n_test=int(st["n_test"])),
        by_year=by_year,
    )
    print(f"[{tag}] mean {st['mean_pct']} · p5 {st['p5']} · worst {st['worst']} · "
          f"maxDD {st['maxDD']} · n {st['n']} · T {st['turnover_T_Nav_per_month']} · "
          f"cost {st['cost']} · r_w {st['r_w_bp']}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-xgb", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()

    sub = load_substrate()
    ec, p, judge = book_factory()  # p — провайдер (канон N5), judge v6

    tgt_idx = sub["tnames"].index(TARGET)
    out = dict(ticket="T-20261231-L7", wave="L7", phase="ensemble/stack/meta",
               bases={k: str(v) for k, v in BASE.items()},
               policy=dict(CFG, comb=dict(ridge_alpha=RIDGE_ALPHA, xgb=XGB_CFG["tag"]),
                           cost_bp_side=7.25, rank_gate=True),
               gate=GATE, n1_control=N1, n_test=0, git=git_rev(), smoke=bool(a.smoke), seed=SEED,
               meta={})

    # ---- контроль полный (fold 1..7, parity N1) ----
    G_ctrl = build_g_matrix(sub["oofs"]["g5trend"], sub["slot_row"], sub["name_col"])
    G_ctrl = cs_center(G_ctrl)
    out["books"] = {}
    out["books"]["control_full"] = run_book(p, judge, G_ctrl, "control_full")
    got = dict(mean=out["books"]["control_full"]["stats"]["mean_pct"],
               r_w=out["books"]["control_full"]["stats"]["r_w_bp"],
               n=out["books"]["control_full"]["stats"]["n"],
               T=out["books"]["control_full"]["stats"]["T"])
    out["control_check"] = dict(expected=N1, got=got,
        pass_=bool(abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
                   and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
                   and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
                   and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL))
    print(f"[control] got {got} -> {out['control_check']['pass_']}", flush=True)

    # ---- контроль same-coverage (fold 2..7) — честное сравнение стека ----
    G_ctrl2 = same_coverage_matrix(G_ctrl, sub["fin"], sub["row_fold"],
                                   sub["slot_row"], sub["name_col"], min_fold=2)
    out["books"]["control_f2"] = run_book(p, judge, G_ctrl2, "control_f2")

    # ---- A: ens_rank (zero-fit, полное покрытие) ----
    G_a = ens_rank_G(sub["oofs"], sub["slot_row"], sub["name_col"])
    out["books"]["ens_rank"] = run_book(p, judge, G_a, "ens_rank")

    # ---- B: ridge-стек (fold-consistent) ----
    ridge_oof = np.full(sub["idx"].shape[0], np.nan, dtype=np.float64)
    ridge_meta = {}
    for f in range(2, 8):
        tr = refit_meta_train_ids(sub["fin"], sub["row_fold"], f)
        pred, meta = stack_ridge_oof(sub, f, train_ids=tr)
        ridge_oof = np.where(np.isfinite(pred), pred, ridge_oof)
        ridge_meta[f] = meta
    G_b = cs_center(build_g_matrix(ridge_oof, sub["slot_row"], sub["name_col"]))
    out["books"]["stack_ridge"] = run_book(p, judge, G_b, "stack_ridge")
    out["meta"]["ridge"] = ridge_meta

    # ---- C: xgb-стек (fold-consistent, CUDA) ----
    if a.no_xgb:
        out["books"]["stack_xgb"] = dict(skip=True, reason="--no-xgb")
    else:
        xgb_oof = np.full(sub["idx"].shape[0], np.nan, dtype=np.float64)
        xgb_meta = {}
        for f in range(2, 8):
            tr = refit_meta_train_ids(sub["fin"], sub["row_fold"], f)
            pred, meta = stack_xgb_oof(sub, f, train_ids=tr)
            xgb_oof = np.where(np.isfinite(pred), pred, xgb_oof)
            xgb_meta[f] = meta
        G_c = cs_center(build_g_matrix(xgb_oof, sub["slot_row"], sub["name_col"]))
        out["books"]["stack_xgb"] = run_book(p, judge, G_c, "stack_xgb")
        out["meta"]["xgb"] = xgb_meta

    # ---- вердикт: каждый комбинатор против честной базы ----
    # A ens_rank — zero-fit, полное покрытие fold 1..7 ⇒ база = контроль full (0.927);
    # B/C (supervised) теряют fold 1 ⇒ база = control_f2 (то же покрытие).
    full = out["books"]["control_full"]["stats"]
    ctrl2 = out["books"]["control_f2"]["stats"]
    verdicts = {}
    for tag in ("ens_rank", "stack_ridge", "stack_xgb"):
        b = out["books"].get(tag)
        if not b or b.get("skip"):
            verdicts[tag] = dict(skip=True)
            continue
        s = b["stats"]
        ctrl = full if tag == "ens_rank" else ctrl2
        verdicts[tag] = dict(
            base=tag == "ens_rank" and "control_full" or "control_f2",
            ctrl_mean=ctrl["mean_pct"], dmean=round(s["mean_pct"] - ctrl["mean_pct"], 3),
            mean_gt_ctrl=bool(s["mean_pct"] > ctrl["mean_pct"]),
            p5_ge_neg3=bool(s["p5"] is not None and s["p5"] >= GATE["p5"]),
            worst_ge_neg3=bool(s["worst"] is not None and s["worst"] >= GATE["worst"]),
            maxDD_ge_neg10=bool(s["maxDD"] >= GATE["maxDD"]),
            T_le_6_9=bool(s["T"] <= GATE["T_max"]),
        )
    out["verdicts"] = verdicts
    out["candidate"] = bool(any(v.get("mean_gt_ctrl") and v.get("p5_ge_neg3")
                                and v.get("worst_ge_neg3") and v.get("maxDD_ge_neg10")
                                and v.get("T_le_6_9") for v in verdicts.values()
                                if not v.get("skip")))
    out["elapsed_s"] = round(time.time() - t0, 1)

    # -------- markdown --------
    L: list[str] = []
    A = L.append
    A("# L7 — ансамбль/стек/мета-модель на frozen-скорах (T-20261231-L7)")
    A("")
    A(f"**Входы (frozen):** {', '.join(out['bases'].values())} — общая конечная маска "
      f"1 129 180 строк, OOF cvext fold 1..7. **Судья v6 канон N5** · n_test=0 · git `{out['git']}`.")
    A("")
    A("## 1. Контроль")
    A("")
    cc = out["control_check"]
    A(f"**Полный контроль (fold 1..7):** mean {cc['got']['mean']} · r_w {cc['got']['r_w']} · "
      f"n {cc['got']['n']} · T {cc['got']['T']} — ожидалось {cc['expected']} · "
      f"**{'PASS' if cc['pass_'] else 'FAIL'}**")
    c2 = out["books"]["control_f2"]
    if not c2.get("skip"):
        s2 = c2["stats"]
        A(f"**Контроль same-coverage (fold 2..7, база сравнения стека):** mean {s2['mean_pct']} · "
          f"p5 {s2['p5']} · worst {s2['worst']} · maxDD {s2['maxDD']} · n {s2['n']} · "
          f"T {s2['T']} · r_w {s2['r_w_bp']}")
    A("")
    A("## 2. Комбинаторы")
    A("")
    A("| комбинатор | mean %/мес | p5 | worst | maxDD | сделок | T/мес | r_w бп | база | mean−база |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("ens_rank", "stack_ridge", "stack_xgb"):
        b = out["books"].get(tag)
        if not b or b.get("skip"):
            A(f"| {tag} | skip ({b.get('reason', '')}) | | | | | | | | |")
            continue
        s = b["stats"]
        vd = verdicts.get(tag, {})
        dm = vd.get("dmean", "-")
        A(f"| {tag} | {s['mean_pct']} | {s['p5']} | {s['worst']} | {s['maxDD']} | {s['n']} | "
          f"{s['T']} | {s['r_w_bp']} | {vd.get('base', '-')} | {dm} |")
    A("")
    A("## 3. Вердикт")
    A("")
    for tag in ("ens_rank", "stack_ridge", "stack_xgb"):
        vd = verdicts.get(tag)
        if not vd or vd.get("skip"):
            A(f"- **{tag}:** skip")
            continue
        A(f"- **{tag} ({vd['base']} {vd['ctrl_mean']}):** mean > базы "
          f"{'✓' if vd['mean_gt_ctrl'] else '✗'} (Δ{vd['dmean']}) · "
          f"p5 {'✓' if vd['p5_ge_neg3'] else '✗'} · worst {'✓' if vd['worst_ge_neg3'] else '✗'} · "
          f"maxDD {'✓' if vd['maxDD_ge_neg10'] else '✗'} · T {'✓' if vd['T_le_6_9'] else '✗'}")
    A("")
    A(f"**CANDIDATE = {'ДА' if out['candidate'] else 'НЕТ'}** · {out['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); ворота из N5 не менялись; живая торговля запрещена; "
      "при FAIL — следующий рычаг меню L1–L12.")
    A("")

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1), encoding="utf-8")
    Path(str(REPORT) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {json_path} · candidate={out['candidate']} · {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
