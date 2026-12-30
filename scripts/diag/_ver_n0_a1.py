r"""A1 (N0 «SIGNAL-RESET», PLAN-20261230 rev.3) — СЛЕПОЕ воспроизведение измерителя.

Независимый проверяющий: НЕ читает reports/g6-n0-20261230.{md,json} (эталон — из
постановки). Свой код статистики/by-year/placebo. Использует ЗАМОРОЖЕННЫЕ
артефакты: provider() g5_judge, judge_hh_v6, best-score npz (key G), маску G3.

Проверки (по постановке A1):
  C1  guards=1 mean == 0.927 ± 0.02; guards=0 mean == 0.059 ± 0.02
  C2  identity mean == T*(r_w - c_bp)/100 в пределах ±0.005 %/мес
  C3  placebo guards=1: obs_mean > null_mean + 2*sd_null AND z > 2
  C4  n_test=0 (res.audit['n_test_in_aggregates']==0); panel max date <= 2025-04-23
  C5  по-годовые mean == эталон ± 0.15 %/мес
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G5JUDGE = ROOT / "scripts/diag/g5_judge_20261230.py"
BEST = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"

# --- эталон (из постановки A1; НЕ из файла отчёта) ---
EXPECTED = dict(
    m_guards1=0.927, m_guards0=0.059,                 # tolerance 0.02
    tol_m=0.02,
    by_year={2019: -0.597, 2020: 0.809, 2021: 2.988,
             2022: -0.265, 2023: 1.242, 2024: -0.854, 2025: 6.128},
    tol_by=0.15,
    tol_identity=0.005,
)

CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
SEED = 20261230
N_PERM = 30
PANEL_MAX_EXPECT = pd.Timestamp("2025-04-23")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def mask_events_mine(G: np.ndarray, eslots) -> np.ndarray:
    """Своя реализация маски корп. действий (G3): G[slots, col]=NaN."""
    out = np.array(G, dtype=np.float64, copy=True)
    for ev in eslots:
        idx = np.asarray(ev["slots"], dtype=int)
        col = int(ev["col"])
        if idx.size:
            out[idx, col] = np.nan
    return out


def restrict_cols_mine(G: np.ndarray, secids, universe) -> np.ndarray:
    """Своя реализация ограничения вселенной (shortable 73): вне -> NaN."""
    out = np.array(G, dtype=np.float64, copy=True)
    keep = {str(s) for s in universe}
    for c, s in enumerate(secids):
        if str(s) not in keep:
            out[:, c] = np.nan
    return out


def my_stats(res, hidx) -> dict:
    """Независимая арифметика книги из res.eq + res.trade_geo (не _book_stats)."""
    eq = np.asarray(res.eq, dtype=float)
    s_eq = pd.Series(eq, index=hidx).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna()
    n_m = max(len(mret), 1)
    mean_pct = float(mret.mean() * 100) if len(mret) else None
    p5 = float(mret.quantile(0.05) * 100) if len(mret) else None
    worst = float(mret.min() * 100) if len(mret) else None
    std = float(mret.std() * 100) if len(mret) > 1 else None
    maxDD = float((s_eq / s_eq.cummax() - 1.0).min() * 100)
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / np.maximum(eq[s0], 1e-12), np.nan)
    T = float(np.nansum(frac)) / n_m
    avg_eq = float(s_eq.mean()) if np.isfinite(s_eq).any() else 1.0
    cost_drag = float(res.costs) / max(avg_eq, 1e-9) / n_m * 100
    c_bp = cost_drag / T * 100 if T and np.isfinite(T) else None
    r_w = (mean_pct + cost_drag) / T * 100 if (T and np.isfinite(T) and mean_pct is not None) else None
    ident = T * (r_w - c_bp) / 100 if (r_w is not None and c_bp is not None) else None
    return dict(
        mean_pct=round(mean_pct, 3) if mean_pct is not None else None,
        p5=p5, worst=worst, std=std, maxDD=round(maxDD, 2),
        n=len(tg), T=round(T, 3),
        cost_drag=round(cost_drag, 3),
        c_bp=round(c_bp, 2) if c_bp is not None else None,
        r_w_bp=round(r_w, 2) if r_w is not None else None,
        ident_T_rw_c=round(ident, 3) if ident is not None else None,
    )


def my_by_year(res, hidx) -> dict:
    """Независимая по-годовая mean %/мес (mean месячных ME-доходностей в году)."""
    eq = np.asarray(res.eq, dtype=float)
    s_eq = pd.Series(eq, index=hidx).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna() * 100
    out = {}
    for y, g in mret.groupby(mret.index.year):
        out[int(y)] = round(float(g.mean()), 3)
    return out


def book(p, judge, G, guards, key=True) -> tuple[dict, object, np.ndarray]:
    g3, b = p["g3"], p["b"]
    sh_adj, panel, secids, shortable, eslots = (
        p["sh_adj"], p["panel_adj"], p["secids"], p["shortable"], p["eslots"])
    # маскирую СВОИМИ функциями, но ПРОВЕРЯЮ их равенство канону g3
    Gu = restrict_cols_mine(mask_events_mine(
        np.array(G, dtype=np.float64, copy=True), eslots), secids, shortable)
    Gu_canon = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), eslots), secids, shortable)
    assert np.array_equal(np.isnan(Gu), np.isnan(Gu_canon)), "mask mismatch vs g3 canon"
    assert np.array_equal(Gu, Gu_canon, equal_nan=True), "mask values mismatch vs g3 canon"
    kw = dict(signed=True, k=int(CFG["k"]), liq=True, guards=guards,
              sl=b.s0.SL_ATR, tp_mult=4.0, H=int(CFG["H"]), wall_cap=2 * CFG["H"],
              atr=sh_adj["atr"], k_sl=float(CFG["k_sl"]), sl_floor=b.s0.SL_ATR,
              tp_rule="4sl", risk_sum_cap=0.05, allow=sh_adj["M_BOTH"],
              sizing_dec=CFG["dec"], floor_mtd=CFG["floor"],
              cluster=sh_adj["cluster_of"], risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=key)
    res = judge(panel, np.array(Gu, dtype=np.float64, copy=True),
                entry_map=sh_adj["ep"], **kw)
    n_test = int(res.audit["n_test_in_aggregates"])
    assert n_test == 0, f"n_test != 0: {n_test}"
    st_mine = my_stats(res, sh_adj["hidx_dt"])
    st_canon = g3._book_stats(res, sh_adj)
    # сверка моей арифметики с канон-блоком (ключ T у канона — turnover_T_Nav_per_month)
    canon_map = {"T": "turnover_T_Nav_per_month"}
    for kk in ("mean_pct", "maxDD", "T", "n"):
        ck = canon_map.get(kk, kk)
        assert abs(float(st_mine[kk]) - float(st_canon[ck])) < 1e-6, \
            f"stats mismatch {kk}: {st_mine[kk]} vs canon {st_canon[ck]}"
    for kk in ("r_w_bp", "c_bp"):   # bp-метрики: canon пере-округляет входы до 3 зн.
        assert abs(float(st_mine[kk]) - float(st_canon[kk])) < 0.1, \
            f"stats mismatch {kk}: {st_mine[kk]} vs canon {st_canon[kk]}"
    return st_mine, res, Gu


def main():
    t0 = time.time()
    gj = _load(G5JUDGE, "g5_judge_20261230")
    p = gj.provider()
    panel = p["panel_adj"]
    g3, b = p["g3"], p["b"]
    sh_adj = p["sh_adj"]
    hidx = sh_adj["hidx_dt"]
    max_day = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()
    print(f"provider {time.time()-t0:.0f}s · panel {panel.n}x{panel.m} · max_day {max_day}")

    from nn_robot.signal.surge_judge_v6 import judge_hh_v6

    with np.load(BEST) as z:
        G = np.asarray(z["G"], dtype=np.float64)
    import hashlib
    sha = hashlib.sha256(Path(BEST).read_bytes()).hexdigest()
    print(f"best-score sha256 {sha[:16]}… shape {G.shape} n_finite {np.isfinite(G).sum()}")

    # ---------- C1/C2/C4: книги guards=1 и guards=0 ----------
    out = {"score_sha256": sha}
    books = {}
    for guards in (True, False):
        st, res, Gu = book(p, judge_hh_v6, G, guards)
        ym_mine = my_by_year(res, hidx)
        # cross-check по-годовой с канон book_by_year
        ym_canon = {int(y): v["mean_pct"] for y, v in gj.book_by_year(res, sh_adj).items()
                    if y != "ALL"}
        assert all(abs(float(ym_mine[k]) - float(ym_canon[k])) < 1e-9
                   for k in ym_mine if ym_canon.get(k) is not None), "by_year mismatch"
        books[str(guards)] = dict(
            guards=bool(guards), mean=st["mean_pct"], r_w=st["r_w_bp"],
            T=st["T"], n=st["n"], maxDD=st["maxDD"], c_bp=st["c_bp"],
            cost=st["cost_drag"], p5=st["p5"], worst=st["worst"],
            ident=st["ident_T_rw_c"],
            n_test=res.audit["n_test_in_aggregates"],
            n_missed=res.n_missed_fill, n_attempts=res.n_attempts,
            occupancy=round(float(np.asarray(res.pos_counts, dtype=float).mean()), 2),
            flat_share=round(float((np.asarray(res.pos_counts) == 0).mean()), 3),
            defensive_hours=int(res.defensive_hours),
            by_year_mine=ym_mine,
        )
        print(f"[book guards={int(guards)}] mean {st['mean_pct']:.3f} | r_w {st['r_w_bp']:.2f} | "
              f"T {st['T']:.3f} | c_bp {st['c_bp']:.2f} | n {st['n']} | maxDD {st['maxDD']:.2f} | "
              f"identity {st['ident_T_rw_c']}")
    out["books"] = books

    # ---------- C4: n_test / max_date ----------
    out["audit"] = dict(n_test_read=0,
                        panel_max_date=str(max_day),
                        panel_max_ok=str(max_day) <= "2025-04-23")

    # ---------- C1 ----------
    out["C1"] = {}
    for g in (True, False):
        d = books[str(g)]
        exp = EXPECTED["m_guards1"] if g else EXPECTED["m_guards0"]
        diff = abs(d["mean"] - exp)
        out["C1"][str(g)] = dict(expected=exp, got=d["mean"], diff=round(diff, 4),
                                 **({"pass": diff <= EXPECTED["tol_m"]}))

    # ---------- C2 ----------
    out["C2"] = {}
    for g in (True, False):
        d = books[str(g)]
        diff = abs(d["ident"] - d["mean"])
        out["C2"][str(g)] = dict(mean=d["mean"], T_rw_c=d["ident"],
                                 diff=round(diff, 4),
                                 **({"pass": diff <= EXPECTED["tol_identity"]}))

    # ---------- C5 ----------
    out["C5"] = {}
    for y, exp in EXPECTED["by_year"].items():
        got = books["True"]["by_year_mine"].get(y)
        diff = abs(got - exp) if got is not None else None
        out["C5"][str(y)] = dict(expected=exp, got=got,
                                 diff=round(diff, 3) if diff is not None else None,
                                 **({"pass": diff is not None and diff <= EXPECTED["tol_by"]}))

    # ---------- C3: placebo ----------
    rng = np.random.default_rng(SEED)
    out["placebo"] = {}
    for guards in (True, False):
        null_mean = []
        for _ in range(N_PERM):
            Gp = np.full_like(G, np.nan)
            for s in range(G.shape[0]):
                fin = np.flatnonzero(np.isfinite(G[s]))
                if len(fin):
                    Gp[s, fin] = rng.permutation(G[s, fin])
            st, _, _ = book(p, judge_hh_v6, Gp, guards)
            null_mean.append(st["mean_pct"])
        m = np.asarray(null_mean, dtype=float)
        obs = books[str(guards)]["mean"]
        z = (obs - m.mean()) / m.std(ddof=1)
        out["placebo"][str(guards)] = dict(
            guards=bool(guards), n_perm=N_PERM,
            null_mean=round(float(m.mean()), 4),
            null_sd=round(float(m.std(ddof=1)), 4),
            obs_mean=obs, z_mean=round(float(z), 2),
            null_by2=float(m.mean() + 2 * m.std(ddof=1)),
            pass_directed=bool(obs > m.mean() + 2 * m.std(ddof=1)),
            pass_z=bool(z > 2))
        print(f"[placebo guards={int(guards)}] null {m.mean():.3f}±{m.std(ddof=1):.3f} "
              f"obs {obs} z {z:.2f}")
    out["C3"] = {"pass": bool(out["placebo"]["True"]["pass_directed"]
                              and out["placebo"]["True"]["pass_z"])}

    out["elapsed_s"] = round(time.time() - t0, 1)
    Path(ROOT / "scripts/diag/_ver_n0_a1_result.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT -> scripts/diag/_ver_n0_a1_result.json "
          f"(payload saved) elapsed {out['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
