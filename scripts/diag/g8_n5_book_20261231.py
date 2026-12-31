r"""N5 — книга и объект (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N5).

Лучший сигнал волны зафиксирован ДО оценки книги (пре-рег T-20261230-N5,
commit c08e6f2): N4b-итог «NN снят числом» (ADR-0076) ⇒ скор = GBDT-контроль
``trend_ret_8:xgb_md6_lr03_n800`` (N1: mean 0.927 %/мес, r_w 36.41 бп, n 1350,
T 4.276; потолок набора 2024–25 = 33.73 бп). Это ровно контроль N1 — числа
книги известны, но пре-рег требует ПОЛНУЮ приёмочную батарею на объекте:
mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB > 0 при
T ≤ 6.9 (cost ≤ 1.0 %/мес) и OOF 2019–2025 ≥100 сделок/год в ≥5 лет; фон —
placebo ≥100 (per-slot перестановка, как N0), DSR от полного семейства
N0–N4 (49 скоров), PBO (CSCV), FDR (BH), стресс-слиппедж +20 бп RT.

Политика книги (судья v6, фиксирована, идентична N1-канону):
    k=4, H=24, dec 0.65, floor −2 % (mtd), guards=1, per-slot rank-gate,
    SL=ATR·2.0, TP=4×SL, риск-сумма ≤5 %, risk_cap_nav=True,
    cost_bp 7.25/сторона (14.5 бп RT), warmup 60 дн.
    Ракурсы: k=1 (top-1, потолок ранга), k=4 (осн.), k=5 (справка плана),
    стресс-слиппедж +20 бп RT на k=4 (cost_bp 17.25/сторону).

OOF = cvext 2019–2025 (тот же split, что G5T/N4a); панель ≤ 2025-04-23,
n_test=0 (assert). dividend-adjusted (ADR-0071), маска G3, all_shortable 73.
CPU-only (книги судьи, детерминизм; seed фиксирован).

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_n5_book_20261231.py [--smoke] [--n-perm N] [--n-boot B]
Отчёт:  reports/g8-n5-book-20261231.{json,md}
"""
from __future__ import annotations

import argparse
import hashlib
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

G6TE = ROOT / "scripts/diag/g6_train_eval_20261230.py"
G5T_SCORES = ROOT / "reports/_ver_a1_g5t-scores"
SCORE = G5T_SCORES / "trend_ret_8_xgb_md6_lr03_n800.S.npz"
REPORT = ROOT / "reports/g8-n5-book-20261231"

CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
SEED = 20261231
COST_BP_SIDE = 7.25           # 14.5 бп RT (канон судьи)
STRESS_RT_BP = 20.0           # стресс-слиппедж +20 бп RT
N_PERM_PLACEBO = 200          # placebo ≥100 (пре-рег); --smoke → 20
N_BOOT_CI = 1000              # bootstrap CI LB месячного mean (--smoke → 50)
N_FAMILY = 49                 # скоров полного семейства N0–N4 (reports/_ver_*scores)

# N1-эталон контроля того же скора (допуск 2 %)
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276, rw2425=33.73)
TOL = 0.02
GATE = dict(mean=3.0, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9, cost_max=1.0)

FAMILY_DIRS = ("_ver_a1_g5t-scores", "_ver_a1_g6-scores", "_ver_a1_g8-scores",
               "_ver_a1_g8b-scores", "_ver_n3_g7-scores")


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_g6te_cache = None
def _gte():
    global _g6te_cache
    if _g6te_cache is None:
        _g6te_cache = _import(G6TE, "g6_train_eval_20261230")
    return _g6te_cache


def fixture() -> tuple:
    """(ec, mod_n1, p, judge, G) — провайдер g5 + судья v6 + скор."""
    te = _gte()
    ec = te.EvalContext()                    # он же держит provider/judge по mod.book-канону
    mod = te.n1()
    G = ec.gj.load_score_matrix(SCORE, (ec.panel.n, ec.panel.m))
    return ec, mod, ec.p, ec.judge, G


def book_raw(p, judge, G, *, k: int, H: int, guards: bool, dec: float,
             cost_bp: float | None = None):
    """Книга v6. При cost_bp=None — байт-в-байт мод.book (канон N1)."""
    g3, b = p["g3"], p["b"]
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    kw = dict(signed=True, k=int(k), liq=True, guards=guards,
              sl=b.s0.SL_ATR, tp_mult=4.0, H=int(H), wall_cap=2 * int(H),
              atr=sh_adj["atr"], k_sl=2.0, sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=dec,
              floor_mtd=CFG["floor"], cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=True)
    if cost_bp is not None:
        kw["cost_bp"] = float(cost_bp)
    res = judge(panel, np.array(Gu, dtype=np.float64, copy=True),
                entry_map=sh_adj["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    stats = g3._book_stats(res, sh_adj)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    pc = np.asarray(res.pos_counts, dtype=float)
    stats["occupancy"] = round(float(pc.mean()), 2)
    stats["flat_share"] = round(float((pc == 0).mean()), 3)
    return stats, res, Gu


def monthly_returns(res, sh_adj) -> pd.Series:
    """Месячные доходности eq (конец месяца), %."""
    eq = np.asarray(res.eq, dtype=float)
    s_eq = pd.Series(eq, index=sh_adj["hidx_dt"]).dropna()
    return s_eq.resample("ME").last().pct_change().dropna() * 100


def ci_lb_monthly(mret: pd.Series, seed: int, n_boot: int) -> dict:
    v = np.asarray(mret, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=float)
    for bb in range(int(n_boot)):
        s = rng.choice(v, size=len(v), replace=True)
        means[bb] = float(np.mean(s))
    lb_boot = float(np.quantile(means, 0.05))
    lb_t = (float(np.mean(v)) - 1.96 * float(np.std(v, ddof=1)) / np.sqrt(len(v))
            if len(v) > 1 else None)
    return dict(n_months=int(len(v)), mean=round(float(np.mean(v)), 4),
                std=round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None,
                lb95_boot=round(lb_boot, 4), lb95_t=round(lb_t, 4) if lb_t else None,
                pass_lb_gt0=bool(lb_boot > 0))


def placebo(p, judge, G, *, seed: int, n_perm: int) -> dict:
    """Per-slot перестановка конечных G → null распределение книги (как N0)."""
    G = np.asarray(G, dtype=np.float64)
    rng = np.random.default_rng(seed)
    null_mean, null_rw = [], []
    for _ in range(int(n_perm)):
        Gp = np.full_like(G, np.nan)
        for s in range(G.shape[0]):
            fin = np.flatnonzero(np.isfinite(G[s]))
            if len(fin):
                Gp[s, fin] = rng.permutation(G[s, fin])
        st, _, _ = book_raw(p, judge, Gp, k=CFG["k"], H=CFG["H"],
                            guards=CFG["guards"], dec=CFG["dec"])
        null_mean.append(st["mean_pct"])
        if st["r_w_bp"] is not None:
            null_rw.append(st["r_w_bp"])
    m = np.asarray(null_mean, dtype=float)
    r = np.asarray(null_rw, dtype=float)
    return dict(n_perm=int(n_perm),
                null_mean_mean=round(float(m.mean()), 4),
                null_mean_sd=round(float(m.std(ddof=1)), 4),
                null_rw_mean=round(float(r.mean()), 4) if len(r) else None,
                null_rw_sd=round(float(r.std(ddof=1)), 4) if len(r) else None)


def family_paths() -> list[Path]:
    out = []
    for tag in FAMILY_DIRS:
        d = ROOT / "reports" / tag
        if d.is_dir():
            out += sorted(d.glob("*.S.npz"))
    return out


def git_rev() -> str:
    try:
        import subprocess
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-perm", type=int, default=N_PERM_PLACEBO)
    ap.add_argument("--n-boot", type=int, default=N_BOOT_CI)
    ap.add_argument("--no-family", action="store_true")  # пропустить DSR/PBO/FDR (диагностика)
    a = ap.parse_args(argv)
    t0 = time.time()

    ec, mod, p, judge, G = fixture()
    gj, sh_adj, panel = ec.gj, p["sh_adj"], p["panel_adj"]
    n_perm = 20 if a.smoke else int(a.n_perm)
    n_boot = 50 if a.smoke else int(a.n_boot)
    print(f"panel {panel.n}×{panel.m} · max "
          f"{pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()} · "
          f"n_test=0 · скор {SCORE.stem}", flush=True)

    out = dict(
        ticket="T-20261230-N5", wave="N5", phase="book+object",
        score=SCORE.stem, score_sha256=hashlib.sha256(SCORE.read_bytes()).hexdigest()[:16],
        policy=dict(CFG, cost_bp_side=COST_BP_SIDE, risk_cap_nav=True, rank_gate=True),
        stress_rt_bp=STRESS_RT_BP, gate=GATE, n_family=N_FAMILY, n_test=0,
        git=git_rev(), smoke=bool(a.smoke), seed=SEED,
    )

    # ---- кандидат k=4 (канон-путь EvalContext: book+by_year+ic+epoch+top1) ----
    ev = ec.evaluate(SCORE)
    # ---- независимо: book_raw(k=4) — для месячных рядов и parity-контроля ----
    st4, res4, gu4 = book_raw(p, judge, G, k=CFG["k"], H=CFG["H"],
                              guards=CFG["guards"], dec=CFG["dec"])
    e4 = dict(mean=ev["stats"]["mean_pct"], r_w=ev["stats"]["r_w_bp"],
              n=ev["stats"]["n"], T=ev["stats"]["turnover_T_Nav_per_month"])
    b4 = dict(mean=st4["mean_pct"], r_w=st4["r_w_bp"], n=st4["n"],
              T=st4["turnover_T_Nav_per_month"])
    parity = all(abs(e4[k] - b4[k]) <= 1e-6 for k in ("mean", "r_w", "n", "T"))
    out["parity_bookraw_vs_ev"] = dict(pass_=bool(parity), ev=e4, book_raw=b4)
    if not parity:
        print("!! parity FAIL между book_raw и mod.book (EvalContext)", flush=True)

    mret4 = monthly_returns(res4, sh_adj)
    ci4 = ci_lb_monthly(mret4, seed=SEED, n_boot=n_boot)

    def pack_book(tag, st, res=None, *, show=True):
        by = mod.by_year(res, sh_adj) if res is not None else {}
        years = [(str(y), by[str(y)]["n"], by[str(y)]["mean_pct"], by[str(y)]["r_w_bp"])
                 for y in range(2019, 2026) if str(y) in by]
        n_gt100 = sum(1 for _, n, _, _ in years if n >= 100)
        rec = dict(
            stats=dict(mean_pct=st["mean_pct"], p5=st["p5"], worst=st["worst"],
                       std=st["std"], maxDD=st["maxDD"], n=int(st["n"]),
                       tpm=st["tpm"], T=st["turnover_T_Nav_per_month"],
                       cost=st["cost"], c_bp=st["c_bp"], r_w_bp=st["r_w_bp"],
                       ev_bp=st["ev_bp"], occupancy=st["occupancy"],
                       flat_share=st["flat_share"], n_missed=st["n_missed"],
                       n_test=int(st["n_test"])),
            by_year={yy: {kk: v for kk, v in dict(by[yy]).items() if kk != "ALL"}
                     for yy in (str(y) for y in range(2019, 2026)) if yy in by},
            oof_years_ge100=dict(n_years=n_gt100,
                                 years=[y for y, n, _, _ in years if n >= 100]),
        )
        out["books"][tag] = rec
        if show:
            print(f"[{tag}] mean {st['mean_pct']} · p5 {st['p5']} · worst {st['worst']} · "
                  f"maxDD {st['maxDD']} · n {st['n']} · T {st['turnover_T_Nav_per_month']} · "
                  f"cost {st['cost']} · r_w {st['r_w_bp']} · сд./год≥100 {n_gt100}", flush=True)
        return rec

    out["books"] = {}

    # k=1 (top-1) — из ev.top1 (уже посчитано EvalContext; by_year там есть)
    t1 = ev["top1"]
    out["books"]["k1_top1"] = dict(
        stats=dict(mean_pct=t1["stats"]["mean_pct"], p5=t1["stats"]["p5"],
                   worst=t1["stats"]["worst"], maxDD=t1["stats"]["maxDD"],
                   n=int(t1["stats"]["n"]), T=t1["stats"]["turnover_T_Nav_per_month"],
                   cost=t1["stats"]["cost"], r_w_bp=t1["stats"]["r_w_bp"]),
        by_year={str(y): {kk: v for kk, v in t1["by_year"][str(y)].items()}
                 for y in range(2019, 2026) if str(y) in t1["by_year"]},
        rw_2024=t1["rw_2024"], rw_2025=t1["rw_2025"])
    print(f"[k1_top1] mean {t1['stats']['mean_pct']} · r_w {t1['stats']['r_w_bp']} · "
          f"n {t1['stats']['n']} · rw24 {t1['rw_2024']} · rw25 {t1['rw_2025']}", flush=True)

    st5, res5, _ = book_raw(p, judge, G, k=5, H=CFG["H"],
                            guards=CFG["guards"], dec=CFG["dec"])
    pack_book("k5_sprav", st5, res5)

    p4 = pack_book("k4", st4, res4, show=False)
    p4["ci_lb"] = ci4
    out["books"]["k4"] = p4
    out["books"]["k4_epoch"] = jsonable(ev["epoch"])
    out["books"]["k4_ic"] = jsonable(dict(ic8=ev["ic8"], ic24=ev["ic24"]))

    # ---- stress +20 бп RT на k=4 ----
    st_s, res_s, _ = book_raw(p, judge, G, k=CFG["k"], H=CFG["H"],
                              guards=CFG["guards"], dec=CFG["dec"],
                              cost_bp=COST_BP_SIDE + STRESS_RT_BP / 2.0)
    out["books"]["k4_stress"] = dict(cost_bp_side=COST_BP_SIDE + STRESS_RT_BP / 2.0,
                                     stats=dict(mean_pct=st_s["mean_pct"], p5=st_s["p5"],
                                                worst=st_s["worst"], maxDD=st_s["maxDD"],
                                                n=int(st_s["n"]),
                                                T=st_s["turnover_T_Nav_per_month"],
                                                cost=st_s["cost"], r_w_bp=st_s["r_w_bp"]))
    print(f"[stress] mean {st_s['mean_pct']} · r_w {st_s['r_w_bp']} · n {st_s['n']} · "
          f"T {st_s['turnover_T_Nav_per_month']}", flush=True)

    # ---- контроль-N1 (k=4) ----
    got = dict(mean=st4["mean_pct"], r_w=st4["r_w_bp"], n=st4["n"], T=st4["turnover_T_Nav_per_month"])
    rw2425 = ev["epoch"].get("late_2024_2025", {}).get("r_w_bp")
    out["control_check"] = dict(expected=N1, got=got, rw2425=rw2425,
        pass_=bool(abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
                   and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
                   and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
                   and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL
                   and abs(float(rw2425) - N1["rw2425"]) / abs(N1["rw2425"]) <= TOL))
    print(f"[control] got {got} rw2425 {rw2425} -> {out['control_check']['pass_']}", flush=True)

    # ---- placebo (k=4) ----
    t1p = time.time()
    plb = placebo(p, judge, G, seed=SEED, n_perm=n_perm)
    obs_mean, obs_rw = float(st4["mean_pct"]), float(st4["r_w_bp"])
    z_mean = (obs_mean - plb["null_mean_mean"]) / max(plb["null_mean_sd"], 1e-12)
    z_rw = ((obs_rw - plb["null_rw_mean"]) / max(plb["null_rw_sd"], 1e-12)
            if plb["null_rw_mean"] is not None else None)
    plb.update(obs_mean=obs_mean, obs_rw=obs_rw, z_mean=round(float(z_mean), 2),
               z_rw=round(float(z_rw), 2) if z_rw is not None else None,
               pass_z_gt4=bool(z_mean > 4.0))
    out["placebo"] = plb
    print(f"[placebo] null {plb['null_mean_mean']}±{plb['null_mean_sd']} obs {obs_mean} "
          f"z {plb['z_mean']} · {n_perm} perm · {time.time()-t1p:.0f}s", flush=True)

    # ---- DSR (deflated Sharpe; n_trials = семейство N0–N4) ----
    from nn_robot.backtest.selection_bias import deflated_sharpe
    mr = mret4.to_numpy(dtype=float)
    sr_m = float(np.mean(mr)) / float(np.std(mr, ddof=1)) if len(mr) > 1 else None
    if sr_m is not None:
        dsr = deflated_sharpe(sr_m, int(len(mr)), int(N_FAMILY))
        out["dsr"] = dict(sharpe_monthly=round(sr_m, 3), n_obs=int(len(mr)),
                          n_trials=N_FAMILY,
                          sr_star=jsonable(dsr["sr_star"]), psr=jsonable(dsr["psr"]),
                          psr_95_gate=jsonable(dsr["psr_95_gate"]),
                          pass_dsr=bool(dsr["psr"] > 0.5))
        print(f"[dsr] sharpe {sr_m:.3f} psr {out['dsr']['psr']} "
              f"gate {out['dsr']['psr_95_gate']}", flush=True)
    else:
        out["dsr"] = None

    # ---- PBO (CSCV) + FDR (BH) по семейству N0–N4 (49 скоров, книги k=4) ----
    out["family_audit"] = {}
    if not a.no_family:
        rows_fam = []
        try:
            fam = family_paths()
            from scipy import stats as scs
            from nn_robot.signal.s1e import fdr_bh
            M = np.full((len(fam), 7), np.nan)   # 2019..2025 по годам
            pvals, per = {}, {}
            for i, f in enumerate(fam):
                try:
                    Gs = ec.gj.load_score_matrix(f, (panel.n, panel.m))
                    stF, resF, _ = book_raw(p, judge, Gs, k=CFG["k"], H=CFG["H"],
                                            guards=CFG["guards"], dec=CFG["dec"])
                    mF = monthly_returns(resF, sh_adj)
                    ys = np.array(mF.index.year, dtype=int)
                    for j, y in enumerate(range(2019, 2026)):
                        sel = ys == y
                        if sel.any():
                            M[i, j] = float(np.mean(mF[sel].to_numpy()))
                    if len(mF) >= 3:
                        _, pv = scs.ttest_1samp(mF.to_numpy(), 0.0)
                        pvals[f.stem] = float(pv)
                    per[f.stem] = dict(mean=stF["mean_pct"], n=int(stF["n"]),
                                       r_w=stF["r_w_bp"], months=int(len(mF)))
                except Exception as ex:  # noqa: BLE001
                    per[f.stem] = dict(error=str(ex))
            out["family_audit"]["per_score"] = per

            # PBO: заполнить NaN по строке (≥2 конеч.) — только для матрицы PBO
            keep = np.isfinite(M).sum(axis=1) >= 2
            Mf = np.array(M[keep], dtype=float)
            nams = [f.stem for f, k in zip(fam, keep) if k]
            for i in range(Mf.shape[0]):
                row = Mf[i]
                fin = np.isfinite(row)
                Mf[i][~fin] = np.nanmean(row[fin])
            if Mf.shape[0] >= 2 and np.isfinite(Mf).all():
                from nn_robot.backtest.selection_bias import pboc_cscv
                pbo = pboc_cscv(Mf, n_splits_cv=16, seed=SEED)
                out["family_audit"]["pbo"] = dict(
                    n_family=int(Mf.shape[0]), n_years=Mf.shape[1],
                    years=list(range(2019, 2026)),
                    PBO_le_0_5=jsonable(pbo["PBO_le_0.5"]),
                    PBO_lt_0_5=jsonable(pbo["PBO_lt_0.5"]),
                    PBO=jsonable(pbo.get("PBO", pbo.get("PBO_le_0.5"))),
                    pass_pbo=bool(jsonable(pbo["PBO_le_0.5"]) < 0.50))
            else:
                out["family_audit"]["pbo"] = dict(skip=True, reason="матрица PBO недостаточна",
                                                  n_family=int(Mf.shape[0]))
            # FDR (BH по p-значениям t-теста месячного mean)
            if pvals:
                q = fdr_bh(pvals)
                out["family_audit"]["fdr"] = dict(
                    n_scores=len(pvals),
                    n_significant=sum(1 for pv in q.values() if pv <= 0.05),
                    alpha=0.05)
            else:
                out["family_audit"]["fdr"] = dict(skip=True, reason="нет p-значений")
            print(f"[family] {len(fam)} скора · pbo {out['family_audit'].get('pbo', {}).get('PBO')} "
                  f"· fdr sig {out['family_audit'].get('fdr', {}).get('n_significant')}",
                  flush=True)
        except Exception as ex:  # noqa: BLE001
            out["family_audit"]["error"] = str(ex)
            print(f"[family] error: {ex}", flush=True)

    # ---- вердикт приёмки ----
    v = dict(
        mean_ge_3=bool(st4["mean_pct"] >= GATE["mean"]),
        p5_ge_neg3=bool(st4["p5"] is not None and st4["p5"] >= GATE["p5"]),
        worst_ge_neg3=bool(st4["worst"] is not None and st4["worst"] >= GATE["worst"]),
        maxDD_ge_neg10=bool(st4["maxDD"] >= GATE["maxDD"]),
        ci_lb_gt_0=bool(ci4["lb95_boot"] > 0),
        T_le_6_9=bool(st4["turnover_T_Nav_per_month"] <= GATE["T_max"]),
        cost_le_1_0=bool(st4["cost"] is None or st4["cost"] <= GATE["cost_max"]),
        oof_5yrs_ge100_each=bool(out["books"]["k4"]["oof_years_ge100"]["n_years"] >= 5),
    )
    out["verdict"] = v
    out["candidate"] = bool(all(v.values()))
    out["elapsed_s"] = round(time.time() - t0, 1)

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {json_path} · candidate={out['candidate']} · verdict {v} · "
          f"{out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
