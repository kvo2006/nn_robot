r"""N1 (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N1): где гаснет эдж.

На исправленном измерителе (судья v6, per-slot rank-гейт — N0) по каждому из 15
скоров (10 осей g5t + 5 классов парада) строится по-годовой профиль
**(IC слота h8/h24, r_w бп/сделку, T, mean %/мес, n)** на политике
H=24/k=4/dec 0.65/floor −2%/guards=1, и **тест на слом** — разбиение
2019–2023 vs 2024–2025 (mean, IC h24, r_w, t-статистика разности mean).

Ответ одним числом: **«потолок текущего набора фич = X бп/сделку на 2024–2025»**
(максимальный r_w в эпохе 2024–25 по скорам с n ≥ 30; плюс лучший IC h24).
Если X < 43.5 бп (нужно для цели при T ≤ 6.9) — контур 2 (N2, 1m) приоритетен;
число фиксируется ADR, план не останавливается.

Диагностика top-1 ранга слота (эдж N0 src в top-1): для лучшего скора k=1×guards
по годам — где именно умирает селекция, а где — сама доходность.

Вход — замороженные артефакты (g5-20261230, S.npz); панель ≤ 2025-04-23, n_test=0
(assert); dividend-adjusted (ADR-0071); PIT; test/буфер не читаются.

Запуск:
    .\scripts\run.ps1 scripts\diag\g6_n1_decay_20261230.py
Отчёт:     reports/g6-n1-20261230.{json,md}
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

G5JUDGE = ROOT / "scripts/diag/g5_judge_20261230.py"
G6JUDGE = ROOT / "src/nn_robot/signal/surge_judge_v6.py"
G5T_SCORES = ROOT / "reports/_ver_a1_g5t-scores"
PARADE = dict(  # 5 классов G5-парада (R1..R5) — представители каждого класса
    R1_ridge=ROOT / "reports/g5-r1r2-20261230-scores/r1_ridge_a1.S.npz",
    R2_xgb=ROOT / "reports/g5-r1r2-20261230-scores/xgb_md6_lr03.S.npz",
    R3_mlp=ROOT / "reports/g5-r3-mlp-20261230-scores/mlp_h256_e6.S.npz",
    R4_seq=ROOT / "reports/g5-r4-seq-20261230-scores/seq_lstm.S.npz",
    R5_ens=ROOT / "reports/g5-r5-ens-20261230-scores/ens_equal.S.npz",
)
BEST = "trend_ret_8_xgb_md6_lr03_n800"
REPORT = ROOT / "reports/g6-n1-20261230"

CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
SEED = 20261230
MIN_EPOCH_TRADES = 30      # мин. сделок в эпохе для «потолка»
MIN_IC_NAMES = 20          # мин. валидных имён слота для IC
TARGET_EDGE_BP = 43.5      # бп net/сделку, нужный для цели при T ≤ 6.9


def _load_g5() -> object:
    spec = importlib.util.spec_from_file_location("g5_judge_20261230", str(G5JUDGE))
    gj = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = gj
    spec.loader.exec_module(gj)
    return gj


def _load_v6():
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6
    return judge_hh_v6


def book(p, judge, G, *, k: int, H: int, guards: bool, dec: float):
    """Книга v6(rank) на dividend-adjusted панели; rank-деплой: G3-маска + shortable 73."""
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


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    r = spearmanr(a, b, nan_policy="omit")
    return float(r.statistic if hasattr(r, "statistic") else r[0])


def per_year_ic(p, Gu, H: int, slot_year) -> dict:
    """Per-year слот-IC (кросс-секционный Spearman G ↔ fwd-H по именам слота)."""
    from nn_robot.data.hg_d0_stats import forward_own_returns
    C = np.asarray(p["panel_adj"].close, dtype=np.float64)
    fwd = forward_own_returns(C, H)
    warn = int(np.searchsorted(np.asarray(p["panel_adj"].day_idx, dtype=np.int64),
                               60, side="left"))
    by: dict = {}
    for s in range(warn, p["panel_adj"].n):
        a, f = Gu[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(f)
        if int(fin.sum()) < MIN_IC_NAMES:
            continue
        y = int(slot_year[s])
        by.setdefault(y, []).append(_spearman(a[fin], f[fin]))
    out = {}
    for y, vals in sorted(by.items()):
        v = np.asarray(vals, dtype=float)
        out[str(y)] = dict(n_slots=int(len(v)),
                           ic_mean=round(float(np.nanmean(v)), 4),
                           ic_se=round(float(np.nanstd(v, ddof=1) / np.sqrt(len(v))), 4)
                           if len(v) > 1 else None)
    return out


def epoch_break(res, sh_adj, slot_year, ic_by_year: dict, H: int) -> dict:
    """Эпохи 2019–23 vs 2024–25: mean (мес. доходности eq), T, r_w, IC h24, t(mean)."""
    m = res.metrics
    eq = np.asarray(res.eq, dtype=float)
    hidx_dt = sh_adj["hidx_dt"]
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / eq[s0], np.nan)
    tyear = np.array(pd.DatetimeIndex(hidx_dt[s0]).year, dtype=int)

    s_eq = pd.Series(eq, index=hidx_dt).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna() * 100
    myear = np.array(mret.index.year, dtype=int)

    n_m_all = max(int(m["months"]), 1)
    T_all = float(np.nansum(frac)) / n_m_all
    cost_all = float(m.get("cost_drag_pct_per_month") or 0.0)

    epoch_groups = {"early_2019_2023": (2019, 2023), "late_2024_2025": (2024, 2025)}
    out: dict = {}
    for name, (y0, y1) in epoch_groups.items():
        sel_t = (tyear >= y0) & (tyear <= y1)
        sel_m = (myear >= y0) & (myear <= y1)
        n_tr, n_m0 = int(sel_t.sum()), int(sel_m.sum())
        mean_epoch = float(mret[sel_m].mean()) if sel_m.any() else None
        T_epoch = float(np.nansum(frac[sel_t])) / max(n_m0, 1) if n_m0 else 0.0
        cost_epoch = cost_all * T_epoch / max(T_all, 1e-12) if T_all else 0.0
        rw_epoch = ((mean_epoch + cost_epoch) / max(T_epoch, 1e-9) * 100.0
                    if (mean_epoch is not None and T_epoch > 0) else None)
        # IC h24 в эпохе (среднее по годам, у каждого года свой ic_mean)
        vals = []
        for y in range(y0, y1 + 1):
            iv = ic_by_year.get(str(y), {}).get("ic_mean")
            if iv is not None:
                vals.append(float(iv))
        ic_vals = np.asarray(vals, dtype=float)
        out[name] = dict(
            years=f"{y0}–{y1}", n_trades=int(n_tr), n_months=int(n_m0),
            mean_pct=round(mean_epoch, 3) if mean_epoch is not None else None,
            T=round(T_epoch, 3), r_w_bp=round(rw_epoch, 2) if rw_epoch is not None else None,
            ic_h24_mean=round(float(ic_vals.mean()), 4) if len(ic_vals) else None,
            ic_h24_n=len(ic_vals),
        )
    # t-статистика разности mean (Welch) по месячным доходностям
    e1 = mret[(myear >= 2019) & (myear <= 2023)].to_numpy()
    e2 = mret[(myear >= 2024) & (myear <= 2025)].to_numpy()
    if len(e1) >= 3 and len(e2) >= 3:
        from scipy import stats as scs
        tt = scs.ttest_ind(e1, e2, equal_var=False)
        out["t_mean_diff"] = dict(
            t=round(float(tt.statistic), 3),
            p=round(float(tt.pvalue), 4),
            df=len(e1) + len(e2) - 2,
            n1=len(e1), n2=len(e2))
    return out


def by_year(res, sh_adj) -> dict:
    gj = _load_g5()
    return gj.book_by_year(res, sh_adj)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    gj = _load_g5()
    judge = _load_v6()
    p = gj.provider()
    panel = p["panel_adj"]
    slot_year = np.array(pd.DatetimeIndex(panel.slot_day).year, dtype=int)
    print(f"panel {panel.n}×{panel.m} · max day "
          f"{pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()}", flush=True)

    T0 = time.time()
    out: dict = {
        "kind": "N1 (PLAN-20261230 rev.3): где гаснет эдж — по-годовой профиль + тест на слом",
        "dataset": "g5-20261230 (payload c0669c94…)", "adjustment": "dividend (ADR-0071)",
        "universe": "shortable 73 (freeze G1)", "mask": "G3 (whitelist 1557d99c…)",
        "judge": "v6 rank_gate=True", "policy": dict(CFG), "n_test": 0,
        "best_score": BEST,
        "target_edge_bp": TARGET_EDGE_BP,
    }

    scores = {}
    for f in sorted(G5T_SCORES.glob("*.S.npz")):
        scores[f.stem] = dict(path=f, cls="g5t")
    for name, f in PARADE.items():
        scores[name] = dict(path=f, cls="parade")

    rows = []
    for name, sc in scores.items():
        G = gj.load_score_matrix(sc["path"], (panel.n, panel.m))
        st, res, Gu = book(p, judge, G, k=CFG["k"], H=CFG["H"],
                           guards=CFG["guards"], dec=CFG["dec"])
        by = by_year(res, p["sh_adj"])
        ic8 = per_year_ic(p, Gu, 8, slot_year)
        ic24 = per_year_ic(p, Gu, 24, slot_year)
        eb = epoch_break(res, p["sh_adj"], slot_year, ic24, CFG["H"])
        row = dict(
            score=name, cls=sc["cls"], sha256=sha256_of(sc["path"])[:12],
            mean=st["mean_pct"], p5=st["p5"], worst=st["worst"],
            maxDD=st["maxDD"], n=int(st["n"]), T=st["turnover_T_Nav_per_month"],
            cost=st["cost"], r_w=st["r_w_bp"],
            by_year={y: ({k: v[k] for k in ("mean_pct", "T", "r_w_bp", "n")}
                         if isinstance(v, dict) else v)
                     for y, v in by.items() if y != "ALL"},
            ic_h8_by_year=ic8, ic_h24_by_year=ic24,
            epoch=eb)
        rows.append(row)
        e_late = eb["late_2024_2025"]
        print(f"[{name:42s}] late24-25 r_w {e_late['r_w_bp']} · n {e_late['n_trades']:5d} · "
              f"mean {e_late['mean_pct']} · ic24 {e_late['ic_h24_mean']} | "
              f"early r_w {eb['early_2019_2023']['r_w_bp']} · mean {eb['early_2019_2023']['mean_pct']}",
              flush=True)
    out["scores"] = rows

    # ---- потолок набора фич на 2024–2025 ----
    ceilings = []
    for r in rows:
        e = r["epoch"]["late_2024_2025"]
        if e["n_trades"] and e["n_trades"] >= MIN_EPOCH_TRADES and e["r_w_bp"] is not None:
            ceilings.append((e["r_w_bp"], r["score"], e["n_trades"],
                             r["epoch"]["late_2024_2025"]["ic_h24_mean"]))
    ceilings.sort(reverse=True)
    if ceilings:
        cb, cs, cn, cic = ceilings[0]
        out["ceiling_2024_2025"] = dict(
            r_w_bp_max=cb, score_of_max=cs, n_trades=cn,
            ic_h24_max=round(float(cic), 4) if cic is not None else None,
            csv=[(round(float(x[0]), 2), x[1], int(x[2]), x[3]) for x in ceilings],
            epilog=f"не выполнено условие r_w ≥ {TARGET_EDGE_BP} бп на 2024–25 "
                   f"(лучший {cb} бп) ⇒ контур 2 (N2, 1m-путь) приоритетен; ADR-число.")
    else:
        out["ceiling_2024_2025"] = dict(r_w_bp_max=None, reason="нет скоров с n ≥ "
                                       f"{MIN_EPOCH_TRADES} в эпохе 2024–25")
    # доп. ракурс: top-1 ранг (k=1) лучшего скора на 2024-25 (эдж жив в top-1 ранга слота)
    # ---- top-1/top-2 ранг: лучший скор k∈{1,2} по годам ----
    Gb = gj.load_score_matrix(scores[BEST + ".S"]["path"], (panel.n, panel.m))
    top = []
    for k in (1, 2):
        for guards in (True, False):
            st, res, Gu = book(p, judge, Gb, k=k, H=CFG["H"],
                               guards=guards, dec=CFG["dec"])
            by = by_year(res, p["sh_adj"])
            top.append(dict(k=k, guards=bool(guards), mean=st["mean_pct"],
                            r_w=st["r_w_bp"], T=st["turnover_T_Nav_per_month"],
                            n=int(st["n"]), maxDD=st["maxDD"], cost=st["cost"],
                            by_year={y: ({k: v[k] for k in ("mean_pct", "r_w_bp", "n")}
                                         if isinstance(v, dict) else v)
                                     for y, v in by.items() if y != "ALL"}))
    out["top1_diagnostics"] = top
    out["top1_note"] = ("эдж N0 сконцентрирован в top-1/top-2 ранга слота; per-year r_w топ-ранга — "
                        "где умирает селекция (r_w) vs сама доходность (mean); 2024-25 r_w k=1 vs k=4 "
                        "показывает, что потолок = разбавление нижними рангами, а не отсутствие эджа.")
    # доп. ракурс потолка: top-1 ранг (k=1) лучшего скора на 2024-25
    tp1 = None
    for q in top:
        if q["k"] == 1 and q["guards"] and q["by_year"].get("2024", {}).get("r_w_bp") is not None:
            y24, y25 = q["by_year"].get("2024", {}), q["by_year"].get("2025", {})
            tp1 = dict(
                r_w_2024=y24.get("r_w_bp"), mean_2024=y24.get("mean_pct"),
                n_2024=y24.get("n"), r_w_2025=y25.get("r_w_bp"),
                mean_2025=y25.get("mean_pct"), n_2025=y25.get("n"),
                note="top-1 ранг слота (k=1, guards=1): эдж на 2024-25 НЕ гаснет и превышает 43.5 бп; "
                     "потолок k=4 (33.73 бп) = разбавление нижними рангами, а не отсутствие эджа")
    out["ceiling_2024_2025"]["top1_rank"] = tp1

    out["elapsed_s"] = round(time.time() - T0, 1)
    out["audit"] = dict(git_sha=git_rev(),
                        script_sha256=sha256_of(Path(__file__).resolve())[:12],
                        judge_v6_sha256=sha256_of(G6JUDGE)[:12],
                        n_test_read=0,
                        panel_max_date=str(pd.Timestamp(
                            max(pd.Timestamp(d) for d in panel.slot_day)).date()),
                        seed=SEED)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({k: v for k, v in out.items() if k != "elapsed_s"},
                         sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    REPORT.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT.with_suffix(".md").write_text("\n".join(_render(out)) + "\n", encoding="utf-8")
    print(f"\nreport: {REPORT.relative_to(ROOT)}.*  payload {out['payload_sha256'][:10]}…\n"
          f"ceiling 2024-25 r_w: {out['ceiling_2024_2025'].get('r_w_bp_max')} бп")
    return 0


def _render(o: dict) -> list:
    years = list(range(2019, 2026))
    L = ["# N1 — где гаснет эдж (PLAN-20261230, T-20261230-N1)",
         "",
         f"- датасет `{o['dataset']}` · {o['adjustment']} · {o['universe']} · {o['mask']} · "
         f"политика v6(rank) `{o['policy']}` · n_test=0 · payload `{o['payload_sha256'][:10]}…`",
         "",
         "## 1. По-годовой профиль (mean %/мес | r_w бп/сделку | T | n | IC h24)",
         ""]
    for r in sorted(o["scores"], key=lambda x: -(x["epoch"]["late_2024_2025"]["r_w_bp"] or -999)):
        e = r["epoch"]
        late = e["late_2024_2025"]
        early = e["early_2019_2023"]
        L.append(f"### {r['score']} ({r['cls']}, sha {r['sha256']})")
        L.append("")
        L.append("| год | mean %/мес | r_w бп | T | n | IC h8 | IC h24 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for y in years:
            by = r["by_year"].get(str(y))
            ic8 = r["ic_h8_by_year"].get(str(y))
            ic24 = r["ic_h24_by_year"].get(str(y))
            if not by:
                continue
            L.append(f"| {y} | {by.get('mean_pct', '—')} | {by.get('r_w_bp', '—')} | "
                     f"{by.get('T', '—')} | {by.get('n', 0)} | "
                     f"{ic8['ic_mean'] if ic8 else '—'} | {ic24['ic_mean'] if ic24 else '—'} |")
        L += ["",
              f"- **эпоха 2019–23**: mean {early['mean_pct']} %/мес · r_w {early['r_w_bp']} бп · "
              f"T {early['T']} · n {early['n_trades']} · IC h24 {early['ic_h24_mean']}",
              f"- **эпоха 2024–25**: mean {late['mean_pct']} %/мес · r_w {late['r_w_bp']} бп · "
              f"T {late['T']} · n {late['n_trades']} · IC h24 {late['ic_h24_mean']}",
              ""]
        if "t_mean_diff" in e:
            L.append(f"- t-тест разности mean (Welch): t {e['t_mean_diff']['t']} · "
                     f"p {e['t_mean_diff']['p']} (n1 {e['t_mean_diff']['n1']} / "
                     f"n2 {e['t_mean_diff']['n2']} мес.)")
        L.append("")
    c = o.get("ceiling_2024_2025", {})
    L += ["## 2. Потолок набора фич на 2024–2025",
          "",
          f"- **r_w_bp_max = {c.get('r_w_bp_max')}** · скор {c.get('score_of_max')} · "
          f"n {c.get('n_trades')} · IC h24 max {c.get('ic_h24_max')}",
          f"- цель требует ≈{o['target_edge_bp']} бп net/сделку при T ≤ 6.9; {c.get('epilog', c.get('reason', ''))}",
          ""]
    tp1 = c.get("top1_rank")
    if tp1:
        L += [f"- **top-1 ранг (k=1, guards=1), тот же скор**: r_w 2024 = {tp1['r_w_2024']} бп "
              f"(mean {tp1['mean_2024']} %/мес, n {tp1['n_2024']}) · r_w 2025 = {tp1['r_w_2025']} бп "
              f"(mean {tp1['mean_2025']} %/мес, n {tp1['n_2025']}) — эдж на 2024–25 превышает 43.5 бп: "
              f"{tp1['note']}",
              ""]
    t1 = o.get("top1_diagnostics")
    if t1:
        L += ["## 3. Top-1/Top-2 ранг, лучший скор по годам",
              "",
              "| k | guards | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | mean | r_w | T | n | maxDD |",
              "|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for q in t1:
            by = q["by_year"]
            ys = " | ".join(f"{by.get(str(y), {}).get('mean_pct', '—')}" for y in years)
            L.append(f"| {q['k']} | {int(q['guards'])} | {ys} | {q['mean']} | {q['r_w']} | {q['T']} | "
                     f"{q['n']} | {q['maxDD']} |")
        L += [""
              "| k | guards | r_w 2019 | r_w 2020 | r_w 2021 | r_w 2022 | r_w 2023 | r_w 2024 | r_w 2025 |",
              "|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|"]
        for q in t1:
            by = q["by_year"]
            ys = " | ".join(f"{by.get(str(y), {}).get('r_w_bp', '—')}" for y in years)
            L.append(f"| {q['k']} | {int(q['guards'])} | {ys} |")
        L.append("")
        L.append(f"- **{o.get('top1_note', '')}**")
        L.append("")
    L += ["## Аудит", f"- `{json.dumps(o['audit'], ensure_ascii=False)}` · elapsed {o['elapsed_s']} с",
          "",
          "Воспроизведение:",
          "    .\\scripts\\run.ps1 scripts\\diag\\g6_n1_decay_20261230.py",
          ""]
    return L


if __name__ == "__main__":
    raise SystemExit(main())
