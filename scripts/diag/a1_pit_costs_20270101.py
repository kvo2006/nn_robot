r"""A1 (PLAN-20270101 «FULL-STACK») — PIT-издержки из 1m: пересчёт канон-книги.

Пре-рег: T-20270101-A1 (docs/experiments/TRIALS.md).

Плоская ставка судьи v6 ``cost_bp=7.25`` бп/сторону на ВСЕ имена/годы заменяется на
PIT per-name-per-day издержки из 1m-озера:

  h_bp     — PIT Roll полу-спред (медиана за предыдущие 20 торговых дней имени),
              знаменатель close_{D-1} (PIT-строго);
  cs_half  — Corwin–Schultz полу-спред (пары D-2/D-1) — кросс-проверка Roll;
  comm     — 0.05 %/сторону («Трейдер», акции);
  impact   — sqrt-закон: impact_coef * sigma_day * sqrt(w*NAV_rub/ADV_rub),
              фактический размер w берёт судья изнутри (врезка cost_mat/adv/sigma).

Варианты книги (k=4/H=24/dec .65/floor −2%/guards/rank_gate, судья v6):
  V0 flat   — cost_bp=7.25 (parity к N1 0.927/36.41/n1350/T4.276, допуск 2 %);
  V1 spr+comm — cost_mat = h_bp + 5.0 бп (без импакта);
  V2 +impact — V1 + sqrt-импакт по фактическому w (impact_coef=1.0, NAV=250 000 ₽).
Инжекция проверяется числом: cost_mat = 7.25×ones + (adv/sigma=NaN) ≡ V0 (бит-в-бит).

Отчёт: reports/a1-pit-costs-20270101.{json,md} (+ SHA256 рядом в json); n_test=0.

Запуск:  .\scripts\run.ps1 scripts\diag\a1_pit_costs_20270101.py [--smoke]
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

import g8_n5_book_20261231 as nb  # noqa: E402
from nn_robot.data.event_baseline import bar_days_msk  # noqa: E402
from nn_robot.data.pit_costs import (  # noqa: E402
    COMMISSION_BP_SIDE, FLAT_COST_BP_SIDE, panel_pit_matrices, pit_cost_frame,
)

LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
REPORT = ROOT / "reports/a1-pit-costs-20270101"

WINDOW_DAYS = 20
MIN_VALID = 5
IMPACT_COEF = 1.0              # Y в impact = Y·σ·√(participation)
NAV_RUB = 250_000.0            # план-счёт владельца (STATE §3/§7)
SEED = 20270101

# N1-эталон контроля того же скора (канон, допуск 2 %)
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276)
TOL = 0.02


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def book_kw(p) -> dict:
    """Тот же словарь судьи, что в g8_n5_book.book_raw."""
    g3, b = p["g3"], p["b"]
    sh_adj = p["sh_adj"]
    return dict(signed=True, k=4, liq=True, guards=True,
                sl=b.s0.SL_ATR, tp_mult=4.0, H=24, wall_cap=48,
                atr=sh_adj["atr"], k_sl=2.0, sl_floor=b.s0.SL_ATR, tp_rule="4sl",
                risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=0.65,
                floor_mtd=-0.02, cluster=sh_adj["cluster_of"],
                risk_cap_nav=True, cash_break=True,
                warmup_days=int(sh_adj["warmup"]), rank_gate=True)


def deploy(p, G):
    """Gu — маска G3 + shortable, как в nb.book_raw (тот же вход для судьи)."""
    g3 = p["g3"]
    return g3.restrict_columns(
        g3.mask_score_events(np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])


def run_book(p, judge, G, *, cost_mat=None, adv=None, sigma=None,
             impact_coef=0.0, nav_rub=NAV_RUB):
    """Судья v6 с опциональной PIT-врезкой; возвращает (stats, res, Gu)."""
    g3 = p["g3"]
    Gu = deploy(p, G)
    kw = book_kw(p)
    if cost_mat is not None:
        kw["cost_mat"] = cost_mat
    if adv is not None:
        kw["adv_mat"] = adv
    if sigma is not None:
        kw["sigma_mat"] = sigma
    if impact_coef > 0.0:
        kw["impact_coef"] = impact_coef
        kw["nav_rub"] = nav_rub
    res = judge(p["panel_adj"], np.array(Gu, dtype=np.float64, copy=True),
                entry_map=p["sh_adj"]["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    stats = g3._book_stats(res, p["sh_adj"])
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    pc = np.asarray(res.pos_counts, dtype=float)
    stats["occupancy"] = round(float(pc.mean()), 2)
    stats["flat_share"] = round(float((pc == 0).mean()), 3)
    return stats, res, Gu


def pack_stats(st) -> dict:
    return dict(mean_pct=st["mean_pct"], p5=st["p5"], worst=st["worst"],
                std=st["std"], maxDD=st["maxDD"], n=int(st["n"]),
                tpm=st["tpm"], T=st["turnover_T_Nav_per_month"],
                cost=st["cost"], c_bp=st["c_bp"], r_w_bp=st["r_w_bp"],
                ev_bp=st["ev_bp"], occupancy=st["occupancy"],
                flat_share=st["flat_share"], n_missed=st["n_missed"],
                n_test=int(st["n_test"]))


def trade_cost_stats(res, cost_mat, secids) -> dict:
    """Per-trade RT-издержки из cost_mat на входах (s0) и выходах (s0+held)."""
    col_of = {name: i for i, name in enumerate(secids)}
    rt = []
    entry_bp = []
    for t in res.trade_geo:
        col = col_of.get(str(t["secid"]))
        if col is None:
            continue
        s0 = int(t["s0"])
        s_ex = s0 + int(t["held"])
        c_in = float(cost_mat[s0, col])
        c_out = float(cost_mat[s_ex, col]) if s_ex < cost_mat.shape[0] else c_in
        entry_bp.append(c_in)
        rt.append(c_in + c_out)
    rt = np.asarray(rt, dtype=float)
    eb = np.asarray(entry_bp, dtype=float)
    def q(x, v):
        return float(np.percentile(x, v)) if len(x) else None
    return dict(n=len(rt),
                rt_mean=float(rt.mean()) if len(rt) else None,
                rt_p50=q(rt, 50), rt_p90=q(rt, 90), rt_p10=q(rt, 10),
                rt_gt_14_5_share=float((rt > 2 * FLAT_COST_BP_SIDE).mean()) if len(rt) else None,
                entry_mean=float(eb.mean()) if len(eb) else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()

    ec, mod, p, judge, G = nb.fixture()
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    secids = list(panel.secids)
    print(f"panel {panel.n}x{panel.m} · {len(secids)} имён · скор {nb.SCORE.stem}", flush=True)

    out = dict(ticket="T-20270101-A1", wave="A1", phase="pit-costs-book",
               score=nb.SCORE.stem,
               score_sha256=hashlib.sha256(nb.SCORE.read_bytes()).hexdigest()[:16],
               policy=dict(k=4, H=24, dec=0.65, floor=-0.02, guards=True,
                           rank_gate=True, cost_bp_pre_a1=FLAT_COST_BP_SIDE,
                           commission_bp_side=COMMISSION_BP_SIDE,
                           window_days=WINDOW_DAYS, min_valid=MIN_VALID,
                           impact_coef=IMPACT_COEF, nav_rub=NAV_RUB),
               n_test=0, seed=SEED, git=nb.git_rev(), smoke=bool(a.smoke))

    # ---- PIT-фреймы из 1m (per-name per-day) — с кэшем в .tmp ----
    t1 = time.time()
    frames = {}
    cache = ROOT / ".tmp" / "a1_pit_frames_20270101.parquet"
    if cache.exists() and not a.smoke:
        comb = pd.read_parquet(cache)
        for name, g in comb.groupby("secid", sort=False):
            frames[str(name)] = g.set_index("day_ord")[
                ["close_prev", "h_price", "h_bp", "cs_half_bp", "adv_rub",
                 "sigma_day", "n_olap_prev"]]
        print(f"[pit] кэш {cache} · {time.time()-t1:.0f}s", flush=True)
    else:
        for name in secids:
            fr = pit_cost_frame(LAKE, name, window_days=WINDOW_DAYS, min_valid=MIN_VALID)
            frames[name] = fr
        comb = pd.concat([d.assign(secid=name).reset_index() for name, d in frames.items()
                          if d is not None])
        cache.parent.mkdir(exist_ok=True)
        comb.to_parquet(cache, index=False)
        print(f"[pit] собрано {len(frames)} имён → {cache} · {time.time()-t1:.0f}s",
              flush=True)
    n_lake = sum(1 for d in frames.values() if d is not None)
    out["coverage"] = dict(names_in_lake=n_lake, names_panel=len(secids),
                           cache=str(cache))

    mats = panel_pit_matrices(panel, frames, commission_bp_side=COMMISSION_BP_SIDE,
                              fallback_bp_side=FLAT_COST_BP_SIDE)
    cost_bp_mat = mats["cost_bp"]
    adv_mat = mats["adv"]
    sigma_mat = mats["sigma"]

    if a.smoke:
        out["coverage"]["sample_h_bp"] = dict(
            median=float(np.nanmedian(cost_bp_mat)),
            q90=float(np.nanpercentile(cost_bp_mat, 90)))
        # smoke: только V0-parity + инжекция-проверка
        st0, res0, _ = run_book(p, judge, G)
        flat = np.full(cost_bp_mat.shape, FLAT_COST_BP_SIDE)
        st_flat, res_flat, _ = run_book(p, judge, G, cost_mat=flat)
        ident = {k: float(st_flat[k]) == float(st0[k]) for k in
                 ("mean_pct", "p5", "worst", "maxDD", "n", "cost")
                 if st0.get(k) is not None}
        out["smoke"] = dict(injection_parity=ident)
        print(f"[smoke] injection parity {ident}", flush=True)
    else:
        # ---- V0 flat (parity к N1) ----
        st0, res0, _ = run_book(p, judge, G)
        got = dict(mean=st0["mean_pct"], r_w=st0["r_w_bp"], n=st0["n"],
                   T=st0["turnover_T_Nav_per_month"])
        out["books_v0_flat"] = dict(stats=pack_stats(st0))
        out["n1_parity"] = dict(expected=N1, got=got,
            pass_=bool(abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
                       and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
                       and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
                       and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL))
        print(f"[V0] mean {st0['mean_pct']} · {got}", flush=True)
        assert out["n1_parity"]["pass_"], "V0 vs N1 parity FAIL — инструмент невалиден"

        # ---- инжекция-проверка: cost_mat=7.25×ones ≡ V0 ----
        flat = np.full(cost_bp_mat.shape, FLAT_COST_BP_SIDE)
        st_flat, _, _ = run_book(p, judge, G, cost_mat=flat)
        inj_ok = {k: float(st_flat[k]) == float(st0[k]) for k in
                  ("mean_pct", "p5", "worst", "maxDD", "n", "cost", "T")
                  if st0.get(k) is not None}
        out["injection_parity_flat"] = dict(pass_=all(inj_ok.values()), bits=inj_ok)
        print(f"[inj] cost_mat=7.25 ≡ flat {all(inj_ok.values())}", flush=True)

        # ---- V1 spread+commission ----
        st1, res1, _ = run_book(p, judge, G, cost_mat=cost_bp_mat)
        out["books_v1_spread_comm"] = dict(stats=pack_stats(st1), params=dict(res1.params))

        # ---- V2 + impact (фактический w изнутри судьи) ----
        st2, res2, _ = run_book(p, judge, G, cost_mat=cost_bp_mat,
                                adv=adv_mat, sigma=sigma_mat,
                                impact_coef=IMPACT_COEF, nav_rub=NAV_RUB)
        out["books_v2_impact"] = dict(stats=pack_stats(st2), params=dict(res2.params))

        # ---- стресс-варианты (диагностика чувствительности: издержки ×1.25; импакт ×2) ----
        st1x, res1x, _ = run_book(p, judge, G, cost_mat=cost_bp_mat * 1.25)
        st2x, res2x, _ = run_book(p, judge, G, cost_mat=cost_bp_mat,
                                  adv=adv_mat, sigma=sigma_mat,
                                  impact_coef=2.0, nav_rub=NAV_RUB)
        out["books_v1_stress_125"] = dict(stats=pack_stats(st1x))
        out["books_v2_stress_impact2"] = dict(stats=pack_stats(st2x))

        # ---- A1-метрики ----
        by_year = {}
        for variant, res in (("v0", res0), ("v1", res1), ("v2", res2)):
            by = mod.by_year(res, sh_adj)
            by_year[variant] = {str(y): dict(n=by[str(y)]["n"],
                                             mean_pct=by[str(y)]["mean_pct"],
                                             r_w_bp=by[str(y)]["r_w_bp"],
                                             cost=by[str(y)].get("cost"))
                                for y in range(2019, 2026) if str(y) in by}
        out["by_year"] = by_year

        def scale(tag, st):
            c = st.get("c_bp")
            rw = st.get("r_w_bp")
            T = st.get("turnover_T_Nav_per_month")
            return dict(c_bp=float(c), r_w=float(rw), T=float(T),
                        mean_identity=round(float(T * (rw - c) / 100.0), 4),
                        t_pct_mo=round(float(T * (rw - c) / 100.0), 4),
                        d_c_bp_vs_pre=round(float(c - 14.73), 3),
                        dt_pct_mo_vs_pre=round(float(T * (rw - c) / 100.0 - 0.927), 4),
                        surviv_share=round(float(T * (rw - c) / 100.0) / 0.927, 3))
        out["scale_error"] = dict(
            v0=scale("v0", st0), v1=scale("v1", st1), v2=scale("v2", st2))
        out["scale_error"]["v1_stress125"] = scale("v1s", st1x)
        out["scale_error"]["v2_stress_impact2"] = scale("v2s", st2x)

        # по-годовые средние RT-издержки по фактическим сделкам (V1/V2)
        sd_all = np.array([np.datetime64(ts, "D") for ts in panel.slot_day])
        def _by_year_cost(res, mat):
            colof = {name: i for i, name in enumerate(secids)}
            acc: dict[str, list] = {}
            for t in res.trade_geo:
                col = colof.get(str(t["secid"]))
                if col is None:
                    continue
                s0 = int(t["s0"]); s_ex = s0 + int(t["held"])
                c_in = float(mat[s0, col])
                c_out = float(mat[s_ex, col]) if s_ex < mat.shape[0] else c_in
                y = str(pd.Timestamp(sd_all[s0]).year)
                acc.setdefault(y, []).append(c_in + c_out)
            return {y: dict(n=len(xs),
                            rt_mean=round(float(np.mean(xs)), 3),
                            rt_p50=round(float(np.median(xs)), 3))
                    for y, xs in acc.items()}
        out["by_year_cost"] = dict(v1=_by_year_cost(res1, cost_bp_mat),
                                   v2=_by_year_cost(res2, cost_bp_mat))

        out["trade_costs"] = dict(
            v1=trade_cost_stats(res1, cost_bp_mat, secids),
            v2=trade_cost_stats(res2, cost_bp_mat, secids))
        # fallback-доля: сколько сделок сели на ячейки без PIT-h (fallback=7.25)
        col_of = {name: i for i, name in enumerate(secids)}
        tr_cells = [(int(t["s0"]), col_of.get(str(t["secid"])))
                    for t in res1.trade_geo if col_of.get(str(t["secid"])) is not None]
        n_fb = sum(1 for s, c in tr_cells
                   if np.isfinite(cost_bp_mat[s, c])
                   and abs(float(cost_bp_mat[s, c]) - FLAT_COST_BP_SIDE) < 1e-9)
        out["trade_costs"]["fallback_cells"] = dict(
            n=len(tr_cells), n_fallback=n_fb,
            share=round(n_fb / len(tr_cells), 4) if tr_cells else None)

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(nb.jsonable(out), ensure_ascii=False, indent=1),
                         encoding="utf-8")
    sha = hashlib.sha256(json_path.read_bytes()).hexdigest()[:16]
    out["sha256"] = sha
    json_path.write_text(json.dumps(nb.jsonable(out), ensure_ascii=False, indent=1),
                         encoding="utf-8")
    print(f"-> {json_path} sha {sha} · {time.time()-t0:.0f}s", flush=True)

    md_path = Path(str(REPORT) + ".md")
    _write_md(md_path, out)
    return 0


def _write_md(path: Path, out: dict) -> None:
    L = ["# A1 — PIT-издержки из 1m: пересчёт канон-книги",
         "", f"Пре-рег T-20270101-A1 · n_test=0 · git {out.get('git')}",
         "", "Книга: судья v6, k=4/H=24/dec .65/floor −2%/guards/rank_gate, скор "
             f"{out.get('score')}.", ""]
    if "n1_parity" in out:
        L += ["## V0 (плоская 7.25) → parity N1",
              "", "- `" + str(out["n1_parity"]) + "`", ""]
        L += _book_lines("V0 плоская", out["books_v0_flat"]["stats"])
        L += ["**Инжекция-проверка:** cost_mat = 7.25×ones ≡ V0 → "
              f"{out.get('injection_parity_flat', {}).get('pass_')}", ""]
    if "books_v1_spread_comm" in out:
        L += ["## V1: спред + комиссия (h_bp + 5.0)", ""]
        L += _book_lines("V1", out["books_v1_spread_comm"]["stats"])
        L += ["## V2: V1 + sqrt-импакт (Y=1.0, NAV 250k, фактический w)", ""]
        L += _book_lines("V2", out["books_v2_impact"]["stats"])
        if "books_v1_stress_125" in out:
            L += ["## Стресс (диагностика чувствительности)", ""]
            L += _book_lines("V1 ×1.25", out["books_v1_stress_125"]["stats"])
            L += _book_lines("V2 импакт×2.0", out["books_v2_stress_impact2"]["stats"])
            L += ["", ""]
        L += ["## Несогласованность масштаба", "",
              "| вариант | c_bp | r_w | T | mean=T·(r_w−c) | Δc vs пре (14.73) | Δmean vs 0.927 | выжило |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in out["scale_error"].items():
            L += [f"| {k} | {v['c_bp']} | {v['r_w']} | {v['T']} | {v['mean_identity']} "
                  f"| {v['d_c_bp_vs_pre']} | {v['dt_pct_mo_vs_pre']} | {v['surviv_share']} |"]
        L += ["", "## Издержки по сделкам (V1)", ""]
        tc = out["trade_costs"]["v1"]
        L += ["- RT: mean "
              f"{tc.get('rt_mean')} бп · p10 {tc.get('rt_p10')} · p50 {tc.get('rt_p50')} · "
              f"p90 {tc.get('rt_p90')} · доля RT>14.5 бп {tc.get('rt_gt_14_5_share')} · "
              f"n {tc.get('n')}",
              "- fallback-ячеек (без PIT-h, на 7.25): "
              f"{out['trade_costs']['fallback_cells']}", ""]
        L += ["## Издержки по годам (средний RT, бп; фактические сделки)", "",
              "| год | V1 n | V1 RT mean | V1 RT p50 | V2 n | V2 RT mean | V2 RT p50 |",
              "|---|---|---|---|---|---|---|"]
        for y in range(2019, 2026):
            r1 = out["by_year_cost"].get("v1", {}).get(str(y), {})
            r2 = out["by_year_cost"].get("v2", {}).get(str(y), {})
            L += [f"| {y} | {r1.get('n')} | {r1.get('rt_mean')} | {r1.get('rt_p50')} "
                  f"| {r2.get('n')} | {r2.get('rt_mean')} | {r2.get('rt_p50')} |"]
        L += ["## По годам (n и mean %/мес), парно V0/V1/V2", "",
              "| год | n(V0) | mean V0 | mean V1 | mean V2 | r_w V0 | r_w V1 | r_w V2 |",
              "|---|---|---|---|---|---|---|---|"]
        for y in range(2019, 2026):
            rows = {v: out["by_year"].get(v, {}).get(str(y), {}) for v in ("v0", "v1", "v2")}
            n0 = rows["v0"].get("n")
            L += [f"| {y} | {n0} | {rows['v0'].get('mean_pct')} "
                  f"| {rows['v1'].get('mean_pct')} | {rows['v2'].get('mean_pct')} "
                  f"| {rows['v0'].get('r_w_bp')} | {rows['v1'].get('r_w_bp')} "
                  f"| {rows['v2'].get('r_w_bp')} |"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _book_lines(tag: str, st: dict) -> list[str]:
    return [f"**{tag}:** mean {st['mean_pct']} %/мес · p5 {st['p5']} · worst {st['worst']} "
            f"· std {st['std']} · maxDD {st['maxDD']} · n {st['n']} · T {st['T']} "
            f"· cost {st['cost']} %/мес · c_bp {st['c_bp']} · r_w {st['r_w_bp']} бп · "
            f"occupancy {st['occupancy']}", ""]


if __name__ == "__main__":
    raise SystemExit(main())
