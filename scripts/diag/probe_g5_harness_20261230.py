r"""Зонд «почему книга G5 почти не торгует» (read-only, CPU, без обучения).

Вход — только замороженные артефакты: датасет `data/processed/datasets/g5-20261230`
(payload `c0669c94…`) и матрицы скоров `reports/_ver_a1_g5t-scores/*.S.npz`
(лучшие конфиги осей G5-target). Ничего не пишет в `data/`; test/буфер не читаются.

Что измеряет (четыре блока):
  1. **q-гейт по годам.** Абсолютный порог `|G| >= thr` (thr = train-q85 = 0.001388)
     при разбросе скора, гуляющем по годам в 8.7× (std |G| 0.00077…0.0067),
     пропускает от 2.9 % (2025) до 28.1 % (2021) ячеек.
  2. **Кандидаты в слоте vs порог судьи.** Судья v4/v5 (`judge_hh_v4:371`) пропускает
     слот целиком, если после гейта в нём < MIN_NAMES_PER_SLOT (=10) имён. Медиана —
     2 кандидата на слот ⇒ порог проходят 27.2 % слотов (2019 — 0.3 %, 2025 — 4.6 %).
     Это и есть причина T = 2.25/мес при ёмкости ~33/мес.
  3. **«Теневая книга».** Правило без судьи: каждые `stride` слотов берём top-4 по
     `|G - mean|`, сторона = sign, доход = `ret_net_h8` (net 14.5 бп). Даёт честный
     per-trade edge и его распад по годам + sign-hit и |ret| отобранных имён.
  4. **Сводка по всем сохранённым осям** (IC, edge, sign-hit, «первые-три»/«последние-два»
     года) + обратная арифметика цели (`mean = T·(r_w − c)`, нужный IC).

Запуск:
    .\scripts\run.ps1 scripts\diag\probe_g5_harness_20261230.py
Отчёт: `reports/probe-g5-harness-20261230.{json,md}`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/datasets/g5-20261230"
SCORES = ROOT / "reports/_ver_a1_g5t-scores"
BEST = "trend_ret_8_xgb_md6_lr03_n800"
THR = 0.001388            # thr_q85 из reports/g5-judge-<BEST>-20261230.json (audit.thr_q85)
MIN_NAMES_SLOT = 10       # hh_harvest_judge.MIN_NAMES_PER_SLOT (judge v4/v5)
COST_BP = 14.5            # канон судьи: 7.25 бп/сторона
K_TOP = 4                 # канон CFG судьи (k=4/dec 0.65/floor −2 %/q 0.85)
REPORT = ROOT / "reports/probe-g5-harness-20261230"


def _rank_ic(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.array(pd.Series(a).rank(), dtype=float, copy=True)
    rb = np.array(pd.Series(b).rank(), dtype=float, copy=True)
    ra -= ra.mean(); rb -= rb.mean()
    den = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


class Panel:
    """Индекс датасета + таргеты (read-only)."""

    def __init__(self) -> None:
        idx = pd.read_parquet(DS / "index.parquet")
        self.tn = json.loads((DS / "target_names.json").read_text("utf-8"))
        man = json.loads((DS / "manifest.json").read_text("utf-8"))
        n_obs = int(man["N_obs"])
        self.Y = np.memmap(DS / "targets.raw", dtype=np.float32, mode="r",
                           shape=(n_obs, len(self.tn)))
        self.slot = idx["slot_row"].to_numpy(np.int64)
        self.col = idx["name_col"].to_numpy(np.int64)
        self.day = pd.to_datetime(idx["day"]).to_numpy()
        self.n_slots = int(self.slot.max()) + 1
        self.order = np.lexsort((self.col, self.slot))
        self.first = np.searchsorted(self.slot[self.order], np.arange(self.n_slots))
        self.last = np.searchsorted(self.slot[self.order], np.arange(self.n_slots),
                                    side="right")
        self.slot_day = np.empty(self.n_slots, dtype="datetime64[ns]")
        self.slot_year = np.zeros(self.n_slots, dtype=int)
        for s in range(self.n_slots):
            r = self.order[self.first[s]:self.last[s]]
            if len(r):
                self.slot_day[s] = self.day[r[0]]
                self.slot_year[s] = pd.Timestamp(self.day[r[0]]).year
        self.months = len(np.unique(pd.DatetimeIndex(self.slot_day).to_period("M")))

    def target(self, name: str) -> np.ndarray:
        return np.asarray(self.Y[:, self.tn.index(name)], dtype=float)

    def rows(self, s: int) -> np.ndarray:
        return self.order[self.first[s]:self.last[s]]


def block_gate(p: Panel, G: np.ndarray) -> dict:
    """1) доля |G|>=thr по годам; 2) кандидаты в слоте vs MIN_NAMES_PER_SLOT."""
    gated = np.where(np.abs(G) >= THR, G, np.nan)
    n_cand = np.isfinite(gated).sum(axis=1)
    df = pd.DataFrame({"year": p.slot_year, "n_cand": n_cand})
    for n in (4, 10, 20):
        df[f"ge{n}"] = df["n_cand"] >= n
    df["ge10"] = df["n_cand"] >= MIN_NAMES_SLOT
    g = df.groupby("year").agg(slots=("n_cand", "size"), med_cand=("n_cand", "median"),
                               share_ge4=("ge4", "mean"), share_ge10=("ge10", "mean"),
                               share_ge20=("ge20", "mean")).round(3)
    cells_gate = {}
    for y in sorted(set(p.slot_year.tolist())):
        m = p.slot_year[p.slot] == y
        v = G[p.slot[m], p.col[m]]
        fin = np.isfinite(v)
        cells_gate[str(int(y))] = dict(
            n_cells=int(m.sum()), n_finite=int(fin.sum()),
            share_ge_thr=round(float((np.abs(v[fin]) >= THR).mean()), 4),
            std_g=round(float(np.std(v[fin])), 6),
            p90_abs=round(float(np.quantile(np.abs(v[fin]), 0.90)), 6))
    return dict(
        thr=THR, min_names_slot=MIN_NAMES_SLOT,
        cells_by_year=cells_gate,
        candidates_by_year=g.to_dict(orient="index"),
        share_slots_ge4=round(float(df["ge4"].mean()), 4),
        share_slots_ge10=round(float(df["ge10"].mean()), 4),
        share_slots_ge20=round(float(df["ge20"].mean()), 4),
        median_candidates_per_slot=int(np.median(n_cand)),
        p75_candidates=int(np.quantile(n_cand, 0.75)),
        p95_candidates=int(np.quantile(n_cand, 0.95)),
    )


def block_shadow(p: Panel, G: np.ndarray, ret: np.ndarray, stride: int) -> dict:
    """3) «теневая книга»: top-4 по |G-mean| каждые stride слотов, net ret_net_h8."""
    recs, ics = [], []
    for s in range(0, p.n_slots, stride):
        r = p.rows(s)
        if len(r) == 0:
            continue
        g, y = G[s, p.col[r]], ret[r]
        fin = np.isfinite(g) & np.isfinite(y)
        if fin.sum() < 2 * K_TOP:
            continue
        gf, yf = g[fin], y[fin]
        d = gf - gf.mean()
        sel = np.argsort(-np.abs(d))[:K_TOP]
        side = np.sign(d[sel])
        pnl = side * yf[sel]
        recs.append((p.slot_day[s], float(pnl.mean()) * 1e4,
                     float((np.sign(yf[sel]) == side).mean()),
                     float(np.abs(yf[sel]).mean()) * 1e4))
        ics.append(_rank_ic(gf, yf))
    df = pd.DataFrame(recs, columns=["day", "bp", "hit", "absret_bp"])
    df["year"] = pd.to_datetime(df["day"]).dt.year
    dmean = df.groupby("day")["bp"].mean()
    se = float(dmean.std(ddof=1) / np.sqrt(len(dmean)))
    T = len(df) / max(p.months, 1)
    per_year = {str(int(y)): dict(n=int(v["count"]), bp=round(float(v["mean"]), 1))
                for y, v in df.groupby("year")["bp"].agg(["count", "mean"]).iterrows()}
    return dict(
        stride=int(stride), windows=int(len(df)), T_per_month=round(T, 2),
        cost_drag_pct_per_month=round(T * COST_BP / 100.0, 2),
        bp_per_trade=round(float(df["bp"].mean()), 1), se_bp=round(se, 2),
        t_stat=round(float(df["bp"].mean()) / se, 2) if se > 0 else None,
        sign_hit_pct=round(100.0 * float(df["hit"].mean()), 1),
        selected_absret_bp=round(float(df["absret_bp"].mean()), 0),
        ic_slot=round(float(np.nanmean(ics)), 4),
        projected_mean_pct_per_month=round(T * float(df["bp"].mean()) / 100.0, 2),
        by_year=per_year)


def block_axes(p: Panel, ret8: np.ndarray, ret24: np.ndarray, stride: int = 8) -> list:
    """4) сводка по всем сохранённым скорам: IC / edge / sign-hit / распад по годам."""
    rows = []
    for f in sorted(SCORES.glob("*.S.npz")):
        G = np.load(f)["G"]
        for tname, tgt in (("h8", ret8), ("h24", ret24)):
            recs, ics = [], []
            for s in range(0, p.n_slots, stride):
                r = p.rows(s)
                if len(r) == 0:
                    continue
                g, y = G[s, p.col[r]], tgt[r]
                fin = np.isfinite(g) & np.isfinite(y)
                if fin.sum() < 2 * K_TOP:
                    continue
                gf, yf = g[fin], y[fin]
                d = gf - gf.mean()
                sel = np.argsort(-np.abs(d))[:K_TOP]
                side = np.sign(d[sel])
                pnl = side * yf[sel]
                recs.append((p.slot_day[s], float(pnl.mean()) * 1e4,
                             float((np.sign(yf[sel]) == side).mean())))
                ics.append(_rank_ic(gf, yf))
            df = pd.DataFrame(recs, columns=["day", "bp", "hit"])
            df["year"] = pd.to_datetime(df["day"]).dt.year
            per = df.groupby("year")["bp"].mean()
            rows.append(dict(
                score=f.name.replace(".S.npz", ""), horizon=tname,
                ic=round(float(np.nanmean(ics)), 4),
                bp_per_trade=round(float(df["bp"].mean()), 1),
                sign_hit_pct=round(100.0 * float(df["hit"].mean()), 1),
                first3_years_bp=round(float(per.reindex([2019, 2020, 2021]).mean()), 1),
                last2_years_bp=round(float(per.reindex([2024, 2025]).mean()), 1)))
    return rows


def block_arithmetic(sigma8_bp: float, sigma24_bp: float) -> dict:
    """Обратная арифметика: mean = T·(r_w − c); E[r|отбор] = IC·E[z|отбор]·sigma."""
    budget = 1.0  # %/мес приёмочный cost drag (ADR-0067)
    T_max = budget * 100.0 / COST_BP
    tbl = []
    for T in (2.25, 4.0, 6.0, round(T_max, 2)):
        need = 300.0 / T
        tbl.append(dict(T=T, need_net_bp=round(need, 1),
                        need_gross_bp=round(need + COST_BP, 1),
                        cost_drag_pct_per_month=round(T * COST_BP / 100.0, 2)))
    ic = []
    for lab, ez, sig in (("top-10% 8ч", 1.755, sigma8_bp),
                         ("top-10% 24ч", 1.755, sigma24_bp),
                         ("rank-1 24ч", 2.15, sigma24_bp)):
        ic.append(dict(selection=lab, sigma_bp=round(sig, 1),
                       ic_for_58bp=round(58.0 / (ez * sig), 3),
                       ic_for_133bp=round(133.0 / (ez * sig), 3)))
    return dict(cost_bp=COST_BP, cost_budget_pct_per_month=budget, T_max=T_max,
                by_T=tbl, ic_requirements=ic)


def block_judge(n_perm: int = 20) -> dict:
    """5) прямой прогон судьи v5 (тяжёлый провайдер, ~2 мин):
    (а) матрица H×gate×guards; (б) нуль-распределение placebo (перестановка внутри слота).

    Показывает: реальный эффект «простоя» (канон 0.782 → лучший вариант 1.267 %/мес, ×1.6),
    что рост участия СНИЖАЕТ эдж (T 2.25→9.09, r_w 48.9→15.2), и что наблюдение значимо
    выше нуля (z ≈ 5.5 по mean): эдж модели настоящий, но малый.
    """
    import importlib.util

    from nn_robot.signal.surge_judge_v5 import judge_hh_v5

    spec = importlib.util.spec_from_file_location(
        "g5_judge_20261230", str(ROOT / "scripts/diag/g5_judge_20261230.py"))
    gj = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = gj
    spec.loader.exec_module(gj)

    pr = gj.provider()
    g3, b = pr["g3"], pr["b"]
    panel, sh_adj = pr["panel_adj"], pr["sh_adj"]
    secids, shortable, eslots = pr["secids"], pr["shortable"], pr["eslots"]
    G = gj.load_score_matrix(SCORES / f"{BEST}.S.npz", (panel.n, panel.m))
    thr = b.gate_threshold(pr["sh"], G, 0.85)

    def book(Gm, H, gate, guards):
        kw = dict(signed=True, k=4, liq=True, guards=guards, sl=b.s0.SL_ATR,
                  tp_mult=4.0, H=H, wall_cap=2 * H, atr=sh_adj["atr"], k_sl=2.0,
                  sl_floor=b.s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05,
                  allow=sh_adj["M_BOTH"], sizing_dec=0.65, floor_mtd=-0.02,
                  cluster=sh_adj["cluster_of"], risk_cap_nav=True, cash_break=True,
                  warmup_days=int(sh_adj["warmup"]))
        Gu = gj.deploy_score(Gm, thr if gate else 0.0, eslots, secids, shortable)
        res = judge_hh_v5(panel, np.array(Gu, dtype=np.float64, copy=True),
                          entry_map=sh_adj["ep"], **kw)
        st = g3._book_stats(res, sh_adj)
        pc = np.asarray(res.pos_counts)
        return dict(mean=st["mean_pct"], r_w=st["r_w_bp"], T=st["turnover_T_Nav_per_month"],
                    n=int(st["n"]), c=st["c_bp"], occ=round(float(pc.mean()), 2),
                    flat_share=round(float((pc == 0).mean()), 3),
                    attempts=int(res.n_attempts), defensive_hours=int(res.defensive_hours))

    matrix = []
    for H in (8, 24):
        for gate in (True, False):
            for guards in (True, False):
                r = book(G, H, gate, guards)
                matrix.append(dict(H=H, gate=bool(gate), guards=bool(guards), **r))
    obs = [m for m in matrix if m["H"] == 24 and m["gate"] and m["guards"]][0]

    rng = np.random.default_rng(20261230)
    null = []
    for _ in range(int(n_perm)):
        Gp = np.full_like(G, np.nan)
        for s in range(G.shape[0]):
            fin = np.flatnonzero(np.isfinite(G[s]))
            if len(fin):
                Gp[s, fin] = rng.permutation(G[s, fin])
        null.append(book(Gp, 24, True, True))

    null_stats = {}
    for key in ("mean", "r_w", "T"):
        v = np.array([x[key] for x in null], dtype=float)
        sd = float(v.std(ddof=1))
        null_stats[key] = dict(mean=round(float(v.mean()), 3), sd=round(sd, 3),
                               min=round(float(v.min()), 3), max=round(float(v.max()), 3),
                               obs=obs[key],
                               z=round((obs[key] - float(v.mean())) / sd, 2) if sd > 0 else None)
    return dict(thr_q85=round(float(thr), 6), matrix=matrix, n_perm=int(n_perm),
                placebo=dict(stats=null_stats,
                             means=[round(x["mean"], 3) for x in null]),
                canon=obs)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-judge", action="store_true",
                    help="пропустить блок прямого прогона судьи (~2 мин)")
    ap.add_argument("--n-perm", type=int, default=20, help="число placebo-перестановок")
    a = ap.parse_args()

    p = Panel()
    ret8, ret24 = p.target("ret_net_h8"), p.target("ret_net_h24")
    G = np.load(SCORES / f"{BEST}.S.npz")["G"]
    sigma = {}
    for nm, t in (("h8", ret8), ("h24", ret24)):
        vals = [np.nanstd(t[p.rows(s)]) * 1e4 for s in range(0, p.n_slots, 7)]
        sigma[nm] = float(np.nanmedian([v for v in vals if np.isfinite(v)]))
    out = {
        "kind": "probe g5 harness (read-only): q-гейт vs MIN_NAMES_PER_SLOT, "
                "теневая книга, сводка осей, арифметика цели",
        "dataset": "g5-20261230", "best_score": BEST,
        "sigma_cs_bp": {"h8": round(sigma["h8"], 1), "h24": round(sigma["h24"], 1)},
        "gate": block_gate(p, G),
        "shadow": [block_shadow(p, G, ret8, s) for s in (8, 24, 32, 40)],
        "axes": block_axes(p, ret8, ret24),
        "arithmetic": block_arithmetic(sigma["h8"], sigma["h24"]),
    }
    if not a.no_judge:
        out["judge"] = block_judge(a.n_perm)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT.with_suffix(".md").write_text("\n".join(_render(out)) + "\n",
                                         encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("sigma_cs_bp",)}, ensure_ascii=False))
    g = out["gate"]
    print(f"порог судьи: слоты с >={g['min_names_slot']} кандидатами — "
          f"{100 * g['share_slots_ge10']:.1f} % (медиана кандидатов "
          f"{g['median_candidates_per_slot']})")
    for s in out["shadow"]:
        print(f"  stride {s['stride']:>2}: T {s['T_per_month']:5.2f} · "
              f"{s['bp_per_trade']:6.1f} бп/сделку (t {s['t_stat']}) · "
              f"hit {s['sign_hit_pct']} % · "
              f"проекция {s['projected_mean_pct_per_month']} %/мес")
    print(pd.DataFrame(out["axes"]).to_string(index=False))
    j = out.get("judge")
    if j:
        print("\nсудья v5: матрица H × gate × guards (k=4, dec 0.65, floor -2%)")
        for m in j["matrix"]:
            print(f"  H={m['H']:>2} gate={int(m['gate'])} guards={int(m['guards'])}: "
                  f"mean {m['mean']:>7} | r_w {m['r_w']:>7} | T {m['T']:>6} | "
                  f"n {m['n']:>5} | occ {m['occ']} | flat {m['flat_share']}")
        st = j["placebo"]["stats"]
        for k in ("mean", "r_w", "T"):
            s = st[k]
            print(f"  placebo {k}: {s['mean']} ± {s['sd']} "
                  f"[{s['min']}, {s['max']}] · наблюдение {s['obs']} · z {s['z']}")
    print(f"report: {REPORT.relative_to(ROOT)}.*")
    return 0


def _render(o: dict) -> list:
    g = o["gate"]
    L = ["# Зонд: почему книга G5 почти не торгует (read-only, CPU)", "",
         f"- датасет `{o['dataset']}` · лучший скор `{o['best_score']}` · "
         f"sigma поперёк имён: 8ч {o['sigma_cs_bp']['h8']} бп, "
         f"24ч {o['sigma_cs_bp']['h24']} бп",
         "", "## 1. q-гейт `|G| >= thr` по годам (абсолютный порог, train-q85)",
         "", "| год | ячеек | конечных | доля ≥ thr | std G | p90 abs(G) |",
         "|---|---:|---:|---:|---:|---:|"]
    for y, v in g["cells_by_year"].items():
        L.append(f"| {y} | {v['n_cells']} | {v['n_finite']} | {v['share_ge_thr']} | "
                 f"{v['std_g']} | {v['p90_abs']} |")
    L += ["", "## 2. Кандидаты после гейта vs порог судьи "
          f"MIN_NAMES_PER_SLOT = {g['min_names_slot']}", "",
          "| год | слотов | медиана кандидатов | доля ≥4 | доля ≥10 | доля ≥20 |",
          "|---|---:|---:|---:|---:|---:|"]
    for y, v in g["candidates_by_year"].items():
        L.append(f"| {y} | {int(v['slots'])} | {v['med_cand']} | {v['share_ge4']} | "
                 f"{v['share_ge10']} | {v['share_ge20']} |")
    L += ["", f"- слоты с ≥10 кандидатами: **{100 * g['share_slots_ge10']:.1f} %**; "
          f"с ≥4: {100 * g['share_slots_ge4']:.1f} %; медиана кандидатов в слоте "
          f"**{g['median_candidates_per_slot']}**, p75 {g['p75_candidates']}, "
          f"p95 {g['p95_candidates']}.",
          "- Судья v4/v5 (`src/nn_robot/signal/surge_judge_v4.py:371`) пропускает слот "
          "целиком при `len(idx) < MIN_NAMES_PER_SLOT`; `idx` — уже после q-гейта "
          "(NaN-маска). Итог: книга торгует только в «широких по скору» годах.",
          "", "## 3. «Теневая книга» (без судьи): top-4 по `|G − mean|` каждые stride слотов",
          "", "| stride | окон | T/мес | cost %/мес | бп/сделку | se | t | sign-hit | "
          "abs(ret) отобр. | IC слота | проекция %/мес |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in o["shadow"]:
        L.append(f"| {s['stride']} | {s['windows']} | {s['T_per_month']} | "
                 f"{s['cost_drag_pct_per_month']} | {s['bp_per_trade']} | {s['se_bp']} | "
                 f"{s['t_stat']} | {s['sign_hit_pct']} % | {s['selected_absret_bp']} бп | "
                 f"{s['ic_slot']} | {s['projected_mean_pct_per_month']} |")
    s8 = o["shadow"][0]
    L += ["", "по годам (stride 8, бп/сделку): " + ", ".join(
        f"{y}:{v['bp']:.1f}(n{v['n']})" for y, v in s8["by_year"].items()), "",
          "## 4. Сводка по сохранённым осям (stride 8)", "",
          "| скор | горизонт | IC | бп/сделку | sign-hit % | 2019-21 бп | 2024-25 бп |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for r in o["axes"]:
        L.append(f"| {r['score']} | {r['horizon']} | {r['ic']} | {r['bp_per_trade']} | "
                 f"{r['sign_hit_pct']} | {r['first3_years_bp']} | {r['last2_years_bp']} |")
    a = o["arithmetic"]
    L += ["", "## 5. Арифметика цели (`mean = T·(r_w − c)`)", "",
          "| T /мес | нужно net бп/сделку | нужно gross бп | cost drag %/мес |",
          "|---:|---:|---:|---:|"]
    for t in a["by_T"]:
        L.append(f"| {t['T']} | {t['need_net_bp']} | {t['need_gross_bp']} | "
                 f"{t['cost_drag_pct_per_month']} |")
    L += ["", f"Потолок T по бюджету издержек {a['cost_budget_pct_per_month']} %/мес: "
          f"**T <= {a['T_max']:.2f}**.", "",
          "| отбор | sigma бп | IC для 58 бп | IC для 133 бп |", "|---|---:|---:|---:|"]
    for r in a["ic_requirements"]:
        L.append(f"| {r['selection']} | {r['sigma_bp']} | {r['ic_for_58bp']} | "
                 f"{r['ic_for_133bp']} |")
    j = o.get("judge")
    if j:
        L += ["", "## 6. Прямой прогон судьи v5 (k=4, dec 0.65, floor −2 %): H × gate × guards", "",
              "| H | gate | guards | mean %/мес | r_w бп | T | n | занятость | доля 0-слотов | attempts | def.h |",
              "|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m in j["matrix"]:
            L.append(f"| {m['H']} | {int(m['gate'])} | {int(m['guards'])} | {m['mean']} | "
                     f"{m['r_w']} | {m['T']} | {m['n']} | {m['occ']} | {m['flat_share']} | "
                     f"{m['attempts']} | {m['defensive_hours']} |")
        st = j["placebo"]["stats"]
        L += ["", f"### Placebo ({j['n_perm']} перестановок скора внутри слота, канон-политика)", "",
              "| метрика | нуль: среднее ± sd | [min, max] | наблюдение | z |", "|---|---:|---:|---:|---:|"]
        for k in ("mean", "r_w", "T"):
            s = st[k]
            L.append(f"| {k} | {s['mean']} ± {s['sd']} | [{s['min']}, {s['max']}] | "
                     f"{s['obs']} | {s['z']} |")
        L += ["", "- Читать так: канон-книга (0.782 %/мес) **значимо выше нуля** (z ≈ 5.5) — эдж модели",
              "  настоящий, но малый; при этом рост участия его **снижает** (H=24/gate=0/guards=0:",
              "  T 9.09, r_w 15.2 → mean 0.06 %/мес), а отключение guards даёт максимум матрицы",
              "  (H=24/gate=1/guards=0: 1.267 %/мес, ×1.6 к канону) — т. е. дефект харнесса стоит",
              "  множитель ~1.6, а не ×4."]
    L += ["", "Воспроизведение:", "```",
          r".\scripts\run.ps1 scripts\diag\probe_g5_harness_20261230.py", "```"]
    return L


if __name__ == "__main__":
    raise SystemExit(main())
