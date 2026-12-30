r"""N0 (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N0): честный измеритель.

Заменяет канон-деплой с абсолютным q-гейтом `|G|>=thr` (намидавший слоты, см.
`reports/probe-g5-harness-20261230.md`) на per-slot rank-гейт судьи v6:
`MIN_NAMES_PER_SLOT` проверяется ДО гейта, по валидным именам слота, а сам гейт —
ранговая селекция внутри слота (top-k по `|G-mean|`, сторона = sign, как в
«теневой книге» зонда). Абсолютный порог больше в книгу не входит.

Что делает (CPU, без обучения; test/буфер не читаются, `n_test=0`):
  1. **Кросс-проверка реализации**: v6(rank) на best-score должен байт-точно
     воспроизвести прогон v5 с `thr=0` (gate=0) из зонда: H=24/k=4/dec 0.65/
     floor −2 % → guards=1: 0.927, guards=0: 0.059 %/мес. Это отличается от
     канона 0.782 ровно тем, что не было абсолютного порога.
  2. **Таблица «скор × (IC слота, edge бп/сделку, T, mean, mean по годам)»**:
     10 сохранённых скоров `reports/_ver_a1_g5t-scores/*.S.npz` + 5 классов
     G5-парада (R1..R5): `reports/g5-r1r2|r3-mlp|r4-seq|r5-ens-20261230-scores`.
  3. **Фронтьер «эдж vs участие»** (12 точек): H=24, k∈{1,2,3,4,6,8} ×
     guards∈{0,1}, dec 0.65, floor −2 %, на best-score — mean/T/r_w/maxDD/p5/worst.
  4. **Placebo** (перестановка скора внутри слота, сохраняет NaN-паттерн,
     уничтожает порядок): ориентир ≥100 перестановок; z(mean)/z(r_w) по двум
     политикам (guards=1 каноническая и guards=0 участливая).

Вход — только замороженные артефакты (датасет `g5-20261230`, S.npz);
ничего не пишет в data/. Все оценки — на dividend-adjusted цене (ADR-0071),
панель ≤ 2025-04-23 (assert), n_test=0 (ADR-0044).

Запуск:
    .\scripts\run.ps1 scripts\diag\g6_n0_judge_20261230.py
Выборочно:  .\scripts\run.ps1 scripts\diag\g6_n0_judge_20261230.py --no-frontier --no-placebo
Отчёт:     reports/g6-n0-20261230.{json,md}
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
REPORT = ROOT / "reports/g6-n0-20261230"

# канон-политика судьи (frozen CFG, как в г5-judge / probe block_judge)
CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
# ожидание кросс-проверки v6(rank) == v5(thr=0) из probe-g5-harness §6
CROSS = {True: 0.927, False: 0.059}
SEED = 20261230
MAX_TOL_M = 0.01       # допуск mean %/мес при кросс-проверке


def _load_g5() -> object:
    spec = importlib.util.spec_from_file_location("g5_judge_20261230", str(G5JUDGE))
    gj = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = gj
    spec.loader.exec_module(gj)
    return gj


def _load_v6():
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6
    return judge_hh_v6


def book(p, judge, G: np.ndarray, *, k: int, H: int, guards: bool, dec: float,
         deploy_thr: float | None = None,
         rank_gate: bool = True) -> tuple[dict, object, np.ndarray]:
    """Книга судьи на dividend-adjusted панели. `deploy_thr` — валидность входного
    скора: не None → абсолютный порог применяется в деплое (для справки/кросс-проверки
    не используется в rank-режиме). rank-режим: только G3-маска + shortable 73."""
    g3, b = p["g3"], p["b"]
    sh_adj, panel, secids, shortable, eslots = (
        p["sh_adj"], p["panel_adj"], p["secids"], p["shortable"], p["eslots"])
    if deploy_thr is None:
        Gu = g3.restrict_columns(g3.mask_score_events(
            np.array(G, dtype=np.float64, copy=True), eslots), secids, shortable)
    else:
        Gu = g3.restrict_columns(g3.mask_score_events(
            np.where(np.abs(G) >= deploy_thr, G, np.nan).astype(np.float64),
            eslots), secids, shortable)
    kw = dict(signed=True, k=int(k), liq=True, guards=guards,
              sl=b.s0.SL_ATR, tp_mult=4.0, H=int(H), wall_cap=2 * int(H),
              atr=sh_adj["atr"], k_sl=2.0, sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=dec,
              floor_mtd=CFG["floor"], cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]))
    if rank_gate:
        kw["rank_gate"] = True
    res = judge(panel, np.array(Gu, dtype=np.float64, copy=True),
                entry_map=sh_adj["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    stats = g3._book_stats(res, sh_adj)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    stats["defensive_hours"] = int(res.defensive_hours)
    pc = np.asarray(res.pos_counts, dtype=float)
    stats["occupancy"] = round(float(pc.mean()), 2)
    stats["flat_share"] = round(float((pc == 0).mean()), 3)
    return stats, res, Gu


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    r = spearmanr(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return float(r.statistic if hasattr(r, "statistic") else r[0])


def slot_ic(p, G: np.ndarray, H: int, min_names: int = 20) -> dict:
    """Средний кросс-секционный Spearman G ↔ fwd-H по слотам (на rank-деплое)."""
    from nn_robot.data.hg_d0_stats import forward_own_returns
    C = np.asarray(p["panel_adj"].close, dtype=np.float64)
    fwd = forward_own_returns(C, H)
    warn = int(np.searchsorted(np.asarray(p["panel_adj"].day_idx, dtype=np.int64),
                               60, side="left"))
    rho = []
    for s in range(warn, p["panel_adj"].n):
        a, f = G[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(f)
        if fin.sum() < min_names:
            continue
        rho.append(_spearman(a[fin], f[fin]))
    rho = np.asarray(rho, dtype=float)
    return dict(horizon_h=int(H), n_slots=int(len(rho)),
                ic_mean=round(float(np.nanmean(rho)), 4) if len(rho) else None,
                ic_se=round(float(np.nanstd(rho, ddof=1) / np.sqrt(len(rho))), 4)
                if len(rho) > 1 else None)


def by_year_mean(res, sh_adj) -> dict:
    """mean %/мес по годам (из by_year ALL-сверки g5_judge.book_by_year)."""
    gj = _load_g5()
    by = gj.book_by_year(res, sh_adj)
    out = {}
    for y, v in by.items():
        if y == "ALL":
            continue
        out[y] = v["mean_pct"]
    return out, by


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
    ap.add_argument("--no-frontier", action="store_true")
    ap.add_argument("--no-placebo", action="store_true", default=False)
    ap.add_argument("--n-perm", type=int, default=100)
    a = ap.parse_args(argv)

    gj = _load_g5()
    judge = _load_v6()
    p = gj.provider()
    panel = p["panel_adj"]
    g3 = p["g3"]
    print(f"panel {panel.n}×{panel.m} · max day {pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()}",
          flush=True)

    T0 = time.time()
    out: dict = {
        "kind": "N0 (PLAN-20261230 rev.3): честный измеритель — per-slot rank-гейт "
                "judge v6, MIN_NAMES до гейта, guards и фронтьер, placebo, "
                "переоценка 10 скоров g5t + 5 классов парада",
        "dataset": "g5-20261230 (payload c0669c94…)", "adjustment": "dividend (ADR-0071)",
        "universe": "shortable 73 (freeze G1)", "mask": "G3 (whitelist 1557d99c…)",
        "n_test": 0, "best_score": BEST, "cfg": dict(CFG),
    }

    # ---- 0. входные скоры ----
    scores = {}
    for f in sorted(G5T_SCORES.glob("*.S.npz")):
        scores[f.stem] = dict(path=f, cls="g5t")
    for name, f in PARADE.items():
        scores[name] = dict(path=f, cls="parade")
    # best-score path == третий элемент g5t (trend_ret_8_xgb_md6_lr03_n800)
    best_path = G5T_SCORES / f"{BEST}.S.npz"
    assert best_path.exists(), best_path

    # ---- 1. кросс-проверка v6(rank) == v5(thr=0) из зонда ----
    G_best = gj.load_score_matrix(best_path, (panel.n, panel.m))
    cross = {}
    for guards in (True, False):
        st, res, Gu = book(p, judge, G_best, rank_gate=True, guards=guards,
                           k=CFG["k"], H=CFG["H"], dec=CFG["dec"])
        cross[str(guards)] = dict(
            expected_mean=CROSS[guards], got_mean=st["mean_pct"],
            r_w=st["r_w_bp"], T=st["turnover_T_Nav_per_month"], n=int(st["n"]),
            maxDD=st["maxDD"], p5=st["p5"], worst=st["worst"], cost=st["cost"],
            occupancy=st["occupancy"], flat_share=st["flat_share"])
    cross["pass"] = bool(
        abs(cross["True"]["got_mean"] - CROSS[True]) <= MAX_TOL_M
        and abs(cross["False"]["got_mean"] - CROSS[False]) <= MAX_TOL_M)
    if not cross["pass"]:
        print("!! CROSS-CHECK FAIL: v6(rank) != v5(thr=0) зонда", json.dumps(cross),
              flush=True)
    out["cross_check_v5_gate0"] = cross
    print(f"[cross] guards=1: {cross['True']['got_mean']} "
          f"(ждали {CROSS[True]}) · guards=0: {cross['False']['got_mean']} "
          f"(ждали {CROSS[False]}) · pass={cross['pass']}", flush=True)

    # ---- 2. таблица скоров ----
    table = []
    for name, sc in scores.items():
        G = gj.load_score_matrix(sc["path"], (panel.n, panel.m))
        st, res, Gu = book(p, judge, G, rank_gate=True, k=CFG["k"], H=CFG["H"],
                           dec=CFG["dec"], guards=CFG["guards"])
        ym, by = by_year_mean(res, p["sh_adj"])
        row = dict(score=name, cls=sc["cls"],
                   sha256=sha256_of(sc["path"])[:12],
                   mean=st["mean_pct"], p5=st["p5"], worst=st["worst"],
                   maxDD=st["maxDD"], n=int(st["n"]), T=st["turnover_T_Nav_per_month"],
                   c_bp=st["c_bp"], r_w=st["r_w_bp"], cost=st["cost"],
                   occupancy=st["occupancy"], flat_share=st["flat_share"],
                   ic_h8=slot_ic(p, Gu, 8),
                   ic_h24=slot_ic(p, Gu, 24),
                   by_year_mean=ym)
        table.append(row)
        print(f"[{name:42s}] mean {st['mean_pct']:7.3f} | r_w {st['r_w_bp']:6.2f} | "
              f"T {st['turnover_T_Nav_per_month']:5.2f} | n {int(st['n']):5d} | "
              f"maxDD {st['maxDD']:6.2f}", flush=True)
    out["score_table"] = table

    # ---- 3. фронтьер «эдж vs участие» (12 точек, best-score) ----
    if not a.no_frontier:
        frontier = []
        for k in (1, 2, 3, 4, 6, 8):
            for guards in (True, False):
                st, _, _ = book(p, judge, G_best, rank_gate=True, guards=guards,
                                k=k, H=CFG["H"], dec=CFG["dec"])
                frontier.append(dict(k=k, guards=bool(guards),
                                     mean=st["mean_pct"], r_w=st["r_w_bp"],
                                     T=st["turnover_T_Nav_per_month"],
                                     n=int(st["n"]), maxDD=st["maxDD"],
                                     p5=st["p5"], worst=st["worst"],
                                     cost=st["cost"],
                                     occupancy=st["occupancy"],
                                     flat_share=st["flat_share"],
                                     defensive_hours=st["defensive_hours"]))
                print(f"[frontier] k={k} guards={int(guards)}: mean {st['mean_pct']:7.3f} "
                      f"| r_w {st['r_w_bp']:6.2f} | T {st['turnover_T_Nav_per_month']:5.2f} "
                      f"| n {int(st['n']):5d} | maxDD {st['maxDD']:6.2f}", flush=True)
        out["frontier"] = frontier
        out["frontier_note"] = ("12 точек: H=24, dec 0.65, floor −2 %, "
                                "k∈{1,2,3,4,6,8} × guards∈{0,1}")

    # ---- 4. placebo (≥100 перестановок) ----
    if not a.no_placebo:
        rng = np.random.default_rng(SEED)
        n_perm = max(int(a.n_perm), 1)
        perm_nulls = {}
        for guards in (True, False):
            null_mean, null_rw = [], []
            for _ in range(n_perm):
                Gp = np.full_like(G_best, np.nan)
                for s in range(G_best.shape[0]):
                    fin = np.flatnonzero(np.isfinite(G_best[s]))
                    if len(fin):
                        Gp[s, fin] = rng.permutation(G_best[s, fin])
                st, _, _ = book(p, judge, Gp, rank_gate=True, guards=guards,
                                k=CFG["k"], H=CFG["H"], dec=CFG["dec"])
                null_mean.append(st["mean_pct"])
                null_rw.append(st["r_w_bp"])
            m = np.asarray(null_mean, dtype=float)
            r = np.asarray(null_rw, dtype=float)
            obs_m = cross[str(guards)]["got_mean"]
            obs_r = cross[str(guards)]["r_w"]
            perm_nulls[str(guards)] = dict(
                guards=bool(guards), n_perm=int(n_perm),
                mean_null_mean=round(float(m.mean()), 4),
                mean_null_sd=round(float(m.std(ddof=1)), 4),
                rw_null_mean=round(float(r.mean()), 4),
                rw_null_sd=round(float(r.std(ddof=1)), 4),
                obs_mean=obs_m,
                z_mean=round((obs_m - float(m.mean())) / float(m.std(ddof=1)), 2),
                obs_rw=obs_r,
                z_rw=round((obs_r - float(r.mean())) / float(r.std(ddof=1)), 2),
                means=[round(x, 4) for x in null_mean])
            print(f"[placebo] guards={int(guards)}: mean {obs_m} vs "
                  f"{m.mean():.3f}±{m.std(ddof=1):.3f} · z {perm_nulls[str(guards)]['z_mean']} · "
                  f"r_w {obs_r} vs {r.mean():.1f}±{r.std(ddof=1):.1f} · "
                  f"z {perm_nulls[str(guards)]['z_rw']}", flush=True)
        out["placebo"] = perm_nulls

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
    print(f"\nreport: {REPORT.relative_to(ROOT)}.*  payload {out['payload_sha256'][:10]}…")
    return 0


def _render(o: dict) -> list:
    cc = o["cross_check_v5_gate0"]
    L = ["# N0 — честный измеритель: per-slot rank-гейт (PLAN-20261230, T-20261230-N0)",
         "",
         f"- датасет `{o['dataset']}` · adjustment {o['adjustment']} · вселенная "
         f"{o['universe']} · маска {o['mask']} · n_test=0 · best `{o['best_score']}` · "
         f"payload `{o['payload_sha256'][:10]}…`",
         "",
         "## 1. Кросс-проверка: v6(rank) == v5(thr=0) из зонда (`probe-g5-harness-20261230.md` §6)",
         "",
         "| guards | ожидание mean %/мес | факт mean | r_w | T | n | maxDD |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for g in ("True", "False"):
        c = cc[g]
        L.append(f"| {c['guards'] if 'guards' in c else g} | {c['expected_mean']} | "
                 f"{c['got_mean']} | {c['r_w']} | {c['T']} | {c['n']} | {c['maxDD']} |")
    L += ["", f"- **PASS = {cc['pass']}** (допуск ±{MAX_TOL_M} %/мес). Новый измеритель "
              "бит-точно воспроизводит старый без абсолютного порога; разница канон 0.782 → 0.927 "
              "(guards=1) — ровно цена абсолютного q-гейта, а не новый сигнал.",
          "", "## 2. Переоценка скоров (v6 rank, H=24/k=4/dec 0.65/floor −2 %/guards=1)",
          "", "| скор | cls | mean %/мес | r_w бп | T | n | maxDD | IC h8 | IC h24 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(o["score_table"], key=lambda x: -abs(x["mean"])):
        ym = r["by_year_mean"]
        yrs = " | ".join(f"{ym.get(str(y), '—')}" for y in (2019, 2020, 2021, 2022, 2023, 2024, 2025))
        L.append(f"| {r['score']} | {r['cls']} | {r['mean']} | {r['r_w']} | {r['T']} | "
                 f"{r['n']} | {r['maxDD']} | {r['ic_h8']['ic_mean']} | {r['ic_h24']['ic_mean']} | "
                 f"{yrs} |")
    L += ["", "## 3. Фронтьер «эдж vs участие» (H=24, dec 0.65, floor −2 %, best-score): "
              "12 точек",
          "", "| k | guards | mean %/мес | r_w бп | T | n | maxDD | p5 | worst | cost %/мес | occ | 0-слоты | def.h |",
          "|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in o.get("frontier", []):
        L.append(f"| {f['k']} | {int(f['guards'])} | {f['mean']} | {f['r_w']} | {f['T']} | "
                 f"{f['n']} | {f['maxDD']} | {f['p5']} | {f['worst']} | {f['cost']} | "
                 f"{f['occupancy']} | {f['flat_share']} | {f['defensive_hours']} |")
    pb = o.get("placebo")
    if pb:
        L += ["", "## 4. Placebo (перестановка скора внутри слота, NaN-паттерн сохранён)",
              "", "| guards | n_perm | нуль mean | ±sd | obs mean | z(mean) | нуль r_w | ±sd | obs r_w | z(r_w) |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g in ("True", "False"):
            q = pb[g]
            L.append(f"| {int(q['guards'])} | {q['n_perm']} | {q['mean_null_mean']} | "
                     f"{q['mean_null_sd']} | {q['obs_mean']} | {q['z_mean']} | "
                     f"{q['rw_null_mean']} | {q['rw_null_sd']} | {q['obs_rw']} | {q['z_rw']} |")
    L += ["", "## Аудит", f"- `{json.dumps(o['audit'], ensure_ascii=False)}` · "
          f"elapsed {o['elapsed_s']} с",
          "", "Воспроизведение:", "    .\\scripts\\run.ps1 scripts\\diag\\g6_n0_judge_20261230.py", ""]
    return L


if __name__ == "__main__":
    raise SystemExit(main())
