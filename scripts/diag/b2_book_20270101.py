r"""B2 (PLAN-20270101 «FULL-STACK») — ΔEV-книга судьи v6 для G1 на панели B1.

Подшаг B2 после IC-прироста G1 (пре-рег T-20270101-B2, ворота 3 — справочный гейт):
книга канон-судьи v6 (k=4/H=24/dec .65/floor −2%/guards/rank_gate, frozen HP канона)
для baseline (канон-51) и G1 (канон-51+g6-36+спред-3) на ОДНОЙ B1-панели
(247 имён, ≤ 2025-12-02, dividend-adjusted, маска G3). ΔEV = разность
mean %/мес, r_w бп, n между руками.

Входы (кэши уже на диске, GPU НЕ нужен — книга детерминированная CPU):
  .tmp/b2-20270101/g_baseline.npz, g_G1.npz   (G-матрицы cs_center из b2_feature_groups)
  .tmp/b2-20270101/sh_adj.npz + sh_adj.json   (ep_adj/atr/M_BOTH/cluster_of/warmup, b2_build_shadj)
  .tmp/b1_lake_hourly_20270101.parquet         (B1-кэш баров → build_panel_and_adjusted)
  data/reference/tradable_universe/RUN-20261228-g1/universe.json (shortable 73)

Критичный фикс (пойман субагентом-реконструктором): судья v6 жёстко считает
``n_test_in_aggregates`` по импортированному ``VAL_END=2025-04-23``
(surge_judge_v6:62, 540-545) ⇒ на B1-панели (≤2025-12-02) assert упал бы.
Перед вызовом судьи патчим глобал ``surge_judge_v6.VAL_END = pd.Timestamp(VAL_END_B1)``
(имя в машине судьи разрешается в глобал модуля); test реально не читался
(панель ≤ 2025-12-02 от B1/CACHE, n_test_read=0 assert).

Геометрия/издержки книги — канон N5 (единый судья v6): signed, liq, guards,
sl=0.02·ATR, k_sl=2.0, sl_floor=0.02, tp_mult=4.0 (tp_rule="4sl"), H=24,
wall_cap=48, risk_sum_cap=0.05, allow=M_BOTH, risk_cap_nav=True, cash_break=True,
warmup=60, rank_gate=True, cost_bp=7.25/сторона (14.5 бп RT, flat канона — PIT
cost_mat/adv для B1 не собраны, ADR-0089 затронул канон-окно).

Запуск:
    .\scripts\run.ps1 scripts\diag\b2_book_20270101.py
Отчёт: reports/b2-feature-groups-20270101.{json,md} (дополняется блоком "book").
"""
from __future__ import annotations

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

import b1_lake_panel_20270101 as b1                  # noqa: E402  (B1_CACHE, VAL_END_B1, build_panel_and_adjusted)
import surge_g3_canon_20261229 as g3                 # noqa: E402  (_book_stats, restrict_columns, mask_score_events)
from nn_robot.signal.surge_judge_v6 import judge_hh_v6  # noqa: E402

CACHE = ROOT / ".tmp" / "b2-20270101"
REPORT_STEM = ROOT / "reports" / "b2-feature-groups-20270101"
UNIVERSE_JSON = ROOT / "data/reference/tradable_universe/RUN-20261228-g1/universe.json"

CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
COST_BP_SIDE = 7.25                     # 14.5 бп RT (канон судьи; flat, как N5-книга)
VAL_END_B1 = pd.Timestamp(b1.VAL_END_B1)   # 2025-12-02


def _read_ep(arr: np.ndarray) -> dict:
    """Структурированный массив [secid,day,hour,entry] -> dict (как build_entry_map)."""
    out: dict[tuple, float] = {}
    for row in arr:
        # day сохранён строкой ISO; pd.Timestamp(np.str_) несовместим в этой pandas
        day = pd.Timestamp(str(row["day"]))
        out[(str(row["secid"]), day, int(row["hour"]))] = float(row["entry"])
    return out


def _read_cluster(arr: np.ndarray) -> dict:
    return {str(r["secid"]): str(r["cluster"]) for r in arr}


def build_p_ctx() -> dict:
    """Контекст книги: panel_adj + sh_adj (из кэшей) + eslots/shortable."""
    # B1-панель (adjusted, G3-маска) — та же, что в b2_feature_groups.
    h = pd.read_parquet(b1.B1_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    assert h["day"].max() <= VAL_END_B1, "B1 cache test leak"
    bd = b1.build_panel_and_adjusted(h)
    panel = bd["panel_adj"]                      # (23174, 247)
    secids = [str(s) for s in bd["secids"]]
    n, m = int(panel.n), int(panel.m)
    assert h["day"].max() <= VAL_END_B1 and pd.Timestamp(max(panel.slot_day)) <= VAL_END_B1

    # sh_adj из .tmp (построен b2_build_shadj; n_test=0 утверждён там).
    z = np.load(CACHE / "sh_adj.npz")
    ep = _read_ep(z["ep_adj"])
    atr = np.asarray(z["atr"], dtype=np.float64)
    M_BOTH = np.asarray(z["M_BOTH"], dtype=bool)
    cluster_of = _read_cluster(z["cluster_of"])
    warmup = int(np.asarray(z["warmup"]).item())
    assert set(str(s) for s, _, _ in ep) <= set(secids), "ep вне панели"
    assert atr.shape == (n, m) and M_BOTH.shape == (n,), \
        f"atr/M_BOTH shape mismatch: {atr.shape} {(n, m)} / {M_BOTH.shape} {(n,)}"
    # hidx_dt (канон: cand2._shared:239) — в sh_adj.npz не сохранялся, собираем из панели.
    hidx_dt = pd.to_datetime(np.asarray(panel.hidx))
    sh_adj = dict(ep=ep, atr=atr, M_BOTH=M_BOTH, cluster_of=cluster_of,
                  warmup=warmup, hidx_dt=hidx_dt)

    # G3-маска и shortable 73 (frozen G1 канона) — как в канон-книгах.
    eslots = bd["eslots"]
    uni = json.loads(UNIVERSE_JSON.read_text(encoding="utf-8"))
    shortable = [str(s) for s in uni["shortable"]]
    assert len(shortable) == 73 == uni["n_shortable"]
    assert set(shortable) <= set(secids), "shortable вне B1"
    return dict(g3=g3, sh_adj=sh_adj, panel_adj=panel, secids=secids,
                eslots=eslots, shortable=shortable, n=int(n), m=int(m))


def book(p, judge, G, *, k: int, H: int, guards: bool, dec: float):
    """Книга v6 (rank_gate) — byte-in-byte паттерн g8_n5_book_20261231.book_raw."""
    g3, sh_adj, panel = p["g3"], p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    kw = dict(signed=True, k=int(k), liq=True, guards=guards,
              sl=0.02, tp_mult=4.0, H=int(H), wall_cap=2 * int(H),
              atr=sh_adj["atr"], k_sl=2.0, sl_floor=0.02, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=dec,
              floor_mtd=CFG["floor"], cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=True,
              cost_bp=COST_BP_SIDE)
    # КРИТИЧНО: судья зашит на VAL_END=2025-04-23; B1-окно требует 2025-12-02.
    import nn_robot.signal.surge_judge_v6 as v6mod
    v6mod.VAL_END = VAL_END_B1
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
    eq = np.asarray(res.eq, dtype=float)
    s_eq = pd.Series(eq, index=sh_adj["hidx_dt"]).dropna()
    return s_eq.resample("ME").last().pct_change().dropna() * 100


def by_year(res, sh_adj) -> dict:
    """По-годая справка (mean %/мес, n, r_w-прокси) — как g5_judge.book_by_year."""
    import g5_judge_20261230 as gj     # noqa: E402  (scripts/diag в sys.path)
    return gj.book_by_year(res, sh_adj)


def main() -> int:
    t0 = time.time()
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6 as judge

    p = build_p_ctx()
    print(f"[b2-book] panel {p['n']}×{p['m']} · max "
          f"{pd.Timestamp(max(p['panel_adj'].slot_day)).date()} · ep {len(p['sh_adj']['ep'])} "
          f"· atr_fin {int(np.isfinite(p['sh_adj']['atr']).sum())} · "
          f"M_BOTH on {int(p['sh_adj']['M_BOTH'].sum())} · shortable {len(p['shortable'])}",
          flush=True)

    arms = ["baseline", "G1"]
    books = {}
    for tag in arms:
        z = np.load(CACHE / f"g_{tag}.npz")
        G = np.asarray(z["G"], dtype=np.float64)
        assert G.shape == (p["n"], p["m"]), f"{tag}: G shape {G.shape}"
        st, res, Gu = book(p, judge, G, k=CFG["k"], H=CFG["H"],
                           guards=CFG["guards"], dec=CFG["dec"])
        mr = monthly_returns(res, p["sh_adj"])
        by = by_year(res, p["sh_adj"])
        rec = dict(
            mean_pct=st["mean_pct"], p5=st["p5"], worst=st["worst"],
            std=st["std"], maxDD=st["maxDD"], n=int(st["n"]),
            tpm=st["tpm"], T=st["turnover_T_Nav_per_month"], cost=st["cost"],
            c_bp=st["c_bp"], r_w_bp=st["r_w_bp"], ev_bp=st["ev_bp"],
            occupancy=st["occupancy"], flat_share=st["flat_share"],
            n_missed=st["n_missed"], n_test=int(st["n_test"]),
            n_months=int(len(mr)), mean_monthly_std=round(float(mr.std(ddof=1)), 4),
            by_year={yy: by[str(yy)] for yy in range(2019, 2026) if str(yy) in by},
        )
        books[tag] = rec
        print(f"[{tag}] mean {st['mean_pct']} · r_w {st['r_w_bp']} · n {st['n']} · "
              f"T {st['turnover_T_Nav_per_month']} · cost {st['cost']} · n_test {st['n_test']}",
              flush=True)

    base, g1 = books["baseline"], books["G1"]
    de = dict(d_mean_pct=round(float(g1["mean_pct"] - base["mean_pct"]), 4),
              d_rw=round(float(g1["r_w_bp"] - base["r_w_bp"]), 2),
              d_n=int(g1["n"] - base["n"]),
              direction=("improves" if g1["mean_pct"] > base["mean_pct"] else "worsens"))
    book_out = {
        "policy": dict(CFG, cost_bp_side=COST_BP_SIDE, risk_cap_nav=True,
                       cash_break=True, rank_gate=True, signed=True, liq=True),
        "VAL_END_patch": "surge_judge_v6.VAL_END -> 2025-12-02 (n_test=0 audit на B1-окне)",
        "baseline": {"ic24": 0.0246, **{k: books["baseline"][k] for k in
                     ("mean_pct", "r_w_bp", "n", "T", "cost", "maxDD", "p5", "worst")}},
        "G1": {"ic24": 0.0362, **{k: books["G1"][k] for k in
               ("mean_pct", "r_w_bp", "n", "T", "cost", "maxDD", "p5", "worst")}},
        "de": de,
        "by_year": {t: books[t]["by_year"] for t in arms},
    }
    # ---- дополнить отчёт базового шага (books + book_note) -------------------
    report_path = REPORT_STEM.with_suffix(".json")
    out = json.loads(report_path.read_text(encoding="utf-8"))
    out["book"] = book_out
    out["book_note"] = (f"ΔEV-книга судьи v6 (k4/H24, frozen HP) на B1: baseline "
                        f"{base['mean_pct']} %/мес / r_w {base['r_w_bp']} бп / n {base['n']} → "
                        f"G1 {g1['mean_pct']} %/мес / r_w {g1['r_w_bp']} бп / n {g1['n']} "
                        f"(Δ mean {de['d_mean_pct']:+.3f} %/мес, Δ r_w {de['d_rw']:+.2f} бп, "
                        f"Δ n {de['d_n']:+d}, книга {de['direction']}); "
                        f"IC24 {0.0246}→{0.0362} (ΔIC {0.0362 - 0.0246:+.4f})")
    out["book_elapsed_s"] = round(time.time() - t0, 1)
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(
        render_md_import(out), encoding="utf-8")

    print(json.dumps({"step": "B2 ΔEV-book", "n_test_read": 0, "arms": arms,
                      "de": de, "elapsed_s": out["book_elapsed_s"]},
                     ensure_ascii=False, indent=1))
    return 0


def render_md_import(out: dict) -> str:
    """render_md из основного драйвера (единый источник макета отчёта)."""
    import b2_feature_groups_20270101 as b2fg   # noqa: E402  (scripts/diag в sys.path)
    return b2fg.render_md(out)


if __name__ == "__main__":
    raise SystemExit(main())
