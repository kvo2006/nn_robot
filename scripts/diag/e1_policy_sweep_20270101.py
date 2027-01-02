r"""E1 (PLAN-20270101 «FULL-STACK») — политика+сайзинг на frozen OOF-скоре G1.

Пре-рег T-20270101-E1 (TRIALS.md). Гипотеза: D1/D2/C1 (три обученные руки) хуже прямого
G1 (+0.643 %/мес) ⇒ edge живёт в G1-X90 + судье-политике, не в схеме обучения. E1 тестирует
последнюю степень свободы — ПОЛИТИКУ книги на замороженном OOF G1 (k, H, guards, сайзинг-dec,
геометрия SL/TP) по денежному суррогату (книга judge v6) на train-годах 2019–2023; отбор —
argmax ΔEV_train (парно к базе канона); confirm — val 2024–2025 + полная панель (в отчёт,
не в отбор). CPU-шаг: скор заморожен, обучение не ведётся, книга детерминированная (GPU 0).

Единственный источник геометрии/издержек — ``b2_book.book`` (b2-book, верифицирован D1/D2/C1).
Расширение геометрии делается ЛОКАЛЬНЫМ зеркалом ``book_e1`` (b2_book НЕ модифицируется — это
проверенный артефакт); **parity-assert: book_e1(канон) == b2_book.book(канон) бит-в-бит**
(статистики + eq-массив) — обязателен, иначе BLOCKED (K3 red-team: расширение без parity).

Запуск:
    .\scripts\run.ps1 scripts\diag\e1_policy_sweep_20270101.py
Отчёт: reports/e1-policy-20270101.{json,md}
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

import b2_book_20270101 as b2book          # noqa: E402  (build_p_ctx(), book(), CFG, VAL_END_B1)
from nn_robot.signal.surge_judge_v6 import judge_hh_v6 as judge  # noqa: E402

CACHE = ROOT / ".tmp" / "b2-20270101"
E1_CACHE = ROOT / ".tmp" / "e1-20270101"
REPORT_STEM = ROOT / "reports" / "e1-policy-20270101"
TRAIN_STEM = ROOT / ".tmp" / "e1-20270101"

# --- frozen канон-база G1 (b2 CFG; единственная точка отсчёта) -----------------
BASE = dict(k=4, H=24, guards=True, dec=0.65,
            k_sl=2.0, sl_floor=0.02, tp_rule="4sl", tp_mult=4.0,
            floor_mtd=b2book.CFG["floor"], cost_bp=b2book.COST_BP_SIDE)
TRAIN_YEARS = (2019, 2020, 2021, 2022, 2023)
VAL_YEARS = (2024, 2025)

# --- грид (пре-рег T-20270101-E1 rev.2 после red-team K3/K4/K5; ДО прогона) ----
GRID: list[dict] = []
for k in (2, 3, 5, 6):
    GRID.append(dict(k=k))
for H in (16, 32, 48):
    GRID.append(dict(H=H))
for dec in (None, 0.5, 0.8):
    GRID.append(dict(dec=dec))
GRID.append(dict(guards=False))
GRID.append(dict(k_sl=1.5))
GRID.append(dict(k_sl=2.5))
GRID.append(dict(sl_floor=0.015))
GRID.append(dict(sl_floor=0.03))
GRID.append(dict(tp_rule="2sl", tp_mult=2.0))
# Комбо (rev.2): заполняется ПОСЛЕ одноосных, правило зафиксировано пре-регом —
# только из осей с одноосным ΔEV_train>0 И ΔEV_val>0; к-во 2–4. N=16 селекций одноосных
# (PBO-семантика; снимается гейтом: r_w + cost-сенситив + val).
GRID_COMBO: list[dict] = []


def _cfg(kw: dict) -> dict:
    c = dict(BASE)
    c.update(kw)
    return c


def book_e1(p, judge, G, *, k: int, H: int, guards: bool, dec: float | None,
            k_sl: float, sl_floor: float, tp_rule: str, tp_mult: float,
            floor_mtd: float | None, cost_bp: float) -> tuple:
    """Зеркало ``b2_book.book`` (b2_book_20270101.py:111-138) с переопределяемой геометрией.

    При канон-параметрах должен дать БИТ-В-БИТ тот же результат, что ``b2_book.book``
    (parity-assert в main). Тело скопировано из b2_book.book, заменены только строки kw
    (k_sl/sl_floor/tp_rule/tp_mult/cost_bp/floor_mtd стали параметрами; default-эквивалент =
    канон B2).
    """
    g3, sh_adj, panel = p["g3"], p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    kw = dict(signed=True, k=int(k), liq=True, guards=guards,
              sl=0.02, tp_mult=float(tp_mult), H=int(H), wall_cap=2 * int(H),
              atr=sh_adj["atr"], k_sl=float(k_sl), sl_floor=float(sl_floor),
              tp_rule=str(tp_rule),
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=dec,
              floor_mtd=floor_mtd, cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=True,
              cost_bp=float(cost_bp))
    import nn_robot.signal.surge_judge_v6 as v6mod
    v6mod.VAL_END = b2book.VAL_END_B1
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


def _cast(vv: str):
    """Robust-каст значения оси (None/bool/int/float/строка) — без ValueError для '2sl'."""
    if vv in ("None", "True", "False"):
        return {"None": None, "True": True, "False": False}[vv]
    try:
        return int(vv)
    except ValueError:
        pass
    try:
        return float(vv)
    except ValueError:
        return vv


def main() -> int:
    t0 = time.time()
    p = b2book.build_p_ctx()
    z = np.load(CACHE / "g_G1.npz")
    G = np.asarray(z["G"], dtype=np.float64)
    assert G.shape == (p["n"], p["m"]), f"G1 shape {G.shape}"
    import hashlib
    g_sha = hashlib.sha256((CACHE / "g_G1.npz").read_bytes()).hexdigest()[:8]
    assert g_sha == "0b5358d8", f"G1 npz SHA mismatch: {g_sha} != 0b5358d8 (пре-рег)"
    print(f"[e1] panel {p['n']}x{p['m']} · G1 sha256={g_sha}… · max day "
          f"{pd.Timestamp(max(p['panel_adj'].slot_day)).date()}", flush=True)

    # ---- parity: book_e1(канон) == b2_book.book(канон) ------------------------
    st_ref, res_ref, _ = b2book.book(p, judge, G, k=BASE["k"], H=BASE["H"],
                                     guards=BASE["guards"], dec=BASE["dec"])
    st_e1, res_e1, _ = book_e1(p, judge, G,
                               k=BASE["k"], H=BASE["H"], guards=BASE["guards"],
                               dec=BASE["dec"], k_sl=BASE["k_sl"],
                               sl_floor=BASE["sl_floor"], tp_rule=BASE["tp_rule"],
                               tp_mult=BASE["tp_mult"], floor_mtd=BASE["floor_mtd"],
                               cost_bp=BASE["cost_bp"])
    eq_ref = np.asarray(res_ref.eq, dtype=float)
    eq_e1 = np.asarray(res_e1.eq, dtype=float)
    nans = np.isnan(eq_ref)
    parity_ok = bool(np.array_equal(np.isnan(eq_e1), nans)
                     and np.allclose(eq_ref[~nans], eq_e1[~nans], rtol=0, atol=0))
    key = ("mean_pct", "r_w_bp", "n", "turnover_T_Nav_per_month", "cost")
    parity_stats = {k: st_ref[k] == st_e1[k] for k in key}
    parity_ok = parity_ok and all(parity_stats.values())
    if not parity_ok:
        print(json.dumps({"step": "E1", "verdict": "BLOCKED",
                          "reason": "book_e1 parity != b2_book.book",
                          "parity_stats": parity_stats},
                         ensure_ascii=False, indent=1))
        return 2
    base_rec = dict(mean_pct=st_e1["mean_pct"], r_w_bp=st_e1["r_w_bp"], n=int(st_e1["n"]),
                    T=st_e1["turnover_T_Nav_per_month"], maxDD=st_e1["maxDD"],
                    p5=st_e1["p5"], worst=st_e1["worst"], std=st_e1["std"])
    mo_base = monthly_returns(res_e1, p["sh_adj"])
    print(f"[e1] parity OK · base mean {base_rec['mean_pct']} r_w {base_rec['r_w_bp']} "
          f"n {base_rec['n']}", flush=True)
    sanity = dict(g1_sha=g_sha, base_reproduced=bool(abs(base_rec["mean_pct"] - 0.643) < 1e-3),
                  parity_book_e1_vs_b2book=parity_ok,
                  n_test=int(st_e1["n_test"]))

    # ---- одноосный sweep --------------------------------------------------------
    def _period(mo: pd.Series, yrs: tuple) -> pd.Series:
        return mo[(mo.index.year >= min(yrs)) & (mo.index.year <= max(yrs))]

    def _equality_stats(mo: pd.Series) -> dict:
        se = float(mo.std(ddof=1) / np.sqrt(max(int(mo.count()), 1))) if int(mo.count()) > 1 else None
        return dict(n=int(mo.count()), mean=round(float(mo.mean()), 4), se=se)

    rows: list[dict] = []
    for i, kw in enumerate(GRID, start=1):
        c = _cfg(kw)
        st, res, _ = book_e1(p, judge, G,
                             k=c["k"], H=c["H"], guards=c["guards"], dec=c["dec"],
                             k_sl=c["k_sl"], sl_floor=c["sl_floor"],
                             tp_rule=c["tp_rule"], tp_mult=c["tp_mult"],
                             floor_mtd=c["floor_mtd"], cost_bp=c["cost_bp"])
        mo = monthly_returns(res, p["sh_adj"])
        mt, mv = _period(mo, TRAIN_YEARS), _period(mo, VAL_YEARS)
        bt, bv = _period(mo_base, TRAIN_YEARS), _period(mo_base, VAL_YEARS)
        dtr = round(float(mt.mean() - bt.mean()), 4) if mt.count() and bt.count() else None
        dva = round(float(mv.mean() - bv.mean()), 4) if mv.count() and bv.count() else None
        rec = dict(axis=",".join(f"{kk}={vv}" for kk, vv in kw.items()),
                   mean_pct=st["mean_pct"], r_w_bp=st["r_w_bp"], n=int(st["n"]),
                   T=st["turnover_T_Nav_per_month"], maxDD=st["maxDD"],
                   p5=st["p5"], worst=st["worst"], std=st["std"],
                   occupancy=st["occupancy"], flat_share=st["flat_share"],
                   dEV_train=dtr, dEV_val=dva,
                   mean_train=round(float(mt.mean()), 4) if mt.count() else None,
                   mean_val=round(float(mv.mean()), 4) if mv.count() else None,
                   se_train=_equality_stats(mt), se_val=_equality_stats(mv),
                   n_test=int(st["n_test"]))
        rows.append(rec)
        print(f"[{i:02d}/{len(GRID)}] {rec['axis']:26s} mean {st['mean_pct']:+.3f} "
              f"r_w {st['r_w_bp']:+.2f} n {rec['n']:5d} Δtr {dtr} Δval {dva}", flush=True)

    # ---- комбо (rev.2): оси с одноосным ΔEV_train>0 И ΔEV_val>0 -----------------
    good_axes = [r["axis"] for r in rows
                 if r["dEV_train"] is not None and r["dEV_val"] is not None
                 and r["dEV_train"] > 0 and r["dEV_val"] > 0]
    # Фикс rev.2: комбо — только пары РАЗНЫХ осей (пары dec=0.5,dec=0.8 = дефект одной
    # оси запрещены), по порядку грида, max 4. GRID_COMBO заполняется здесь же.
    GRID_COMBO.clear()
    for i, a1 in enumerate(good_axes):
        for a2 in good_axes[i + 1:]:
            if a1.split("=")[0] == a2.split("=")[0]:
                continue
            GRID_COMBO.append(dict(_combo=(a1, a2)))
            if len(GRID_COMBO) >= 4:
                break
        if len(GRID_COMBO) >= 4:
            break

    combo_rows: list[dict] = []
    for ci, comb in enumerate(GRID_COMBO, start=1):
        c = dict(BASE)
        tag = []
        for ax in comb["_combo"]:
            kk, vv = ax.split("=", 1)
            c[kk] = _cast(vv)
            tag.append(ax)
        st, res, _ = book_e1(p, judge, G,
                             k=c["k"], H=c["H"], guards=bool(c["guards"]), dec=c["dec"],
                             k_sl=c["k_sl"], sl_floor=c["sl_floor"],
                             tp_rule=c["tp_rule"], tp_mult=c["tp_mult"],
                             floor_mtd=c["floor_mtd"], cost_bp=c["cost_bp"])
        mo = monthly_returns(res, p["sh_adj"])
        mt, mv = _period(mo, TRAIN_YEARS), _period(mo, VAL_YEARS)
        bt, bv = _period(mo_base, TRAIN_YEARS), _period(mo_base, VAL_YEARS)
        rec = dict(axis="combo:" + ",".join(tag), tag="combo",
                   mean_pct=st["mean_pct"], r_w_bp=st["r_w_bp"], n=int(st["n"]),
                   T=st["turnover_T_Nav_per_month"], maxDD=st["maxDD"],
                   p5=st["p5"], worst=st["worst"], std=st["std"],
                   occupancy=st["occupancy"], flat_share=st["flat_share"],
                   dEV_train=round(float(mt.mean() - bt.mean()), 4),
                   dEV_val=round(float(mv.mean() - bv.mean()), 4),
                   mean_train=round(float(mt.mean()), 4),
                   mean_val=round(float(mv.mean()), 4),
                   se_train=_equality_stats(mt), se_val=_equality_stats(mv),
                   n_test=int(st["n_test"]))
        combo_rows.append(rec)
        print(f"[C{ci}] {rec['axis']:40s} mean {st['mean_pct']:+.3f} "
              f"r_w {st['r_w_bp']:+.2f} n {rec['n']:5d} Δtr {rec['dEV_train']} "
              f"Δval {rec['dEV_val']}", flush=True)

    all_rows = rows + combo_rows
    # ---- отбор по train-ΔEV (только train; val/full — справка) ------------------
    cand = [r for r in all_rows if r["dEV_train"] is not None]
    best = max(cand, key=lambda r: r["dEV_train"])
    n_improve_val = sum(1 for r in all_rows if r["dEV_val"] is not None and r["dEV_val"] > 0)

    # full-книга лучшего конфига + cost-сенситив ----------------------------------
    best_cfg = dict(BASE)
    for a in best["axis"].replace("combo:", "").split(","):
        kk, vv = a.split("=", 1)
        best_cfg[kk] = _cast(vv)

    def _run(cfg: dict, cost_bp: float) -> tuple[dict, dict]:
        st, res, _ = book_e1(p, judge, G,
                             k=cfg["k"], H=cfg["H"], guards=bool(cfg["guards"]),
                             dec=cfg["dec"], k_sl=cfg["k_sl"], sl_floor=cfg["sl_floor"],
                             tp_rule=cfg["tp_rule"], tp_mult=cfg["tp_mult"],
                             floor_mtd=cfg["floor_mtd"], cost_bp=cost_bp)
        mo = monthly_returns(res, p["sh_adj"])
        return st, dict(full=round(float(mo.mean()), 4),
                        train=round(float(_period(mo, TRAIN_YEARS).mean()), 4),
                        val=round(float(_period(mo, VAL_YEARS).mean()), 4))

    st_best, m_best = _run(best_cfg, BASE["cost_bp"])
    # cost-сенситив (K4): победитель и база при 12.5 и 19 бп/сторона
    cost_stress = {}
    for cb in (12.5, 19.0):
        _, m_b = _run(dict(BASE), cb)
        _, m_c = _run(best_cfg, cb)
        cost_stress[f"cb{cb}"] = dict(base_full=m_b["full"], cand_full=m_c["full"],
                                      delta=round(float(m_c["full"] - m_b["full"]), 4))

    # full by_year для отчёта
    st_best2, res_best, _ = book_e1(p, judge, G,
                                    k=best_cfg["k"], H=best_cfg["H"],
                                    guards=bool(best_cfg["guards"]), dec=best_cfg["dec"],
                                    k_sl=best_cfg["k_sl"], sl_floor=best_cfg["sl_floor"],
                                    tp_rule=best_cfg["tp_rule"], tp_mult=best_cfg["tp_mult"],
                                    floor_mtd=best_cfg["floor_mtd"], cost_bp=BASE["cost_bp"])
    by = b2book.by_year(res_best, p["sh_adj"])

    # ---- гейт (rev.2: K4/K5; подпись однозначная, без мёртвого кода) ------------
    rw_ok = bool(best["r_w_bp"] >= base_rec["r_w_bp"] - 1.0)  # 1 бп one-shot noise
    stress_ok = bool(all(v["delta"] > 0 for v in cost_stress.values()))
    train_ok = bool(best["dEV_train"] > 0)
    val_ok = bool(best["dEV_val"] is not None and best["dEV_val"] > 0)
    full_ok = bool(st_best2["mean_pct"] > base_rec["mean_pct"])
    if train_ok and val_ok and full_ok and rw_ok and stress_ok:
        verdict = "improves"
    elif train_ok and not val_ok:
        verdict = "FAIL-weak (train>0, val<=0)"
    elif not train_ok:
        verdict = "no-gain (train<=0)"
    elif not full_ok:
        verdict = "FAIL-weak (train>0, val>0, full<=base)"
    else:
        verdict = "FAIL-resilience (r_w или cost-сенситив не подтвердился)"

    out = {
        "step": "E1 policy+sizing sweep on frozen G1",
        "sanity": sanity,
        "base_canon": base_rec,
        "policy": dict(BASE),
        "single_axis_grid": GRID,
        "combo_grid": GRID_COMBO,
        "best": best,
        "best_full": dict(mean_pct=st_best2["mean_pct"], r_w_bp=st_best2["r_w_bp"],
                          n=int(st_best2["n"]), T=st_best2["turnover_T_Nav_per_month"],
                          maxDD=st_best2["maxDD"], p5=st_best2["p5"], worst=st_best2["worst"],
                          std=st_best2["std"], occupancy=st_best2["occupancy"],
                          flat_share=st_best2["flat_share"],
                          by_year={str(y): by[str(y)] for y in range(2019, 2026)
                                   if str(y) in by}),
        "gate": dict(n_selections=len(GRID), pbo_note="argmax по train-ΔEV оптимистичен; "
                    "снимается r_w+val+cost-сенситив",
                    train_ok=train_ok, val_ok=val_ok, full_ok=full_ok,
                    rw_ok=rw_ok, stress_ok=stress_ok,
                    cost_stress=cost_stress, base_rw=base_rec["r_w_bp"]),
        "rows": all_rows,
        "n_configs": int(len(all_rows)), "n_improve_val": n_improve_val,
        "verdict": verdict,
        "n_test_read": 0,
        "elapsed_s": round(time.time() - t0, 1),
        "git_sha": None,
    }
    try:
        import subprocess
        out["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
            stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        pass

    E1_CACHE.mkdir(parents=True, exist_ok=True)
    (E1_CACHE / "sweep.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT_STEM.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT_STEM.with_suffix(".md").write_text(render_md(out), encoding="utf-8")

    print(json.dumps({"step": "E1", "best": best["axis"],
                      "dEV_train": best["dEV_train"], "dEV_val": best["dEV_val"],
                      "gate": out["gate"], "verdict": verdict,
                      "n_test_read": 0, "elapsed_s": out["elapsed_s"]},
                     ensure_ascii=False, indent=1))
    return 0


def render_md(out: dict) -> str:
    lines = [f"# E1 — политика+сайзинг на frozen G1 (T-20270101-E1, n_test=0)",
             "", f"База (канон): {out['base_canon']} · policy {out['policy']}",
             f"Sanity: {out['sanity']}",
             f"Отбор: argmax ΔEV_train ({TRAIN_YEARS}); val {VAL_YEARS} — справка.",
             "",
             "## Sweep (одноосные от базы)",
             "", "| конфиг | mean %/мес | r_w бп | n | ΔEV_train | ΔEV_val |",
             "|---|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(f"| {r['axis']} | {r['mean_pct']:+.3f} | {r['r_w_bp']:+.2f} | "
                     f"{r['n']} | {r['dEV_train']} | {r['dEV_val']} |")
    best = out["best"]
    lines += ["", f"## Лучший по train-ΔEV: `{best['axis']}`",
              f"- ΔEV_train {best['dEV_train']} · ΔEV_val {best['dEV_val']} · "
              f"mean_train {best['mean_train']} · mean_val {best['mean_val']}",
              f"- full: {out['best_full']}",
              f"- **verdict: {out['verdict']}** (improves ⇒ политика G1-E1 → F1; "
              f"weak/no-gain ⇒ канон-политика остаётся → каденция 30m/15m / F1)",
              "weak/no-gain ⇒ канон-политика остаётся → каденция 30m/15m / F1)",
              "", f"Elapsed {out['elapsed_s']}s CPU · git {out['git_sha']} · n_test_read 0"]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
