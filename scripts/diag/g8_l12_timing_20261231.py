r"""L12 — тайминг входов: delay_min-свип entry-map на frozen-скоре (T-20261231-L12).

Гипотеза (пре-рег TRIALS T-20261231-L12, ДО прогона): последняя неразведанная ручка судьи на каноне
``trend_ret_8`` — тайминг входа. Канон ADR-0040 = ``delay_min 7`` (T+7′, entry-бар после снимка T+5′). В чистой
entry-таблице (``.tmp/hg_hourly_entry_300.parquet``, immutable) есть только ``delay_min ∈ {7, 15, 60}`` — парный
свип {15, 60} (позднее заполнение) против контроля 7. Гипотеза: позднее заполнение снижает adverse selection →
хвосты подтягиваются при mean ≥ контроля. Честное ожидание (ADR-0081): сигнал — узкое место ⇒ вероятный FAIL.

Дизайн (фиксирован до прогона):
  - Субстрат: frozen ``g5trend`` OOF cvext fold 1..7, маска 1 129 180, панель ≤2025-04-23, n_test=0.
  - Единственная переменная: ``p["sh_adj"]["ep"]`` = ``build_entry_map(ent, delay_min=dm)`` для {7, 15, 60},
    каждый dividend-масштабирован ``adj.scale_entry_map(ep, p["sh"]["panel"], p["F"])`` (как канон sh_adj["ep"]).
  - Книга: судья v6 канон N5 (g8_n5_book.book_raw, k4/H24/dec .65/floor −2%/guards1/rank_gate, cost 7.25).
  - Точки: C dm=7 (контроль/канон), D15 dm=15 (T+15′), D60 dm=60 (T+60′). Всё остальное — бит-в-бит N5.

Ворота (из N5, не меняются): CONFIRMED ⇔ mean > 0.927 ∧ p5 ≥ −3 ∧ worst ≥ −3 ∧ maxDD ≥ −10 ∧ T ≤ 6.9
(хотя бы у D15/D60). test не читается (assert n_test=0). CPU-only.

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l12_timing_20261231.py [--smoke]
Отчёт:  reports/g8-l12-timing-20261231.{json,md}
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

from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402  (build_entry_map)

N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
L11 = ROOT / "scripts/diag/g8_l11_confidence_20261231.py"
G6 = ROOT / "scripts/diag/g6_train_eval_20261230.py"

ENTRY_TABLE = ROOT / ".tmp/hg_hourly_entry_300.parquet"
REPORT = ROOT / "reports/g8-l12-timing-20261231"
SEED = 20261231
CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
DELAYS = (7, 15, 60)          # 7 — канон ADR-0040 (контроль); 15/60 — поздние входы (доступны в таблице)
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


_L11 = {}


def l11_mod():
    if "m" not in _L11:
        _L11["m"] = _import(L11, "g8_l11_confidence_20261231")
    return _L11["m"]


def substrate() -> dict:
    """Загрузка субстрата (реюз L11: index/targets/folds/oof) + G (cs-центрированный канон)."""
    m = l11_mod()
    sub = m.load_substrate()
    G = m.cs_center(m.build_g_matrix(sub["oof"], sub["slot_row"], sub["name_col"]))
    return sub, G


_N5 = {}


def n5_mod():
    if "m" not in _N5:
        _N5["m"] = _import(N5, "g8_n5_book_20261231")
    return _N5["m"]


def book_factory() -> tuple:
    mod = n5_mod()
    ec, _, p, judge, _G = mod.fixture()
    return p, judge


def build_scaled_ep(p, ent: pd.DataFrame, dm: int) -> tuple:
    """ep для delay_min=dm, dividend-масштабированный F — ровно как канон sh_adj["ep"]."""
    ep = hhj.build_entry_map(ent, delay_min=int(dm))
    ep_adj, n_miss = p["adj"].scale_entry_map(ep, p["sh"]["panel"], p["F"])
    return ep_adj, n_miss


def run_book(p, judge, G, tag: str) -> dict:
    mod = n5_mod()
    sh_adj = p["sh_adj"]
    st, res, _Gu = mod.book_raw(p, judge, G, k=CFG["k"], H=CFG["H"],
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
                   flat_share=st["flat_share"], n_test=int(st["n_test"]),
                   n_missed=int(st["n_missed"]), n_attempts=int(st["n_attempts"])),
        by_year=by_year,
    )
    print(f"[{tag}] mean {st['mean_pct']} · p5 {st['p5']} · worst {st['worst']} · "
          f"maxDD {st['maxDD']} · n {st['n']} · T {st['turnover_T_Nav_per_month']} · "
          f"cost {st['cost']} · r_w {st['r_w_bp']} · missed {st['n_missed']}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()

    sub, G = substrate()

    ent = pd.read_parquet(ENTRY_TABLE)
    avail = sorted(int(x) for x in ent["delay_min"].unique())
    assert tuple(avail) == (7, 15, 60), avail
    print(f"entry table {ENTRY_TABLE} · rows {len(ent)} · delay_min {avail} · "
          f"panel {sub['day'].min().date()}..{sub['day'].max().date()} · n_test=0", flush=True)

    p, judge = book_factory()

    out = dict(ticket="T-20261231-L12", wave="L12", phase="entry-timing-delay-sweep",
               entry_table=str(ENTRY_TABLE), delays=list(DELAYS),
               canon_delay=7, policy=dict(CFG, cost_bp_side=7.25, rank_gate=True,
                                          scale="adj.scale_entry_map(F, канон)"),
               gate=GATE, n1_control=N1, n_test=0, git=git_rev(), smoke=bool(a.smoke), seed=SEED)

    out["books"] = {}
    out["ep_meta"] = {}
    for dm in DELAYS:
        tag = f"delay_{dm}"
        # p содержит модули (g3/adj/b) — нельзя deepcopy; заменяем только sh_adj["ep"]
        p2 = dict(p)
        ep_adj, n_miss = build_scaled_ep(p, ent, dm)
        p2["sh_adj"] = dict(p["sh_adj"], ep=ep_adj)
        out["ep_meta"][tag] = dict(delay_min=dm, n_entry_has=len(ep_adj), n_miss_scale=n_miss)
        out["books"][tag] = run_book(p2, judge, G, tag)

    # контроль: dm=7 — parity с N1 (допуск 2 %)
    got = dict(mean=out["books"]["delay_7"]["stats"]["mean_pct"],
               r_w=out["books"]["delay_7"]["stats"]["r_w_bp"],
               n=out["books"]["delay_7"]["stats"]["n"],
               T=out["books"]["delay_7"]["stats"]["T"])
    out["control_check"] = dict(expected=N1, got=got,
        pass_=bool(abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
                   and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
                   and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
                   and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL))
    print(f"[control dm=7] got {got} -> {out['control_check']['pass_']} (ожидалось {N1})", flush=True)

    ctrl = out["books"]["delay_7"]["stats"]
    verdicts = {}
    for dm in (15, 60):
        tag = f"delay_{dm}"
        s = out["books"][tag]["stats"]
        verdicts[tag] = dict(
            dmean=round(s["mean_pct"] - ctrl["mean_pct"], 3),
            mean_gt_ctrl=bool(s["mean_pct"] > ctrl["mean_pct"]),
            p5_ge_neg3=bool(s["p5"] is not None and s["p5"] >= GATE["p5"]),
            worst_ge_neg3=bool(s["worst"] is not None and s["worst"] >= GATE["worst"]),
            maxDD_ge_neg10=bool(s["maxDD"] >= GATE["maxDD"]),
            T_le_6_9=bool(s["T"] <= GATE["T_max"]),
        )
    out["verdicts"] = verdicts
    out["candidate"] = bool(any(v.get("mean_gt_ctrl") and v.get("p5_ge_neg3")
                                and v.get("worst_ge_neg3") and v.get("maxDD_ge_neg10")
                                and v.get("T_le_6_9") for v in verdicts.values()))
    out["elapsed_s"] = round(time.time() - t0, 1)

    # -------- markdown --------
    L: list[str] = []
    A = L.append
    A("# L12 — тайминг входов: delay_min-свип entry-map (T-20261231-L12)")
    A("")
    A(f"**Субстрат:** frozen `trend_ret_8` (маска 1 129 180, OOF cvext fold 1..7, панель ≤2025-04-23, "
      f"n_test=0). **Судья v6 канон N5** · git `{out['git']}`. Entry-table "
      f"`{ENTRY_TABLE.name}`: delay_min {avail}; канон T+7′ (ADR-0040). Поздние входы T+15′/T+60′.")
    A("")
    A("## 1. Контроль (parity N5, dm=7)")
    cc = out["control_check"]
    A(f"**delay_7:** mean {cc['got']['mean']} · r_w {cc['got']['r_w']} · n {cc['got']['n']} · "
      f"T {cc['got']['T']} — ожидалось {cc['expected']} · **{'PASS' if cc['pass_'] else 'FAIL'}**")
    A("")
    A("## 2. Тайминг входов")
    A("| точка | вход | entry | mean %/мес | p5 | worst | maxDD | сделок | T/мес | r_w бп | mean−ctrl | missed |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dm in DELAYS:
        tag = f"delay_{dm}"
        b = out["books"][tag]; s = b["stats"]
        vd = verdicts.get(tag, {})
        lbl = "канон" if dm == 7 else f"T+{dm}′"
        A(f"| {tag} | {lbl} | {out['ep_meta'][tag]['n_entry_has']} | {s['mean_pct']} | {s['p5']} | "
          f"{s['worst']} | {s['maxDD']} | {s['n']} | {s['T']} | {s['r_w_bp']} | "
          f"{vd.get('dmean', '—')} | {s['n_missed']} |")
    A("")
    A("## 3. Вердикт")
    for dm in (15, 60):
        tag = f"delay_{dm}"
        vd = verdicts.get(tag)
        A(f"- **{tag} (T+{dm}′):** mean > ctrl {'✓' if vd['mean_gt_ctrl'] else '✗'} (Δ{vd['dmean']}) · "
          f"p5 {'✓' if vd['p5_ge_neg3'] else '✗'} · worst {'✓' if vd['worst_ge_neg3'] else '✗'} · "
          f"maxDD {'✓' if vd['maxDD_ge_neg10'] else '✗'} · T {'✓' if vd['T_le_6_9'] else '✗'}")
    A("")
    A(f"**CANDIDATE = {'ДА' if out['candidate'] else 'НЕТ'}** · {out['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); ворота из N5 не менялись; ep масштабирован F (dividend, ADR-0071); "
      "живая торговля запрещена; при FAIL — следующий шаг L9-ADR (ADR-0080, зона владельца).")
    A("")

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1), encoding="utf-8")
    Path(str(REPORT) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {json_path} · candidate={out['candidate']} · {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
