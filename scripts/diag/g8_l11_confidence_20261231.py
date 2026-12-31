r"""L11 — калибровка/отбор по уверенности: |G|-магнитудный гейт на frozen-скоре (T-20261231-L11).

Гипотеза (пре-рег TRIALS T-20261231-L11, ДО прогона): единственная неразведанная ручка судьи на каноне
``trend_ret_8`` — отбор по уверенности (магнитуда скор |G|). В каждом слоте сохраняем rank top-k (как канон N5),
но требуем |G| входа >= порога уверенности θ_q. Ожидаем (гипотеза): отсечение низкой уверенности снимает шумные
входы → хвосты (p5/worst/maxDD) подтягиваются и mean > контроля 0.927 %/мес. Честное ожидание ADR-0081:
сигнал — узкое место, не политика ⇒ вероятный FAIL с числом.

Дизайн (фиксирован до прогона):
  - Субстрат: frozen ``g5trend`` OOF cvext fold 1..7, сетка g5, маска 1 129 180, панель ≤2025-04-23, n_test=0.
  - Порог θ_q = q-квантиль распределения |G| по **конечным train-строкам** (fold 1..6; fold 7 не трогаем —
    PIT-честно: порог считается только по данным, доступным до последнего фолда; test/буфер не читаются).
  - Гейт: G[r,c] := NaN, где |G[r,c]| < θ_q (входы слабее порога в слот не попадают; rank top-k по остатку).
  - Точки: A q60, B q70, C q80. Контроль: full-G (канон N5) — parity 0.927/36.41/1350/4.276 (допуск 2%).
  - Книга: судья v6 канон N5 (g8_n5_book.book_raw, k4/H24/dec .65/floor −2%/guards1/rank_gate, cost 7.25).

Ворота (из N5, не меняются): CONFIRMED ⇔ mean > 0.927 ∧ p5 ≥ −3 ∧ worst ≥ −3 ∧ maxDD ≥ −10 ∧ T ≤ 6.9
(хотя бы у одной точки). nth test не читается (assert n_test=0). CPU-only.

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l11_confidence_20261231.py [--smoke]
Отчёт:  reports/g8-l11-confidence-20261231.{json,md}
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
SCORE_NPZ = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"
REPORT = ROOT / "reports/g8-l11-confidence-20261231"
SEED = 20261231
CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276, rw2425=33.73)
TOL = 0.02
GATE = dict(mean=3.0, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9)
TARGET = "trend_ret_8"
QUANTILES = (0.60, 0.70, 0.80)
TRAIN_FOLDS = (1, 2, 3, 4, 5, 6)   # порог считаем по train-фолдам (PIT: fold7 не трогаем)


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
    o = np.load(SCORE_NPZ)
    oof = np.asarray(o["oof"], dtype=np.float64)
    fin = np.isfinite(oof)
    assert fin.sum() == 1_129_180, fin.sum()
    print(f"obs {idx.shape[0]} · finite {int(fin.sum())} · panel "
          f"{day.min().date()}..{day.max().date()} · n_test=0", flush=True)
    return dict(idx=idx, day=day, slot_row=slot_row, name_col=name_col,
                y=y, oof=oof, fin=fin, row_fold=row_fold, tnames=tnames)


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


def row_mask_abs_gate(G: np.ndarray, theta: float) -> np.ndarray:
    """Возвращает cs-центрированный G с NaN там, где |G[r,c]| < theta.
    Порог — глобальная константа, применяется к матрице без повторного центрирования.
    """
    Gc = np.asarray(G, dtype=np.float64).copy()
    Gc[np.abs(Gc) < theta] = np.nan
    return Gc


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
    a = ap.parse_args(argv)
    t0 = time.time()

    sub = load_substrate()

    # ---------- G (cs-центрированный канон) ----------
    G = cs_center(build_g_matrix(sub["oof"], sub["slot_row"], sub["name_col"]))
    # квантили |G| по train-строкам (fold 1..6) — PIT: fold7 не используется
    tr = sub["fin"] & np.isin(sub["row_fold"], TRAIN_FOLDS)
    absg = np.abs(G[sub["slot_row"][tr], sub["name_col"][tr]])
    thetas = {f"q{int(round(q*100))}": float(np.quantile(absg, q)) for q in QUANTILES}
    print(f"|G| по train fold1..6: n {len(absg)} · q60/q70/q80 = "
          f"{thetas['q60']:.4f}/{thetas['q70']:.4f}/{thetas['q80']:.4f}", flush=True)

    out = dict(ticket="T-20261231-L11", wave="L11", phase="confidence-magnitude-gate",
               base=SCORE_NPZ.relative_to(ROOT).as_posix(),
               policy=dict(CFG, cost_bp_side=7.25, rank_gate=True,
                           gate="|G|<theta_q -> NaN", train_folds=list(TRAIN_FOLDS),
                           quantiles=list(QUANTILES), theta=thetas),
               gate=GATE, n1_control=N1, n_test=0, git=git_rev(), smoke=bool(a.smoke), seed=SEED)

    # ---------- контроль full-G (parity N5) ----------
    ec, p, judge = book_factory()
    out["books"] = {}
    out["books"]["control_full"] = run_book(p, judge, G, "control_full")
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

    # ---------- точки A/B/C ----------
    ctrl = out["books"]["control_full"]["stats"]
    verdicts = {}
    for tag, theta in (("q60", thetas["q60"]), ("q70", thetas["q70"]), ("q80", thetas["q80"])):
        Gm = row_mask_abs_gate(G, theta)
        keep = np.isfinite(Gm).sum()
        out["books"][f"gate_{tag}"] = run_book(p, judge, Gm, f"gate_{tag}")
        s = out["books"][f"gate_{tag}"]["stats"]
        verdicts[tag] = dict(
            theta=theta, kept_slots=int(keep),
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
    A("# L11 — калибровка/отбор по уверенности: |G|-магнитудный гейт (T-20261231-L11)")
    A("")
    A(f"**Субстрат:** frozen {out['base']} — маска 1 129 180, OOF cvext fold 1..7. **Судья v6 канон N5** · "
      f"n_test=0 · git `{out['git']}`. Порог θ_q — q-квантиль |G| по train fold1..6 "
      f"(q60 {out['policy']['theta']['q60']:.4f}/q70 {out['policy']['theta']['q70']:.4f}/"
      f"q80 {out['policy']['theta']['q80']:.4f}); fold7 — только оценка.")
    A("")
    A("## 1. Контроль (parity N5)")
    cc = out["control_check"]
    A(f"**full-G:** mean {cc['got']['mean']} · r_w {cc['got']['r_w']} · n {cc['got']['n']} · "
      f"T {cc['got']['T']} — ожидалось {cc['expected']} · **{'PASS' if cc['pass_'] else 'FAIL'}**")
    A("")
    A("## 2. Гейты уверенности")
    A("| точка | θ | mean %/мес | p5 | worst | maxDD | сделок | T/мес | r_w бп | mean−ctrl |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("q60", "q70", "q80"):
        b = out["books"].get(f"gate_{tag}")
        s = b["stats"]; vd = verdicts.get(tag, {})
        A(f"| {tag} | {vd.get('theta', 0):.4f} | {s['mean_pct']} | {s['p5']} | {s['worst']} | "
          f"{s['maxDD']} | {s['n']} | {s['T']} | {s['r_w_bp']} | {vd.get('dmean', '-')} |")
    A("")
    A("## 3. Вердикт")
    for tag in ("q60", "q70", "q80"):
        vd = verdicts.get(tag)
        A(f"- **{tag} (θ {vd['theta']:.4f}):** mean > ctrl {'✓' if vd['mean_gt_ctrl'] else '✗'} "
          f"(Δ{vd['dmean']}) · p5 {'✓' if vd['p5_ge_neg3'] else '✗'} · "
          f"worst {'✓' if vd['worst_ge_neg3'] else '✗'} · maxDD {'✓' if vd['maxDD_ge_neg10'] else '✗'} · "
          f"T {'✓' if vd['T_le_6_9'] else '✗'} · слотов {vd['kept_slots']}")
    A("")
    A(f"**CANDIDATE = {'ДА' if out['candidate'] else 'НЕТ'}** · {out['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); ворота из N5 не менялись; порог — train-fold1..6 (PIT); "
      "живая торговля запрещена; при FAIL — следующий рычаг L12 (тайминг).")
    A("")

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1), encoding="utf-8")
    Path(str(REPORT) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {json_path} · candidate={out['candidate']} · {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
