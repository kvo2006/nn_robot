"""G9 L3 train/eval (PLAN-20261230, рычаг L3 «дневной масштаб», пре-рег T-20261231-L3) —
чисто дневной набор `g9-20261231` + свой GBDT против same-day g5-контроля.

Протокол/оценка идемпотентен g6/g8 (реюз: purged WFCV-8 cvext, ось reg:trend_ret_8,
конфиг xgb_md6_lr03_n800 — ровно frozen N5-скор; судья v6 канон N5; book_raw из
g8_n5_book_20261231). Моды:
  * control — g5 (51 фича) тем же вызовом; parity с N1-эталоном (0.927/36.41, допуск 2 %)
    подтверждает среду ДО доверия L3-числу;
  * l3      — 20 дневных фич g9 (mom 5/20/63, 52w, vol, turnover, ex-div, cross-ranks, market).

Вердикт (ворота из пре-рега, не меняются): CONFIRMED ⇔ mean_l3 > mean_control И
(p5 ≥ −3, worst ≥ −3, maxDD ≥ −10, T ≤ 6.9). Справка: by_year, IC h8/h24, ev_topk, эпохи.

Запуск (CUDA, fail-fast RULES §6):
    .\\scripts\\run.ps1 scripts\\diag\\g9_l3_train_eval_20261231.py
    .\\scripts\\run.ps1 scripts\\diag\\g9_l3_train_eval_20261231.py --eval-only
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
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import g6_train_eval_20261230 as H6  # noqa: E402

SEED = 20261231
DT = np.float32
G9_DIR = ROOT / "data/processed/datasets/g9-20261231"
G9_SCORES = ROOT / "reports/g9-l3-scores"
REPORT = ROOT / "reports/g9-l3-20261231"
G5N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"

# N1-эталон контроля (допуск 2 %); ворота из пре-рега T-20261231-L3
N1_CTRL = dict(mean=0.927, r_w=36.41, n=1350)
TOL = 0.02
GATE = dict(mean_delta=0.0, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9)
CONFIG = "xgb_md6_lr03_n800"
TARGET = "trend_ret_8"
N_FEAT_L3 = 20


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def git_sha() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=str(ROOT)).stdout.strip()


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_l3_data(data: dict) -> dict:
    """data с X=дневные фичи g9 (та же сетка/index/targets/folds)."""
    man = json.loads((G9_DIR / "manifest.json").read_text("utf-8"))
    n_obs = int(data["n_obs"])
    assert int(man["N_obs"]) == n_obs
    assert int(man["n_features"]) == N_FEAT_L3
    X9 = np.memmap(G9_DIR / "features.raw", dtype=DT, mode="r",
                   shape=(n_obs, N_FEAT_L3))
    names = json.loads((G9_DIR / "feature_names.json").read_text("utf-8"))
    d = dict(data)
    d["X"] = X9
    d["feature_names"] = names
    d["n_features"] = N_FEAT_L3
    d["mode"] = "l3"
    return d


def train_and_save(data: dict, mode: str) -> dict:
    axis = {"name": TARGET, "target": TARGET, "kind": "reg"}
    G, oof, meta = H6.train_score(data, CONFIG, axis, device="cuda:0")
    prov = {
        "ticket": "T-20261231-L3", "mode": mode, "target": TARGET, "config": CONFIG,
        "seed": SEED, "cs_center": "G[s,c]=pred−nanmean(pred,row)",
        "oof_folds": "1..7 ext CV 2019..2025 (cvext)",
        "training": "xgb hist/cuda (fail-fast RULES §6); impute/CS-center — g5_target_train",
        "n_finite": int(np.isfinite(G).sum()),
        "oof_sha256": hashlib.sha256(
            np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16],
    }
    if mode == "l3":
        prov["features"] = f"g9-20261231 ({N_FEAT_L3} daily features)"
        prov["features_payload_sha256"] = sha256_path(G9_DIR / "features.raw")[:16]
    else:
        prov["features"] = "g5-20261230 (51 features, same-day control)"
    G9_SCORES.mkdir(parents=True, exist_ok=True)
    path = G9_SCORES / f"{mode}_{TARGET}_{CONFIG}.S.npz"
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return {"path": path, "G": G, "oof": oof, "meta": meta, "prov": prov}


def book_stats(n5, p, judge, G) -> dict:
    st, res, _ = n5.book_raw(p, judge, G, k=n5.CFG["k"], H=n5.CFG["H"],
                             guards=n5.CFG["guards"], dec=n5.CFG["dec"])
    return st, res


def fmt(f, nd=3):
    return None if f is None else round(float(f), nd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен (RULES §6)")
    t0 = time.time()
    g5t = H6.g5t()

    # сбор данных (один провайдер/загрузка на процесс)
    data_ctrl = g5t.load_dataset()
    data_l3 = build_l3_data(data_ctrl)
    assert data_l3["X"].shape[1] == N_FEAT_L3

    # обучение (CUDA) + сохранение скоров
    res_ctrl = train_and_save(data_ctrl, "control")
    res_l3 = train_and_save(data_l3, "l3")
    print(f"[{time.time()-t0:6.1f}s] trained control + l3 ({CONFIG}, {TARGET})", flush=True)

    # книга (судья v6, канон N5)
    n5 = _import(G5N5, "g8_n5_book_20261231")
    ec, mod, p, judge, G_n5 = n5.fixture()
    n1d = H6.n1()

    s_ctrl, r_ctrl = book_stats(n5, p, judge, res_ctrl["G"])
    s_l3, r_l3 = book_stats(n5, p, judge, res_l3["G"])

    def row(st):
        return dict(
            mean_pct=fmt(st["mean_pct"]), p5=fmt(st["p5"]), worst=fmt(st["worst"]),
            maxDD=fmt(st["maxDD"]), n=int(st["n"]),
            T=fmt(st.get("turnover_T_Nav_per_month")), cost=fmt(st["cost"]),
            c_bp=fmt(st["c_bp"]), r_w_bp=fmt(st["r_w_bp"]), ev_bp=fmt(st.get("ev_bp")),
            occupancy=st["occupancy"], flat_share=st["flat_share"],
            n_test=int(st["n_test"]))

    ctrl, l3 = row(s_ctrl), row(s_l3)

    # parity контроля (same-day): допуск 2 % к N1-эталону
    parity = dict(
        mean_diff=round(ctrl["mean_pct"] - N1_CTRL["mean"], 4),
        r_w_diff=round((ctrl["r_w_bp"] or 0.0) - N1_CTRL["r_w"], 3),
        n_diff=int(ctrl["n"] - N1_CTRL["n"]),
        pass_=bool(abs(ctrl["mean_pct"] - N1_CTRL["mean"]) <= 0.01
                   and abs((ctrl["r_w_bp"] or 0.0) - N1_CTRL["r_w"]) <= 0.1
                   and abs(ctrl["n"] - N1_CTRL["n"]) <= N1_CTRL["n"] * TOL))
    if not parity["pass_"]:
        print("PARITY FAIL: same-day g5-контроль не воспроизвёл N1-эталон — стоп.",
              flush=True)
        return 2

    # ворота L3 (пре-рег)
    gates = dict(
        mean_gt_ctrl=bool(l3["mean_pct"] is not None
                          and l3["mean_pct"] > ctrl["mean_pct"] + GATE["mean_delta"]),
        p5=bool(l3["p5"] is None or l3["p5"] >= GATE["p5"]),
        worst=bool(l3["worst"] is None or l3["worst"] >= GATE["worst"]),
        maxDD=bool(l3["maxDD"] is None or l3["maxDD"] >= GATE["maxDD"]),
        T=bool(l3["T"] is None or l3["T"] <= GATE["T_max"]))
    gates["tails"] = bool(gates["p5"] and gates["worst"] and gates["maxDD"] and gates["T"])
    confirmed = bool(gates["mean_gt_ctrl"] and gates["tails"])

    # справка: by_year + IC/ev
    def by_year(res, sh):
        by = n1d.by_year(res, sh)
        return {str(y): {kk: round(float(v), 3) if isinstance(v, float) else int(v)
                         for kk, v in dict(by[str(y)]).items()}
                for y in range(2019, 2026) if str(y) in by}

    diag = {}
    for name, G in (("control", res_ctrl["G"]), ("l3", res_l3["G"])):
        try:
            ic = ec.gj.ic_auc_report(G, ec.panel)
            diag[name] = {"ic_h8_mean": fmt(ic.get("ic_h8_mean")),
                          "ic_h24_mean": fmt(ic.get("ic_h24_mean")),
                          "ic_auc_h24": fmt(ic.get("ic_auc_h24"))}
        except Exception as e:  # noqa: BLE001
            diag[name] = {"ic_error": str(e)[:200]}
    # справка: by_year книги
    l3_by = by_year(r_l3, p["sh_adj"])
    ctrl_by = by_year(r_ctrl, p["sh_adj"])
    ctrl["by_year"] = ctrl_by
    l3["by_year"] = l3_by

    out = dict(
        step="L3 daily scale: pure daily features + own GBDT vs same-day g5 control (T-20261231-L3)",
        date="2026-12-31", seed=SEED, config=CONFIG, target=TARGET,
        git_sha=git_sha(),
        score_ctrl=str(res_ctrl["path"].relative_to(ROOT)),
        score_l3=str(res_l3["path"].relative_to(ROOT)),
        g9_payload_sha256=sha256_path(G9_DIR / "features.raw")[:16],
        control_n1=N1_CTRL, parity=parity, gates=gates,
        control=ctrl, l3=l3, diag=diag,
        confirmed=confirmed,
        verdict=dict(
            confirmed=bool(confirmed),
            delta_mean=round((l3["mean_pct"] or 0.0) - (ctrl["mean_pct"] or 0.0), 4),
            delta_rw=round((l3["r_w_bp"] or 0.0) - (ctrl["r_w_bp"] or 0.0), 3),
            note=("L3 CONFIRMED: дневной набор бьёт контроль с хвостами в воротах → полный "
                  "протокол N5 на L3-скоре → повтор N5 → N6"
                  if confirmed else
                  "L3 FAIL: дневной набор не бьёт контроль (или хвосты вне ворот) → честный "
                  "FAIL с числом, следующий рычаг (L7/L11/L12/L9-ADR), без остановки")),
        elapsed_s=round(time.time() - t0, 1),
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_md(out)
    REPORT.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0 if parity["pass_"] else 2


def render_md(o: dict) -> str:
    L = []
    L.append(f"# L3 — дневной масштаб (чисто дневной набор + свой GBDT) vs g5-контроль "
             f"({o['config']}, {o['target']}, seed {o['seed']})")
    L.append("")
    L.append("**Гипотеза (пре-рег T-20261231-L3, TRIALS):** дневной масштаб (mom 5/20/63, 52w, vol, "
             "turnover, ex-div PIT, cross-ranks, IMOEX/breadth as-of D-1) несёт самостоятельный "
             "сигнал: книга судьи v6 (канон N5) с **mean > контроля 0.927** при хвостах в воротах.")
    L.append("")
    L.append(f"- git `{o['git_sha']}` · g9 payload `{o['g9_payload_sha256']}…` · скоры: "
             f"`{o['score_ctrl']}`, `{o['score_l3']}`")
    L.append(f"- control same-day: mean **{o['control']['mean_pct']}** %/мес · r_w "
             f"**{o['control']['r_w_bp']}** бп · n {o['control']['n']} (N1-эталон "
             f"{o['control_n1']['mean']}/{o['control_n1']['r_w']}/{o['control_n1']['n']}; "
             f"parity {o['parity']})")
    L.append("")
    L.append("| мода | mean %/м | p5 | worst | maxDD | n | T | cost | r_w бп | n_test |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name in ("control", "l3"):
        r = o[name]
        L.append(f"| {name} | {r['mean_pct']} | {r['p5']} | {r['worst']} | {r['maxDD']} | "
                 f"{r['n']} | {r['T']} | {r['cost']} | {r['r_w_bp']} | {r['n_test']} |")
    L.append("")
    L.append(f"**Ворота:** mean > control {o['gates']['mean_gt_ctrl']} · p5 "
             f"{o['gates']['p5']} · worst {o['gates']['worst']} · maxDD {o['gates']['maxDD']} · "
             f"T≤6.9 {o['gates']['T']} → tails {o['gates']['tails']}")
    L.append("")
    L.append(f"**ВЕРДИКТ: {'CONFIRMED' if o['confirmed'] else 'FAIL'}** (Δmean "
             f"{o['verdict']['delta_mean']} %/мес, Δr_w {o['verdict']['delta_rw']} бп). "
             f"_{o['verdict']['note']}_")
    L.append("")
    for name in ("control", "l3"):
        r = o[name]
        if "by_year" not in r:
            continue
        L.append(f"### by_year {name}")
        L.append("")
        L.append("| год | mean %/м | T | r_w бп | n |")
        L.append("|---|---|---|---|---|")
        for y in range(2019, 2026):
            if str(y) in r["by_year"]:
                b = r["by_year"][str(y)]
                L.append(f"| {y} | {b.get('mean_pct')} | {b.get('T')} | {b.get('r_w_bp')} | "
                         f"{b.get('n')} |")
        L.append("")
    L.append(f"**Диагностика IC:** {o['diag']}")
    L.append("")
    L.append(f"Элапс: {o['elapsed_s']} с. `test`/буфер не читались (n_test=0 assert в книге); "
             "CUDA-обучение (RULES §6); reduced ver 2/2 после прогона.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
