r"""L13 — feature-representation reset: риск-нормализованное представление (T-20261231-L13).

Гипотеза (пре-рег TRIALS T-20261231-L13, ДО прогона): канон ``trend_ret_8:GBDT`` (N5, ADR-0077)
выбирает ВОЛАТИЛЬНЫЕ имена (σ отобранных 370 бп против 181 бп по вселенной, sign-hit 50.5 % —
диагноз PLAN-20261230 §0.2), потому что таргет = СЫРОЙ forward-return (``trend_ret_8``): модель
«учится предсказывать волатильность», а не направленный эдж (PLAN §0.5: «нет risk-normalized таргета»).
L13 сбрасывает ПРЕДСТАВЛЕНИЕ: риск-нормализованный таргет (forward-return / собственная RV) и/или
риск-нормализованные фичи (отношения ret/RV). Гипотеза: отделение скора от уровня волатильности имени
сдвигает отбор с «волатильных» на «risk-normalized» имена → IC/mean выше контроля 0.927. Честное
ожидание — FAIL (IC 0.01–0.05 — узкое место, ADR-0081/0082/0083), но закрывает категорию «представление».

Дизайн (фиксирован ДО прогона, никакого выбора под результат):
  - Субстрат: frozen ``g5-20261230`` (payload c0669c94…), cvext fold 1..7 (OOF 2019–2025),
    панель ≤2025-04-23, n_test=0. Протокол idem ``g5_target_train.score_axis`` (PIT train-медиана
    impute, early-stop на stop_f, seed 20261230), модель ``xgb_md6_lr03_n800`` (CUDA, require_cuda).
  - 4 руки — единственная переменная = представление:
      C  контроль/parity:  tar=trend_ret_8, 51 фича        (обязан воспроизвести 0.927/36.41 ±2 %)
      A  таргет-rn:        tar=rn8=trend_ret_8/max(rv_60,1e-4), 51 фича
      B  фичи-rn:          tar=trend_ret_8, 51 + 6 фич (r1h_rv60, ron_rv60, rid_rv60, mom5_rv60,
                           mom20_rv60, vwap_rv60; знам. max(rv_60,1e-4), PIT)
      D  таргет+фичи:      tar=rn8, 51 + 6 фич
  - Оценка: судья v6 канон N5 (g8_n5_book.book_raw, k4/H24/dec .65/floor −2%/guards/TP=4SL/rank_gate,
    cost 7.25, risk_cap_nav) + IC h8/h24 (per_year_ic), эпохи 2019–23 vs 2024–25, by-year 7 лет,
    диагностика corr(|G|, rv_60) — «отбор = волатильность» по рукам.

Ворота (пре-рег, строгие/детерминированные, относительные к контролю C): рука CONFIRMED ⇔
mean ≥ mean_C ∧ IC_h24 ≥ IC_h24_C ∧ r_w ≥ r_w_C. CONFIRMED → повтор N5 на лучшей руке → N6 (ADR-0044).
Ни одна рука — FAIL → ADR-0084. test не читается (n_test=0).

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l13_represent_20261231.py [--smoke]
Отчёт: reports/g8-l13-represent-20261231.{json,md}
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
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G5T = ROOT / "scripts/diag/g5_target_train_20261230.py"
G6 = ROOT / "scripts/diag/g6_train_eval_20261230.py"
N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
CANON_SCORE = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"
SCORES_DIR = ROOT / "reports/_ver_a1_l13-scores"
REPORT = ROOT / "reports/g8-l13-represent-20261231"

SEED = 20261231
CFG_XGB = dict(max_depth=6, eta=0.03, min_child_weight=200, n_estimators=800,
               subsample=0.8, colsample_bytree=0.8)
RV_FLOOR = 1e-4                      # знаменатель риск-нормализации (пре-рег, не подбирается)
DERIVED_RATIOS = ("r1h_rv60", "ron_rv60", "rid_rv60", "mom5_rv60", "mom20_rv60", "vwap_rv60")
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276)
TOL = 0.02
GATE = dict(mean=3.0, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9, cost_max=1.0)

# (tag, target_spec, n_feat) — фиксировано ДО прогона (пре-рег)
ARMS = {
    "C": dict(tag="C_ctrl_raw",        target="trend_ret_8", feats="g5_51"),
    "A": dict(tag="A_target_rn",       target="rn8",         feats="g5_51"),
    "B": dict(tag="B_feats_rn",        target="trend_ret_8", feats="g5_51+6rn"),
    "D": dict(tag="D_target_feats_rn", target="rn8",         feats="g5_51+6rn"),
}


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_g5t = _gte = _n5 = None


def g5t():
    global _g5t
    if _g5t is None:
        _g5t = _import(G5T, "g5_target_train_20261230")
    return _g5t


def gte():
    global _gte
    if _gte is None:
        _gte = _import(G6, "g6_train_eval_20261230")
    return _gte


def n5mod():
    global _n5
    if _n5 is None:
        _n5 = _import(N5, "g8_n5_book_20261231")
    return _n5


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
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def _nvidia() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"name": parts[0] if parts else "",
                "mem_used_mb": float(parts[2]) if len(parts) > 2 else None,
                "util_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def build_representations(data: dict) -> dict:
    """X_aug (n_obs,57) float32 (51 frozen + 6 ratio) + t_raw/t_rn (n_obs,) float64 + rv_matrix."""
    X = data["X"]
    fmap = {n: i for i, n in enumerate(data["feature_names"])}
    cols = {k: np.asarray(X[:, fmap[k]], dtype=np.float64) for k in
            ("ret_1h", "ret_overnight", "ret_intraday", "mom_5", "mom_20",
             "vwap_dev", "rv_60")}
    den = np.maximum(cols["rv_60"], RV_FLOOR)          # NaN сохраняется (np.maximum(NaN,x)=NaN)
    ratio_cols = (
        cols["ret_1h"] / den, cols["ret_overnight"] / den,
        cols["ret_intraday"] / den, cols["mom_5"] / den,
        cols["mom_20"] / den, cols["vwap_dev"] / den,
    )
    X_aug = np.empty((data["n_obs"], len(data["feature_names"]) + len(DERIVED_RATIOS)),
                     dtype=np.float32)
    X_aug[:, :len(data["feature_names"])] = np.asarray(X, dtype=np.float32)
    for j, c in enumerate(ratio_cols):
        X_aug[:, len(data["feature_names"]) + j] = np.asarray(c, dtype=np.float32)
    ti = data["target_names"].index("trend_ret_8")
    t_raw = np.asarray(data["Y"][:, ti], dtype=np.float64)
    t_rn = t_raw / den
    # rv_60 как (S,N)-матрица по строкам (как score): для диагностики corr(|G|, rv)
    n_slots = int(data["slot_row"].max()) + 1
    RV = np.full((n_slots, 153), np.nan, dtype=np.float64)
    rows = np.arange(data["n_obs"])
    fin = np.isfinite(cols["rv_60"])
    RV[data["slot_row"][fin], data["name_col"][fin]] = cols["rv_60"][fin]
    return dict(X_aug=X_aug, t_raw=t_raw, t_rn=t_rn, den=den, rv60=cols["rv_60"],
                rv_matrix=RV, fmap=fmap)


def arm_dataset(data: dict, rep: dict, target: str, feats: str) -> dict:
    """data-словарь для score_axis: X (float32) и Y (n_obs,1) под представление руки."""
    if feats == "g5_51":
        X = rep["X_aug"][:, :len(data["feature_names"])]
        fnames = list(data["feature_names"])
    else:
        X = rep["X_aug"]
        fnames = list(data["feature_names"]) + list(DERIVED_RATIOS)
    y = rep["t_raw"] if target == "trend_ret_8" else rep["t_rn"]
    return dict(
        index=data["index"], slot_row=data["slot_row"], name_col=data["name_col"],
        day=data["day"], X=X, Y=y.astype(np.float32).reshape(-1, 1),
        folds=data["folds"], n_features=X.shape[1], n_targets=1, n_obs=int(data["n_obs"]),
        feature_names=fnames, target_names=[target],
        payload_sha256=data["payload_sha256"],
        cvext_payload_sha256=data["cvext_payload_sha256"],
    )


def train_arm(data: dict, target: str, feats: str, device: str) -> tuple[np.ndarray, dict]:
    d = arm_dataset(data, _REP, target, feats)
    cfg = dict(cls="R2", model="xgb", tag="xgb_md6_lr03_n800", **CFG_XGB)
    axis = dict(name=target, target=target, kind="reg")
    oof, meta = g5t().score_axis(d, cfg, axis, device)
    torch.cuda.synchronize()
    S = g5t().build_g_matrix(oof, d["slot_row"], d["name_col"])
    G = g5t().cs_center(S)
    return G, oof, meta


def save_score(tag: str, G: np.ndarray, oof: np.ndarray, target: str, feats: str,
               meta: dict, gpu: dict) -> Path:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path = SCORES_DIR / f"{tag}.S.npz"
    prov = {"ticket": "T-20261231-L13", "arm": tag, "target": target, "feats": feats,
            "seed": SEED, "model": "xgb_md6_lr03_n800",
            "rv_floor": RV_FLOOR, "derived_ratios": list(DERIVED_RATIOS),
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "oof_folds": "1..7 ext CV 2019..2025 (cvext)",
            "n_finite": int(np.isfinite(G).sum()),
            "oof_sha256": hashlib.sha256(
                np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16],
            "gpu": jsonable(gpu), "train_meta": jsonable(meta)}
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return path


def vol_sel_simple(G: np.ndarray, RV: np.ndarray) -> float | None:
    """corr(|G| по конечным ячейкам, rv_60 по тем же (slot,name) ячейкам).

    RV — (S,N)-матрица rv_60 (PIT собственной волатильности), выровнена как G
    (build_g_matrix). Косвенная мера «отбор = волатильность» (PLAN §0.2).
    """
    m = np.isfinite(G) & np.isfinite(RV)
    if m.sum() < 1000:
        return None
    a = np.abs(np.asarray(G, dtype=np.float64))[m]
    v = np.asarray(RV, dtype=np.float64)[m]
    return round(float(np.corrcoef(a, v)[0, 1]), 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="не переобучать руки, чьи .S.npz уже есть (дообучение B/D после смока C/A)")
    a = ap.parse_args(argv)
    if a.smoke:
        # смок: только parity C + таргет-rn A (быстрая проверка харнесса)
        todo = ("C", "A")
    else:
        todo = tuple(ARMS)
    t0 = time.time()
    if not torch.cuda.is_available() and not a.skip_existing:
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучение запрещено (RULES §6)")

    g5t().set_determinism()
    data = g5t().load_dataset()
    panel_max = str(pd.Timestamp(max(pd.Timestamp(d) for d in data["day"])).date())
    assert pd.Timestamp(panel_max) <= pd.Timestamp("2025-04-23"), f"панель > 2025-04-23: {panel_max}"
    assert not (data["index"]["split"] == "test").any(), "test в датасете (запрещено)"
    n_test = 0

    global _REP
    _REP = build_representations(data)
    print(f"obs {data['n_obs']} · panel {panel_max} · n_test={n_test} · "
          f"X_aug {_REP['X_aug'].shape} · target rn8 n_finite "
          f"{np.isfinite(_REP['t_rn']).sum()}", flush=True)

    gpu_before = _nvidia()
    scores: dict[str, Path] = {}
    train_meta: dict[str, dict] = {}
    for arm in todo:
        spec = ARMS[arm]
        tag = spec["tag"]
        p_existing = SCORES_DIR / f"{tag}.S.npz"
        if a.skip_existing and p_existing.is_file():
            scores[arm] = p_existing
            train_meta[arm] = dict(skip=True, n_finite=int(
                np.isfinite(np.load(p_existing)["G"]).sum()))
            print(f"... {tag}: skip-existing ({p_existing.name})", flush=True)
            continue
        tf = time.time()
        print(f"=== L13 train {arm} ({tag}: target={spec['target']}, feats={spec['feats']}) ...",
              flush=True)
        G, oof, meta = train_arm(data, spec["target"], spec["feats"], "cuda:0")
        p = save_score(tag, G, oof, spec["target"], spec["feats"], meta, gpu_before)
        scores[arm] = p
        train_meta[arm] = dict(elapsed_s=round(time.time() - tf, 1),
                               n_finite=int(np.isfinite(G).sum()))
        print(f"... {tag}: n_finite {np.isfinite(G).sum()} · {train_meta[arm]['elapsed_s']}с",
              flush=True)

    # --- оценка всех рук + канон-контроль (судья v6 канон N5) ---
    ctx = gte().EvalContext()
    rows: dict[str, dict] = {}
    paths = {"canon": CANON_SCORE}
    for arm in todo:
        paths[arm] = scores[arm]
    for key, p in paths.items():
        print(f"[eval] {key} ...", flush=True)
        rows[key] = ctx.evaluate(p)

    # --- диагностика отбора (corr |G| vs rv_60) ---
    vol_sel: dict[str, float | None] = {}
    for key, p in paths.items():
        Gp = ctx.gj.load_score_matrix(p, (ctx.panel.n, ctx.panel.m))
        vol_sel[key] = vol_sel_simple(Gp, _REP["rv_matrix"])

    control = rows["canon"]
    c_mean, c_rw = control["stats"]["mean_pct"], control["stats"]["r_w_bp"]
    c_ic24 = gte().ic_all(control, 24)
    c_ic8 = gte().ic_all(control, 8)
    print(f"[control canon] mean {c_mean} · r_w {c_rw} · IC8 {c_ic8} · IC24 {c_ic24} · "
          f"vol_sel {vol_sel['canon']}", flush=True)

    verdicts: dict[str, dict] = {}
    for arm in todo:
        r = rows[arm]
        s = r["stats"]
        v = dict(
            mean=round(float(s["mean_pct"]), 4) if s["mean_pct"] is not None else None,
            r_w=round(float(s["r_w_bp"]), 3) if s["r_w_bp"] is not None else None,
            ic8=gte().ic_all(r, 8), ic24=gte().ic_all(r, 24),
            dmean=round(float(s["mean_pct"]) - c_mean, 4) if s["mean_pct"] is not None else None,
            mean_ge_ctrl=bool(s["mean_pct"] is not None and s["mean_pct"] >= c_mean),
            ic24_ge_ctrl=bool(gte().ic_all(r, 24) is not None and
                              gte().ic_all(r, 24) >= (c_ic24 if c_ic24 is not None else 0.0)),
            rw_ge_ctrl=bool(s["r_w_bp"] is not None and s["r_w_bp"] >= c_rw),
            confirmed=bool(s["mean_pct"] is not None
                           and s["mean_pct"] >= c_mean
                           and gte().ic_all(r, 24) is not None
                           and gte().ic_all(r, 24) >= (c_ic24 if c_ic24 is not None else 0.0)
                           and s["r_w_bp"] is not None and s["r_w_bp"] >= c_rw),
        )
        verdicts[arm] = v
        print(f"[{arm}] mean {s['mean_pct']} · r_w {s['r_w_bp']} · IC8 {v['ic8']} · "
              f"IC24 {v['ic24']} · confirmed {v['confirmed']}", flush=True)

    # --- контроль parity C vs canon (допуск 2 %) ---
    if "C" in rows:
        sc = rows["C"]["stats"]
        got = dict(mean=sc["mean_pct"], r_w=sc["r_w_bp"], n=int(sc["n"]),
                   T=sc["turnover_T_Nav_per_month"])
        parity = bool(abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
                      and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
                      and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
                      and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL)
        print(f"[parity C vs canon] got {got} -> {'PASS' if parity else 'FAIL'} (ожидалось {N1})",
              flush=True)
    else:
        parity = None

    confirmed_any = any(verdicts[a]["confirmed"] for a in todo if a != "C")
    candidate = False  # ворота N5 (mean ≥3.0 и т.д.) проверяются отдельно в повторе N5
    out = dict(
        ticket="T-20261231-L13", wave="L13", phase="feature-representation-reset",
        rv_floor=RV_FLOOR, derived_ratios=list(DERIVED_RATIOS), model="xgb_md6_lr03_n800",
        seed=SEED, n_test=0, panel_max=panel_max,
        gate=dict(mean_ge_ctrl=True, ic24_ge_ctrl=True, rw_ge_ctrl=True),
        control=dict(mean=c_mean, r_w=c_rw, ic8=c_ic8, ic24=c_ic24,
                     n=int(control["stats"]["n"]), T=control["stats"]["turnover_T_Nav_per_month"],
                     vol_sel=vol_sel["canon"]),
        parity_C_vs_canon=parity,
        rows={k: dict(stats=rows[k]["stats"], by_year={
                str(y): {kk: vv for kk, vv in d.items()}
                for y, d in rows[k]["by_year"].items()},
            epoch=rows[k]["epoch"], ic8=rows[k]["ic8"], ic24=rows[k]["ic24"],
            top1=dict(rw_2024=rows[k]["top1"]["rw_2024"],
                      rw_2025=rows[k]["top1"]["rw_2025"])) for k in rows},
        train_meta=train_meta, vol_sel=vol_sel, verdicts=verdicts,
        confirmed_any=confirmed_any, candidate=candidate,
        gpu=gpu_before, git=git_rev(), smoke=bool(a.smoke),
        elapsed_s=round(time.time() - t0, 1),
    )

    json_path = Path(str(REPORT) + ".json")
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1,
                                    default=str), encoding="utf-8")

    # -------- markdown --------
    L: list[str] = []
    A = L.append
    A("# L13 — feature-representation reset: риск-нормализованное представление (T-20261231-L13)")
    A("")
    A(f"- Субстрат: frozen `g5-20261230` (payload {data['payload_sha256'][:12]}…) · "
      f"{data['n_obs']} obs × 51 фича · панель ≤ {panel_max} · n_test=0 · **cvext fold 1..7** "
      f"(OOF 2019–2025). Модель `xgb_md6_lr03_n800` (CUDA). Судья v6 канон N5 "
      f"(k4/H24/dec .65/floor −2%/guards/TP=4SL/rank_gate, cost 7.25).")
    A(f"- Знаменатель риск-нормализации `max(rv_60, {RV_FLOOR})` (rv_60 = own rolling std ret_1h, "
      f"60 баров, PIT). Производные фичи: {', '.join(DERIVED_RATIOS)}.")
    A(f"- git `{out['git']}` · seed {SEED} · GPU `{out['gpu'].get('name')}` · "
      f"{out['elapsed_s']}s.")
    A("")
    A("## 1. Контроль (parity C vs canon)")
    if "C" in rows:
        A(f"**C (retrained, parity):** mean {rows['C']['stats']['mean_pct']} · "
          f"r_w {rows['C']['stats']['r_w_bp']} · n {rows['C']['stats']['n']} · "
          f"T {rows['C']['stats']['turnover_T_Nav_per_month']} — "
          f"**{'PASS' if parity else 'FAIL'}** (ожидалось {N1}, допуск 2 %).")
    A(f"**control (canon `{CANON_SCORE.stem}`):** mean {c_mean} · r_w {c_rw} · "
      f"n {control['stats']['n']} · T {control['stats']['turnover_T_Nav_per_month']} · "
      f"IC8 {c_ic8} · IC24 {c_ic24} · corr(|G|,rv) {vol_sel['canon']}.")
    A("")
    A("## 2. Руки (представление)")
    A("| arm | target | feats | mean %/мес | Δmean | r_w бп | IC8 | IC24 | maxDD | n | T | corr|G|,rv | "
      "mean≥C | IC24≥C | r_w≥C | CONFIRMED |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|:-:|:-:|:-:|")
    for arm in todo:
        r = rows[arm]
        s = r["stats"]
        v = verdicts[arm]
        A(f"| {arm} (`{ARMS[arm]['tag']}`) | {ARMS[arm]['target']} | {ARMS[arm]['feats']} | "
          f"{s['mean_pct']} | {v['dmean']} | {s['r_w_bp']} | {v['ic8']} | {v['ic24']} | "
          f"{s['maxDD']} | {s['n']} | {s['turnover_T_Nav_per_month']} | "
          f"{vol_sel.get(arm, '—')} | {'✓' if v['mean_ge_ctrl'] else '✗'} | "
          f"{'✓' if v['ic24_ge_ctrl'] else '✗'} | {'✓' if v['rw_ge_ctrl'] else '✗'} | "
          f"{'**ДА**' if v['confirmed'] else '—'} |")
    A("")
    A("## 3. Эпохи 2019–23 vs 2024–25 (распад)")
    A("| arm | mean 2019–23 | r_w 2019–23 | IC24 2019–23 | mean 2024–25 | r_w 2024–25 | IC24 2024–25 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for key in ("canon",) + todo:
        eb = rows[key]["epoch"]
        e, t = eb["early_2019_2023"], eb["late_2024_2025"]
        A(f"| {key} | {e['mean_pct']} | {e['r_w_bp']} | {e['ic_h24_mean']} | "
          f"{t['mean_pct']} | {t['r_w_bp']} | {t['ic_h24_mean']} |")
    A("")
    A("## 4. By-year (7 лет, mean %/мес)")
    A("| arm | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("canon",) + todo:
        by = rows[key]["by_year"]
        A(f"| {key} | " + " | ".join(
            str(by.get(str(y), {}).get("mean_pct", "—")) for y in range(2019, 2026)) + " |")
    A("")
    A("## 5. Вердикт")
    for arm in todo:
        v = verdicts[arm]
        A(f"- **{arm}:** mean≥C {'✓' if v['mean_ge_ctrl'] else '✗'} (Δ{v['dmean']}) · "
          f"IC24≥C {'✓' if v['ic24_ge_ctrl'] else '✗'} · r_w≥C {'✓' if v['rw_ge_ctrl'] else '✗'} · "
          f"**CONFIRMED = {'ДА' if v['confirmed'] else 'НЕТ'}**")
    A("")
    A(f"**CONFIRMED_ANY = {'ДА' if confirmed_any else 'НЕТ'}** · CANDIDATE = НЕТ (ворота N5 "
      f"mean≥3.0 — только на повторе N5, если представление подтверждено) · {out['elapsed_s']}s")
    A("")
    A("`test` не читался (n_test=0); ворота из N5 не менялись; при FAIL — следующий рычаг "
      "(закрытие категории «представление» числом, ADR-0084); живая торговля запрещена (G7/G8).")
    A("")
    Path(str(REPORT) + ".md").write_text("\n".join(L), encoding="utf-8")
    print(f"-> {json_path} · confirmed_any={confirmed_any} · candidate={candidate} · "
          f"{out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
