r"""N4a (PLAN-20261230 «SIGNAL-RESET» rev.3, T-20261230-N4) — таргеты под деньги (GBDT).

Производные риск-нормализованные таргеты ``ret/σ_trailing`` (датасет ``g8-20261230``)
и квантильные головы на существующей GBDT-таблице g5 (51 фича), обучение на cvext-фолдах
``g5-20261230-cvext``, оценка на канон-книге судьи **v6** (k=4/H=24/dec 0.65/floor −2 %/
guards=1) — ровно протокол N2/N3 (``g6_train_eval_20261230``/``g6_n1_decay_20261230``),
чтобы цифры были сопоставимы со всем планом (контроль 0.927/36.41).

Оси (kind:target):
  * reg:ret_net_h24   — прямой денежный горизонт h24 (не мерился в G5-target);
  * reg:ret_sigma_h24 — риск-нормализованный, σ_trailing = rv_60·√hh, floor 1e-3·√hh (ОСНОВНОЙ);
  * reg:ret_sigma_h8 / reg:ret_sigma_h4 — горизонт-скан;
  * qu:ret_net_h24@0.10/0.50/0.90 — квантильные головы (reg:quantileerror);
  * reg:trend_ret_8 — same-day контроль (= N1 0.927/36.41 бит-в-бит).

Тренировка: GBDT XGBoost CUDA (xgb_md6_lr03, xgb_md6_lr03_n800), early-stop 30, rmse
(quantile — ``quantile``), fold_stats/impute (train-median, ровно g5_target_train).
OOF → build_g_matrix → cs_center → G (frozen протокол). Скоры — reports/_ver_a1_g8-scores/.

Оценка: EvalContext (v6) по каждому .S.npz — by_year, IC8/IC24, эпохи 19–23/24–25, top-1.
Δ против same-day контроля (trend_ret_8 n800) — mean/r_w на ALL и 2024–25.
Диагностика квант: покрытие OOF q10/q50/q90 (доля реализаций ≤ предсказанной головы).

Запреты: test/буфер не читаются (n_test=0, assert ≤ 2025-04-23); require_cuda; dividend-adjusted.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag\\g8_n4a_train_eval_20261230.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

SEED = 20261230
DT = np.float32

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
CVEXT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"
G8_DIR = ROOT / "data/processed/datasets/g8-20261230"
SCORES_DIR = ROOT / "reports/_ver_a1_g8-scores"
REPORT_STEM = "reports/g8-n4a-20261230"
CTRL_REPORT_STEM = "reports/g8-n4a-control-20261230"

G5T_CHECK_SCORE = ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz"
EXPECTED_N1_N800 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276,
                        per_year_mean=[-0.597, 0.809, 2.988, -0.265, 1.242, -0.854, 6.128])
TOL = 0.02

CONFIGS = {
    "xgb_md6_lr03": dict(max_depth=6, eta=0.03, min_child_weight=200,
                         n_estimators=400, subsample=0.8, colsample_bytree=0.8),
    "xgb_md6_lr03_n800": dict(max_depth=6, eta=0.03, min_child_weight=200,
                              n_estimators=800, subsample=0.8, colsample_bytree=0.8),
}
# (name, kind, target, quantile_alpha)
AXES = [
    ("ret_net_h24", "reg", "ret_net_h24", None),
    ("ret_sigma_h24", "reg", "ret_sigma_h24", None),
    ("ret_sigma_h8", "reg", "ret_sigma_h8", None),
    ("ret_sigma_h4", "reg", "ret_sigma_h4", None),
    ("ret_net_h24_q90", "qu", "ret_net_h24", 0.90),
    ("ret_net_h24_q50", "qu", "ret_net_h24", 0.50),
    ("ret_net_h24_q10", "qu", "ret_net_h24", 0.10),
    ("trend_ret_8", "reg", "trend_ret_8", None),   # control
]
G8_NAMES = ["ret_sigma_h4", "ret_sigma_h8", "ret_sigma_h24"]
RET_REF = "ret_net_h24"          # реализация для покрытия квантилей


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_g5t = None
_g6e = None


def g5t():
    global _g5t
    if _g5t is None:
        _g5t = load_module(ROOT / "scripts/diag/g5_target_train_20261230.py",
                           "g5_target_train_20261230")
    return _g5t


def g6e():
    global _g6e
    if _g6e is None:
        _g6e = load_module(ROOT / "scripts/diag/g6_train_eval_20261230.py",
                           "g6_train_eval_20261230")
    return _g6e


# ---------------------------------------------------------------------------
# данные: g5 + расширенные таргеты из g8 (combined, без записи в frozen)
# ---------------------------------------------------------------------------

def build_data() -> dict:
    data = g5t().load_dataset()
    man = json.loads((DATASET_DIR / "manifest.json").read_text("utf-8"))
    n, nt = int(man["N_obs"]), int(man["n_targets"])
    ext = np.memmap(G8_DIR / "ext_targets.raw", dtype="float32", mode="r",
                    shape=(n, len(G8_NAMES)))
    Y = np.asarray(data["Y"][:, :], dtype=DT)
    Yc = np.hstack([Y, np.asarray(ext[:, :], dtype=DT)])     # (n, nt+3)
    data = dict(data)
    data["Y"] = Yc
    data["target_names"] = list(data["target_names"]) + G8_NAMES
    data["n_targets"] = int(nt) + len(G8_NAMES)
    data["g8_payload_sha256"] = json.loads((G8_DIR / "manifest.json").read_text("utf-8"))[
        "payload_sha256"]
    return data


def quantile_coverage(oof: np.ndarray, data: dict, axis_name: str, alpha: float) -> dict:
    """Доля реализаций (ret_net_h24) ≤ предсказанной кванты на OOF; идеал = alpha."""
    i_ret = data["target_names"].index(RET_REF)
    real = np.asarray(data["Y"][:, i_ret], dtype=np.float64)
    ok = np.isfinite(oof) & np.isfinite(real)
    if int(ok.sum()) == 0:
        return {"n": 0, "coverage": None, "ideal": alpha}
    cov = float(np.mean(real[ok] <= oof[ok]))
    return {"n": int(ok.sum()), "coverage": round(cov, 4), "ideal": alpha}


# ---------------------------------------------------------------------------
# обучение одной оси (reg через g5t.score_axis; quantile — локальная ветка)
# ---------------------------------------------------------------------------

def run_xgb_quantile(Xfit, yfit, Xstop, ystop, Xev, cfg, alpha) -> tuple[np.ndarray, int]:
    from xgboost import XGBRegressor
    p = g5t()._xgb_base_params(cfg, "reg:quantileerror", "quantile",
                               params_extra={"quantile_alpha": float(alpha)})
    p["early_stopping_rounds"] = g5t().XGB_EARLY_STOP if len(Xstop) >= 50 else None
    m = XGBRegressor(**p)
    m.fit(Xfit, yfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict(Xev)
    return np.asarray(pred, dtype=np.float64), n_best


def score_axis_quantile(data, cfg, axis, device) -> tuple[np.ndarray, dict]:
    """OOF quantile-оси — зеркалит рег-ветку g5t.score_axis (те же impute/folds)."""
    G5T = g5t()
    X, folds = data["X"], data["folds"]
    oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
    meta: dict = {"folds": {}, "n_best": {}}
    alpha = float(axis[3])
    t0 = time.time()
    for f in range(1, 8):
        tr, ev = folds[f]["train"], folds[f]["eval"]
        ytr = G5T.axis_target(data, axis_dict(axis), tr)
        yev = G5T.axis_target(data, axis_dict(axis), ev)
        keep = np.isfinite(ytr)
        tr_ok = tr[keep]
        ytr_ok = ytr[keep]
        st = G5T.fold_stats(X[tr_ok])
        Xtr = G5T.impute(X[tr_ok], st)
        fit_id = np.flatnonzero(np.isin(tr_ok, folds[f]["fit"]))
        stop_id = np.flatnonzero(np.isin(tr_ok, folds[f]["stop"]))
        Xfit, Xstop = Xtr[fit_id], Xtr[stop_id]
        yfit, ystop = ytr_ok[fit_id], ytr_ok[stop_id]
        ok_fit = np.isfinite(yfit)
        ok_stop = np.isfinite(ystop)
        Xfit, yfit = Xfit[ok_fit], yfit[ok_fit]
        Xstop, ystop = Xstop[ok_stop], ystop[ok_stop]
        Xev = G5T.impute(X[ev], st)
        pred, n_best = run_xgb_quantile(Xfit, yfit, Xstop, ystop, Xev, cfg, alpha)
        oof[ev] = pred
        meta["folds"][f] = {"n_fit": int(len(fit_id)), "n_stop": int(len(stop_id)),
                            "n_eval": int(len(ev)),
                            "n_best": n_best,
                            "n_drop_nan_target":
                                int((~ok_fit).sum()) + int((~ok_stop).sum())}
        meta["n_best"][f] = n_best
    meta["elapsed_s"] = round(time.time() - t0, 2)
    return oof, meta


def axis_dict(axis: tuple) -> dict:
    return {"name": axis[0], "target": axis[2], "kind": "reg", "alpha": axis[3]}


def train_score_axis(data, cfg_tag, axis) -> tuple[np.ndarray, np.ndarray, dict]:
    """OOF + G (cs-centered) + meta для оси×конфиг (reg или quantile)."""
    G5T = g5t()
    cfg = dict(cls="R2", model="xgb", tag=str(cfg_tag), **CONFIGS[cfg_tag])
    if axis[1] == "qu":
        oof, meta = score_axis_quantile(data, cfg, axis, "cuda:0")
    else:
        ax = {"name": axis[0], "target": axis[2], "kind": "reg"}
        oof, meta = G5T.score_axis(data, cfg, ax, "cuda:0")
    S = G5T.build_g_matrix(oof, data["slot_row"], data["name_col"])
    G = G5T.cs_center(S)
    return oof, G, meta


def save_score(axis_name: str, cfg_tag: str, G, oof, prov_extra: dict) -> Path:
    safe = f"{axis_name}_{cfg_tag}"
    path = SCORES_DIR / f"{safe}.S.npz"
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    prov = {"ticket": "T-20261230-N4", "axis": axis_name, "config": cfg_tag,
            "seed": SEED,
            "cs_center": "G[s,c]=pred−nanmean(pred,row)",
            "oof_folds": "1..7 ext CV 2019..2025 (cvext)",
            "n_finite": int(np.isfinite(G).sum()),
            "oof_sha256": hashlib.sha256(
                np.asarray(oof, dtype=np.float64).tobytes()).hexdigest()[:16]}
    prov.update(prov_extra)
    np.savez(path, G=np.asarray(G, dtype=np.float64),
             oof=np.asarray(oof, dtype=np.float64),
             provenance=json.dumps(prov, ensure_ascii=False))
    return path


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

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


def _within(a, e, tol) -> bool:
    if a is None or e is None:
        return False
    if abs(e) < 1e-9:
        return abs(a) < tol
    return abs(a - e) <= tol * abs(e)


def _nvidia() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"name": parts[0], "mem_total_mb": float(parts[1]),
                "mem_used_mb": float(parts[2]), "util_pct": float(parts[3])}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def _nvidia_used_mb() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True)
        return float(out.stdout.strip().split(",")[0].strip())
    except Exception:  # noqa: BLE001
        return 0.0


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def ic_all(row: dict) -> float | None:
    vals = [v["ic_mean"] for y, v in row["ic24"].items() if v.get("ic_mean") is not None]
    if not vals:
        return None
    return round(float(np.mean(vals)), 5)


def write_reports(rows, delta_meta, data, evaluator, coverage, runtime,
                  control_tag, json_path: Path, md_path: Path):
    vd = {"control": control_tag, "control_ok": delta_meta["control_ok"],
          "control_same_day_bit": delta_meta["control_same_day_bit"]}
    L = [
        "# N4a — таргеты под деньги (GBDT): ret/σ_trailing + квантили (T-20261230-N4)",
        "",
        f"- Датасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · {data['n_obs']} obs"
        f" × {data['n_features']} фич · max-day ≤ 2025-04-23 · n_test=0 · cvext `{data['cvext_payload_sha256'][:12]}…`.",
        f"- Расширенные таргеты `g8-20261230` payload `{data['g8_payload_sha256'][:12]}…` "
        f"(`ret_sigma_hh = ret_net_hh / max(rv_60·√hh, 1e-3·√hh)` из frozen g5-колонок).",
        f"- Оценка — судья **v6** (k=4/H=24/dec 0.65/floor −2 %/guards=1, `g6_n1_decay`), "
        f"протокол N2/N3. GPU `{runtime.get('gpu_name')}` · seed {SEED} · "
        f"всего {runtime.get('total_elapsed_s')} с · VRAM peak {runtime.get('peak_mb')} МБ.",
        "- Контроль (same-day `trend_ret_8:xgb_md6_lr03_n800`):"
        f" **{delta_meta['control_ok_string']}** — mean {delta_meta['control_actual_mean']},"
        f" r_w {delta_meta['control_actual_rw']} · байт-равенство N1: **{delta_meta['control_same_day_bit']}**.",
        "",
        "| ось:конфиг | kind | mean %/мес | r_w бп | T | n | maxDD | IC h24 all | 19–23 r_w / IC24 | 24–25 r_w / IC24 | top1 rw 2024/2025 |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for tag in sorted(rows):
        r = rows[tag]
        st = r["stats"]
        eb = r["epoch"]
        early, late = eb["early_2019_2023"], eb["late_2024_2025"]
        t1 = r["top1"]
        kind = "qu" if tag.startswith("ret_net_h24_q") else "reg"
        L.append(
            f"| {tag} | {kind} | {st['mean_pct']} | {st['r_w_bp']} | "
            f"{st['turnover_T_Nav_per_month']} | {st['n']} | {st['maxDD']} | "
            f"{ic_all(r)} | {early.get('r_w_bp')} / {early.get('ic_h24_mean')} | "
            f"{late.get('r_w_bp')} / {late.get('ic_h24_mean')} | "
            f"{t1['rw_2024']} / {t1['rw_2025']} |")
    L += ["",
          "### Δ против same-day контроля `trend_ret_8:xgb_md6_lr03_n800` (r_w 36.41 / mean 0.927)",
          "",
          "| ось:конфиг | Δmean %/мес | Δr_w ALL бп | Δr_w 24–25 бп | ΔIC24 ALL | ΔIC24 24–25 | превзошёл контроль (ALL ∧ 24–25) |",
          "|---|---:|---:|---:|---:|---:|:---:|"]
    for tag in sorted(delta_meta["delta"]):
        d = delta_meta["delta"][tag]
        beat = (d["d_mean_pct"] is not None and d["d_mean_pct"] > 0
                and d["d_rw_late_bp"] is not None and d["d_rw_late_bp"] > 0)
        L.append(f"| {tag} | {d['d_mean_pct']} | {d['d_rw_all_bp']} | {d['d_rw_late_bp']} | "
                 f"{d['d_ic24_all']} | {d['d_ic24_late']} | {'✓' if beat else '✗'} |")
    if coverage:
        L += ["", "### Покрытие квантильных голов (OOF, реализация ret_net_h24; идеал = α)",
              "", "| ось | α | n | coverage | Δ(α) |", "|---|---|--:|--:|--:|"]
        for tag, d in sorted(coverage.items()):
            L.append(f"| {tag} | {d['ideal']} | {d['n']} | {d['coverage']} | "
                     f"{d.get('delta')} |")
    L += ["", "## Вердикт (ориентир N4, план §N4)", ""]
    beat_tags = [tag for tag in sorted(delta_meta["delta"])
                 if delta_meta["delta"][tag]["d_mean_pct"] and
                 delta_meta["delta"][tag]["d_mean_pct"] > 0 and
                 delta_meta["delta"][tag]["d_rw_late_bp"] and
                 delta_meta["delta"][tag]["d_rw_late_bp"] > 0]
    L.append(f"- {len(beat_tags)} новая ось(ей) превзошли контроль по mean>0 и r_w 24–25>0: "
             f"{', '.join(beat_tags) if beat_tags else '—'}.")
    L.append("- Ориентир N4a: таргет(ы) под деньги на GBDT лучше/равно raw-эталона — числа выше. "
             "NN-геометрия (N4b set transformer) — следующий шаг; N4 не блокирует книгу.")
    L += ["", "## Воспроизведение", "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g8_n4a_train_eval_20261230.py", "```",
          "", "## Runtime",
          "", "```", json.dumps(runtime, ensure_ascii=False, indent=1), "```"]
    md_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(_jsonable(vd)), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--axes", nargs="*", default=[], help="подмножество осей")
    ap.add_argument("--configs", nargs="*", default=[],
                    help="xgb_md6_lr03 / xgb_md6_lr03_n800")
    ap.add_argument("--train-only", action="store_true",
                    help="train+score, без оценки судьёй")
    a = ap.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучения запрещено (RULES §6)")
    device = "cuda:0"

    G5T = g5t()
    G5T.set_determinism()
    data = build_data()
    axes = [ax for ax in AXES if (not a.axes or ax[0] in a.axes)]
    cfg_want = a.configs or list(CONFIGS)
    evaluator = g6e().EvalContext()

    runtime = {"meta": {}}
    t0_all = time.time()
    max_peak_mb = 0.0
    rows: dict = {}
    coverage: dict = {}
    for ax in axes:
        for cfg_tag in cfg_want:
            tag = f"{ax[0]}:{cfg_tag}"
            print(f"=== N4a {tag} ({ax[1]}) ...", flush=True)
            stop = threading.Event()
            peak = {"v": 0.0}

            def _sample():
                while not stop.is_set():
                    peak["v"] = max(peak["v"], _nvidia_used_mb())

            _th = threading.Thread(target=_sample, daemon=True)
            _th.start()
            oof, G, meta = train_score_axis(data, cfg_tag, ax)
            stop.set()
            _th.join(timeout=5.0)
            gpu_peak = round(peak["v"], 1)
            max_peak_mb = max(max_peak_mb, gpu_peak)
            score_path = save_score(ax[0], cfg_tag, G, oof, {
                "target": ax[2], "kind": ax[1],
                "quantile_alpha": ax[3] if ax[1] == "qu" else None})
            if not a.train_only:
                row = evaluator.evaluate(score_path)
            else:
                row = {"eval_skipped": True}
            rows[tag] = row
            if ax[1] == "qu":
                cov = quantile_coverage(oof, data, ax[0], ax[3])
                cov["delta"] = (round(cov["coverage"] - ax[3], 4)
                                if cov["coverage"] is not None else None)
                coverage[tag] = cov
            runtime["meta"][tag] = {
                "train_elapsed_s": meta["elapsed_s"],
                "n_best": meta["n_best"], "n_finite": int(np.isfinite(G).sum()),
                "gpu_peak_mb": gpu_peak, "score_npz": str(score_path.relative_to(ROOT))}
            print(f"... {tag}: n_finite {int(np.isfinite(G).sum())} · "
                  f"train {meta['elapsed_s']} с · GPU-память peak {gpu_peak} МБ", flush=True)

    runtime["gpu0_after"] = _nvidia()
    runtime["total_elapsed_s"] = round(time.time() - t0_all, 1)
    runtime["peak_mb"] = round(max_peak_mb, 1)
    runtime["gpu_name"] = (_nvidia().get("name"))
    runtime["git_sha"] = _git_sha()

    ctrl_tag = "trend_ret_8:xgb_md6_lr03_n800"
    ctrl = rows.get(ctrl_tag, {})
    ctrl_ok = False
    ctrl_bit = False
    if ctrl and not ctrl.get("eval_skipped"):
        exp = EXPECTED_N1_N800
        st = ctrl["stats"]
        ctrl_ok = (_within(st["mean_pct"], exp["mean"], TOL)
                   and _within(st["r_w_bp"], exp["r_w"], TOL)
                   and abs(int(st["n"]) - exp["n"]) <= max(1, TOL * exp["n"]))
        # байт-равенство: oof контроля (мой, same-day) vs frozen N1
        try:
            my_path = SCORES_DIR / "trend_ret_8_xgb_md6_lr03_n800.S.npz"
            a = np.load(my_path)["oof"].astype(np.float64, copy=False)
            b = np.load(G5T_CHECK_SCORE)["oof"].astype(np.float64, copy=False)
            ctrl_bit = bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
        except Exception:  # noqa: BLE001
            ctrl_bit = False
    delta = {}
    if ctrl and not ctrl.get("eval_skipped"):
        ctrl_row = {"mean": ctrl["stats"]["mean_pct"], "r_w": ctrl["stats"]["r_w_bp"],
                    "ic24_all": ic_all(ctrl),
                    "ic24_late": ctrl["epoch"]["late_2024_2025"].get("ic_h24_mean"),
                    "rw_late": ctrl["epoch"]["late_2024_2025"].get("r_w_bp")}
        for tag, r in rows.items():
            if tag == ctrl_tag:
                continue
            def lab(c):
                stats_key = {"mean": "mean_pct", "r_w": "r_w_bp"}[c]
                v, cv = r["stats"][stats_key], ctrl_row[c]
                return None if (v is None or cv is None) else round(float(v - cv), 2)
            delta[tag] = {
                "d_mean_pct": lab("mean"),
                "d_rw_all_bp": lab("r_w"),
                "d_rw_late_bp": (round(float(r["epoch"]["late_2024_2025"].get("r_w_bp") -
                                              ctrl_row["rw_late"]), 2)
                                 if r["epoch"]["late_2024_2025"].get("r_w_bp") is not None
                                 and ctrl_row["rw_late"] is not None else None),
                "d_ic24_all": (round(float(ic_all(r) - ctrl_row["ic24_all"]), 4)
                               if ic_all(r) is not None and ctrl_row["ic24_all"] is not None
                               else None),
                "d_ic24_late": (round(float(r["epoch"]["late_2024_2025"].get("ic_h24_mean") -
                                             ctrl_row["ic24_late"]), 4)
                                if r["epoch"]["late_2024_2025"].get("ic_h24_mean") is not None
                                and ctrl_row["ic24_late"] is not None else None),
            }
    dmeta = {
        "control": ctrl_tag, "control_ok": ctrl_ok,
        "control_same_day_bit": ctrl_bit,
        "control_ok_string": "PASS" if ctrl_ok else "FAIL",
        "control_actual_mean": (ctrl.get("stats", {}).get("mean_pct") if ctrl else None),
        "control_actual_rw": (ctrl.get("stats", {}).get("r_w_bp") if ctrl else None),
        "delta": delta,
    }

    json_path = ROOT / (REPORT_STEM + ".json")
    md_path = ROOT / (REPORT_STEM + ".md")
    write_reports(rows, dmeta, data, evaluator, coverage, runtime, ctrl_tag,
                  json_path, md_path)
    print(json.dumps({"report": str(REPORT_STEM), "control_ok": ctrl_ok,
                      "control_same_day_bit": bool(ctrl_bit),
                      "n_scores": len(rows), "elapsed_s": runtime["total_elapsed_s"],
                      "peak_mb": runtime["peak_mb"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
