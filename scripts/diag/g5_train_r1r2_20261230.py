r"""G5 (PLAN-20261229 rev.4 §5, ADR-0071, T-20261230-G5) — классы R1 (linear) + R2 (GBDT).

Парад моделей **только R1+R2** на замороженном dividend-adjusted датасете
``g5-20261230`` (payload ``c0669c94…``): существует ли обученный скор ``G``
(напр. = sign(G), сайзинг/конвикшен = |G|), у которого канон-книга judge v5
(``risk_cap_nav=True``) даёт ворота **``r_w ≥ 50 бп ∧ mean > 0``**, устойчиво
OOF, **≥5/7 лет mean>0**?  Ворота зарегистрированы в ``docs/experiments/TRIALS.md``
(T-20261230-G5) ДО прогонов.

Протокол (verbatim TRIALS):
* purged WFCV-8: fold 0 — warm-up (не обучаем); fold f=1..7 — train на
  ``train_f`` (или ``fit_f`` + ранняя остановка на ``stop_f`` для GBDT),
  predict на ``eval_f``; одна и та же сетка на всех folds.
* Целевой — ``ret_net_h8`` (регрессия); ``rank_pct_h8`` — справка (OOF-кор,
  не ворота).
* Признаки — PIT: train-статистики внутрифолдно, NaN заполняются train-медианой
  (train-only), стандартизация для linear; GBDT — median-impute без z-score
  (деревья инвариантны к монотонным сдвигам).
* OOF → ``(20087, 153)`` матрица → CS-центрирование по именам в каждом слоте
  (``G[s,c] = pred − nanmean(pred, axis=1)``) → npz key ``G`` → judge-харнесс
  ``g5_judge_20261230.py`` (score=|G|, sides=sign(G), q85-гейт, маска G3,
  shortable 73).

Классы (DSR: 4 + 2 = 6 триалов, по одному на конфиг):
* R1 linear — ridge α∈{10,1} (torch CUDA, closed form) · elastic-net
  l1_ratio∈{0.9,0.5} (α_total=1.0, GPU FISTA proximal gradient);
* R2 GBDT — XGBoost-CUDA ``tree_method=hist``: (md6/η.03/mcw200/n400) и
  (md4/η.05/mcw300/n300), subsample 0.8.

Запреты: ``test``/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert);
val не трогается при подборе/ранней остановке (stop-срез — ВНУТРИ train);
тихий CPU-обучения запрещён (require_cuda fail-fast, RULES §6); seed 20261230
фиксирован; в отчёт — GPU-часы/VRAM/utilization (nvidia-smi + torch.cuda).

Запуск (реально, без коммита — коммитит оркестратор):
    .\scripts\run.ps1 scripts\diag\g5_train_r1r2_20261230.py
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

SEED = 20261230
DT = np.float32

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
N_SLOTS, N_NAMES = 20087, 153
TARGET_MAIN = "ret_net_h8"
TARGET_REF = "rank_pct_h8"

# --- конфиги (DSR: каждый = один триал; TRIALS T-20261230-G5) -----------------
R1_RIDGE_ALPHAS = (10.0, 1.0)
R1_ELASTIC = ({"l1_ratio": 0.9, "alpha": 1.0}, {"l1_ratio": 0.5, "alpha": 1.0})
R2_XGB = (
    dict(name="xgb_md6_lr03", max_depth=6, eta=0.03, min_child_weight=200,
         n_estimators=400, subsample=0.8, colsample_bytree=0.8),
    dict(name="xgb_md4_lr05", max_depth=4, eta=0.05, min_child_weight=300,
         n_estimators=300, subsample=0.8, colsample_bytree=0.8),
)
XGB_EARLY_STOP = 30
XGB_EVAL_METRIC = "rmse"


def _configs() -> list[dict]:
    out = []
    for alpha in R1_RIDGE_ALPHAS:
        out.append(dict(cls="R1", model="ridge", alpha=float(alpha),
                        tag=f"r1_ridge_a{float(alpha):g}"))
    for e in R1_ELASTIC:
        out.append(dict(cls="R1", model="elastic", l1_ratio=float(e["l1_ratio"]),
                        alpha=float(e["alpha"]),
                        tag=f"r1_el_{str(float(e['l1_ratio'])).replace('.', '')}"))
    for x in R2_XGB:
        out.append(dict(cls="R2", model="xgb", tag=str(x["name"]),
                        **{k: v for k, v in x.items() if k != "name"}))
    return out


def nvidia_smi() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True)
        parts = [p.strip() for p in out.stdout.split(",")]
        return {"line": out.stdout.strip(),
                "name": str(parts[0]) if len(parts) else "",
                "mem_total_mb": float(parts[1]) if len(parts) > 1 else None,
                "mem_used_mb": float(parts[2]) if len(parts) > 2 else None,
                "util_pct": float(parts[3]) if len(parts) > 3 else None}
    except Exception:  # noqa: BLE001
        return {"line": "nvidia-smi unavailable"}


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def set_determinism() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:  # noqa: BLE001  (некоторые сборки не дают хард-режим)
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# загрузка frozen-датасета (read-only; в data/processed/datasets НЕ пишем)
# ---------------------------------------------------------------------------

def load_dataset() -> dict:
    if not (DATASET_DIR / "manifest.json").is_file():
        raise FileNotFoundError(f"датасет не найден: {DATASET_DIR} (г5 должен быть собран)")
    idx = pd.read_parquet(DATASET_DIR / "index.parquet")
    man = json.loads((DATASET_DIR / "manifest.json").read_text("utf-8"))
    n_obs = int(man["N_obs"])
    X = np.memmap(DATASET_DIR / "features.raw", dtype=DT, mode="r",
                  shape=(n_obs, int(man["n_features"])))
    Y = np.memmap(DATASET_DIR / "targets.raw", dtype=DT, mode="r",
                  shape=(n_obs, int(man["n_targets"])))
    fz = np.load(DATASET_DIR / "fold_indices.npz")
    tgt = json.loads((DATASET_DIR / "target_names.json").read_text("utf-8"))
    i_main, i_ref = tgt.index(TARGET_MAIN), tgt.index(TARGET_REF)
    folds = {f: {k: fz[f"{k}_{f}"] for k in ("train", "fit", "stop", "eval")}
             for f in range(1, 8)}
    day = pd.to_datetime(idx["day"])
    assert day.max() <= pd.Timestamp("2025-04-23 23:00"), "test/буфер прочитан (запрещено)"
    assert not (idx["split"] == "test").any(), "test в датасете (запрещено)"
    return dict(
        index=idx,
        slot_row=idx["slot_row"].to_numpy(np.int64),
        name_col=idx["name_col"].to_numpy(np.int64),
        day=day.to_numpy(dtype="datetime64[ns]"),
        X=X, Y=Y, folds=folds,
        i_main=int(i_main), i_ref=int(i_ref),
        n_features=int(man["n_features"]), n_targets=int(man["n_targets"]),
        n_obs=n_obs, target_main=TARGET_MAIN, target_ref=TARGET_REF,
        feature_names=json.loads((DATASET_DIR / "feature_names.json").read_text("utf-8")),
        target_names=tgt, payload_sha256=man["payload_sha256"],
    )


# ---------------------------------------------------------------------------
# preprocess (PIT, train-only)
# ---------------------------------------------------------------------------

def fold_stats(Xtr: np.ndarray) -> dict:
    """Train-статистики одного фолда: медиана (impute), mean/std (z-score)."""
    Xtr = np.asarray(Xtr, dtype=np.float64)
    med = np.nanmedian(Xtr, axis=0)
    mean = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    med = np.where(np.isfinite(med), med, 0.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return {"med": med, "mean": mean, "std": sd}


def impute_std(X: np.ndarray, st: dict) -> np.ndarray:
    """NaN → train-медиана, затем z-score (linear-путь). Возвращает float32."""
    Xo = np.asarray(X, dtype=np.float64)
    if not np.isfinite(Xo).all():
        Xo = np.where(np.isfinite(Xo), Xo, st["med"])
    Xo = (Xo - st["mean"]) / st["std"]
    return Xo.astype(np.float32)


def impute(X: np.ndarray, st: dict) -> np.ndarray:
    """NaN → train-медиана без z-score (GBDT-путь). Возвращает float32."""
    Xo = np.asarray(X, dtype=np.float64)
    if not np.isfinite(Xo).all():
        Xo = np.where(np.isfinite(Xo), Xo, st["med"])
    return Xo.astype(np.float32)


# ---------------------------------------------------------------------------
# R1 linear — torch CUDA double
# ---------------------------------------------------------------------------

def ridge_weights(X: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    """Closed-form ridge: (XᵀX + αI)⁻¹ Xᵀy. X, y — CUDA float64."""
    XtX = X.t() @ X
    Xty = X.t() @ y
    A = XtX + alpha * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    return torch.linalg.solve(A, Xty)


def fista_elastic(X: torch.Tensor, y: torch.Tensor, alpha: float,
                  l1_ratio: float, n_iter: int = 4000, tol: float = 1e-10) -> torch.Tensor:
    """GPU FISTA proximal gradient:
    0.5‖Xw−y‖² + λ₁‖w‖₁ + 0.5·λ₂‖w‖₂², λ₁=alpha·l1, λ₂=alpha·(1−l1)
    (скоуп = sklearn ElasticNet). Детерминированно (без RNG), double."""
    lam1 = float(alpha * l1_ratio)
    lam2 = float(alpha * (1.0 - l1_ratio))
    XtX = X.t() @ X
    Xty = X.t() @ y
    L = torch.linalg.eigvalsh(XtX)[-1].clamp_min(1e-8)          # Lipshits-скейл
    step = 1.0 / L
    w = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    z = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    tk = 1.0
    for _ in range(int(n_iter)):
        x = z - step * (XtX @ z - Xty)                            # градиентный шаг
        w_new = torch.sign(x) * torch.clamp(torch.abs(x) - lam1 * step, min=0.0) \
            / (1.0 + lam2 * step)                                 # proximal (soft+L2)
        tk_new = (1.0 + np.sqrt(1.0 + 4.0 * tk * tk)) / 2.0       # Nesterov
        z = w_new + ((tk - 1.0) / tk_new) * (w_new - w)
        tk = tk_new
        if float((w_new - w).abs().max()) < tol:
            w = w_new
            break
        w = w_new
    return w.detach()


def predict_linear(Xeval: torch.Tensor, w: torch.Tensor) -> np.ndarray:
    return (Xeval @ w).detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# R2 GBDT — XGBoost CUDA (hist), early-stop на внутри-train стоп-срезе
# ---------------------------------------------------------------------------

def _xgb_params(cfg: dict) -> dict:
    return dict(
        max_depth=int(cfg["max_depth"]), learning_rate=float(cfg["eta"]),
        min_child_weight=float(cfg["min_child_weight"]),
        n_estimators=int(cfg["n_estimators"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg.get("colsample_bytree", 1.0)),
        reg_lambda=1.0, reg_alpha=0.0,
        eval_metric=XGB_EVAL_METRIC,
        tree_method="hist", device="cuda",
        random_state=SEED, verbosity=0,
    )


def run_xgb_fold(Xfit, yfit, Xstop, ystop, Xev, cfg: dict) -> tuple[np.ndarray, int]:
    from xgboost import XGBRegressor
    p = _xgb_params(cfg)
    if len(Xstop) < 50:
        p["early_stopping_rounds"] = None                       # нет стоп-среза
    else:
        p["early_stopping_rounds"] = XGB_EARLY_STOP
    m = XGBRegressor(**p)
    m.fit(Xfit, yfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict(Xev)
    return np.asarray(pred, dtype=np.float64), n_best


# ---------------------------------------------------------------------------
# OOF -> матрица -> CS-центрирование
# ---------------------------------------------------------------------------

def build_g_matrix(oof: np.ndarray, slot_row: np.ndarray,
                   name_col: np.ndarray) -> np.ndarray:
    """OOF-вектор -> (n_slots, n_names) матрица (NaN = нет кандидата)."""
    oof = np.asarray(oof, dtype=np.float64)
    S = np.full((N_SLOTS, N_NAMES), np.nan, dtype=np.float64)
    fin = np.isfinite(oof)
    if fin.any():
        S[slot_row[fin], name_col[fin]] = oof[fin]
    return S


def cs_center(S: np.ndarray) -> np.ndarray:
    """G[s,c] = S[s,c] − nanmean(S[s,:]) (CS-центрирование по именам в слоте)."""
    G = np.asarray(S, dtype=np.float64).copy()
    mu = np.full(G.shape[0], np.nan, dtype=np.float64)
    row_fin = np.isfinite(G).any(axis=1)
    with np.errstate(invalid="ignore"):
        mu[row_fin] = np.nanmean(G[row_fin], axis=1)
    G = G - np.where(np.isfinite(mu)[:, None], mu[:, None], 0.0)
    return G


# ---------------------------------------------------------------------------
# runner одного конфига
# ---------------------------------------------------------------------------

def run_config(cfg: dict, data: dict, device: str) -> dict:
    X, Y = data["X"], data["Y"]
    folds = data["folds"]
    i_main, i_ref = data["i_main"], data["i_ref"]
    oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
    oof_ref = np.full(data["n_obs"], np.nan, dtype=np.float64)
    meta: dict = {"folds": {}, "n_best": {}}
    t0 = time.time()
    for f in range(1, 8):
        tr_raw = folds[f]["train"]
        keep = np.isfinite(np.asarray(Y[tr_raw, i_main], dtype=np.float64))
        tr = tr_raw[keep]
        st = fold_stats(X[tr])
        ev = folds[f]["eval"]
        if cfg["cls"] == "R1":
            Xtr = impute_std(X[tr], st)
            ytr = np.asarray(Y[tr, i_main], dtype=np.float64)
            Xt = torch.as_tensor(Xtr, dtype=torch.float64, device=device)
            yt = torch.as_tensor(ytr, dtype=torch.float64, device=device)
            if cfg["model"] == "ridge":
                w = ridge_weights(Xt, yt, float(cfg["alpha"]))
            else:
                w = fista_elastic(Xt, yt, float(cfg["alpha"]), float(cfg["l1_ratio"]))
            Xev = impute_std(X[ev], st)
            oof[ev] = predict_linear(torch.as_tensor(Xev, dtype=torch.float64, device=device), w)
            # справка: ref-таргет тем же solver'ом (только конечные ref-строки
            # хронологически-первых 85 % train — не ворота, лишь OOF-кор)
            yr = np.asarray(Y[tr, i_ref], dtype=np.float64)
            keep_r = np.isfinite(yr)
            if int(keep_r.sum()) > 10:
                if cfg["model"] == "ridge":
                    wr = ridge_weights(Xt[keep_r],
                                       torch.as_tensor(yr[keep_r], dtype=torch.float64,
                                                       device=device),
                                       float(cfg["alpha"]))
                else:
                    wr = fista_elastic(Xt[keep_r],
                                       torch.as_tensor(yr[keep_r], dtype=torch.float64,
                                                       device=device),
                                       float(cfg["alpha"]), float(cfg["l1_ratio"]))
                oof_ref[ev] = predict_linear(
                    torch.as_tensor(Xev, dtype=torch.float64, device=device), wr)
            meta["folds"][f] = {"n_train": int(keep.sum()), "n_eval": int(len(ev))}
            torch.cuda.empty_cache()
        else:
            Xtr = impute(X[tr], st)
            fit_id = np.flatnonzero(np.isin(tr, folds[f]["fit"]))
            stop_id = np.flatnonzero(np.isin(tr, folds[f]["stop"]))
            Xfit, Xstop = Xtr[fit_id], Xtr[stop_id]
            yfit = np.asarray(Y[tr[fit_id], i_main], dtype=np.float64)
            ystop = np.asarray(Y[tr[stop_id], i_main], dtype=np.float64)
            ok_fit = np.isfinite(yfit)
            ok_stop = np.isfinite(ystop)
            Xfit, yfit = Xfit[ok_fit], yfit[ok_fit]
            Xstop, ystop = Xstop[ok_stop], ystop[ok_stop]
            n_drop = int((~ok_fit).sum()) + int((~ok_stop).sum())
            Xev = impute(X[ev], st)
            pred, n_best = run_xgb_fold(Xfit, yfit, Xstop, ystop, Xev, cfg)
            oof[ev] = pred
            meta["folds"][f] = {"n_fit": int(len(fit_id)), "n_stop": int(len(stop_id)),
                                "n_eval": int(len(ev)), "n_best": n_best,
                                "n_drop_nan_target": n_drop}
            meta["n_best"][f] = n_best
    meta["elapsed_s"] = round(time.time() - t0, 2)
    return {"oof": oof, "oof_ref": oof_ref, "meta": meta}


# ---------------------------------------------------------------------------
# судья (g5_judge_20261230) + отчёт + вердикт
# ---------------------------------------------------------------------------

def _load_judge():
    spec = importlib.util.spec_from_file_location(
        "g5_judge_20261230", str(ROOT / "scripts/diag/g5_judge_20261230.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def verdict(rows: dict[str, dict]) -> dict:
    """Ворота T-20261230-G5: r_w ≥ 50 бп ∧ mean > 0 (adjusted, судья) ∧ ≥5/7 лет."""
    best = None
    for tag, r in rows.items():
        st = r["book_adj"]
        rw = st.get("r_w_bp")
        mean = st.get("mean_pct")
        ymap = r.get("by_year", {})
        pos = [str(y) for y, v in ymap.items() if y != "ALL" and isinstance(v, dict)
               and v.get("mean_pct") is not None and float(v["mean_pct"]) > 0]
        n_pos = int(len(pos))
        rw_ok = bool(rw is not None and float(rw) >= 50.0)
        mean_ok = bool(mean is not None and float(mean) > 0.0)
        years_ok = bool(n_pos >= 5)
        r["_gate"] = dict(r_w_ok=rw_ok, mean_ok=mean_ok, years_ok=years_ok,
                          n_pos_years=n_pos, pos_years=pos,
                          pass_all=bool(rw_ok and mean_ok and years_ok))
        if r["_gate"]["pass_all"] and best is None:
            best = tag
    return {"pass": bool(best), "best_config": best}


def _year_summary(by_year: dict) -> str:
    parts = [f"{y}:{v.get('mean_pct')}" for y in
             ("2019", "2020", "2021", "2022", "2023", "2024", "2025")
             if (v := by_year.get(y)) is not None]
    return " ".join(parts)


def write_reports(rows: dict[str, dict], data: dict, runtime: dict,
                  out_json: Path) -> Path:
    vd = verdict(rows)
    md = out_json.with_suffix(".md")
    maxday = pd.Timestamp(sorted(data["day"])[-1]).date()
    L = [
        "# G5 — R1+R2 парад (T-20261230-G5): канон-книга на dividend-adjusted",
        "",
        f"- Дадасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · "
        f"{data['n_obs']} obs × {data['n_features']} фич, макс-день {maxday} "
        f"(assert ≤ 2025-04-23) · n_test=0.",
        f"- Целевой `{TARGET_MAIN}` (регрессия); `{TARGET_REF}` — справка.",
        f"- Ворота: **r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5/7 лет** (TRIALS T-20261230-G5). "
        f"Вердикт по R1+R2: **{'PASS' if vd['pass'] else 'FAIL'}** "
        f"(best `{vd['best_config']}`).",
        f"- Runtime: GPU `{runtime.get('gpu_name')}` · seed {SEED} · "
        f"всего {runtime.get('total_elapsed_s')} с · VRAM peak "
        f"{runtime.get('peak_mb')} МБ · util {runtime.get('util_pct')} %.",
        "",
        "| конфиг | класс | mean %/мес | r_w бп | T | c бп | Ω % | maxDD | n | "
        "EV бп | r_w≥50∧mean>0 | ≥5/7 лет | по-годовая mean |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|---|",
    ]
    for tag in sorted(rows):
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        L.append(
            f"| {tag} | {r['_cls']} | {st['mean_pct']} | {st['r_w_bp']} | "
            f"{st['turnover_T_Nav_per_month']} | {st['c_bp']} | {r.get('omega_pct_rw')} | "
            f"{st['maxDD']} | {st['n']} | {r['ev_topk']['ev_bp_per_trade']} | "
            f"{'✓' if g['r_w_ok'] and g['mean_ok'] else '✗'} | "
            f"{'✓' if g['years_ok'] else '✗'} ({g['n_pos_years']}) | "
            f"{_year_summary(r['by_year'])} |")
    L += ["",
          "## Вердикт",
          "- **PASS (R1/R2: кандидат есть → G6)**"
          if vd["pass"] else
          "- **FAIL (R1/R2: кандидата нет; следующий класс MLP — запускает оркестратор)**",
          f"- `{json.dumps(vd, ensure_ascii=False)}`",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r1r2_20261230.py",
          "```",
          "",
          "- Судья-харнесс `scripts/diag/g5_judge_20261230.py` (VER-022) — по одному "
          "прогону на скор (см. `reports/g5-judge-<cfg>-20261230.json`).",
          "- Runtime meta:", "```",
          json.dumps(runtime.get("meta", {}), ensure_ascii=False, indent=1),
          "```",
    ]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({
        "ticket": "T-20261230-G5", "wave": "G5", "classes": ["R1", "R2"],
        "dataset_payload": data["payload_sha256"], "seed": SEED,
        "configs": rows, "verdict": vd, "runtime": runtime,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_train_r1r2_20261230.py",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="reports/g5-r1r2-20261230",
                    help="префикс {out}.json/.md; S.npz — в {out}-scores/")
    ap.add_argument("--configs", default="",
                    help="подмножество тэгов через запятую (по умолчанию — все 6)")
    ap.add_argument("--no-judge", action="store_true",
                    help="train+score только, без судьи (проверка пайплайна)")
    a = ap.parse_args(argv)

    set_determinism()
    cfg_all = _configs()
    wanted = [c["tag"] for c in cfg_all] if not a.configs else \
        [x.strip() for x in a.configs.split(",")]
    cfgs = [c for c in cfg_all if c["tag"] in wanted]
    if not cfgs:
        raise SystemExit(f"нет конфигов среди: {wanted}")
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучения запрещено (RULES §6)")
    device = "cuda:0"
    gpu0 = nvidia_smi()

    data = load_dataset()
    t0 = time.time()
    rows: dict[str, dict] = {}
    runtime = {"meta": {"gpu0_before": gpu0}}
    max_peak_mb = 0.0
    for cfg in cfgs:
        tag = cfg["tag"]
        print(f"=== G5 {tag} ({cfg['cls']} {cfg['model']}) ...", flush=True)
        res = run_config(cfg, data, device)
        S_main = cs_center(build_g_matrix(res["oof"], data["slot_row"], data["name_col"]))
        S_ref = cs_center(build_g_matrix(res["oof_ref"], data["slot_row"], data["name_col"]))
        t_j = time.time()
        score_dir = ROOT / (a.out_dir + "-scores")
        score_dir.mkdir(parents=True, exist_ok=True)
        score_path = score_dir / f"{tag}.S.npz"
        prov = {"ticket": "T-20261230-G5", "class": cfg["cls"], "model": cfg["model"],
                "config": cfg, "target": TARGET_MAIN, "seed": SEED,
                "cs_center": "G[s,c]=pred−nanmean(pred,row)", "oof_folds": "1..7 (fold0 skip)",
                "n_finite": int(np.isfinite(S_main).sum()),
                "oof_sha256": hashlib.sha256(
                    res["oof"].astype(np.float64).tobytes()).hexdigest()[:16]}
        np.savez(score_path, G=S_main.astype(np.float64),
                 G_ref=S_ref.astype(np.float64),
                 oof=res["oof"].astype(np.float64),
                 provenance=json.dumps(prov, ensure_ascii=False))
        torch.cuda.synchronize()
        peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) \
            if torch.cuda.is_available() else 0.0
        max_peak_mb = max(max_peak_mb, peak_mb)

        rec = {"_cls": cfg["cls"], "_cfg": cfg,
               "train_elapsed_s": res["meta"]["elapsed_s"],
               "meta": res["meta"], "score_npz": str(score_path.relative_to(ROOT)),
               "n_finite_oof": int(np.isfinite(res["oof"]).sum()),
               "gpu_peak_mb": peak_mb}
        fin = np.isfinite(S_main) & np.isfinite(S_ref)
        if int(fin.sum()) > 10:
            rec["corr_G_ref"] = round(float(np.corrcoef(S_main[fin], S_ref[fin])[0, 1]), 4)
        if not a.no_judge:
            gj = _load_judge()
            o = gj.run_one(score_path, f"reports/g5-judge-{tag}-20261230",
                           gj.ORACLE_NPZ, label=f"g5-{tag}")
            o["_cls"] = cfg["cls"]
            o["_cfg"] = cfg
            o["train_elapsed_s"] = res["meta"]["elapsed_s"]
            rows[tag] = o
        rec["judge_elapsed_s"] = round(time.time() - t_j, 1)
        runtime["meta"][tag] = rec
        print(f"... {tag}: n_finite {rec['n_finite_oof']} · corr_ref "
              f"{rec.get('corr_G_ref')} · peak {peak_mb} МБ · train "
              f"{rec['train_elapsed_s']} с", flush=True)
        torch.cuda.reset_peak_memory_stats()

    if not rows:
        print("!! no_judge: судья не запускался")
        return 0

    runtime["gpu0_after"] = nvidia_smi()
    runtime["total_elapsed_s"] = round(time.time() - t0, 1)
    runtime["peak_mb"] = round(max_peak_mb, 1)
    runtime["gpu_name"] = gpu0.get("name")
    runtime["util_pct"] = gpu0.get("util_pct")
    runtime["git_sha"] = git_sha()

    out_json = ROOT / (a.out_dir + ".json")
    write_reports(rows, data, runtime, out_json)
    vd = verdict(rows)
    print(json.dumps({"verdict": vd, "report": str(out_json),
                      "elapsed_s": runtime["total_elapsed_s"],
                      "peak_mb": runtime["peak_mb"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
