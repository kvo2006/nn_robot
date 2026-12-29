r"""G5-target (PLAN-20261229 rev.5 §5, ADR-0071, T-20261230-G5T) — ось таргетов.

Повторение G5 на замороженном датасете ``g5-20261230`` (payload ``c0669c94…``,
данные/фичи НЕ меняются) с НОВЫМИ таргетами и РАСШИРЕННЫМ walk-forward CV
(``g5-20261230-cvext``, payload ``5f599d94…``): OOF покрывает ВСЕ годы
2019…2025. Ворота T-20261230-G5T: лучший скор ``r_w ≥ 50 бп ∧ mean > 0``
устойчиво OOF и ``≥ 5 положительных ПОКРЫТЫХ лет``.

Оси таргетов (каждая — отдельная подгруппа триалов, DSR-N считается честно):
  a) rank:        ``rank_pct_h8``, ``rank_pct_h24`` — rank-цель: GBDT = lambdarank
                   ``rank:pairwise`` (query = slot); linear = ridge/elastic на
                   per-slot rank-нормированном таргете (НЕ сырые ret).
  b) binary:      ``tp_before_sl_8/24`` — классификация P(TP раньше SL):
                   GBDT = ``binary:logistic`` + isotonic-калибровка (cross-fold
                   OOF, leave-one-fold-fit); linear = LPM (ridge/elastic на {0,1})
                   + та же калибровка. Скор = CS-центрированная P.
  c) multiclass:  ``barrier_outcome_8/24`` — SL/TP/timeout: GBDT = ``multi:softprob``
                   (классы SL/TP, timeout=NaN), скор = P(TP) − P(SL); linear = два
                   LPM (delta-SL, delta-TP) → predTP − predSL.
  d) holding-path:``trend_ret_8``, ``signed_path_area_8`` (регрессия), ``qv_8`` =
                   комбинация ``signed_path_area_8 / sqrt(1e-12+qv_8)`` (регрессия).

Модели (один набор признаков, один судья — ``g5_judge_20261230.py``):
  R2 GBDT (XGBoost-CUDA, bf16 via hist): ``xgb_md6_lr03`` [референс],
  ``xgb_md4_lr05``, ``xgb_md6_lr03_n800``, ``xgb_md8_lr02``.
  R1 linear (torch CUDA): ridge α∈{10,1}, elastic l1_ratio∈{0.9,0.5}.

Протокол WF-CV расширенного фолда (idem датасет для fold `f`):
  train на ``train_f`` (R2: fit_f + early-stop на stop_f; R1: train_f целиком),
  predict на ``eval_f``; признаки PIT (train-медиана impute; linear — z-score);
  OOF → (20087,153) матрица → CS-центрирование → npz key ``G`` → judge v5
  ``risk_cap_nav=True`` (k=4/dec 0.65/floor −2 %/q 0.85, shortable 73, adj-цена).

Запреты: test/буфер/заповедник НЕ читаются (панель ≤ 2025-04-23 assert, n_test=0);
val НЕ используется для подбора HP/ранней остановки (stop-срез — внутри train);
тихий CPU-обучения запрещён (require_cuda fail-fast, RULES §6); seed 20261230;
в отчёт — GPU-часы/VRAM/utilization.

Запуск:
    .\scripts\run.ps1 scripts\diag\g5_target_train_20261230.py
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
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

SEED = 20261230
DT = np.float32

DATASET_DIR = ROOT / "data/processed/datasets/g5-20261230"
CVEXT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"
N_SLOTS, N_NAMES = 20087, 153

XGB_EARLY_STOP = 30
XGB_EVAL_METRIC = "rmse"

# --- оси таргетов (порядок = приоритет волны G5-target) ---------------------
AXES = [
    dict(name="rank_pct_h8",   target="rank_pct_h8",      kind="rank"),
    dict(name="rank_pct_h24",  target="rank_pct_h24",     kind="rank"),
    dict(name="tp_before_sl_8",  target="tp_before_sl_8", kind="binary"),
    dict(name="tp_before_sl_24", target="tp_before_sl_24", kind="binary"),
    dict(name="barrier_outcome_8",  target="barrier_outcome_8",  kind="multiclass"),
    dict(name="barrier_outcome_24", target="barrier_outcome_24", kind="multiclass"),
    dict(name="trend_ret_8",     target="trend_ret_8",     kind="reg"),
    dict(name="signed_path_area_8", target="signed_path_area_8", kind="reg"),
    dict(name="qv_8",            target="qv_8",            kind="reg", composite=True),
]

# --- модели (R2 GBDT + R1 linear), одна сетка на всех осях -------------------
R2_XGB = (
    dict(name="xgb_md6_lr03", max_depth=6, eta=0.03, min_child_weight=200,
         n_estimators=400, subsample=0.8, colsample_bytree=0.8),
    dict(name="xgb_md4_lr05", max_depth=4, eta=0.05, min_child_weight=300,
         n_estimators=300, subsample=0.8, colsample_bytree=0.8),
    dict(name="xgb_md6_lr03_n800", max_depth=6, eta=0.03, min_child_weight=200,
         n_estimators=800, subsample=0.8, colsample_bytree=0.8),
    dict(name="xgb_md8_lr02", max_depth=8, eta=0.02, min_child_weight=200,
         n_estimators=600, subsample=0.8, colsample_bytree=0.8),
)
R1_RIDGE_ALPHAS = (10.0, 1.0)
R1_ELASTIC = ({"l1_ratio": 0.9, "alpha": 1.0}, {"l1_ratio": 0.5, "alpha": 1.0})


def configs() -> list[dict]:
    out = []
    for x in R2_XGB:
        out.append(dict(cls="R2", model="xgb", tag=str(x["name"]),
                        **{k: v for k, v in x.items() if k != "name"}))
    for alpha in R1_RIDGE_ALPHAS:
        out.append(dict(cls="R1", model="ridge", alpha=float(alpha),
                        tag=f"r1_ridge_a{float(alpha):g}"))
    for e in R1_ELASTIC:
        out.append(dict(cls="R1", model="elastic", l1_ratio=float(e["l1_ratio"]),
                        alpha=float(e["alpha"]),
                        tag=f"r1_el_{str(float(e['l1_ratio'])).replace('.', '')}"))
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
    except Exception:  # noqa: BLE001
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# загрузка frozen-датасета + расширенных фолдов (всё read-only)
# ---------------------------------------------------------------------------

def load_dataset() -> dict:
    if not (DATASET_DIR / "manifest.json").is_file():
        raise FileNotFoundError(f"датасет не найден: {DATASET_DIR}")
    if not (CVEXT_DIR / "fold_indices_ext.npz").is_file():
        raise FileNotFoundError(f"ext-фолды не найдены: {CVEXT_DIR}")
    idx = pd.read_parquet(DATASET_DIR / "index.parquet")
    man = json.loads((DATASET_DIR / "manifest.json").read_text("utf-8"))
    mn2 = json.loads((CVEXT_DIR / "manifest.json").read_text("utf-8"))
    n_obs = int(man["N_obs"])
    X = np.memmap(DATASET_DIR / "features.raw", dtype=DT, mode="r",
                  shape=(n_obs, int(man["n_features"])))
    Y = np.memmap(DATASET_DIR / "targets.raw", dtype=DT, mode="r",
                  shape=(n_obs, int(man["n_targets"])))
    fz = np.load(CVEXT_DIR / "fold_indices_ext.npz")
    tgt = json.loads((DATASET_DIR / "target_names.json").read_text("utf-8"))
    folds = {f: {k: fz[f"{k}_{f}"] for k in ("train", "fit", "stop", "eval")}
             for f in range(1, 8)}
    day = pd.to_datetime(idx["day"])
    assert day.max() <= pd.Timestamp("2025-04-23 23:00"), "test/буфер прочитан (запрещено)"
    assert not (idx["split"] == "test").any(), "test в датасете (запрещено)"
    need = {ax["target"] for ax in AXES} | {"signed_path_area_8", "qv_8"}
    missing = sorted(n for n in need if n not in tgt)
    assert not missing, f"в target_names нет осей: {missing}"
    return dict(
        index=idx,
        slot_row=idx["slot_row"].to_numpy(np.int64),
        name_col=idx["name_col"].to_numpy(np.int64),
        day=day.to_numpy(dtype="datetime64[ns]"),
        X=X, Y=Y, folds=folds,
        n_features=int(man["n_features"]), n_targets=int(man["n_targets"]),
        n_obs=n_obs,
        feature_names=json.loads((DATASET_DIR / "feature_names.json").read_text("utf-8")),
        target_names=tgt, payload_sha256=man["payload_sha256"],
        cvext_payload_sha256=mn2["payload_sha256"],
    )


# ---------------------------------------------------------------------------
# preprocess (PIT, train-only) — idem R1R2
# ---------------------------------------------------------------------------

def fold_stats(Xtr: np.ndarray) -> dict:
    Xtr = np.asarray(Xtr, dtype=np.float64)
    med = np.nanmedian(Xtr, axis=0)
    mean = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    med = np.where(np.isfinite(med), med, 0.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return {"med": med, "mean": mean, "std": sd}


def impute_std(X: np.ndarray, st: dict) -> np.ndarray:
    Xo = np.asarray(X, dtype=np.float64)
    if not np.isfinite(Xo).all():
        Xo = np.where(np.isfinite(Xo), Xo, st["med"])
    Xo = (Xo - st["mean"]) / st["std"]
    return Xo.astype(np.float32)


def impute(X: np.ndarray, st: dict) -> np.ndarray:
    Xo = np.asarray(X, dtype=np.float64)
    if not np.isfinite(Xo).all():
        Xo = np.where(np.isfinite(Xo), Xo, st["med"])
    return Xo.astype(np.float32)


# ---------------------------------------------------------------------------
# R1 linear — torch CUDA (idem R1R2)
# ---------------------------------------------------------------------------

def ridge_weights(X: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    XtX = X.t() @ X
    Xty = X.t() @ y
    A = XtX + alpha * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    return torch.linalg.solve(A, Xty)


def fista_elastic(X: torch.Tensor, y: torch.Tensor, alpha: float,
                  l1_ratio: float, n_iter: int = 4000, tol: float = 1e-10) -> torch.Tensor:
    lam1 = float(alpha * l1_ratio)
    lam2 = float(alpha * (1.0 - l1_ratio))
    XtX = X.t() @ X
    Xty = X.t() @ y
    L = torch.linalg.eigvalsh(XtX)[-1].clamp_min(1e-8)
    step = 1.0 / L
    w = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    z = torch.zeros(X.shape[1], dtype=X.dtype, device=X.device)
    tk = 1.0
    for _ in range(int(n_iter)):
        x = z - step * (XtX @ z - Xty)
        w_new = torch.sign(x) * torch.clamp(torch.abs(x) - lam1 * step, min=0.0) \
            / (1.0 + lam2 * step)
        tk_new = (1.0 + np.sqrt(1.0 + 4.0 * tk * tk)) / 2.0
        z = w_new + ((tk - 1.0) / tk_new) * (w_new - w)
        tk = tk_new
        if float((w_new - w).abs().max()) < tol:
            w = w_new
            break
        w = w_new
    return w.detach()


def linear_fit_predict(Xtr_np, ytr_np, Xev_np, cfg, device) -> np.ndarray:
    """Один fold R1: ridge/elastic closed-form, float64 CUDA. NaN y исключаются."""
    Xt_all = torch.as_tensor(Xtr_np, dtype=torch.float64, device=device)
    yt = torch.as_tensor(ytr_np, dtype=torch.float64, device=device)
    ok = torch.isfinite(yt)
    Xt, yt = Xt_all[ok], yt[ok]
    if Xt.shape[0] == 0:
        return np.full(len(Xev_np), np.nan, dtype=np.float64)
    if cfg["model"] == "ridge":
        w = ridge_weights(Xt, yt, float(cfg["alpha"]))
    else:
        w = fista_elastic(Xt, yt, float(cfg["alpha"]), float(cfg["l1_ratio"]))
    Xev = torch.as_tensor(Xev_np, dtype=torch.float64, device=device)
    return (Xev @ w).detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# R2 GBDT — XGBoost CUDA
# ---------------------------------------------------------------------------

def _xgb_base_params(cfg: dict, objective: str, metric: str, num_class: int | None = None,
                     params_extra: dict | None = None) -> dict:
    p = dict(
        max_depth=int(cfg["max_depth"]), learning_rate=float(cfg["eta"]),
        min_child_weight=float(cfg["min_child_weight"]),
        n_estimators=int(cfg["n_estimators"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg.get("colsample_bytree", 1.0)),
        reg_lambda=1.0, reg_alpha=0.0,
        objective=objective,
        eval_metric=metric,
        tree_method="hist", device="cuda",
        random_state=SEED, verbosity=0,
    )
    if num_class is not None:
        p["num_class"] = int(num_class)
    if params_extra:
        p.update(params_extra)
    return p


def run_xgb_regress(Xfit, yfit, Xstop, ystop, Xev, cfg) -> tuple[np.ndarray, int]:
    from xgboost import XGBRegressor
    p = _xgb_base_params(cfg, "reg:squarederror", XGB_EVAL_METRIC)
    p["early_stopping_rounds"] = XGB_EARLY_STOP if len(Xstop) >= 50 else None
    m = XGBRegressor(**p)
    m.fit(Xfit, yfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict(Xev)
    return np.asarray(pred, dtype=np.float64), n_best


def run_xgb_rank(Xfit, yfit, gfit, Xstop, ystop, gstop, Xev, gev, cfg) -> tuple[np.ndarray, int]:
    """Lambdarank ``rank:pairwise``: query = slot, метка = целочисленный relevance.

    frozen ``rank_pct`` — непрерывный CS-перцентиль [0,1]; XGBoost rank:pairwise
    требует relevance-метку «0 или положительное целое» ≤31 (экспоненциальный
    NDCG-гейн) → конвертация ``round(rank_pct*30)`` (0..30 уровней), монотонно
    сохраняет порядок.  Выше relevance = выше ожидаемая доходность."""
    from xgboost import XGBRanker
    p = _xgb_base_params(cfg, "rank:pairwise", "ndcg@10")
    p["early_stopping_rounds"] = XGB_EARLY_STOP if len(Xstop) >= 50 else None
    yi = np.clip(np.rint(np.asarray(yfit, dtype=np.float64) * 30.0),
                 0.0, 30.0).astype(np.int64)
    ys = np.clip(np.rint(np.asarray(ystop, dtype=np.float64) * 30.0),
                 0.0, 30.0).astype(np.int64)
    m = XGBRanker(**p)
    m.fit(Xfit, yi, group=gfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ys)],
          eval_group=None if p["early_stopping_rounds"] is None else [gstop],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict(Xev)
    return np.asarray(pred, dtype=np.float64), n_best


def run_xgb_binary(Xfit, yfit, Xstop, ystop, Xev, cfg) -> tuple[np.ndarray, int]:
    """binary:logistic → вероятность P(class=1)."""
    from xgboost import XGBClassifier
    p = _xgb_base_params(cfg, "binary:logistic", "auc")
    p["early_stopping_rounds"] = XGB_EARLY_STOP if len(Xstop) >= 50 else None
    m = XGBClassifier(**p)
    m.fit(Xfit, yfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    pred = m.predict_proba(Xev)[:, 1]
    return np.asarray(pred, dtype=np.float64), n_best


def run_xgb_multiclass(Xfit, yfit, Xstop, ystop, Xev, cfg, cls_score) -> tuple[np.ndarray, int]:
    """multi:softprob → cls_score(P_TP, P_SL) по заданной функции.
    Классы frozen ``barrier_outcome``: {0=SL, 1=TP, 2=timeout} → num_class=3.
    predict_proba колонки: class0=SL, class1=TP, class2=timeout."""
    from xgboost import XGBClassifier
    n_cls = 3
    p = _xgb_base_params(cfg, "multi:softprob", "mlogloss", num_class=n_cls)
    p["early_stopping_rounds"] = XGB_EARLY_STOP if len(Xstop) >= 50 else None
    m = XGBClassifier(**p)
    m.fit(Xfit, yfit,
          eval_set=None if p["early_stopping_rounds"] is None else [(Xstop, ystop)],
          verbose=False)
    n_best = int(m.best_iteration) + 1 if m.best_iteration is not None \
        else int(cfg["n_estimators"])
    proba = m.predict_proba(Xev)               # columns: class0 (SL), class1 (TP)
    pred = cls_score(proba[:, 1], proba[:, 0])
    return np.asarray(pred, dtype=np.float64), n_best


# ---------------------------------------------------------------------------
# одна ось таргета: построение целевого вектора по строковым индексам
# ---------------------------------------------------------------------------

def axis_target(data: dict, axis: dict, rows: np.ndarray) -> np.ndarray:
    """Сырое целевое значение оси для строк ``rows`` (float; NaN — нет цели)."""
    ti = data["target_names"].index(axis["target"])
    raw = np.asarray(data["Y"][rows, ti], dtype=np.float64)
    if axis.get("composite"):
        i_spa = data["target_names"].index("signed_path_area_8")
        i_qv = data["target_names"].index("qv_8")
        spa = np.asarray(data["Y"][rows, i_spa], dtype=np.float64)
        qv = np.asarray(data["Y"][rows, i_qv], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = spa / np.sqrt(1e-12 + np.maximum(qv, 0.0))
        out = np.where(np.isfinite(raw) & np.isfinite(qv) & np.isfinite(spa), out, np.nan)
        return out
    if axis["kind"] == "multiclass":
        # barrier_outcome (frozen): 0.0=SL, 1.0=TP, 2.0=timeout, NaN=нет entry
        # → классы {0=SL, 1=TP, 2=timeout}; скор = P(TP) − P(SL)
        out = np.where(raw == 1.0, 1.0,
                       np.where(raw == 2.0, 2.0,
                                np.where(raw == 0.0, 0.0, np.nan)))
        return out
    return raw


# ---------------------------------------------------------------------------
# обучение ОДНОЙ оси на всех 7 folds + OOF
# ---------------------------------------------------------------------------

def score_axis(data, cfg, axis, device) -> tuple[np.ndarray, dict]:
    """Полный OOF-скор одной (axis, config): dict{oof, meta}, где oof — вектор строк."""
    X, Y = data["X"], data["Y"]
    folds = data["folds"]
    oof = np.full(data["n_obs"], np.nan, dtype=np.float64)
    meta: dict = {"folds": {}, "n_best": {}}
    cal_tracker: dict[str, np.ndarray | None] = {"oof_raw": oof, "kind": axis["kind"]}
    t0 = time.time()
    is_rank = axis["kind"] == "rank"
    is_bin = axis["kind"] == "binary"
    is_mc = axis["kind"] == "multiclass"

    for f in range(1, 8):
        tr = folds[f]["train"]
        ev = folds[f]["eval"]
        ytr = axis_target(data, axis, tr)
        yev = axis_target(data, axis, ev)
        keep = np.isfinite(ytr)
        tr_ok = tr[keep]
        ytr_ok = ytr[keep]
        st = fold_stats(X[tr_ok])
        ev_all = ev

        if cfg["cls"] == "R1":
            Xtr = impute_std(X[tr_ok], st)
            Xev = impute_std(X[ev_all], st)
            # LPM-многокласс: два отдельных linear-фита на индикаторах SL/TP.
            # timeout (класс 2) — НЕ SL и НЕ TP: исключается из обоих фитов (NaN).
            if is_mc:
                y_tp = np.where(ytr_ok == 1.0, 1.0, np.where(ytr_ok == 0.0, 0.0, np.nan))
                y_sl = 1.0 - y_tp
                pr_sl = linear_fit_predict(Xtr, y_sl, Xev, cfg, device)
                pr_tp = linear_fit_predict(Xtr, y_tp, Xev, cfg, device)
                pred = pr_tp - pr_sl
            else:
                pred = linear_fit_predict(Xtr, ytr_ok, Xev, cfg, device)
            oof[ev_all] = pred
            meta["folds"][f] = {"n_train": int(len(tr_ok)), "n_eval": int(len(ev_all))}
            torch.cuda.empty_cache()
        else:
            Xtr = impute(X[tr_ok], st)
            fit_id = np.flatnonzero(np.isin(tr_ok, folds[f]["fit"]))
            stop_id = np.flatnonzero(np.isin(tr_ok, folds[f]["stop"]))
            Xfit, Xstop = Xtr[fit_id], Xtr[stop_id]
            yfit = ytr_ok[fit_id]
            ystop = ytr_ok[stop_id]
            ok_fit = np.isfinite(yfit)
            ok_stop = np.isfinite(ystop)
            Xfit, yfit = Xfit[ok_fit], yfit[ok_fit]
            Xstop, ystop = Xstop[ok_stop], ystop[ok_stop]
            Xev = impute(X[ev_all], st)
            n_drop = int((~ok_fit).sum()) + int((~ok_stop).sum())

            if is_rank:
                # query_id по slot_row: уникальные слоты в порядке появления
                sq = data["slot_row"]
                def _groups(rows):
                    _, inv = np.unique(sq[rows], return_inverse=True)
                    return np.bincount(inv).astype(np.int64)
                g_fit = _groups(tr_ok[fit_id][ok_fit])
                g_stop = _groups(tr_ok[stop_id][ok_stop])
                gev = _groups(ev_all)
                pred, n_best = run_xgb_rank(Xfit, yfit, g_fit, Xstop, ystop, g_stop,
                                            Xev, gev, cfg)
            elif is_bin:
                pred, n_best = run_xgb_binary(
                    Xfit, (yfit > 0.5).astype(np.float64),
                    Xstop, (ystop > 0.5).astype(np.float64), Xev, cfg)
            elif is_mc:
                pred, n_best = run_xgb_multiclass(
                    Xfit, yfit.astype(np.int64),
                    Xstop, ystop.astype(np.int64), Xev, cfg,
                    lambda ptp, psl: (ptp - psl))
            else:
                pred, n_best = run_xgb_regress(Xfit, yfit, Xstop, ystop, Xev, cfg)
            oof[ev_all] = pred
            meta["folds"][f] = {"n_fit": int(len(fit_id)), "n_stop": int(len(stop_id)),
                                "n_eval": int(len(ev_all)), "n_best": n_best,
                                "n_drop_nan_target": n_drop}
            meta["n_best"][f] = n_best
    meta["elapsed_s"] = round(time.time() - t0, 2)
    return oof, meta


def calibrate_binary_crossfold(oof_raw: np.ndarray, data, axis) -> np.ndarray:
    """Isotonic P(class=1) cross-fold (leave-one-fold-fit на OOF ранах)."""
    from sklearn.isotonic import IsotonicRegression
    y_all = axis_target(data, axis, np.arange(data["n_obs"]))
    out = np.full_like(oof_raw, np.nan, dtype=np.float64)
    for f in range(1, 8):
        ev = data["folds"][f]["eval"]
        raw_ev = np.asarray(oof_raw[ev], dtype=np.float64)
        fin_ev = np.isfinite(raw_ev)
        # обучаем калибратор на OOF-ранах ВСЕХ остальных фолдов (по фин. целевым)
        other_ev = np.concatenate([data["folds"][g]["eval"] for g in range(1, 8)
                                   if g != f])
        ro = np.asarray(oof_raw[other_ev], dtype=np.float64)
        yo = np.asarray(y_all[other_ev], dtype=np.float64)
        m_ok = np.isfinite(ro) & np.isfinite(yo)
        cal: list[float] = []
        if int(m_ok.sum()) >= 30 and int(np.unique(np.asarray(yo[m_ok] > 0.5)).size) >= 2:
            iso = IsotonicRegression(out_of_bounds="clip",
                                     y_min=1e-6, y_max=1.0 - 1e-6)
            iso.fit(ro[m_ok], (yo[m_ok] > 0.5).astype(np.float64))
            cal = [float(v) for v in iso.predict(raw_ev[fin_ev])]
        else:
            cal = [float(v) for v in expit(raw_ev[fin_ev])]
        out[ev[fin_ev]] = cal
    return out


# ---------------------------------------------------------------------------
# OOF -> матрица -> CS-центрирование (idem R1R2)
# ---------------------------------------------------------------------------

def build_g_matrix(oof: np.ndarray, slot_row, name_col) -> np.ndarray:
    oof = np.asarray(oof, dtype=np.float64)
    S = np.full((N_SLOTS, N_NAMES), np.nan, dtype=np.float64)
    fin = np.isfinite(oof)
    if fin.any():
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


# ---------------------------------------------------------------------------
# судья + отчёт + вердикт (idem R1R2; единый judge v5 adj)
# ---------------------------------------------------------------------------

def _load_judge():
    spec = importlib.util.spec_from_file_location(
        "g5_judge_20261230", str(ROOT / "scripts/diag/g5_judge_20261230.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def verdict(rows: dict[str, dict]) -> dict:
    """Ворота T-20261230-G5T: r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5 положит. покрытых лет.

    Покрытые годы = годы 2019..2025 с OOF; «пустые» (0 сделок) не считаются
    ни положительными, ни отрицательными. Счёт — по by_year книги (n>0)."""
    best = None
    for tag, r in rows.items():
        st = r["book_adj"]
        rw = st.get("r_w_bp")
        mean = st.get("mean_pct")
        ymap = r.get("by_year", {})
        pos = [str(y) for y, v in ymap.items()
               if y != "ALL" and isinstance(v, dict)
               and v.get("mean_pct") is not None and v.get("n", 0) > 0
               and float(v["mean_pct"]) > 0]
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


def write_reports(rows: dict[str, dict], data: dict, runtime: dict, out_json: Path) -> Path:
    vd = verdict(rows)
    md = out_json.with_suffix(".md")
    maxday = pd.Timestamp(sorted(data["day"])[-1]).date()
    L = [
        "# G5-target — ось таргетов (T-20261230-G5T): канон-книга на dividend-adjusted",
        "",
        f"- Дадасет `g5-20261230` payload `{data['payload_sha256'][:12]}…` · "
        f"{data['n_obs']} obs × {data['n_features']} фич, макс-день {maxday} "
        f"(assert ≤ 2025-04-23) · n_test=0 · **расширенный WF-CV** "
        f"`g5-20261230-cvext` payload `{data['cvext_payload_sha256'][:12]}…` "
        f"(OOF 2019…2025, 7/7 лет).",
        "- Оси: rank (rank_pct_h8/h24) · binary P(TP) (tp_before_sl_8/24, "
        "isotonic cross-fold) · multiclass SL/TP (barrier_outcome_8/24, "
        "P(TP)−P(SL)) · holding-path (trend_ret_8, signed_path_area_8, "
        "qv_8=spa/sqrt(qv)).",
        f"- Ворота: **r_w ≥ 50 бп ∧ mean > 0 ∧ ≥5 положительных покрытых лет** "
        f"(TRIALS T-20261230-G5T). Вердикт: **{'PASS' if vd['pass'] else 'FAIL'}** "
        f"(best `{vd['best_config']}`).",
        f"- Runtime: GPU `{runtime.get('gpu_name')}` · seed {SEED} · "
        f"всего {runtime.get('total_elapsed_s')} с · VRAM peak "
        f"{runtime.get('peak_mb')} МБ · util {runtime.get('util_pct')} %.",
        "",
        "| конфиг | ось | kind | mean %/мес | r_w бп | T | c бп | Ω % | maxDD | n | "
        "EV бп | r_w≥50∧mean>0 | ≥5/7 лет | по-годовая mean |",
        "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|:-:|:-:|---|",
    ]
    for tag in sorted(rows):
        r = rows[tag]
        st = r["book_adj"]
        g = r["_gate"]
        L.append(
            f"| {tag} | {r['_axis']} | {r['_kind']} | {st['mean_pct']} | {st['r_w_bp']} | "
            f"{st['turnover_T_Nav_per_month']} | {st['c_bp']} | {r.get('omega_pct_rw')} | "
            f"{st['maxDD']} | {st['n']} | {r['ev_topk']['ev_bp_per_trade']} | "
            f"{'✓' if g['r_w_ok'] and g['mean_ok'] else '✗'} | "
            f"{'✓' if g['years_ok'] else '✗'} ({g['n_pos_years']}) | "
            f"{_year_summary(r['by_year'])} |")
    L += ["",
          "## Вердикт",
          "- **PASS (кандидат есть → G6)**"
          if vd["pass"] else
          "- **FAIL (кандидата нет; следующий таргет/класс — запускает оркестратор)**",
          f"- `{json.dumps(vd, ensure_ascii=False)}`",
          "",
          "## Воспроизведение",
          "```",
          ".\\scripts\\run.ps1 scripts\\diag\\g5_target_train_20261230.py",
          "```",
          "",
          "- Судья-харнесс `scripts/diag/g5_judge_20261230.py` (VER-022) — по одному "
          "прогону на скор (см. `reports/g5-judge-<cfg>-<axis>-20261230.json`).",
          "- Runtime meta:", "```",
          json.dumps(runtime.get("meta", {}), ensure_ascii=False, indent=1),
          "```",
    ]
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    out_json.write_text(json.dumps({
        "ticket": "T-20261230-G5T", "wave": "G5-target", "classes": ["R1", "R2"],
        "dataset_payload": data["payload_sha256"],
        "cvext_payload": data["cvext_payload_sha256"],
        "seed": SEED, "axes": AXES, "configs": rows, "verdict": vd,
        "runtime": runtime,
        "reproduce": ".\\scripts\\run.ps1 scripts\\diag\\g5_target_train_20261230.py",
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out_json


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="reports/g5-target-20261230",
                    help="префикс {out}.json/.md; S.npz — в {out}-scores/")
    ap.add_argument("--axes", nargs="*", default=[],
                    help="подмножество осей (пробел-разделитель; по умолчанию — все 9)")
    ap.add_argument("--configs", nargs="*", default=[],
                    help="подмножество тэгов конфигов (пробел-разделитель)")
    ap.add_argument("--no-judge", action="store_true",
                    help="train+score только, без судьи (проверка пайплайна)")
    a = ap.parse_args(argv)

    set_determinism()
    axes = [ax for ax in AXES if (not a.axes or ax["name"] in a.axes)]
    cfg_all = configs()
    want = a.configs or [c["tag"] for c in cfg_all]
    cfg_want = [c for c in cfg_all if c["tag"] in want]
    if not cfg_want or not axes:
        raise SystemExit("пусто: осей/конфигов нет")
    if not torch.cuda.is_available():
        raise SystemExit("require_cuda: CUDA недоступен — CPU-обучения запрещено (RULES §6)")
    device = "cuda:0"
    gpu0 = nvidia_smi()

    data = load_dataset()
    t0 = time.time()
    rows: dict[str, dict] = {}
    runtime = {"meta": {"gpu0_before": gpu0}}
    max_peak_mb = 0.0
    for ax in axes:
        for cfg in cfg_want:
            tag = f"{ax['name']}:{cfg['tag']}"
            print(f"=== G5-target {tag} ({cfg['cls']} {cfg['model']}, {ax['kind']}) ...",
                  flush=True)
            res, meta = score_axis(data, cfg, ax, device)
            oof = res if not isinstance(res, tuple) else res
            if ax["kind"] == "binary":
                oof = calibrate_binary_crossfold(oof, data, ax)
            S = cs_center(build_g_matrix(oof, data["slot_row"], data["name_col"]))
            # счётчик сделаем из фактически полученного oof (мета внутри meta)
            t_j = time.time()
            score_dir = ROOT / (a.out_dir + "-scores")
            score_dir.mkdir(parents=True, exist_ok=True)
            safe = tag.replace(":", "_")
            score_path = score_dir / f"{safe}.S.npz"
            prov = {"ticket": "T-20261230-G5T", "class": cfg["cls"], "model": cfg["model"],
                    "target": ax["target"], "kind": ax["kind"], "axis": ax["name"],
                    "composite": bool(ax.get("composite")), "seed": SEED,
                    "cs_center": "G[s,c]=pred−nanmean(pred,row)",
                    "oof_folds": "1..7 (fold0 skip), ext CV 2019..2025",
                    "n_finite": int(np.isfinite(S).sum()),
                    "oof_sha256": hashlib.sha256(
                        oof.astype(np.float64).tobytes()).hexdigest()[:16]}
            np.savez(score_path, G=S.astype(np.float64), oof=oof.astype(np.float64),
                     provenance=json.dumps(prov, ensure_ascii=False))
            torch.cuda.synchronize()
            peak_mb = round(float(torch.cuda.max_memory_allocated()) / 1e6, 1)
            max_peak_mb = max(max_peak_mb, peak_mb)

            rec = {"_cls": cfg["cls"], "_cfg": cfg, "_kind": ax["kind"], "_axis": ax["name"],
                   "train_elapsed_s": meta["elapsed_s"], "meta": meta,
                   "score_npz": str(score_path.relative_to(ROOT)),
                   "n_finite_oof": int(np.isfinite(oof).sum()),
                   "gpu_peak_mb": peak_mb}
            if not a.no_judge:
                gj = _load_judge()
                o = gj.run_one(score_path, f"reports/g5-judge-{safe}-20261230",
                               gj.ORACLE_NPZ, label=f"g5-{safe}")
                o["_cls"] = cfg["cls"]
                o["_cfg"] = cfg
                o["_axis"] = ax["name"]
                o["_kind"] = ax["kind"]
                o["train_elapsed_s"] = meta["elapsed_s"]
                rows[tag] = o
            rec["judge_elapsed_s"] = round(time.time() - t_j, 1)
            runtime["meta"][tag] = rec
            print(f"... {tag}: n_finite {rec['n_finite_oof']} · peak {peak_mb} МБ · "
                  f"train {rec['train_elapsed_s']} с", flush=True)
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
