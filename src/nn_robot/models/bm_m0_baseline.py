"""B3 — M0: дешёвые базлайны на `df-b1` «BIGMOVE sequences» (PLAN-20261221u, пре-рег T-20261221-81).

Волна B3 измеряет **вклад данных** `df-b1` (T-20261221-81): две дешёвые модели
на той же геометрии, что и якорь N1 (B0-канон, judge v2/v3 OOF):

* **M0a — GBDT-bigmove** (XGBoost на CUDA; pip-LightGBM на этом хосте без GPU
  learner — как у B1: авто-выбор ``xgboost``). Скор-голова = регрессия на
  ``ret_net_h24`` (ось EV/ранга судьи; signed-книга), вспомогательные
  классификаторы на ``big_4pct_H24`` (движение ≥ 4 %) и ``barrier_SL2_TP4_H24``
  (3 класса {SL, timeout, TP}) — evidence по классификации/precision@5;
* **M0b — MLP-4heads**: ровно архитектура n1 (общий trunk 512-256) + головы
  magnitude / barrier / direction / ev, протокол n1 (5 сидов, 8 эпоф, bf16,
  seeded slot-батчи, детерминизм через ``deterministic_torch``). Скор книги —
  голова **ev** (регрессия на ``ret_net_h24``, z-нормированный таргет — аффинное
  преобразование, ранжирование судьи идентично).

Признаки (из тензоров df-b1; строго пред-/PIT, **без lookahead**):
* hourly-ветвь (558): по 32 строго-прошлым собственным барам, окна ``{4,8,32}``,
  агрегаты mean/std/last (``last_32`` == вектор 62 признаков ближайшего прошлого
  бара);
* sub-hour-ветвь (52): 5m (36×8) и 15m (12×8) mean/std/last по корзинам;
  аукционы (4) как есть;
* cross-section-ветвь (31): rank/demean/market/hod/overnight-gap как есть.
  Итого **641** признак.

Протокол (идентичен H2/df-h1 — протокол якоря n1): relabel train+val → train;
purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar, fold 0 warm-up);
на каждый фолд одна медианная импутация (медиана по train-фолду), M0b
дополнительно z-скорит train mean/std; OOF по фолдам 1..7 → S-матрица
(n_slots × m_names) → judge v2 (ADR-0045) / judge v3 (floor=None ≡ v2).

Детерминизм: без RNG в data-пути; XGBoost с ``deterministic_histogram`` +
фикс-сидом; MLP под ``deterministic_torch``; канон == RERUN ×2 доказывается
канон-раннером (bit-идентичные S + payload SHA).

GPU обязателен для обеих моделей (RULES 6): fail-fast, без тихого CPU.
``test`` (≥ 2025-04-24) не читается (n_test=0; hard-cut VAL_END на каждое чтение).
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np

from nn_robot.models import hh_n1_multitask as n1m
from nn_robot.models.tcn_v3 import _amp_ctx, cuda_available_torch, deterministic_torch

# ---------------------------------------------------------------------------
# frozen M0 parameters (pre-reg T-20261221-81; do not tune)
# ---------------------------------------------------------------------------

SEQ_LEN = 32                    # df-b1 strict-prior sequence length
SEQ_WINDOWS: tuple[int, ...] = (4, 8, 32)
SH3 = (36, 12)                  # 5m / 15m bucket counts
SH_FEAT = 8

# --- feature layout ---------------------------------------------------------
N_HOUR_FEAT = 62                # per-bar features (df-h1 canonical)
N_SEQ_AGG = len(SEQ_WINDOWS) * 3 * N_HOUR_FEAT   # 558 (mean/std/last per window)
N_SUBHOUR = 2 * 3 * SH_FEAT + 4                  # 5m+15m (mean/std/last) + auc(4) = 52
N_CROSS = 31
N_FEATURES = N_SEQ_AGG + N_SUBHOUR + N_CROSS     # 641
_BLOCKS = ("seq", "subhour", "cross")
_BLOCK_N = {"seq": N_SEQ_AGG, "subhour": N_SUBHOUR, "cross": N_CROSS}


def feature_block_slices(blocks: Iterable[str] = _BLOCKS) -> dict[str, tuple[int, int]]:
    """Deterministic feature column slices for the given blocks (ablation)."""
    blocks = tuple(blocks)
    for b in blocks:
        if b not in _BLOCK_N:
            raise ValueError(f"unknown feature block {b!r} (use {_BLOCK_N})")
    out: dict[str, tuple[int, int]] = {}
    off = 0
    for b in _BLOCKS:
        n = _BLOCK_N[b]
        if b in blocks:
            out[b] = (off, off + n)
        off += n
    return out


# --- M0a (GBDT / XGBoost-GPU) frozen hparams ---------------------------------
M0A_ENGINE = "xgboost"           # pip LightGBM без GPU learner на этом хосте
M0A_N_EST = 200
M0A_MAX_DEPTH = 6
M0A_LR = 0.05
M0A_MIN_CHILD = 200
M0A_SUBSAMPLE = 0.8
M0A_COLSAMPLE = 0.8
M0A_SEED = 0
_M0A_PARAMS = {
    "n_estimators": M0A_N_EST, "max_depth": M0A_MAX_DEPTH,
    "learning_rate": M0A_LR, "min_child_weight": M0A_MIN_CHILD,
    "subsample": M0A_SUBSAMPLE, "colsample_bytree": M0A_COLSAMPLE,
    "tree_method": "hist", "random_state": M0A_SEED,
    "deterministic_histogram": True, "n_jobs": 0, "verbosity": 0,
}

# --- M0b (MLP-4heads) frozen hparams (протокол n1) ---------------------------
M0B_SEEDS = (7, 11, 15, 19, 23)
M0B_HIDDEN = (512, 256)
M0B_BATCH = 4096
M0B_EPOCHS = 8
M0B_LR = 1e-3
M0B_WD = 1e-5
M0B_BAR_W = 0.5
M0B_MAG_W = 0.3
M0B_DIR_W = 0.3
M0B_EV_W = 1.0
M0B_DEVICE = "cuda"
BARRIER_CLASSES = 3


# ---------------------------------------------------------------------------
# feature builder (chunked, deterministic, writes to a float32 memmap)
# ---------------------------------------------------------------------------

def _nan(a: np.ndarray):
    return ~np.isfinite(a)


def _nan_agg(axis_fn, a, axis):
    """nan-агрегат с подавлением RuntimeWarning (все-NaN lead-padded строки)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return axis_fn(a, axis=axis)


def _window_aggs(seq: np.ndarray, windows: tuple[int, ...]) -> np.ndarray:
    """(K, L, F) → (K, len(windows)*3*F) float32; mean/std/last per window.

    Only the *last* ``w`` strictly-prior bars (``t in [L-w, L)``) of each row are
    used; all-NaN lead-padded rows yield NaN aggregates (imputed later).  The
    per-window ``last`` equals the feature vector of the bar at distance ``1``
    (the 62 "hourly features"), ``3``, and ``31`` — strictly prior by
    construction (the tensor itself is strictly-prior, df-b1 QA).
    """
    K, L, F = seq.shape
    out = np.empty((K, len(windows) * 3 * F), dtype=np.float32)
    col = 0
    for w in windows:
        w_row = seq[:, L - w:, :].astype(np.float32, copy=False)
        out[:, col:col + F] = _nan_agg(np.nanmean, w_row, 1)
        col += F
        out[:, col:col + F] = _nan_agg(np.nanstd, w_row, 1)
        col += F
        out[:, col:col + F] = w_row[:, -1, :]
        col += F
    return out


def _subhour_mean_std_last(x: np.ndarray) -> np.ndarray:
    """(K, B, F) → (K, 3*F) float32 (mean/std/last over buckets)."""
    x = x.astype(np.float32, copy=False)
    return np.concatenate(
        [_nan_agg(np.nanmean, x, 1), _nan_agg(np.nanstd, x, 1), x[:, -1, :]],
        axis=1)


def build_feature_matrix(
    seq: np.ndarray, sub5: np.ndarray, sub15: np.ndarray, auc: np.ndarray,
    cross: np.ndarray, out_path: Path, blocks: Iterable[str] = _BLOCKS,
    chunk: int = 40_000,
) -> Path:
    """Build the (N, F) float32 feature matrix from the df-b1 tensors.

    Processes rows in ``chunk`` slices (memmap sources stay on disk), writes to
    ``out_path``.  ``blocks`` selects the feature branches (ablation).  Strictly
    deterministic (no RNG).  Returns ``out_path``.
    """
    blocks = tuple(blocks)
    N = seq.shape[0]
    F = sum(_BLOCK_N[b] for b in blocks)
    sl = feature_block_slices(blocks)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                    shape=(N, F))
    try:
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            cols: list[np.ndarray] = []
            if "seq" in blocks:
                a, b = sl["seq"]
                cols.append(_window_aggs(seq[s:e], SEQ_WINDOWS))
            if "subhour" in blocks:
                a, b = sl["subhour"]
                m5 = _subhour_mean_std_last(sub5[s:e])
                m15 = _subhour_mean_std_last(sub15[s:e])
                auc_c = auc[s:e].astype(np.float32, copy=False)
                cols.append(np.concatenate([m5, m15, auc_c], axis=1))
            if "cross" in blocks:
                cols.append(cross[s:e].astype(np.float32, copy=False))
            out[s:e] = np.concatenate(cols, axis=1)
        out.flush()
    finally:
        del out
    return out_path


# ---------------------------------------------------------------------------
# imputation protocol (mirrors cvm.fold_stats/impute on selected rows)
# ---------------------------------------------------------------------------

def m0_fold_stats(X: np.ndarray, rows: np.ndarray) -> dict:
    """Per-feature median (and mean/std) on the fold-train rows (protocol D3).

    Semantics identical to ``nn_robot.data.hg_d3_cv.fold_stats``: median
    imputation; all-NaN column → median 0; z-stats computed on the *imputed*
    matrix; std clamped ≥ 1e-9 → 1.0.
    """
    M = np.asarray(X, dtype=np.float32)[rows]
    median = _nan_agg(np.nanmedian, M, 0)
    median = np.where(np.isfinite(median), median, 0.0)
    Xi = np.where(np.isfinite(M), M, median)
    mean = _nan_agg(np.nanmean, Xi, 0)
    std = _nan_agg(np.nanstd, Xi, 0)
    std = np.where(np.isfinite(std) & (std >= 1e-9), std, 1.0)
    return {"median": median, "mean": mean, "std": std}


def m0_gather_impute(X: np.ndarray, stats: dict, rows: np.ndarray, *,
                     standardize: bool = False) -> np.ndarray:
    """Gather ``rows`` and median-impute (optionally z-score) them (protocol D3)."""
    M = np.asarray(X, dtype=np.float32)[rows].copy()
    bad = ~np.isfinite(M)
    if bad.any():
        M[bad] = stats["median"][np.nonzero(bad)[1]]
    if standardize:
        M = (M - stats["mean"]) / stats["std"]
    return M


# ---------------------------------------------------------------------------
# M0a — GBDT-bigmove (XGBoost-GPU): score + big4 + barrier
# ---------------------------------------------------------------------------

def _xgb_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == "cpu":
        return "cpu"            # явный CPU разрешён (тесты/smoke; RULES 6)
    if d in ("gpu", "cuda"):
        if not cuda_available_torch():
            raise RuntimeError(
                "M0a: XGBoost device='cuda' запрошен, но CUDA недоступна (RULES 6); "
                "тихий переход на CPU запрещён")
        return "cuda"
    raise ValueError(f"unknown M0a device {device!r}")


def fit_predict_m0a(
    X: np.ndarray, *, tr: np.ndarray, pr: np.ndarray,
    y_score: np.ndarray, y_big: np.ndarray | None, y_bar: np.ndarray | None,
    n_est: int = M0A_N_EST, seed: int = M0A_SEED, device: str = "gpu",
) -> dict:
    """M0a: XGBoost-GPU score + big4/barrier classifiers for one fold.

    ``X`` — (N, F) median-imputed float32 (non-standardized).  ``tr``/``pr`` —
    global row ids.  The score regressor trains on finite ``y_score
    (ret_net_h24)`` rows; big4 on finite binary ``y_big``; barrier on finite
    3-class ``y_bar``.  Returns predictions + meta (all deterministic).
    """
    dev = _xgb_device(device)
    import xgboost as xgb
    Xtr = np.ascontiguousarray(np.asarray(X, dtype=np.float32)[tr])
    Xpr = np.ascontiguousarray(np.asarray(X, dtype=np.float32)[pr])
    meta = {"engine": "xgboost", "device": dev,
            "n_est": int(n_est), "seed": int(seed)}

    fin_s = np.isfinite(np.asarray(y_score, dtype=np.float64)[tr])
    p_s = {k: v for k, v in _M0A_PARAMS.items() if k != "n_estimators"}
    p_s.pop("random_state", None)
    p_s["device"] = dev
    r_s = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=int(n_est),
                           random_state=int(seed), **p_s)
    r_s.fit(Xtr[fin_s], np.asarray(y_score, dtype=np.float32)[tr][fin_s])
    score = r_s.predict(Xpr)
    meta["score_n_fit"] = int(fin_s.sum())

    out = {"score": score, "meta": meta}
    if y_big is not None:
        fin_b = np.isfinite(np.asarray(y_big, dtype=np.float64)[tr])
        c_b = xgb.XGBClassifier(objective="binary:logistic",
                                n_estimators=int(n_est),
                                random_state=int(seed), **p_s)
        lbl = np.asarray(y_big, dtype=np.float32)[tr][fin_b]
        if len(np.unique(lbl.astype(int))) < 2:
            c_b = None
        else:
            c_b.fit(Xtr[fin_b], lbl.astype(int))
        out["big4_prob"] = (
            c_b.predict_proba(Xpr)[:, 1] if c_b is not None
            else np.full(len(pr), np.nan, dtype=np.float32))
        out["meta"]["big4_n_fit"] = int(fin_b.sum())
    if y_bar is not None:
        fin_bar = np.isfinite(np.asarray(y_bar, dtype=np.float64)[tr])
        c_bar = xgb.XGBClassifier(objective="multi:softprob",
                                  num_class=BARRIER_CLASSES,
                                  n_estimators=int(n_est),
                                  random_state=int(seed), **p_s)
        lbl = np.asarray(y_bar, dtype=np.float32)[tr][fin_bar]
        if len(np.unique(lbl.astype(int))) < 2:
            c_bar = None
        else:
            c_bar.fit(Xtr[fin_bar], lbl.astype(int))
        out["barrier_prob"] = (
            c_bar.predict_proba(Xpr) if c_bar is not None
            else np.full((len(pr), BARRIER_CLASSES), np.nan, dtype=np.float32))
        out["meta"]["barrier_n_fit"] = int(fin_bar.sum())
    return out


# ---------------------------------------------------------------------------
# M0b — MLP-4heads (протокол n1: 5 сидов, фикс. эпофы, bf16, seeded batches)
# ---------------------------------------------------------------------------

def m0b_cuda_guard() -> None:
    """Fail-fast: M0b обязан работать на CUDA (RULES 6)."""
    if not cuda_available_torch():
        raise RuntimeError(
            "M0b MLP-4heads requires CUDA (RULES 6); refusing a silent CPU "
            "fallback. device='cpu' допустим только явно (тесты/smoke).")


def m0b_torch_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == "cpu":
        return "cpu"
    if d in ("gpu", "cuda"):
        m0b_cuda_guard()
        return "cuda"
    raise ValueError(f"unknown M0b device {device!r}")


import torch  # noqa: E402
from torch import nn  # noqa: E402


class M0MLPMultitask(nn.Module):
    """Trunk 512-256 (как n1) + 4 головы: barrier / magnitude / direction / ev.

    ``ev`` — регрессия на z-нормированный ``ret_net_h24`` (скор книги судьи);
    magnitude/direction/barrier — вспомогательные головы (evidence/precision).
    """

    def __init__(self, n_feat: int, hidden: tuple[int, int] = M0B_HIDDEN,
                 barrier_classes: int = BARRIER_CLASSES):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_feat, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )
        self.barrier = nn.Linear(hidden[1], barrier_classes)
        self.magnitude = nn.Linear(hidden[1], 1)
        self.direction = nn.Linear(hidden[1], 1)
        self.ev = nn.Linear(hidden[1], 1)

    def forward(self, x):
        h = self.trunk(x)
        return (self.barrier(h), self.magnitude(h).squeeze(-1),
                self.direction(h).squeeze(-1), self.ev(h).squeeze(-1))


def _m0b_loss(b, mg, d, ev, rows, t_bar, t_mag, t_dir, t_ev, *, device,
              weights):
    """Мультиголовая потеря батча (autocast-контекст активен); маски по fin."""
    from torch.nn import functional as F
    loss = torch.zeros((), dtype=torch.float32, device=device)
    fin_bar = torch.isfinite(t_bar[rows])
    if bool(fin_bar.any()):
        loss = loss + weights["barrier"] * F.cross_entropy(
            b.float()[fin_bar], t_bar[rows][fin_bar].long())
    fin_mag = torch.isfinite(t_mag[rows])
    if bool(fin_mag.any()):
        loss = loss + weights["magnitude"] * F.binary_cross_entropy_with_logits(
            mg.float()[fin_mag], t_mag[rows][fin_mag])
    fin_dir = torch.isfinite(t_dir[rows])
    if bool(fin_dir.any()):
        loss = loss + weights["direction"] * F.binary_cross_entropy_with_logits(
            d.float()[fin_dir], t_dir[rows][fin_dir])
    fin_ev = torch.isfinite(t_ev[rows])
    if bool(fin_ev.any()):
        loss = loss + weights["ev"] * F.mse_loss(ev.float()[fin_ev],
                                                 t_ev[rows][fin_ev])
    return loss


def _m0b_fit_seed(factory, Xa, tr_fr, pr_rows, y, slot_of, seed, device,
                  n_epochs, batch_rows, lr, wd, weights) -> tuple:
    """Один сид: фикс. эпофы, seeded shuffled slot-батчи, bf16; ev-скор."""
    dev_name = m0b_torch_device(device)
    dev = torch.device(dev_name)
    t_bar = torch.from_numpy(np.asarray(y["barrier"], dtype=np.float32)).to(dev)
    t_mag = torch.from_numpy(np.asarray(y["magnitude"], dtype=np.float32)).to(dev)
    t_dir = torch.from_numpy(np.asarray(y["direction"], dtype=np.float32)).to(dev)
    t_ev = torch.from_numpy(np.asarray(y["ev"], dtype=np.float32)).to(dev)

    with deterministic_torch(int(seed)):
        net = factory().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=float(lr),
                                weight_decay=float(wd))
        for ep in range(int(n_epochs)):
            rng = np.random.default_rng(int(seed) * 100_003 + int(ep))
            blocks = n1m._epoch_blocks(tr_fr, slot_of, rng)
            net.train()
            for rows, _pairs in n1m._slot_batches(blocks, int(batch_rows)):
                xb = torch.from_numpy(np.ascontiguousarray(Xa[rows])).to(dev)
                opt.zero_grad()
                with _amp_ctx(dev_name, True):
                    b, mg, d, ev = net(xb)
                    loss = _m0b_loss(b, mg, d, ev, rows, t_bar, t_mag, t_dir,
                                     t_ev, device=dev, weights=weights)
                loss.backward()
                opt.step()
    net.eval()
    pr_score = np.full(len(pr_rows), np.nan)
    pr_bar = np.full((len(pr_rows), BARRIER_CLASSES), np.nan)
    pr_mag = np.full(len(pr_rows), np.nan)
    pr_dir = np.full(len(pr_rows), np.nan)
    bs = int(batch_rows)
    with torch.no_grad():
        for s in range(0, len(pr_rows), bs):
            rows = pr_rows[s:s + bs]
            xb = torch.from_numpy(np.ascontiguousarray(Xa[rows])).to(dev)
            with _amp_ctx(dev_name, True):
                b, mg, d, ev = net(xb)
            pr_bar[s:s + bs] = b.float().cpu().numpy()
            pr_mag[s:s + bs] = mg.float().cpu().numpy()
            pr_dir[s:s + bs] = d.float().cpu().numpy()
            pr_score[s:s + bs] = ev.float().cpu().numpy()
    return {"score": pr_score, "barrier": pr_bar, "magnitude": pr_mag,
            "direction": pr_dir}


def fit_predict_m0b(
    X: np.ndarray, *, tr: np.ndarray, pr: np.ndarray, y: dict,
    slot_of: np.ndarray, seeds=M0B_SEEDS, device: str = "gpu",
    n_epochs: int = M0B_EPOCHS, batch_rows: int = M0B_BATCH,
    lr: float = M0B_LR, wd: float = M0B_WD, weights: dict | None = None,
) -> tuple:
    """M0b: детерминированный 5-сидовый ансамбль MLP-4heads, OOF-скор (ev).

    ``X`` — (N, F) float32 imputed **и z-скоренный** (train mean/std фолда).
    ``tr``/``pr`` — глобальные row-ids; ``slot_of`` — slot_row (N,).
    ``y`` = {'barrier','magnitude','direction','ev'} (N,) с NaN; 'ev' — уже
    z-нормированный ``ret_net_h24`` (аффинный — ранжирование судьи неизменно).
    Возвращает ``(mean_score, meta)`` — усреднённый по сидам ev-скор + inf seeds.
    """
    if device in ("gpu", "cuda"):
        m0b_cuda_guard()
    Xa = np.asarray(X, dtype=np.float32)
    if Xa.ndim != 2:
        raise ValueError(f"M0b: X must be 2-D, got {Xa.ndim}")
    tr_fr = np.asarray(tr, dtype=np.int64)
    tr_fr = tr_fr[np.isfinite(np.asarray(y["ev"], dtype=np.float64)[tr_fr])]
    pr_rows = np.asarray(pr, dtype=np.int64)
    if len(tr_fr) < 64:
        raise ValueError(f"M0b: too few finite-ev train rows ({len(tr_fr)})")
    w = dict(barrier=M0B_BAR_W, magnitude=M0B_MAG_W, direction=M0B_DIR_W,
             ev=M0B_EV_W) if weights is None else dict(weights)
    n_feat = Xa.shape[1]

    def factory():
        return M0MLPMultitask(n_feat)

    acc = np.zeros(len(pr_rows))
    metas = []
    for sd in seeds:
        r = _m0b_fit_seed(factory, Xa, tr_fr, pr_rows, y, slot_of, int(sd),
                          device, n_epochs, batch_rows, lr, wd, w)
        metas.append({"seed": int(sd), "epochs": int(n_epochs),
                      "n_train": int(len(tr_fr))})
        acc += np.asarray(r["score"], dtype=np.float64)
    return acc / len(seeds), metas


def m0b_zscore_ev(y_ev: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, float, float]:
    """z-нормировка таргета ev на train-фолде (mean/std только по train).

    Возвращает ``(y_z (N,) NaN-preserving), mu, sigma`` — аффинное преобразование,
    ранжирование судьи по поределённому скору идентично ранжированию по ``y``.
    """
    y = np.asarray(y_ev, dtype=np.float64).copy()
    fin = np.isfinite(np.asarray(y_ev, dtype=np.float64)[rows])
    mu = float(np.mean(y_ev[rows][fin])) if fin.any() else 0.0
    sg = float(np.std(y_ev[rows][fin])) if fin.any() else 1.0
    if not np.isfinite(sg) or sg < 1e-12:
        sg = 1.0
    y[rows] = (y_ev[rows] - mu) / sg
    return y, mu, sg


__all__ = [
    "SEQ_LEN", "SEQ_WINDOWS", "N_HOUR_FEAT", "N_SEQ_AGG", "N_SUBHOUR",
    "N_CROSS", "N_FEATURES", "feature_block_slices", "build_feature_matrix",
    "m0_fold_stats", "m0_gather_impute",
    "M0A_ENGINE", "M0A_N_EST", "M0A_MAX_DEPTH", "M0A_LR", "M0A_MIN_CHILD",
    "M0A_SUBSAMPLE", "M0A_COLSAMPLE", "M0A_SEED",
    "fit_predict_m0a",
    "M0B_SEEDS", "M0B_HIDDEN", "M0B_BATCH", "M0B_EPOCHS", "M0B_LR", "M0B_WD",
    "M0B_BAR_W", "M0B_MAG_W", "M0B_DIR_W", "M0B_EV_W", "M0B_DEVICE",
    "BARRIER_CLASSES", "M0MLPMultitask", "m0b_cuda_guard", "m0b_torch_device",
    "_m0b_loss", "_m0b_fit_seed", "fit_predict_m0b", "m0b_zscore_ev",
]
